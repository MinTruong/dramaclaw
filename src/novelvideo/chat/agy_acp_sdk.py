"""Antigravity CLI (``agy acp --stdio``) chat backend adapter.

Speaks ACP (Agent Client Protocol) JSON-RPC 2.0 over stdin/stdout and emits
normalized ``ChatBackendEvent`` records compatible with ``LiveTurnProjector``
and DramaClaw's chat streaming pipeline.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from novelvideo.chat.runtime_port import ChatBackendEvent

logger = logging.getLogger(__name__)

ACP_PROTOCOL_VERSION = 1
ACP_STDIO_LINE_LIMIT_BYTES = 4 * 1024 * 1024
MAX_IMAGE_ATTACHMENT_BYTES = 10 * 1024 * 1024
_SUPPORTED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_INITIALIZE_TIMEOUT_SECONDS = 30.0
_SESSION_SETUP_TIMEOUT_SECONDS = 30.0
_CANCEL_TERMINATE_TIMEOUT_SECONDS = 5.0
_TURN_IDLE_TIMEOUT_SECONDS = 180.0
_TURN_MAX_TIMEOUT_SECONDS = 900.0
_IDLE_TIMEOUT_ENV = "DRAMACLAW_AGY_IDLE_TIMEOUT_SECONDS"
_MAX_TIMEOUT_ENV = "DRAMACLAW_AGY_MAX_TIMEOUT_SECONDS"
_ALLOWED_MCP_SERVERS = frozenset(
    {"dramaclaw", "dramaclaw_workflows", "dramaclaw_interactive_story"}
)
_ALLOWED_SERVER_TOOL_PREFIXES: dict[str, tuple[str, ...]] = {
    "dramaclaw": ("dramaclaw_", "freezone_"),
    "dramaclaw_interactive_story": ("dramaclaw_",),
    "dramaclaw_workflows": ("workflow_",),
}
_DENIED_TOOL_KINDS = frozenset(
    {"execute", "edit", "delete", "move", "fetch", "switch_mode"}
)
_SERVER_SEPARATORS = (".", ":", "__")
_MCP_TOOL_IDENT_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SERVER_FIELD_KEYS = ("server", "serverName", "mcpServer")
_TOOL_STATUS_TO_WIRE = {
    "pending": "inProgress",
    "in_progress": "inProgress",
    "inProgress": "inProgress",
    "completed": "completed",
    "failed": "failed",
    "cancelled": "declined",
    "declined": "declined",
}
_TERMINAL_TOOL_STATUSES = frozenset({"completed", "failed", "cancelled", "declined"})

_LIVE_THREADS: dict[str, AgyAcpThread] = {}
_LIVE_THREADS_LOCK = threading.Lock()


class _AcpRpcError(RuntimeError):
    """Raised when the ACP server returns a JSON-RPC error object."""

    def __init__(self, error: Any) -> None:
        self.error = error
        message = error.get("message") if isinstance(error, dict) else str(error)
        super().__init__(str(message or "ACP JSON-RPC error"))


def _now_ms() -> int:
    return int(time.time() * 1000)


def _format_acp_mcp_servers(
    mcp_servers: dict[str, dict[str, Any]],
    env: dict[str, str],
) -> list[dict[str, Any]]:
    """Convert DramaClaw MCP config dicts to ACP ``mcpServers`` entries.

    Reads only explicitly listed ``env_vars`` from ``env`` so unrelated
    credentials are never forwarded implicitly. ``enabled_tools`` is enforced
    client-side in ``_is_allowed_mcp_tool`` and ``tool_timeout_sec`` is
    intentionally omitted from the wire payload because ACP stdio server
    entries define only ``name``, ``command``, ``args``, and ``env``.
    """
    formatted: list[dict[str, Any]] = []
    for name, cfg in mcp_servers.items():
        if not isinstance(cfg, dict):
            continue
        command = cfg.get("command")
        if not isinstance(command, str) or not command.strip():
            continue
        args = [str(arg) for arg in (cfg.get("args") or ())]
        env_vars = cfg.get("env_vars") or ()
        server_env = [
            {"name": str(key), "value": str(env[key])}
            for key in env_vars
            if key in env
        ]
        formatted.append(
            {
                "name": str(name),
                "command": command,
                "args": args,
                "env": server_env,
            }
        )
    return formatted


def _split_tool_name_with_sep(
    title: str, *, allow_slash: bool = False
) -> tuple[str, str, str]:
    """Extract ``(server, tool, separator)`` when ``title`` carries an MCP prefix."""
    text = title.strip()
    if text.startswith("mcp__"):
        rest = text[5:]
        if "__" in rest:
            server, tool = rest.split("__", 1)
            return server.strip(), tool.strip(), "__"
        return "", text, ""
    separators = (*_SERVER_SEPARATORS, "/") if allow_slash else _SERVER_SEPARATORS
    for sep in separators:
        if sep in text:
            server, tool = text.split(sep, 1)
            if server.strip() and tool.strip():
                return server.strip(), tool.strip(), sep
    return "", text, ""


def _split_tool_name(title: str) -> tuple[str, str]:
    """Extract ``(server, tool)`` when ``title`` carries an MCP server prefix."""
    server, tool, _sep = _split_tool_name_with_sep(title, allow_slash=True)
    return server, tool


def _resolve_timeout_seconds(
    explicit: float | None,
    env_name: str,
    default: float,
) -> float:
    for candidate in (explicit, os.environ.get(env_name)):
        if candidate is None or candidate == "":
            continue
        try:
            parsed = float(candidate)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed) and parsed > 0:
            return parsed
    return float(default)


def _enabled_tools_for_server(
    mcp_servers: dict[str, dict[str, Any]] | None,
    server_name: str,
) -> frozenset[str] | None:
    if not mcp_servers:
        return None
    cfg = mcp_servers.get(server_name)
    if not isinstance(cfg, dict) or "enabled_tools" not in cfg:
        return None
    raw = cfg["enabled_tools"]
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset()
    return frozenset(str(item).strip() for item in raw if str(item).strip())


def _is_allowed_mcp_tool(
    tool_call: dict[str, Any],
    *,
    mcp_servers: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Allow only non-native DramaClaw MCP server tool permission requests."""
    kind = str(tool_call.get("kind") or "").strip().lower()
    if kind in _DENIED_TOOL_KINDS:
        return False

    explicit_servers: list[str] = []
    for key in _SERVER_FIELD_KEYS:
        if key not in tool_call or tool_call[key] is None:
            continue
        value = tool_call[key]
        if not isinstance(value, str):
            return False
        cleaned = value.strip()
        if cleaned:
            explicit_servers.append(cleaned)

    title = str(tool_call.get("title") or "").strip()
    if explicit_servers:
        if len(set(explicit_servers)) != 1:
            return False
        explicit_server = explicit_servers[0]
        if explicit_server not in _ALLOWED_MCP_SERVERS or not title:
            return False
        server, tool, sep = _split_tool_name_with_sep(title, allow_slash=True)
        if server:
            if server != explicit_server or not _MCP_TOOL_IDENT_RE.fullmatch(tool):
                return False
            if sep in {".", ":"} and "_" not in tool:
                return False
            matched_server, matched_tool = server, tool
        else:
            if (
                not _MCP_TOOL_IDENT_RE.fullmatch(title)
                or "_" not in title
                or not title.startswith(_ALLOWED_SERVER_TOOL_PREFIXES[explicit_server])
            ):
                return False
            matched_server, matched_tool = explicit_server, title
    else:
        server, tool, sep = _split_tool_name_with_sep(title, allow_slash=False)
        if server not in _ALLOWED_MCP_SERVERS or not _MCP_TOOL_IDENT_RE.fullmatch(tool):
            return False
        if sep in {".", ":"} and "_" not in tool:
            return False
        matched_server, matched_tool = server, tool

    enabled = _enabled_tools_for_server(mcp_servers, matched_server)
    if enabled is not None and matched_tool not in enabled:
        return False
    return True


def _choose_permission_option(options: Any, *, allow: bool) -> str | None:
    """Select an ACP permission ``optionId`` without escalating to ``allow_always``."""
    target = "allow_once" if allow else "reject_once"
    if not isinstance(options, list):
        return None
    for opt in options:
        if isinstance(opt, dict) and str(opt.get("kind") or "").strip() == target:
            option_id = str(opt.get("optionId") or "").strip()
            return option_id or target
    for opt in options:
        if isinstance(opt, dict) and str(opt.get("optionId") or "").strip() == target:
            return target
    if allow:
        # Deny closed when allow_once is absent rather than picking allow_always.
        return _choose_permission_option(options, allow=False)
    for opt in options:
        if (
            isinstance(opt, dict)
            and str(opt.get("kind") or "").strip().startswith("reject")
        ):
            option_id = str(opt.get("optionId") or "").strip()
            if option_id:
                return option_id
    return None


def _permission_result(
    params: dict[str, Any],
    *,
    mcp_servers: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tool_call = params.get("toolCall")
    tool_dict = tool_call if isinstance(tool_call, dict) else {}
    allow = _is_allowed_mcp_tool(tool_dict, mcp_servers=mcp_servers)
    option_id = _choose_permission_option(params.get("options"), allow=allow)
    logger.debug(
        "agy_acp_permission tool=%s kind=%s allow=%s option=%s",
        str(tool_dict.get("title") or ""),
        str(tool_dict.get("kind") or ""),
        allow,
        option_id or "cancelled",
    )
    if option_id is None:
        return {"outcome": {"outcome": "cancelled"}}
    return {"outcome": {"outcome": "selected", "optionId": option_id}}


def _extract_text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if value.get("type") == "text" and isinstance(value.get("text"), str):
            return value["text"]
        if "content" in value:
            return _extract_text_content(value["content"])
        return ""
    if isinstance(value, list):
        return "".join(_extract_text_content(part) for part in value)
    return ""


def _sniff_image_mime(raw: bytes) -> str | None:
    """Detect supported image MIME types from magic bytes."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw[:6] in {b"GIF87a", b"GIF89a"}:
        return "image/gif"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def _encode_image_attachment_block(raw_path: Path | str) -> dict[str, Any]:
    """Validate and base64-encode a local image file as an ACP image block."""
    path = Path(raw_path)
    label = path.name or "<image>"
    suffix = path.suffix.lower()
    if suffix and suffix not in _SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image attachment type: {label}")
    try:
        st = path.stat()
    except OSError as exc:
        raise ValueError(f"Missing or unreadable image attachment: {label}") from exc
    if not path.is_file():
        raise ValueError(f"Missing or unreadable image attachment: {label}")
    if st.st_size <= 0:
        raise ValueError(f"Empty image attachment: {label}")
    if st.st_size > MAX_IMAGE_ATTACHMENT_BYTES:
        raise ValueError(
            f"Image attachment exceeds {MAX_IMAGE_ATTACHMENT_BYTES} byte limit: {label}"
        )
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_IMAGE_ATTACHMENT_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"Missing or unreadable image attachment: {label}") from exc
    if not raw:
        raise ValueError(f"Empty image attachment: {label}")
    if len(raw) > MAX_IMAGE_ATTACHMENT_BYTES:
        raise ValueError(
            f"Image attachment exceeds {MAX_IMAGE_ATTACHMENT_BYTES} byte limit: {label}"
        )
    mime_type = _sniff_image_mime(raw)
    if mime_type is None:
        raise ValueError(f"Unsupported or invalid image attachment: {label}")
    return {
        "type": "image",
        "mimeType": mime_type,
        "data": base64.b64encode(raw).decode("ascii"),
    }


def _build_prompt_blocks(
    prompt: str,
    context_prefix: str,
    image_paths: Sequence[Path],
) -> list[dict[str, Any]]:
    if context_prefix and prompt:
        text = f"{context_prefix}\n\n{prompt}"
    else:
        text = context_prefix or prompt
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for path in image_paths:
        blocks.append(_encode_image_attachment_block(path))
    return blocks


def _meta_params(developer_instructions: str) -> dict[str, Any]:
    if not developer_instructions:
        return {}
    return {
        "_meta": {
            "antigravity": {
                "systemPrompt": {"append": developer_instructions},
            }
        }
    }


def _display_tool_name(server: str, tool: str) -> str:
    return f"{server}.{tool}" if server else tool


class _TurnNormalizer:
    """Translate ACP ``session/update`` payloads into ``ChatBackendEvent``s."""

    def __init__(self, *, session_id: str, turn_id: str) -> None:
        self.session_id = session_id
        self.turn_id = turn_id
        self.assistant_text = ""
        self._msg_seq = 0
        self._msg_item_id: str | None = None
        self._msg_text = ""
        self._rsn_seq = 0
        self._rsn_item_id: str | None = None
        self._rsn_text = ""
        self._tools: dict[str, dict[str, Any]] = {}

    def _close_thought(self) -> list[ChatBackendEvent]:
        if self._rsn_item_id is None:
            return []
        item_id, text = self._rsn_item_id, self._rsn_text
        self._rsn_item_id = None
        self._rsn_text = ""
        return [
            ChatBackendEvent(
                type="item_completed",
                item={"id": item_id, "type": "reasoning", "summary": [text]},
                item_id=item_id,
                text=text,
                thread_id=self.session_id,
                turn_id=self.turn_id,
            )
        ]

    def _close_message(self) -> list[ChatBackendEvent]:
        if self._msg_item_id is None:
            return []
        item_id, text = self._msg_item_id, self._msg_text
        self._msg_item_id = None
        self._msg_text = ""
        return [
            ChatBackendEvent(
                type="item_completed",
                item={"id": item_id, "type": "agentMessage", "text": text},
                item_id=item_id,
                text=text,
                thread_id=self.session_id,
                turn_id=self.turn_id,
            )
        ]

    def close_open_text_items(self) -> list[ChatBackendEvent]:
        return [*self._close_thought(), *self._close_message()]

    def handle_update(self, update: dict[str, Any]) -> list[ChatBackendEvent]:
        kind = str(update.get("sessionUpdate") or "").strip()
        if kind == "agent_thought_chunk":
            return self._handle_thought_chunk(update)
        if kind == "agent_message_chunk":
            return self._handle_message_chunk(update)
        if kind == "tool_call":
            return self._handle_tool_call(update)
        if kind == "tool_call_update":
            return self._handle_tool_call_update(update)
        return []

    def _handle_thought_chunk(self, update: dict[str, Any]) -> list[ChatBackendEvent]:
        chunk = _extract_text_content(update.get("content"))
        if not chunk:
            return []
        events = self._close_message()
        if self._rsn_item_id is None:
            self._rsn_seq += 1
            self._rsn_item_id = f"rsn-{self.turn_id}-{self._rsn_seq}"
            self._rsn_text = ""
            events.append(
                ChatBackendEvent(
                    type="item_started",
                    item={"id": self._rsn_item_id, "type": "reasoning", "summary": []},
                    item_id=self._rsn_item_id,
                    started_at_ms=_now_ms(),
                    thread_id=self.session_id,
                    turn_id=self.turn_id,
                    native_kind="agent_thought_chunk",
                )
            )
        self._rsn_text += chunk
        events.append(
            ChatBackendEvent(
                type="item_delta",
                item_id=self._rsn_item_id,
                name="reasoning",
                text=chunk,
                summary_index=0,
                thread_id=self.session_id,
                turn_id=self.turn_id,
                native_kind="agent_thought_chunk",
            )
        )
        return events

    def _handle_message_chunk(self, update: dict[str, Any]) -> list[ChatBackendEvent]:
        chunk = _extract_text_content(update.get("content"))
        if not chunk:
            return []
        events = self._close_thought()
        if self._msg_item_id is None:
            self._msg_seq += 1
            self._msg_item_id = f"msg-{self.turn_id}-{self._msg_seq}"
            self._msg_text = ""
            events.append(
                ChatBackendEvent(
                    type="item_started",
                    item={"id": self._msg_item_id, "type": "agentMessage", "text": ""},
                    item_id=self._msg_item_id,
                    started_at_ms=_now_ms(),
                    thread_id=self.session_id,
                    turn_id=self.turn_id,
                    native_kind="agent_message_chunk",
                )
            )
        self._msg_text += chunk
        self.assistant_text += chunk
        events.append(
            ChatBackendEvent(
                type="item_delta",
                item_id=self._msg_item_id,
                name="text",
                text=chunk,
                thread_id=self.session_id,
                turn_id=self.turn_id,
                native_kind="agent_message_chunk",
            )
        )
        return events

    def _handle_tool_call(self, update: dict[str, Any]) -> list[ChatBackendEvent]:
        events = self.close_open_text_items()
        call_id = str(
            update.get("toolCallId")
            or update.get("tool_call_id")
            or update.get("id")
            or f"tc-{len(self._tools) + 1}"
        )
        title = str(update.get("title") or "").strip()
        server, tool = _split_tool_name(title)
        status = str(update.get("status") or "in_progress").strip().lower()
        started_status = (
            "inProgress"
            if status in _TERMINAL_TOOL_STATUSES
            else _TOOL_STATUS_TO_WIRE.get(status, "inProgress")
        )
        raw_input = update.get("rawInput", update.get("input", update.get("arguments")))
        display_name = _display_tool_name(server, tool)
        item: dict[str, Any] = {
            "id": call_id,
            "type": "mcpToolCall",
            "server": server,
            "tool": tool,
            "status": started_status,
            "arguments": raw_input if raw_input is not None else {},
        }
        self._tools[call_id] = {
            "item": item,
            "raw_input": raw_input,
            "started": True,
            "closed": False,
        }
        events.append(
            ChatBackendEvent(
                type="item_started",
                item=dict(item),
                item_id=call_id,
                call_id=call_id,
                name=display_name,
                status=status,
                input=raw_input,
                started_at_ms=_now_ms(),
                thread_id=self.session_id,
                turn_id=self.turn_id,
                native_kind="tool_call",
                lifecycle_only=True,
            )
        )
        events.append(
            ChatBackendEvent(
                type="tool_started",
                call_id=call_id,
                name=display_name,
                status=started_status,
                input=raw_input,
                text=f"\x1b[90m• Running MCP\x1b[0m {display_name}\n",
                thread_id=self.session_id,
                turn_id=self.turn_id,
                native_kind="tool_call",
            )
        )
        if status in _TERMINAL_TOOL_STATUSES:
            events.extend(
                self._handle_tool_call_update(
                    {**update, "toolCallId": call_id, "status": status},
                    native_kind="tool_call",
                )
            )
        return events

    def _handle_tool_call_update(
        self, update: dict[str, Any], *, native_kind: str = "tool_call_update"
    ) -> list[ChatBackendEvent]:
        call_id = str(
            update.get("toolCallId")
            or update.get("tool_call_id")
            or update.get("id")
            or ""
        )
        if not call_id:
            return []
        state = self._tools.get(call_id)
        if state is None:
            server, tool = _split_tool_name(str(update.get("title") or "").strip())
            state = {
                "item": {
                    "id": call_id,
                    "type": "mcpToolCall",
                    "server": server,
                    "tool": tool,
                    "status": "inProgress",
                    "arguments": {},
                },
                "raw_input": None,
                "started": False,
                "closed": False,
            }
            self._tools[call_id] = state
        if state["closed"]:
            return []

        item = state["item"]
        title = str(update.get("title") or "").strip()
        if title:
            item["server"], item["tool"] = _split_tool_name(title)
        if any(key in update for key in ("rawInput", "input", "arguments")):
            raw_input = update.get("rawInput", update.get("input", update.get("arguments")))
            state["raw_input"] = raw_input
            item["arguments"] = raw_input if raw_input is not None else {}

        status = str(update.get("status") or "").strip().lower()
        if status:
            item["status"] = _TOOL_STATUS_TO_WIRE.get(status, status)

        raw_output = update.get("rawOutput", update.get("output"))
        content_text = _extract_text_content(update.get("content"))
        structured = raw_output if isinstance(raw_output, dict) else None
        preview_text = content_text
        if not preview_text and raw_output is not None:
            preview_text = (
                raw_output
                if isinstance(raw_output, str)
                else json.dumps(raw_output, ensure_ascii=False)
            )
        if preview_text or structured is not None:
            result: dict[str, Any] = {
                "content": [{"type": "text", "text": preview_text}] if preview_text else []
            }
            if structured is not None:
                result["structuredContent"] = structured
            item["result"] = result

        error_obj = update.get("error")
        if status == "failed" and error_obj is None and preview_text:
            error_obj = {"message": preview_text}
        if error_obj is not None:
            item["error"] = error_obj if isinstance(error_obj, dict) else {"message": str(error_obj)}

        display_name = _display_tool_name(item["server"], item["tool"])
        if status in _TERMINAL_TOOL_STATUSES:
            state["closed"] = True
            wire_status = _TOOL_STATUS_TO_WIRE.get(status, status)
            output_value = raw_output if raw_output is not None else (preview_text or None)
            return [
                ChatBackendEvent(
                    type="item_completed",
                    item=dict(item),
                    item_id=call_id,
                    call_id=call_id,
                    name=display_name,
                    status=status,
                    input=state["raw_input"],
                    output=output_value,
                    structured=structured,
                    error=item.get("error"),
                    text=preview_text or None,
                    thread_id=self.session_id,
                    turn_id=self.turn_id,
                    native_kind=native_kind,
                ),
                ChatBackendEvent(
                    type="tool_updated",
                    call_id=call_id,
                    name=display_name,
                    status=wire_status,
                    input=state["raw_input"],
                    output=output_value,
                    structured=structured,
                    error=item.get("error"),
                    text=preview_text or f"\x1b[90m[{wire_status}]\x1b[0m {display_name}\n",
                    thread_id=self.session_id,
                    turn_id=self.turn_id,
                    native_kind=native_kind,
                ),
            ]
        if not state["started"]:
            state["started"] = True
            started_status = _TOOL_STATUS_TO_WIRE.get(status, "inProgress")
            return [
                ChatBackendEvent(
                    type="item_started",
                    item=dict(item),
                    item_id=call_id,
                    call_id=call_id,
                    name=display_name,
                    status=status or "in_progress",
                    input=state["raw_input"],
                    started_at_ms=_now_ms(),
                    thread_id=self.session_id,
                    turn_id=self.turn_id,
                    native_kind="tool_call_update",
                    lifecycle_only=True,
                ),
                ChatBackendEvent(
                    type="tool_started",
                    call_id=call_id,
                    name=display_name,
                    status=started_status,
                    input=state["raw_input"],
                    text=f"\x1b[90m• Running MCP\x1b[0m {display_name}\n",
                    thread_id=self.session_id,
                    turn_id=self.turn_id,
                    native_kind="tool_call_update",
                ),
            ]
        return []


def interrupt_live_agy_turn(session_id: str) -> bool:
    """Send ``session/cancel`` to an active ACP turn, terminating on timeout."""
    key = str(session_id or "").strip()
    if not key:
        return False
    with _LIVE_THREADS_LOCK:
        thread = _LIVE_THREADS.get(key)
    if thread is None:
        return False
    return thread.request_cancel()


class AgyAcpThread:
    """One logical ACP session implementing ``AgentRuntimeThreadPort``."""

    def __init__(self, client: AgyAcpClient, *, thread_id: str | None = None) -> None:
        self._client = client
        self.id: str | None = str(thread_id or "").strip() or None
        self._next_id = 0
        self._process: asyncio.subprocess.Process | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._cancelled = False
        self._turn_done_event: asyncio.Event | None = None
        self._cancel_task: asyncio.Task[None] | None = None

    def _alloc_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _write_json_nowait(self, payload: dict[str, Any]) -> bool:
        proc = self._process
        if proc is None or proc.stdin is None or proc.stdin.is_closing():
            return False
        try:
            raw = json.dumps(payload, ensure_ascii=False) + "\n"
            proc.stdin.write(raw.encode("utf-8"))
        except (OSError, ConnectionError, ValueError):
            return False
        return True

    async def _send_json(self, payload: dict[str, Any]) -> None:
        proc = self._process
        if proc is None or proc.stdin is None:
            raise RuntimeError("ACP subprocess stdin is unavailable")
        if not self._write_json_nowait(payload):
            raise RuntimeError("ACP subprocess stdin is unavailable")
        await proc.stdin.drain()

    async def _read_message(self) -> dict[str, Any] | None:
        proc = self._process
        if proc is None or proc.stdout is None:
            return None
        while True:
            line = await proc.stdout.readline()
            if not line:
                return None
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            msg = json.loads(text)
            if isinstance(msg, dict):
                return msg

    async def _handle_server_request(self, msg: dict[str, Any]) -> None:
        req_id = msg.get("id")
        method = msg.get("method")
        if method == "session/request_permission":
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            await self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": _permission_result(
                        params, mcp_servers=self._client.mcp_servers
                    ),
                }
            )
            return
        await self._send_json(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": "method not allowed"},
            }
        )

    async def _call(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float,
    ) -> dict[str, Any]:
        req_id = self._alloc_id()
        await self._send_json(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        )
        deadline = time.monotonic() + timeout
        while True:
            remaining = max(0.01, deadline - time.monotonic())
            msg = await asyncio.wait_for(self._read_message(), timeout=remaining)
            if msg is None:
                raise RuntimeError(f"ACP process exited while awaiting {method}")
            if "method" in msg and "id" in msg:
                await self._handle_server_request(msg)
                continue
            if msg.get("id") == req_id:
                if "error" in msg and msg["error"] is not None:
                    raise _AcpRpcError(msg["error"])
                result = msg.get("result")
                return result if isinstance(result, dict) else {}

    async def _open_session(self) -> str:
        formatted_servers = _format_acp_mcp_servers(
            self._client.mcp_servers, self._client.env
        )
        base_params: dict[str, Any] = {
            "cwd": str(self._client.cwd),
            "mcpServers": formatted_servers,
            **_meta_params(self._client.developer_instructions),
        }
        if self.id:
            try:
                loaded = await self._call(
                    "session/load",
                    {"sessionId": self.id, **base_params},
                    timeout=_SESSION_SETUP_TIMEOUT_SECONDS,
                )
                return str(loaded.get("sessionId") or self.id)
            except _AcpRpcError as exc:
                logger.warning(
                    "agy_acp_session_load_failed falling_back_to_new=true error=%s",
                    exc,
                )
        created = await self._call(
            "session/new",
            base_params,
            timeout=_SESSION_SETUP_TIMEOUT_SECONDS,
        )
        session_id = str(created.get("sessionId") or "").strip()
        if not session_id:
            raise RuntimeError("ACP session/new returned no sessionId")
        return session_id

    def request_cancel(self) -> bool:
        """Request graceful ``session/cancel`` on this thread's running loop."""
        proc = self._process
        loop = self._loop
        if (
            proc is None
            or loop is None
            or loop.is_closed()
            or proc.returncode is not None
        ):
            return False
        self._cancelled = True
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is loop:
            self._schedule_cancel()
        else:
            try:
                loop.call_soon_threadsafe(self._schedule_cancel)
            except RuntimeError:
                return False
        return True

    def _schedule_cancel(self) -> None:
        if self._cancel_task is not None and not self._cancel_task.done():
            return
        if self._loop is None or self._loop.is_closed():
            return
        proc = self._process
        wrote = False
        if self.id is not None:
            wrote = self._write_json_nowait(
                {
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": {"sessionId": self.id},
                }
            )
        if not wrote:
            if proc is not None and proc.returncode is None:
                with suppress(RuntimeError):
                    self._cancel_task = self._loop.create_task(self._stop_process())
            return
        with suppress(RuntimeError):
            self._cancel_task = self._loop.create_task(self._drain_and_terminate())

    async def _drain_and_terminate(self) -> None:
        proc = self._process
        if proc is not None and proc.stdin is not None:
            with suppress(OSError, ConnectionError):
                await proc.stdin.drain()
        if self._turn_done_event is not None:
            try:
                await asyncio.wait_for(
                    self._turn_done_event.wait(),
                    timeout=_CANCEL_TERMINATE_TIMEOUT_SECONDS,
                )
                return
            except asyncio.TimeoutError:
                pass
        await self._stop_process()

    async def _stop_process(self) -> None:
        proc = self._process
        if proc is None or proc.returncode is not None:
            return
        with suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            with suppress(ProcessLookupError):
                proc.kill()
            with suppress(Exception):
                await proc.wait()

    @staticmethod
    async def _drain_stderr(stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                return

    async def stream(
        self,
        prompt: str,
        *,
        image_paths: Sequence[Path] = (),
    ) -> AsyncIterator[ChatBackendEvent]:
        """Launch ``agy acp --stdio`` for one turn and yield normalized events."""
        prompt_blocks = _build_prompt_blocks(
            prompt, self._client.context_prefix, image_paths
        )
        self._loop = asyncio.get_running_loop()
        self._cancelled = False
        self._turn_done_event = asyncio.Event()
        self._cancel_task = None
        registered_id: str | None = None
        stderr_task: asyncio.Task[None] | None = None

        cmd = [str(self._client.cli_path), *self._client.cli_args]
        self._process = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self._client.cwd),
            env=self._client.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=ACP_STDIO_LINE_LIMIT_BYTES,
        )
        stderr_task = asyncio.create_task(self._drain_stderr(self._process.stderr))

        try:
            await self._call(
                "initialize",
                {
                    "protocolVersion": ACP_PROTOCOL_VERSION,
                    "clientCapabilities": {},
                },
                timeout=_INITIALIZE_TIMEOUT_SECONDS,
            )
            session_id = await self._open_session()
            self.id = session_id
            registered_id = session_id
            with _LIVE_THREADS_LOCK:
                _LIVE_THREADS[registered_id] = self

            turn_id = uuid.uuid4().hex
            normalizer = _TurnNormalizer(session_id=session_id, turn_id=turn_id)
            yield ChatBackendEvent(
                type="thread_started", thread_id=session_id, turn_id=turn_id
            )
            yield ChatBackendEvent(
                type="turn_started",
                thread_id=session_id,
                turn_id=turn_id,
                status="in_progress",
            )

            prompt_id = self._alloc_id()
            await self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": prompt_id,
                    "method": "session/prompt",
                    "params": {"sessionId": session_id, "prompt": prompt_blocks},
                }
            )

            prompt_error: Any = None
            stop_reason: str | None = None
            timed_out = False
            idle_timeout = _resolve_timeout_seconds(
                self._client.turn_idle_timeout_seconds,
                _IDLE_TIMEOUT_ENV,
                _TURN_IDLE_TIMEOUT_SECONDS,
            )
            max_timeout = _resolve_timeout_seconds(
                self._client.turn_max_timeout_seconds,
                _MAX_TIMEOUT_ENV,
                _TURN_MAX_TIMEOUT_SECONDS,
            )
            turn_deadline = time.monotonic() + max_timeout
            while True:
                remaining_turn = turn_deadline - time.monotonic()
                if remaining_turn <= 0:
                    timed_out = True
                    prompt_error = {
                        "message": f"ACP turn exceeded max timeout ({max_timeout:g}s)"
                    }
                    await self._stop_process()
                    break
                wait_timeout = min(idle_timeout, remaining_turn)
                try:
                    msg = await asyncio.wait_for(
                        self._read_message(), timeout=wait_timeout
                    )
                except asyncio.TimeoutError:
                    timed_out = True
                    if remaining_turn <= idle_timeout:
                        prompt_error = {
                            "message": f"ACP turn exceeded max timeout ({max_timeout:g}s)"
                        }
                    else:
                        prompt_error = {
                            "message": f"ACP turn exceeded idle timeout ({idle_timeout:g}s)"
                        }
                    await self._stop_process()
                    break
                if msg is None:
                    if not self._cancelled:
                        prompt_error = {"message": "ACP process exited unexpectedly"}
                    stop_reason = "cancelled" if self._cancelled else "error"
                    break
                method = msg.get("method")
                if method == "session/update":
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    update = params.get("update")
                    if isinstance(update, dict):
                        for event in normalizer.handle_update(update):
                            yield event
                    continue
                if method is not None and "id" in msg:
                    await self._handle_server_request(msg)
                    continue
                if msg.get("id") == prompt_id:
                    if "error" in msg and msg["error"] is not None:
                        prompt_error = msg["error"]
                    result = msg.get("result")
                    if isinstance(result, dict):
                        raw_reason = result.get("stopReason")
                        stop_reason = str(raw_reason) if raw_reason is not None else None
                    break

            for event in normalizer.close_open_text_items():
                yield event

            if stop_reason == "cancelled" or self._cancelled:
                status, disposition = "cancelled", "interrupted"
            elif timed_out:
                status, disposition = "failed", "timeout"
            elif prompt_error is not None:
                status, disposition = "failed", "failed"
            else:
                status, disposition = "completed", "completed"

            yield ChatBackendEvent(
                type="turn_completed",
                thread_id=session_id,
                turn_id=turn_id,
                status=status,
                disposition=disposition,
                error=prompt_error,
                text=normalizer.assistant_text,
            )
            yield ChatBackendEvent(
                type="complete",
                thread_id=session_id,
                turn_id=turn_id,
                status=status,
                disposition=disposition,
                error=prompt_error,
                text=normalizer.assistant_text,
            )
        finally:
            if registered_id is not None:
                with _LIVE_THREADS_LOCK:
                    if _LIVE_THREADS.get(registered_id) is self:
                        _LIVE_THREADS.pop(registered_id, None)
            if self._turn_done_event is not None:
                self._turn_done_event.set()
            if self._cancel_task is not None and not self._cancel_task.done():
                self._cancel_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._cancel_task
            if self._process is not None and self._process.stdin is not None:
                with suppress(Exception):
                    self._process.stdin.close()
            await self._stop_process()
            if stderr_task is not None:
                stderr_task.cancel()
                with suppress(asyncio.CancelledError):
                    await stderr_task
            self._process = None
            self._loop = None
            self._cancel_task = None


class AgyAcpClient:
    """Spawn configuration factory producing ``AgyAcpThread`` instances."""

    def __init__(
        self,
        cli_path: Path,
        cwd: Path,
        env: dict[str, str],
        mcp_servers: dict[str, dict[str, Any]],
        cli_args: Sequence[str] = ("acp", "--stdio"),
        developer_instructions: str = "",
        context_prefix: str = "",
        turn_idle_timeout_seconds: float | None = None,
        turn_max_timeout_seconds: float | None = None,
    ) -> None:
        self.cli_path = Path(cli_path)
        self.cwd = Path(cwd)
        self.env = dict(env)
        self.mcp_servers = dict(mcp_servers)
        self.cli_args = tuple(str(arg) for arg in cli_args)
        self.developer_instructions = str(developer_instructions or "")
        self.context_prefix = str(context_prefix or "")
        self.turn_idle_timeout_seconds = turn_idle_timeout_seconds
        self.turn_max_timeout_seconds = turn_max_timeout_seconds

    def thread_start(self) -> AgyAcpThread:
        return AgyAcpThread(self)

    def thread_resume(self, thread_id: str) -> AgyAcpThread:
        return AgyAcpThread(self, thread_id=thread_id)
