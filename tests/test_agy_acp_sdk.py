import sys
from pathlib import Path

import pytest

from novelvideo.chat import agy_acp_sdk
from novelvideo.chat.agy_acp_sdk import AgyAcpClient, interrupt_live_agy_turn
from novelvideo.chat.codex_live import LiveTurnProjector
from novelvideo.chat.runtime_port import AgentRuntimeThreadPort


def _write_fake_acp_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_agy.py"
    script.write_text(
        """
import json
import sys

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/load":
        if msg["params"]["sessionId"] == "stale-session":
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "error": {"code": -32001, "message": "not found"}}), flush=True)
        else:
            print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": msg["params"]["sessionId"]}}), flush=True)
    elif method == "session/new":
        params = msg["params"]
        servers = params["mcpServers"]
        assert any(s["name"] == "dramaclaw" for s in servers)
        dramaclaw = next(s for s in servers if s["name"] == "dramaclaw")
        assert dramaclaw["env"] == [{"name": "ALLOWED_VAR", "value": "ok-value"}]
        assert params["_meta"]["antigravity"]["systemPrompt"]["append"] == "Be concise."
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "agy-sess-1"}}), flush=True)
    elif method == "session/prompt":
        prompt_text = msg["params"]["prompt"][0]["text"]
        assert prompt_text == "[ctx]\\n\\nhello canvas"
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "agy-sess-1",
            "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking "}},
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "agy-sess-1",
            "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "step 2"}},
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "session/request_permission", "params": {
            "sessionId": "agy-sess-1",
            "toolCall": {"toolCallId": "perm-bad", "title": "run_command", "kind": "execute"},
            "options": [
                {"optionId": "allow_once", "kind": "allow_once"},
                {"optionId": "reject_once", "kind": "reject_once"},
            ],
        }}), flush=True)
        perm_reply = json.loads(sys.stdin.readline())
        assert perm_reply["id"] == 99
        assert perm_reply["result"]["outcome"]["optionId"] == "reject_once"
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "agy-sess-1",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-1",
                "title": "dramaclaw.freezone_get_canvas_snapshot",
                "status": "in_progress",
                "rawInput": {"canvas_id": "c1"},
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "agy-sess-1",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-1",
                "status": "completed",
                "rawOutput": {"ok": True, "nodes": 2},
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "agy-sess-1",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "Da tao "}},
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "agy-sess-1",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "xong."}},
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )
    return script


@pytest.mark.asyncio
async def test_agy_acp_stream_normalizes_events_denies_native_exec_and_recovers_stale_session(tmp_path):
    script = _write_fake_acp_script(tmp_path)
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={"ALLOWED_VAR": "ok-value", "DRAMACLAW_AGENT_TOKEN": "secret-token"},
        mcp_servers={
            "dramaclaw": {
                "type": "stdio",
                "command": sys.executable,
                "args": ["-m", "novelvideo.chat.dramaclaw_mcp"],
                "env_vars": ["ALLOWED_VAR"],
            }
        },
        developer_instructions="Be concise.",
        context_prefix="[ctx]",
    )
    thread = client.thread_resume("stale-session")
    assert isinstance(thread, AgentRuntimeThreadPort)

    events = [ev async for ev in thread.stream("hello canvas")]
    types = [ev.type for ev in events]
    assert "thread_started" in types
    assert "turn_started" in types
    assert "item_started" in types
    assert "item_delta" in types
    assert "item_completed" in types
    assert any(ev.type == "turn_completed" and ev.text == "Da tao xong." for ev in events)
    assert any(ev.type == "complete" and ev.text == "Da tao xong." for ev in events)
    assert thread.id == "agy-sess-1"

    # Verify LiveTurnProjector consumes normalized events cleanly.
    projector = LiveTurnProjector(turn_id="biz-turn-1")
    frames = []
    for ev in events:
        if ev.type == "thread_started":
            projector.bind(ev.turn_id)
        elif ev.type == "item_started":
            frame = projector.started(ev.item, ev.started_at_ms)
            if frame is not None:
                frames.append(frame)
        elif ev.type == "item_delta":
            frame = projector.delta(ev.item_id, ev.name, ev.text, ev.summary_index)
            if frame is not None:
                frames.append(frame)
        elif ev.type == "item_completed":
            frame = projector.completed(ev.item)
            if frame is not None:
                frames.append(frame)
    frames.extend(projector.finish())
    assert any(f["type"] == "item" and f["card"]["type"] == "agent_thought" for f in frames)
    assert any(f["type"] == "item" and f["card"]["type"] == "tool_status" for f in frames)
    assert any(
        f["type"] == "item"
        and f["card"]["type"] == "text"
        and f["card"]["text"] == "Da tao xong."
        for f in frames
    )


@pytest.mark.asyncio
async def test_agy_acp_permission_allows_only_dramaclaw_mcp_servers(tmp_path):
    script = tmp_path / "fake_agy_perms.py"
    script.write_text(
        """
import json, sys

CASES = [
    ("dramaclaw.freezone_get_canvas_snapshot", "other", None, "allow_once"),
    ("mcp__dramaclaw_workflows__list_workflows", "read", None, "allow_once"),
    ("dramaclaw_interactive_story:confirm_stages", "other", None, "allow_once"),
    ("dramaclaw__create_node", "other", None, "allow_once"),
    ("dramaclaw/get_state", "read", "dramaclaw", "allow_once"),
    ("dramaclaw/get_state", "read", None, "reject_once"),
    ("dramaclaw.run_shell", "execute", None, "reject_once"),
    ("run_command", "execute", None, "reject_once"),
    ("edit_file", "edit", None, "reject_once"),
    ("delete_file", "delete", None, "reject_once"),
    ("dramaclaw_evil.tool", "other", None, "reject_once"),
    ("other_mcp.tool", "read", None, "reject_once"),
    ("freezone_get_canvas_snapshot", "read", None, "reject_once"),
    ("dramaclaw.fake_tool", "read", "other_server", "reject_once"),
]

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "perm-sess"}}), flush=True)
    elif method == "session/prompt":
        for idx, (title, kind, server, expected) in enumerate(CASES, start=100):
            tool_call = {"toolCallId": f"tc-{idx}", "title": title, "kind": kind}
            if server is not None:
                tool_call["server"] = server
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": idx,
                "method": "session/request_permission",
                "params": {
                    "sessionId": "perm-sess",
                    "toolCall": tool_call,
                    "options": [
                        {"optionId": "allow_once", "kind": "allow_once"},
                        {"optionId": "reject_once", "kind": "reject_once"},
                    ],
                },
            }), flush=True)
            reply = json.loads(sys.stdin.readline())
            actual = reply["result"]["outcome"]["optionId"]
            assert actual == expected, f"{title} ({kind}, server={server}): expected {expected}, got {actual}"
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )
    thread = client.thread_start()
    events = [ev async for ev in thread.stream("check perms")]
    assert any(ev.type == "turn_completed" and ev.status == "completed" for ev in events)


@pytest.mark.asyncio
async def test_interrupt_live_agy_turn_sends_session_cancel(tmp_path):
    script = tmp_path / "fake_agy_cancel.py"
    script.write_text(
        """
import json, sys

prompt_id = None
for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "cancel-sess"}}), flush=True)
    elif method == "session/prompt":
        prompt_id = mid
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "cancel-sess",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "working"}},
        }}), flush=True)
    elif method == "session/cancel":
        assert msg["params"]["sessionId"] == "cancel-sess"
        print(json.dumps({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "cancelled"}}), flush=True)
        break
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )
    thread = client.thread_start()
    events = []
    cancelled = False
    async for ev in thread.stream("long task"):
        events.append(ev)
        if ev.type == "item_delta" and not cancelled:
            cancelled = interrupt_live_agy_turn("cancel-sess")
    assert cancelled is True
    assert any(ev.type == "turn_completed" and ev.status == "cancelled" and ev.disposition == "interrupted" for ev in events)
    assert interrupt_live_agy_turn("cancel-sess") is False


@pytest.mark.asyncio
async def test_interrupt_live_agy_turn_terminates_process_on_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(agy_acp_sdk, "_CANCEL_TERMINATE_TIMEOUT_SECONDS", 0.15)
    script = tmp_path / "fake_agy_hang.py"
    script.write_text(
        """
import json, sys, time

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "hang-sess"}}), flush=True)
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "hang-sess",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "hanging"}},
        }}), flush=True)
    elif method == "session/cancel":
        time.sleep(30)
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )
    thread = client.thread_start()
    events = []
    cancelled = False
    async for ev in thread.stream("hang forever"):
        events.append(ev)
        if ev.type == "item_delta" and not cancelled:
            cancelled = interrupt_live_agy_turn("hang-sess")
    assert cancelled is True
    assert any(ev.type == "turn_completed" and ev.status == "cancelled" for ev in events)
    assert interrupt_live_agy_turn("hang-sess") is False


@pytest.mark.asyncio
async def test_agy_acp_large_ndjson_line_succeeds(tmp_path):
    big_text = "x" * (1024 * 1024)
    script = tmp_path / "fake_agy_large.py"
    script.write_text(
        """
import json, sys

BIG = "x" * (1024 * 1024)
for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "big-sess"}}), flush=True)
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "big-sess",
            "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": BIG}},
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )
    thread = client.thread_start()
    events = [ev async for ev in thread.stream("big output")]
    assert any(ev.type == "turn_completed" and ev.text == big_text for ev in events)


@pytest.mark.asyncio
async def test_agy_acp_permission_closes_allowlist_loopholes(tmp_path):
    script = tmp_path / "fake_agy_loopholes.py"
    script.write_text(
        """
import json, sys

CASES = [
    ({"title": "dramaclaw.freezone_get_canvas_snapshot", "kind": "move"}, "reject_once"),
    ({"title": "dramaclaw.freezone_get_canvas_snapshot", "kind": "fetch"}, "reject_once"),
    ({"title": "dramaclaw.freezone_get_canvas_snapshot", "kind": "switch_mode"}, "reject_once"),
    ({"title": "dramaclaw/src/foo.py", "kind": "read"}, "reject_once"),
    ({"title": "dramaclaw/src/foo.py", "kind": "read", "server": "dramaclaw"}, "reject_once"),
    ({"title": "dramaclaw.env", "kind": "read"}, "reject_once"),
    ({"title": "dramaclaw: run shell command", "kind": "other"}, "reject_once"),
    ({"title": "dramaclaw: run shell command", "kind": "other", "server": "dramaclaw"}, "reject_once"),
    ({"title": "dramaclaw.freezone_get_canvas_snapshot", "kind": "read", "server": "dramaclaw", "serverName": "other_server"}, "reject_once"),
    ({"title": "dramaclaw.freezone_get_canvas_snapshot", "kind": "read", "server": "dramaclaw", "mcpServer": "dramaclaw_workflows"}, "reject_once"),
    ({"title": "", "kind": "read", "server": "dramaclaw"}, "reject_once"),
    ({"title": "other.freezone_get_canvas_snapshot", "kind": "read", "server": "dramaclaw"}, "reject_once"),
]

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "loop-sess"}}), flush=True)
    elif method == "session/prompt":
        for idx, (tool_call, expected) in enumerate(CASES, start=200):
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": idx,
                "method": "session/request_permission",
                "params": {
                    "sessionId": "loop-sess",
                    "toolCall": {"toolCallId": f"tc-{idx}", **tool_call},
                    "options": [
                        {"optionId": "allow_once", "kind": "allow_once"},
                        {"optionId": "reject_once", "kind": "reject_once"},
                    ],
                },
            }), flush=True)
            reply = json.loads(sys.stdin.readline())
            actual = reply["result"]["outcome"]["optionId"]
            assert actual == expected, f"{tool_call}: expected {expected}, got {actual}"
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )
    thread = client.thread_start()
    events = [ev async for ev in thread.stream("check loopholes")]
    assert any(ev.type == "turn_completed" and ev.status == "completed" for ev in events)


@pytest.mark.asyncio
async def test_agy_acp_permission_never_escalates_to_allow_always(tmp_path):
    script = tmp_path / "fake_agy_allow_always.py"
    script.write_text(
        """
import json, sys

OPTION_SETS = [
    ([{"optionId": "always", "kind": "allow_always"}, {"optionId": "deny", "kind": "reject_once"}], {"outcome": "selected", "optionId": "deny"}),
    ([{"optionId": "always", "kind": "allow_always"}], {"outcome": "cancelled"}),
]

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "always-sess"}}), flush=True)
    elif method == "session/prompt":
        for idx, (options, expected) in enumerate(OPTION_SETS, start=300):
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": idx,
                "method": "session/request_permission",
                "params": {
                    "sessionId": "always-sess",
                    "toolCall": {
                        "toolCallId": f"tc-{idx}",
                        "title": "dramaclaw.freezone_get_canvas_snapshot",
                        "kind": "read",
                    },
                    "options": options,
                },
            }), flush=True)
            reply = json.loads(sys.stdin.readline())
            actual = reply["result"]["outcome"]
            assert actual == expected, f"{options}: expected {expected}, got {actual}"
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )
    thread = client.thread_start()
    events = [ev async for ev in thread.stream("check allow_always")]
    assert any(ev.type == "turn_completed" and ev.status == "completed" for ev in events)


@pytest.mark.asyncio
async def test_agy_acp_terminal_tool_call_closes_without_update(tmp_path):
    script = tmp_path / "fake_agy_terminal_tool.py"
    script.write_text(
        """
import json, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "term-sess"}}), flush=True)
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "term-sess",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-done",
                "title": "dramaclaw.freezone_get_canvas_snapshot",
                "status": "completed",
                "rawOutput": {"ok": True, "count": 3},
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "term-sess",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-fail",
                "title": "dramaclaw.freezone_create_node",
                "status": "failed",
                "error": {"message": "boom"},
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )
    thread = client.thread_start()
    events = [ev async for ev in thread.stream("terminal tools")]

    completed = {ev.call_id: ev for ev in events if ev.type == "item_completed" and ev.call_id}
    assert set(completed) == {"tc-done", "tc-fail"}
    assert completed["tc-done"].status == "completed"
    assert completed["tc-done"].structured == {"ok": True, "count": 3}
    assert completed["tc-fail"].status == "failed"
    assert completed["tc-fail"].error == {"message": "boom"}

    projector = LiveTurnProjector(turn_id="biz-term-1")
    cards = {}
    for ev in events:
        if ev.type == "thread_started":
            projector.bind(ev.turn_id)
        elif ev.type == "item_started":
            frame = projector.started(ev.item, ev.started_at_ms)
            if frame is not None and frame["card"] is not None:
                cards[frame["item_id"]] = frame["card"]
        elif ev.type == "item_completed":
            frame = projector.completed(ev.item)
            if frame is not None and frame["card"] is not None:
                cards[frame["item_id"]] = frame["card"]
    for frame in projector.finish():
        if frame["card"] is not None:
            cards[frame["item_id"]] = frame["card"]

    assert cards["tc-done"]["event"]["raw"]["status"] == "completed"
    assert cards["tc-fail"]["event"]["raw"]["status"] == "failed"
    assert cards["tc-fail"]["event"]["raw"]["error"] == "boom"


@pytest.mark.asyncio
async def test_agy_acp_stream_encodes_supported_image_attachments_in_prompt(tmp_path):
    import base64

    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    jpg_bytes = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    webp_bytes = b"RIFF\x1a\x00\x00\x00WEBPVP8L\x0e\x00\x00\x00/\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    gif_bytes = b"GIF89a\x01\x00\x01\x00\x00\x00\x00;"

    png_path = tmp_path / "shot.png"
    jpg_path = tmp_path / "photo.jpg"
    webp_path = tmp_path / "frame.webp"
    gif_path = tmp_path / "loop.gif"
    mislabeled_path = tmp_path / "actually_jpeg.png"
    extensionless_path = tmp_path / "blob_no_ext"

    png_path.write_bytes(png_bytes)
    jpg_path.write_bytes(jpg_bytes)
    webp_path.write_bytes(webp_bytes)
    gif_path.write_bytes(gif_bytes)
    mislabeled_path.write_bytes(jpg_bytes)
    extensionless_path.write_bytes(png_bytes)

    captured_prompt = tmp_path / "captured_prompt.json"
    script = tmp_path / "fake_agy_images.py"
    script.write_text(
        f"""
import json, sys
from pathlib import Path

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": {{"protocolVersion": 1}}}}), flush=True)
    elif method == "session/new":
        print(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": {{"sessionId": "img-sess"}}}}), flush=True)
    elif method == "session/prompt":
        Path({str(captured_prompt)!r}).write_text(json.dumps(msg["params"]["prompt"]), encoding="utf-8")
        print(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": {{"stopReason": "end_turn"}}}}), flush=True)
""",
        encoding="utf-8",
    )

    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
        context_prefix="[ctx]",
    )
    thread = client.thread_start()
    events = [
        ev
        async for ev in thread.stream(
            "inspect these",
            image_paths=[
                png_path,
                jpg_path,
                webp_path,
                gif_path,
                mislabeled_path,
                extensionless_path,
            ],
        )
    ]
    assert any(ev.type == "turn_completed" and ev.status == "completed" for ev in events)

    import json

    blocks = json.loads(captured_prompt.read_text(encoding="utf-8"))
    assert blocks[0] == {"type": "text", "text": "[ctx]\n\ninspect these"}
    expected = [
        ("image/png", png_bytes),
        ("image/jpeg", jpg_bytes),
        ("image/webp", webp_bytes),
        ("image/gif", gif_bytes),
        ("image/jpeg", jpg_bytes),
        ("image/png", png_bytes),
    ]
    assert len(blocks) == 1 + len(expected)
    for block, (mime, raw) in zip(blocks[1:], expected):
        assert block == {
            "type": "image",
            "mimeType": mime,
            "data": base64.b64encode(raw).decode("ascii"),
        }


@pytest.mark.asyncio
async def test_agy_acp_stream_rejects_invalid_and_oversized_image_attachments(
    tmp_path, monkeypatch
):
    script = tmp_path / "fake_agy_unused.py"
    script.write_text("raise AssertionError('should not spawn')", encoding="utf-8")
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )

    missing = tmp_path / "secret-dir" / "missing.png"
    with pytest.raises(ValueError) as exc_info:
        async for _ in client.thread_start().stream("hi", image_paths=[missing]):
            pass
    assert str(tmp_path) not in str(exc_info.value)

    subdir = tmp_path / "not_a_file.png"
    subdir.mkdir()
    with pytest.raises(ValueError):
        async for _ in client.thread_start().stream("hi", image_paths=[subdir]):
            pass

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError):
        async for _ in client.thread_start().stream("hi", image_paths=[empty_file]):
            pass

    txt_file = tmp_path / "notes.txt"
    txt_file.write_bytes(b"hello world")
    with pytest.raises(ValueError):
        async for _ in client.thread_start().stream("hi", image_paths=[txt_file]):
            pass

    bin_with_png_header = tmp_path / "payload.bin"
    bin_with_png_header.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    with pytest.raises(ValueError):
        async for _ in client.thread_start().stream(
            "hi", image_paths=[bin_with_png_header]
        ):
            pass

    fake_png = tmp_path / "spoofed.png"
    fake_png.write_bytes(b"plain text disguised as png")
    with pytest.raises(ValueError):
        async for _ in client.thread_start().stream("hi", image_paths=[fake_png]):
            pass

    monkeypatch.setattr(agy_acp_sdk, "MAX_IMAGE_ATTACHMENT_BYTES", 32)
    oversized = tmp_path / "big.png"
    oversized.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    with pytest.raises(ValueError, match="size|limit|large|bytes"):
        async for _ in client.thread_start().stream("hi", image_paths=[oversized]):
            pass


@pytest.mark.asyncio
async def test_agy_acp_emits_paired_tool_started_and_tool_updated_events(tmp_path):
    script = tmp_path / "fake_agy_tool_events.py"
    script.write_text(
        """
import json, sys

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "tool-ev-sess"}}), flush=True)
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "tool-ev-sess",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-1",
                "title": "dramaclaw.freezone_create_node",
                "status": "in_progress",
                "rawInput": {"kind": "text"},
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "tool-ev-sess",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-1",
                "status": "completed",
                "rawOutput": {"ok": True, "applied": True, "canvas_apply_status": "applied"},
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "tool-ev-sess",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-2",
                "title": "dramaclaw.freezone_update_node_data",
                "status": "failed",
                "rawInput": {"node_id": "n2"},
                "error": {"message": "denied"},
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "tool-ev-sess",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-3",
                "title": "dramaclaw.freezone_summarize_canvas",
                "status": "in_progress",
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "tool-ev-sess",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-3",
                "status": "cancelled",
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )
    events = [ev async for ev in client.thread_start().stream("tools")]

    started = {ev.call_id: ev for ev in events if ev.type == "tool_started"}
    updated = {ev.call_id: ev for ev in events if ev.type == "tool_updated"}
    assert set(started) == {"tc-1", "tc-2", "tc-3"}
    assert set(updated) == {"tc-1", "tc-2", "tc-3"}

    assert started["tc-1"].name == "dramaclaw.freezone_create_node"
    assert started["tc-1"].status == "inProgress"
    assert started["tc-1"].input == {"kind": "text"}
    assert started["tc-1"].text

    assert updated["tc-1"].name == "dramaclaw.freezone_create_node"
    assert updated["tc-1"].status == "completed"
    assert updated["tc-1"].input == {"kind": "text"}
    assert updated["tc-1"].structured == {
        "ok": True,
        "applied": True,
        "canvas_apply_status": "applied",
    }
    assert updated["tc-1"].output == updated["tc-1"].structured
    assert updated["tc-1"].error is None
    assert updated["tc-1"].text

    assert started["tc-2"].status == "inProgress"
    assert updated["tc-2"].status == "failed"
    assert updated["tc-2"].error == {"message": "denied"}
    assert updated["tc-2"].input == {"node_id": "n2"}

    assert started["tc-3"].status == "inProgress"
    assert updated["tc-3"].status == "declined"


@pytest.mark.asyncio
async def test_agy_acp_permission_enforces_enabled_tools_allowlist(tmp_path):
    script = tmp_path / "fake_agy_enabled_tools.py"
    script.write_text(
        """
import json, sys

CASES = [
    ({"title": "dramaclaw.freezone_get_canvas_snapshot", "kind": "read"}, "allow_once"),
    ({"title": "dramaclaw.freezone_create_node", "kind": "other"}, "reject_once"),
    ({"title": "freezone_create_node", "kind": "other", "server": "dramaclaw"}, "reject_once"),
    ({"title": "freezone_get_canvas_snapshot", "kind": "read", "server": "dramaclaw"}, "allow_once"),
    ({"title": "dramaclaw_interactive_story.dramaclaw_get_interactive_story", "kind": "read"}, "reject_once"),
    ({"title": "dramaclaw_workflows.workflow_catalog_search", "kind": "read"}, "allow_once"),
]

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        # Verify ACP wire payload keeps only standard stdio keys.
        for server in msg["params"]["mcpServers"]:
            assert set(server.keys()) == {"name", "command", "args", "env"}
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "en-sess"}}), flush=True)
    elif method == "session/prompt":
        for idx, (tool_call, expected) in enumerate(CASES, start=400):
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": idx,
                "method": "session/request_permission",
                "params": {
                    "sessionId": "en-sess",
                    "toolCall": {"toolCallId": f"tc-{idx}", **tool_call},
                    "options": [
                        {"optionId": "allow_once", "kind": "allow_once"},
                        {"optionId": "reject_once", "kind": "reject_once"},
                    ],
                },
            }), flush=True)
            reply = json.loads(sys.stdin.readline())
            actual = reply["result"]["outcome"]["optionId"]
            assert actual == expected, f"{tool_call}: expected {expected}, got {actual}"
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )
    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(script),),
        cwd=tmp_path,
        env={},
        mcp_servers={
            "dramaclaw": {
                "type": "stdio",
                "command": sys.executable,
                "args": ["-m", "novelvideo.chat.dramaclaw_mcp"],
                "env_vars": [],
                "tool_timeout_sec": 60,
                "enabled_tools": ["freezone_get_canvas_snapshot"],
            },
            "dramaclaw_interactive_story": {
                "type": "stdio",
                "command": sys.executable,
                "args": ["-m", "novelvideo.chat.interactive_story_mcp"],
                "env_vars": [],
                "enabled_tools": [],
            },
            "dramaclaw_workflows": {
                "type": "stdio",
                "command": sys.executable,
                "args": ["-m", "novelvideo.chat.workflow_mcp"],
                "env_vars": [],
            },
        },
    )
    events = [ev async for ev in client.thread_start().stream("check enabled_tools")]
    assert any(ev.type == "turn_completed" and ev.status == "completed" for ev in events)


def test_agy_acp_permission_rejects_bare_non_mcp_tool_and_cancels_without_reject_option():
    allowed_cases = [
        {"title": "freezone_get_canvas_snapshot", "kind": "read", "server": "dramaclaw"},
        {"title": "dramaclaw_get", "kind": "read", "server": "dramaclaw"},
        {"title": "workflow_catalog_search", "kind": "read", "server": "dramaclaw_workflows"},
        {"title": "dramaclaw_get_interactive_story", "kind": "read", "server": "dramaclaw_interactive_story"},
    ]
    denied_cases = [
        {"title": "run_command", "kind": "other", "server": "dramaclaw"},
        {"title": "write_to_file", "kind": "other", "server": "dramaclaw"},
        {"title": "edit_file", "kind": "other", "server": "dramaclaw"},
        {"title": "read_file", "kind": "read", "server": "dramaclaw"},
        {"title": "bash", "kind": "other", "server": "dramaclaw"},
        {"title": "list_dir", "kind": "read", "server": "dramaclaw"},
        {"title": "run_command", "kind": "other", "server": "dramaclaw_workflows"},
    ]
    opts = [
        {"optionId": "allow_once", "kind": "allow_once"},
        {"optionId": "reject_once", "kind": "reject_once"},
    ]
    for tc in allowed_cases:
        res = agy_acp_sdk._permission_result({"toolCall": tc, "options": opts})
        assert res == {"outcome": {"outcome": "selected", "optionId": "allow_once"}}, tc
    for tc in denied_cases:
        res = agy_acp_sdk._permission_result({"toolCall": tc, "options": opts})
        assert res == {"outcome": {"outcome": "selected", "optionId": "reject_once"}}, tc

    # Without any reject* option, deny must return ACP cancelled outcome without fabricating optionId.
    no_reject = agy_acp_sdk._permission_result(
        {
            "toolCall": {"title": "run_command", "kind": "execute"},
            "options": [{"optionId": "always", "kind": "allow_always"}],
        }
    )
    assert no_reject == {"outcome": {"outcome": "cancelled"}}
    empty_opts = agy_acp_sdk._permission_result(
        {"toolCall": {"title": "run_command", "kind": "execute"}, "options": []}
    )
    assert empty_opts == {"outcome": {"outcome": "cancelled"}}


@pytest.mark.asyncio
async def test_agy_acp_stream_idle_and_max_timeouts_terminate_process(tmp_path, monkeypatch):
    # Idle timeout resets on notification, then fires and terminates the process.
    idle_script = tmp_path / "fake_agy_idle.py"
    idle_script.write_text(
        """
import json, sys, time

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "idle-sess"}}), flush=True)
    elif method == "session/prompt":
        for i in range(3):
            time.sleep(0.08)
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": "idle-sess",
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": f"c{i}"}},
            }}), flush=True)
        time.sleep(30)
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(agy_acp_sdk, "_TURN_IDLE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(agy_acp_sdk, "_TURN_MAX_TIMEOUT_SECONDS", 5.0)
    idle_thread = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(idle_script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    ).thread_start()
    idle_events = [ev async for ev in idle_thread.stream("wait idle")]
    assert any(
        ev.type == "turn_completed"
        and ev.status == "failed"
        and ev.disposition == "timeout"
        for ev in idle_events
    )
    assert any(
        ev.type == "complete"
        and ev.status == "failed"
        and ev.disposition == "timeout"
        and ev.text == "c0c1c2"
        for ev in idle_events
    )
    assert idle_thread._process is None

    # Max timeout fires even while notifications keep arriving faster than idle timeout.
    max_script = tmp_path / "fake_agy_max.py"
    max_script.write_text(
        """
import json, sys, time

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1}}), flush=True)
    elif method == "session/new":
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "max-sess"}}), flush=True)
    elif method == "session/prompt":
        for i in range(100):
            time.sleep(0.05)
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": "max-sess",
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "."}},
            }}), flush=True)
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(agy_acp_sdk, "_TURN_IDLE_TIMEOUT_SECONDS", 2.0)
    monkeypatch.setattr(agy_acp_sdk, "_TURN_MAX_TIMEOUT_SECONDS", 0.22)
    max_thread = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(str(max_script),),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    ).thread_start()
    max_events = [ev async for ev in max_thread.stream("wait max")]
    assert any(
        ev.type == "turn_completed"
        and ev.status == "failed"
        and ev.disposition == "timeout"
        for ev in max_events
    )
    assert max_thread._process is None


@pytest.mark.asyncio
async def test_agy_acp_cancel_handles_closed_loop_and_broken_pipe(tmp_path):
    import asyncio

    client = AgyAcpClient(
        cli_path=Path(sys.executable),
        cli_args=(),
        cwd=tmp_path,
        env={},
        mcp_servers={},
    )

    # Closed loop must return False cleanly instead of raising RuntimeError.
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()

    class AliveProc:
        returncode = None
        stdin = None

    thread = client.thread_start()
    thread.id = "closed-loop-sess"
    thread._loop = closed_loop
    thread._process = AliveProc()
    assert thread.request_cancel() is False

    # Broken pipe during _write_json_nowait must return False and still schedule _stop_process().
    class BrokenStdin:
        def is_closing(self):
            return False

        def write(self, _data):
            raise BrokenPipeError("pipe closed")

    stopped = asyncio.Event()

    class FakeBrokenProc:
        returncode = None
        stdin = BrokenStdin()

    async def fake_stop():
        stopped.set()

    pipe_thread = client.thread_start()
    pipe_thread.id = "broken-pipe-sess"
    pipe_thread._loop = asyncio.get_running_loop()
    pipe_thread._process = FakeBrokenProc()
    pipe_thread._stop_process = fake_stop

    assert pipe_thread._write_json_nowait({"jsonrpc": "2.0", "method": "ping"}) is False
    assert pipe_thread.request_cancel() is True
    await asyncio.wait_for(stopped.wait(), timeout=2.0)

