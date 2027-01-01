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
    ([{"optionId": "always", "kind": "allow_always"}, {"optionId": "deny", "kind": "reject_once"}], "deny"),
    ([{"optionId": "always", "kind": "allow_always"}], "reject_once"),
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
            actual = reply["result"]["outcome"]["optionId"]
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
