from pathlib import Path
from types import SimpleNamespace

import pytest

from novelvideo.chat import hermes_sdk
from novelvideo.chat import service as chat_service
from novelvideo.chat.runtime_port import ChatBackendEvent


def test_agy_bin_path_resolution_and_availability(monkeypatch, tmp_path):
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.delenv("AGY_BIN", raising=False)
    monkeypatch.setattr(chat_service.shutil, "which", lambda _name: None)

    assert chat_service._agy_bin_path() is None
    assert chat_service.is_agy_backend_available() is False

    # Standard local AppData fallback is returned only when present.
    appdata_agy = fake_home / "AppData" / "Local" / "agy" / "bin" / "agy.exe"
    appdata_agy.parent.mkdir(parents=True)
    appdata_agy.write_text("", encoding="utf-8")
    assert chat_service._agy_bin_path() == appdata_agy
    assert chat_service.is_agy_backend_available() is True

    # PATH resolution takes precedence over the AppData fallback.
    path_agy = tmp_path / "path" / "agy.exe"
    path_agy.parent.mkdir()
    path_agy.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        chat_service.shutil,
        "which",
        lambda name: str(path_agy) if name == "agy.exe" else None,
    )
    assert chat_service._agy_bin_path() == path_agy
    assert chat_service.is_agy_backend_available() is True

    # Explicit AGY_BIN overrides everything and fails closed when missing.
    missing_bin = tmp_path / "missing-agy.exe"
    monkeypatch.setenv("AGY_BIN", str(missing_bin))
    assert chat_service._agy_bin_path() == missing_bin
    assert chat_service.is_agy_backend_available() is False

    explicit_bin = tmp_path / "explicit-agy.exe"
    explicit_bin.write_text("", encoding="utf-8")
    monkeypatch.setenv("AGY_BIN", str(explicit_bin))
    assert chat_service._agy_bin_path() == explicit_bin
    assert chat_service.is_agy_backend_available() is True


@pytest.mark.parametrize("setting", ["DRAMACLAW_CHAT_BACKEND", "SUPERTALE_CHAT_BACKEND"])
def test_explicit_agy_backend_selected_and_fails_closed_when_missing(
    monkeypatch, setting
):
    monkeypatch.delenv("DRAMACLAW_CHAT_BACKEND", raising=False)
    monkeypatch.delenv("SUPERTALE_CHAT_BACKEND", raising=False)
    monkeypatch.setenv(setting, "agy")
    monkeypatch.setattr(chat_service, "is_agy_backend_available", lambda: True)
    assert chat_service._chat_backend() == "agy"
    assert chat_service.is_chat_backend_available() is True

    monkeypatch.setattr(chat_service, "is_agy_backend_available", lambda: False)
    with pytest.raises(RuntimeError, match="DRAMACLAW_CHAT_BACKEND=agy requested"):
        chat_service._chat_backend()
    assert chat_service.is_chat_backend_available() is False


def test_hermes_remains_retired_and_default_remains_codex(monkeypatch):
    monkeypatch.setenv("DRAMACLAW_CHAT_BACKEND", "hermes")
    monkeypatch.delenv("SUPERTALE_CHAT_BACKEND", raising=False)
    with pytest.raises(chat_service.RetiredHermesBackend):
        chat_service._chat_backend()

    monkeypatch.delenv("DRAMACLAW_CHAT_BACKEND", raising=False)
    monkeypatch.setattr(chat_service, "is_agy_backend_available", lambda: True)
    monkeypatch.setattr(chat_service, "is_codex_backend_available", lambda: True)
    assert chat_service._chat_backend() == "codex"

    monkeypatch.setattr(chat_service, "is_codex_backend_available", lambda: False)
    with pytest.raises(RuntimeError, match="Codex is unavailable"):
        chat_service._chat_backend()


def test_build_agy_thread_wires_client_mcp_protocol_and_session(monkeypatch, tmp_path):
    agy_bin = tmp_path / "agy.exe"
    agy_bin.write_text("", encoding="utf-8")
    workspace = tmp_path / "workspace"
    codex_home = tmp_path / "codex-home"
    token_file = tmp_path / "turn-token"
    token_file.write_text("per-turn-secret-token", encoding="utf-8")

    monkeypatch.setattr(chat_service, "_agy_bin_path", lambda: agy_bin)
    monkeypatch.setattr(
        chat_service,
        "ensure_user_codex_workspace",
        lambda *_a, **_kw: (workspace, codex_home),
    )
    monkeypatch.setattr(
        chat_service,
        "_build_codex_env",
        lambda *_a, **_kw: {
            "DRAMACLAW_AGENT_TOKEN_FILE": str(token_file),
            "DRAMACLAW_API_URL": "http://127.0.0.1:8780",
            "DRAMACLAW_PROJECT_ID": "project-a",
            "DRAMACLAW_CANVAS_COMMAND_BRIDGE_DIR": str(tmp_path / "bridge"),
        },
    )
    bound_recovery = {}
    monkeypatch.setattr(
        chat_service,
        "_bind_clarification_recovery",
        lambda **kw: bound_recovery.update(kw),
    )
    expected_mcp = {"dramaclaw": {"command": "python", "args": ["-m", "mcp"], "env_vars": []}}
    mcp_calls = []
    monkeypatch.setattr(
        chat_service,
        "_dramaclaw_mcp_servers",
        lambda tool_mode, prompt=None: (mcp_calls.append((tool_mode, prompt)), expected_mcp)[1],
    )
    monkeypatch.setattr(
        chat_service,
        "_codex_protocol_text",
        lambda tool_mode, workspace=None: f"PROTOCOL:{tool_mode}:{workspace}",
    )

    clients = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.calls = []
            clients.append(self)

        def thread_start(self):
            self.calls.append(("start", None))
            return SimpleNamespace(kind="started", client=self)

        def thread_resume(self, session_id):
            self.calls.append(("resume", session_id))
            return SimpleNamespace(kind="resumed", session_id=session_id, client=self)

    monkeypatch.setattr(chat_service, "AgyAcpClient", FakeClient)

    stored_session = {"id": None}
    monkeypatch.setattr(
        chat_service, "_get_codex_thread_id", lambda *_a, **_kw: stored_session["id"]
    )

    thread = chat_service._build_agy_thread(
        "alice",
        "project-a",
        "per-turn-secret-token",
        control_capability="cap-secret-123",
        agent_profile="freezone:main",
        tool_mode="freezone_canvas",
        canvas_id="canvas-1",
        turn_id="turn-1",
        project_state_dir=tmp_path / "state",
        agent_token_file=token_file,
        request_prompt="draw scene",
        turn_context="TURN STATE",
        execution_context='{"node": "n1"}',
    )
    assert thread.kind == "started"
    assert clients[0].calls == [("start", None)]
    assert clients[0].kwargs["cli_path"] == agy_bin
    assert clients[0].kwargs["cwd"] == workspace
    assert clients[0].kwargs["mcp_servers"] == expected_mcp
    assert mcp_calls == [("freezone_canvas", "draw scene")]
    assert "DRAMACLAW_AGENT_TOKEN" not in clients[0].kwargs["env"]
    assert clients[0].kwargs["env"]["DRAMACLAW_AGENT_TOKEN_FILE"] == str(token_file)
    ctx_prefix = clients[0].kwargs["context_prefix"]
    assert f"PROTOCOL:freezone_canvas:{workspace}" in ctx_prefix
    assert "TURN STATE" in ctx_prefix
    assert '{"node": "n1"}' in ctx_prefix
    assert "per-turn-secret-token" not in ctx_prefix
    assert "cap-secret-123" not in ctx_prefix
    assert "per-turn-secret-token" not in clients[0].kwargs["developer_instructions"]
    assert bound_recovery["canvas_id"] == "canvas-1"

    stored_session["id"] = "agy-sess-1"
    resumed = chat_service._build_agy_thread(
        "alice",
        "project-a",
        "per-turn-secret-token",
        agent_profile="freezone:main",
        tool_mode="freezone_canvas",
        canvas_id="canvas-1",
        project_state_dir=tmp_path / "state",
        agent_token_file=token_file,
        request_prompt="continue",
    )
    assert resumed.kind == "resumed"
    assert resumed.session_id == "agy-sess-1"
    assert clients[1].calls == [("resume", "agy-sess-1")]

    # Exact audio action planning disables MCP servers and starts a fresh session.
    planned = chat_service._build_agy_thread(
        "alice",
        "project-a",
        "per-turn-secret-token",
        exact_audio_action_plan=True,
    )
    assert planned.kind == "started"
    assert clients[2].kwargs["mcp_servers"] == {}
    assert clients[2].kwargs["context_prefix"] == ""
    assert clients[2].calls == [("start", None)]


def test_build_agy_thread_fails_closed_when_binary_missing(monkeypatch):
    monkeypatch.setattr(chat_service, "_agy_bin_path", lambda: None)
    with pytest.raises(RuntimeError, match="DRAMACLAW_CHAT_BACKEND=agy requested"):
        chat_service._build_agy_thread("alice", "project-a", "tok")


def test_build_agy_thread_allows_missing_gateway_credentials_while_codex_fails_closed(
    monkeypatch, tmp_path
):
    from novelvideo.chat import hermes_workspace
    from novelvideo.task_backend import subprocesses

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setenv("NEWAPI_API_KEY", "sk-newapi-secret")
    monkeypatch.setenv("MODEL_API_KEY", "sk-model-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-anthropic-secret")
    monkeypatch.setenv("DRAMACLAW_AGENT_TOKEN", "raw-agent-secret")
    monkeypatch.setenv("SUPERTALE_AGENT_TOKEN", "raw-supertale-secret")
    monkeypatch.setenv("DRAMACLAW_CODEX_GATEWAY_BASE_URL", "https://stale.example/v1")

    agy_bin = tmp_path / "agy.exe"
    agy_bin.write_text("", encoding="utf-8")
    codex_bin = tmp_path / "codex.exe"
    codex_bin.write_text("", encoding="utf-8")
    workspace = tmp_path / "workspace"
    codex_home = tmp_path / "codex-home"
    token_file = tmp_path / "turn-token"
    token_file.write_text("per-turn-agent-token", encoding="utf-8")

    monkeypatch.setattr(chat_service, "_agy_bin_path", lambda: agy_bin)
    monkeypatch.setattr(chat_service, "_codex_bin_path", lambda: codex_bin)
    monkeypatch.setattr(
        chat_service,
        "ensure_user_codex_workspace",
        lambda *_a, **_kw: (workspace, codex_home),
    )

    gateway_creds = {"value": ("", "")}
    monkeypatch.setattr(
        hermes_workspace,
        "effective_gateway_credentials",
        lambda: gateway_creds["value"],
    )

    egress_calls = []
    real_build_model_child_env = subprocesses.build_model_child_env

    def spy_build_model_child_env(source, **kwargs):
        egress_calls.append(kwargs)
        return real_build_model_child_env(source, **kwargs)

    monkeypatch.setattr(subprocesses, "build_model_child_env", spy_build_model_child_env)

    captured = {}

    class FakeAgyClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def thread_start(self):
            return SimpleNamespace(kind="started")

        def thread_resume(self, session_id):
            return SimpleNamespace(kind="resumed", session_id=session_id)

    monkeypatch.setattr(chat_service, "AgyAcpClient", FakeAgyClient)

    thread = chat_service._build_agy_thread(
        "alice",
        "project-a",
        "per-turn-agent-token",
        agent_token_file=token_file,
        project_state_dir=tmp_path / "state" / "alice" / "project-a",
    )
    assert thread.kind == "started"
    assert len(egress_calls) == 1

    env = captured["env"]
    for secret_var in (
        "OPENAI_API_KEY",
        "NEWAPI_API_KEY",
        "MODEL_API_KEY",
        "ANTHROPIC_API_KEY",
        "DRAMACLAW_AGENT_TOKEN",
        "SUPERTALE_AGENT_TOKEN",
        "DRAMACLAW_CODEX_GATEWAY_BASE_URL",
    ):
        assert secret_var not in env
    assert env["DRAMACLAW_AGENT_TOKEN_FILE"] == str(token_file)
    assert not (
        tmp_path / "state" / "alice" / "project-a" / "agents" / "codex" / "sessions.json"
    ).exists()

    # When a non-empty gateway base URL is configured, agy env carries the URL only.
    gateway_creds["value"] = ("", "https://gw.example/v1/")
    chat_service._build_agy_thread(
        "alice",
        "project-a",
        "per-turn-agent-token",
        agent_token_file=token_file,
        project_state_dir=tmp_path / "state" / "alice" / "project-a",
    )
    assert len(egress_calls) == 2
    assert captured["env"]["DRAMACLAW_CODEX_GATEWAY_BASE_URL"] == "https://gw.example/v1"
    assert "OPENAI_API_KEY" not in captured["env"]

    # Codex must continue failing closed when gateway credentials are missing.
    gateway_creds["value"] = ("", "")
    with pytest.raises(
        RuntimeError, match="Codex requires a configured DramaClaw model gateway URL"
    ):
        chat_service._build_codex_thread(
            "alice",
            "project-a",
            "per-turn-agent-token",
            agent_token_file=token_file,
            project_state_dir=tmp_path / "state" / "alice" / "project-a",
        )
    assert len(egress_calls) == 3


@pytest.mark.asyncio
async def test_stream_assistant_reply_routes_agy_through_shared_projector_without_codex(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))

    revoked = []
    captured = {}

    class FakeAuthPort:
        async def revoke_agent_session(self, token):
            revoked.append(token)

    async def fake_authorize(**_kwargs):
        return None

    async def fake_create_token(*_args, agent_kind, **_kwargs):
        captured["agent_kind"] = agent_kind
        return "agy-turn-secret-token"

    class FakeAgyThread:
        async def stream(self, prompt, **_kwargs):
            captured["prompt"] = prompt
            yield ChatBackendEvent(
                type="thread_started", thread_id="agy-sess-42", turn_id="agy-turn-42"
            )
            yield ChatBackendEvent(
                type="turn_started",
                thread_id="agy-sess-42",
                turn_id="agy-turn-42",
                status="in_progress",
            )
            yield ChatBackendEvent(
                type="item_started",
                item={"id": "msg-1", "type": "agentMessage", "text": ""},
                item_id="msg-1",
                started_at_ms=100,
                thread_id="agy-sess-42",
                turn_id="agy-turn-42",
            )
            yield ChatBackendEvent(
                type="item_delta",
                item_id="msg-1",
                name="text",
                text="Hello from Agy",
                thread_id="agy-sess-42",
                turn_id="agy-turn-42",
            )
            yield ChatBackendEvent(
                type="item_completed",
                item={"id": "msg-1", "type": "agentMessage", "text": "Hello from Agy"},
                item_id="msg-1",
                text="Hello from Agy",
                thread_id="agy-sess-42",
                turn_id="agy-turn-42",
            )
            yield ChatBackendEvent(
                type="turn_completed",
                thread_id="agy-sess-42",
                turn_id="agy-turn-42",
                status="completed",
                disposition="completed",
                text="Hello from Agy",
            )
            yield ChatBackendEvent(
                type="complete",
                thread_id="agy-sess-42",
                turn_id="agy-turn-42",
                status="completed",
                disposition="completed",
                text="Hello from Agy",
            )

    def fake_build_agy_thread(*args, **kwargs):
        captured["build_args"] = args
        captured["build_kwargs"] = kwargs
        active_turns = chat_service._load_active_codex_turns("alice")
        assert active_turns == {}
        return FakeAgyThread()

    saved_thread_ids = []
    monkeypatch.setattr(
        chat_service,
        "_set_codex_thread_id",
        lambda _u, _p, tid, **_kw: saved_thread_ids.append(tid),
    )
    monkeypatch.setattr(
        chat_service,
        "_build_codex_thread",
        lambda *_a, **_kw: pytest.fail("_build_codex_thread must not be called for agy"),
    )
    checked_persisted = []

    async def fake_active_persisted(_u, _p):
        checked_persisted.append((_u, _p))
        return None

    monkeypatch.setattr(
        chat_service,
        "_active_persisted_codex_turn",
        fake_active_persisted,
    )
    monkeypatch.setattr(chat_service, "_build_agy_thread", fake_build_agy_thread)
    monkeypatch.setattr(chat_service, "authorize_hermes_launch", fake_authorize)
    monkeypatch.setattr(
        chat_service, "_create_page_agent_session_token", fake_create_token
    )
    monkeypatch.setattr(chat_service, "get_auth_session_port", lambda: FakeAuthPort())
    monkeypatch.setattr(hermes_sdk, "_issue_turn_capability", lambda **_kw: "cap-1")
    monkeypatch.setattr(
        chat_service, "complete_pending_drain", lambda *_a: pytest.fail("codex drain called")
    )

    events = []
    observed_active_backends = []

    async def on_event(event):
        if event.get("type") == "thread_started":
            for entry in chat_service._load_active_codex_turns("alice").values():
                observed_active_backends.append(entry.get("backend"))
        events.append(event)

    await chat_service.stream_assistant_reply(
        "alice",
        "project-a",
        "hello",
        on_event,
        project_state_dir=tmp_path / "state" / "alice" / "project-a",
        turn_id="biz-turn-42",
        backend="agy",
    )

    assert captured["agent_kind"] == "agy"
    assert checked_persisted == [("alice", "project-a")]
    assert observed_active_backends == ["agy"]
    assert saved_thread_ids == ["agy-sess-42", "agy-sess-42"]
    assert revoked == ["agy-turn-secret-token"]
    assert not Path(captured["build_kwargs"]["agent_token_file"]).exists()
    assert chat_service._load_active_codex_turns("alice") == {}
    event_types = [e.get("type") for e in events]
    assert "thread_started" in event_types
    assert "turn_started" in event_types
    assert "item" in event_types
    assert "turn_completed" in event_types
    assert event_types[-1] == "done"
    assert "agy-turn-secret-token" not in str(events)
    assert "agy-turn-secret-token" not in str(saved_thread_ids)


@pytest.mark.asyncio
async def test_interrupt_chat_turn_and_active_helpers_dispatch_agy(monkeypatch, tmp_path):
    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(
        chat_service,
        "_chat_backend",
        lambda: (_ for _ in ()).throw(AssertionError("must not re-read backend")),
    )
    monkeypatch.setattr(
        chat_service,
        "interrupt_live_codex_turn",
        lambda *_a: pytest.fail("codex interrupt must not be called for agy"),
    )
    monkeypatch.setattr(
        chat_service,
        "_control_codex_thread",
        lambda *_a: pytest.fail("codex control must not be called for agy"),
    )
    monkeypatch.setattr(
        chat_service,
        "_codex_thread_snapshot",
        lambda *_a, **_kw: pytest.fail("codex snapshot must not be called for agy"),
    )

    interrupted = []
    monkeypatch.setattr(
        chat_service,
        "interrupt_live_agy_turn",
        lambda session_id: (interrupted.append(session_id), True)[1],
    )

    assert (
        await chat_service.interrupt_chat_turn(
            "alice", "project-a", "agy-sess-1", "turn-1", backend="agy"
        )
        is True
    )
    assert (
        await chat_service.interrupt_chat_turn(
            "alice", "project-a", "", "turn-1", backend="agy"
        )
        is False
    )
    assert interrupted == ["agy-sess-1"]

    scope_key = chat_service._codex_scope_key("project-a")
    chat_service._set_active_codex_turn(
        "alice",
        scope_key,
        {
            "backend": "agy",
            "thread_id": "agy-sess-2",
            "turn_id": "agy-turn-2",
            "business_turn_id": "biz-2",
            "lock_key": chat_service._chat_run_lock_key("project-a"),
            "started_at": 1.0,
        },
    )

    # Codex pre-flight, active-turn probe, and sweeper must ignore active agy turns.
    assert await chat_service._active_persisted_codex_turn("alice", "project-a") is None
    assert chat_service._has_active_codex_turns() is False
    await chat_service.sweep_codex_turns(now=99999.0)

    assert (
        await chat_service.interrupt_active_codex_turn("alice", scope_key, "biz-2")
        is True
    )
    assert await chat_service.interrupt_active_codex_turns("alice") is True
    assert interrupted == ["agy-sess-1", "agy-sess-2", "agy-sess-2"]


@pytest.mark.asyncio
async def test_agy_cancelled_turn_finalizes_state_cleans_token_and_closes_stream(
    monkeypatch, tmp_path
):
    import asyncio

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))

    revoked = []
    stream_started = asyncio.Event()
    generator_closed = asyncio.Event()
    captured = {}

    class FakeAuthPort:
        async def revoke_agent_session(self, token):
            revoked.append(token)

    class BlockingAgyThread:
        async def stream(self, _prompt, **_kwargs):
            try:
                yield ChatBackendEvent(
                    type="thread_started",
                    thread_id="agy-sess-cancel",
                    turn_id="agy-turn-cancel",
                )
                stream_started.set()
                await asyncio.Event().wait()
            finally:
                generator_closed.set()

    def fake_build_agy_thread(*_args, **kwargs):
        captured["token_file"] = Path(kwargs["agent_token_file"])
        return BlockingAgyThread()

    async def fake_authorize(**_kwargs):
        return None

    async def fake_create_token(*_args, **_kwargs):
        return "agy-cancel-secret-token"

    monkeypatch.setattr(chat_service, "_build_agy_thread", fake_build_agy_thread)
    monkeypatch.setattr(chat_service, "authorize_hermes_launch", fake_authorize)
    monkeypatch.setattr(
        chat_service, "_create_page_agent_session_token", fake_create_token
    )
    monkeypatch.setattr(chat_service, "get_auth_session_port", lambda: FakeAuthPort())
    monkeypatch.setattr(hermes_sdk, "_issue_turn_capability", lambda **_kw: "cap-c")

    async def on_event(_event):
        return None

    task = asyncio.create_task(
        chat_service.stream_assistant_reply(
            "alice",
            "project-a",
            "hello",
            on_event,
            project_state_dir=tmp_path / "state" / "alice" / "project-a",
            turn_id="biz-cancel",
            backend="agy",
        )
    )
    await asyncio.wait_for(stream_started.wait(), timeout=5.0)
    assert chat_service._load_active_codex_turns("alice") != {}
    assert captured["token_file"].exists()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert generator_closed.is_set()
    assert chat_service._load_active_codex_turns("alice") == {}
    assert not captured["token_file"].exists()
    assert revoked == ["agy-cancel-secret-token"]


@pytest.mark.asyncio
async def test_agy_turn_holds_run_lock_after_thread_started(monkeypatch, tmp_path):
    import asyncio

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))

    started = asyncio.Event()
    release = asyncio.Event()

    class FakeAuthPort:
        async def revoke_agent_session(self, _token):
            return None

    class SlowAgyThread:
        async def stream(self, _prompt, **_kwargs):
            yield ChatBackendEvent(
                type="thread_started",
                thread_id="agy-sess-lock",
                turn_id="agy-turn-lock",
            )
            started.set()
            await release.wait()
            yield ChatBackendEvent(
                type="complete",
                thread_id="agy-sess-lock",
                turn_id="agy-turn-lock",
                status="completed",
                disposition="completed",
                text="done",
            )

    async def fake_authorize(**_kwargs):
        return None

    async def fake_create_token(*_args, **_kwargs):
        return "agy-lock-token"

    monkeypatch.setattr(chat_service, "_build_agy_thread", lambda *_a, **_kw: SlowAgyThread())
    monkeypatch.setattr(chat_service, "authorize_hermes_launch", fake_authorize)
    monkeypatch.setattr(
        chat_service, "_create_page_agent_session_token", fake_create_token
    )
    monkeypatch.setattr(chat_service, "get_auth_session_port", lambda: FakeAuthPort())
    monkeypatch.setattr(hermes_sdk, "_issue_turn_capability", lambda **_kw: "cap-l")

    async def on_event(_event):
        return None

    first = asyncio.create_task(
        chat_service.stream_assistant_reply(
            "alice",
            "project-a",
            "first",
            on_event,
            project_state_dir=tmp_path / "state" / "alice" / "project-a",
            turn_id="biz-1",
            backend="agy",
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5.0)

        # A second concurrent turn on the same scope must still be blocked after thread_started.
        with pytest.raises(chat_service.ChatTurnBusyError):
            await asyncio.wait_for(
                chat_service.stream_assistant_reply(
                    "alice",
                    "project-a",
                    "second",
                    on_event,
                    project_state_dir=tmp_path / "state" / "alice" / "project-a",
                    turn_id="biz-2",
                    backend="agy",
                ),
                timeout=1.0,
            )
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)


def test_build_agy_thread_fails_closed_for_nonexistent_explicit_path(monkeypatch, tmp_path):
    missing = tmp_path / "does-not-exist-agy.exe"
    monkeypatch.setenv("AGY_BIN", str(missing))
    with pytest.raises(RuntimeError, match="DRAMACLAW_CHAT_BACKEND=agy requested"):
        chat_service._build_agy_thread("alice", "project-a", "tok")


@pytest.mark.asyncio
async def test_codex_and_agy_sessions_use_isolated_keys(monkeypatch, tmp_path):
    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))
    state_dir = tmp_path / "state" / "alice" / "project-a"

    chat_service._set_codex_thread_id(
        "alice", "project-a", "codex-tid-1", project_state_dir=state_dir
    )
    chat_service._set_codex_thread_id(
        "alice",
        "project-a",
        "agy-tid-1",
        project_state_dir=state_dir,
        backend="agy",
    )

    assert (
        chat_service._get_codex_thread_id(
            "alice", "project-a", project_state_dir=state_dir
        )
        == "codex-tid-1"
    )
    assert (
        chat_service._get_codex_thread_id(
            "alice", "project-a", project_state_dir=state_dir, backend="agy"
        )
        == "agy-tid-1"
    )

    raw_scope = chat_service._codex_scope_key("project-a")
    sessions = chat_service._load_codex_session_state(
        "alice", "project-a", project_state_dir=state_dir
    )
    assert sessions[raw_scope] == "codex-tid-1"
    assert sessions[f"agy:{raw_scope}"] == "agy-tid-1"

    # Clearing agy must not call Codex history RPC or remove the Codex thread ID.
    monkeypatch.setattr(
        chat_service,
        "_clear_codex_thread_history",
        lambda *_a: pytest.fail("codex clear history must not run for agy"),
    )
    chat_service._set_active_codex_turn(
        "alice",
        raw_scope,
        {
            "backend": "agy",
            "thread_id": "agy-tid-1",
            "turn_id": "agy-turn-1",
            "business_turn_id": "biz-1",
            "lock_key": chat_service._chat_run_lock_key("project-a"),
            "started_at": 1.0,
        },
    )
    cleared = await chat_service.clear_codex_scope_thread(
        "alice", "project-a", project_state_dir=state_dir, backend="agy"
    )
    assert cleared == 1
    assert (
        chat_service._get_codex_thread_id(
            "alice", "project-a", project_state_dir=state_dir
        )
        == "codex-tid-1"
    )
    assert (
        chat_service._get_codex_thread_id(
            "alice", "project-a", project_state_dir=state_dir, backend="agy"
        )
        is None
    )
    assert chat_service._load_active_codex_turns("alice") == {}


@pytest.mark.asyncio
async def test_home_chat_routes_agy_and_rejects_unsupported_backend(
    monkeypatch, tmp_path
):
    from contextlib import asynccontextmanager
    from novelvideo.api.routes import chat as chat_routes
    from novelvideo.chat.codex_app_server import CodexRuntimeError
    from novelvideo.chat.store import ChatScope

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))

    sent_frames = []

    class FakeWebSocket:
        async def send_json(self, payload):
            sent_frames.append(payload)

    @asynccontextmanager
    async def fake_egress_scope(**_kwargs):
        yield None

    stream_calls = []

    async def fake_stream_assistant_reply(
        username,
        project,
        prompt,
        on_event,
        **kwargs,
    ):
        stream_calls.append((username, project, prompt, kwargs))
        await on_event(
            {
                "type": "assistant.message",
                "message": {"role": "assistant", "content": "hi from agy"},
            }
        )
        await on_event({"type": "done", "message": None})

    async def fake_append_message(*_args, **_kwargs):
        return None

    async def fake_requester(*_args, **_kwargs):
        return "local"

    monkeypatch.setattr(chat_service, "get_chat_backend_name", lambda: "agy")
    monkeypatch.setattr(chat_routes, "list_user_projects", lambda _u: [])
    monkeypatch.setattr(chat_routes.chat_store, "append_message_async", fake_append_message)
    monkeypatch.setattr(chat_routes, "_requester_user_id_for_chat", fake_requester)
    monkeypatch.setattr(chat_routes, "request_egress_scope", fake_egress_scope)
    monkeypatch.setattr(
        chat_service, "stream_assistant_reply", fake_stream_assistant_reply
    )

    scope = ChatScope(kind="home")
    await chat_routes._stream_home_turn(
        websocket=FakeWebSocket(),
        user={"username": "alice"},
        username="alice",
        scope=scope,
        text="hello home",
        attachments=[],
        turn_id="turn-home-1",
    )

    assert len(stream_calls) == 1
    username, project, prompt, kwargs = stream_calls[0]
    assert username == "alice"
    assert project == ""
    assert prompt == "hello home"
    assert kwargs["backend"] == "agy"
    assert kwargs["store_scope"] == scope
    assert kwargs["turn_id"] == "turn-home-1"
    assert any(frame.get("type") == "chat.done" for frame in sent_frames)

    # Unsupported non-runtime backends must still fail closed.
    monkeypatch.setattr(chat_service, "get_chat_backend_name", lambda: "claude")
    with pytest.raises(CodexRuntimeError, match="Home chat requires"):
        await chat_routes._stream_home_turn(
            websocket=FakeWebSocket(),
            user={"username": "alice"},
            username="alice",
            scope=scope,
            text="hello home",
            attachments=[],
            turn_id="turn-home-2",
        )


@pytest.mark.asyncio
async def test_clear_chat_scope_accepts_agy_and_rejects_unsupported_backend(
    monkeypatch, tmp_path
):
    from fastapi import HTTPException
    from unittest.mock import AsyncMock
    from novelvideo.api.routes import chat as chat_routes

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))

    monkeypatch.setattr(chat_service, "get_chat_backend_name", lambda: "agy")
    monkeypatch.setattr(
        chat_service, "active_chat_turn", AsyncMock(return_value=None), raising=False
    )
    monkeypatch.setattr(chat_service, "_acquire_chat_run_lock", lambda *_a: "lock-1")
    monkeypatch.setattr(chat_service, "_release_chat_run_lock", lambda *_a: None)

    clear_calls = []
    real_clear = chat_service.clear_codex_scope_thread

    async def spy_clear(*args, **kwargs):
        clear_calls.append((args, kwargs))
        return await real_clear(*args, **kwargs)

    monkeypatch.setattr(chat_service, "clear_codex_scope_thread", spy_clear)
    monkeypatch.setattr(
        chat_routes.chat_store, "clear_messages_async", AsyncMock(return_value=3)
    )

    # Seed an agy home session binding so real clear_codex_scope_thread clears it.
    chat_service._set_codex_thread_id("alice", "", "agy-home-tid", backend="agy")
    chat_service._set_codex_thread_id("alice", "", "codex-home-tid", backend="codex")

    result = await chat_routes.clear_chat_scope(
        chat_routes.ClearChatRequest(scope={"kind": "home"}),
        user={"username": "alice"},
    )

    assert result["data"]["cleared_messages"] == 3
    assert result["data"]["reverted_threads"] == 1
    assert len(clear_calls) == 1
    assert clear_calls[0][1]["backend"] == "agy"
    assert chat_service._get_codex_thread_id("alice", "", backend="agy") is None
    assert (
        chat_service._get_codex_thread_id("alice", "", backend="codex")
        == "codex-home-tid"
    )

    # Unsupported backends must still return HTTP 409.
    monkeypatch.setattr(chat_service, "get_chat_backend_name", lambda: "claude")
    with pytest.raises(HTTPException) as exc_info:
        await chat_routes.clear_chat_scope(
            chat_routes.ClearChatRequest(scope={"kind": "home"}),
            user={"username": "alice"},
        )
    assert exc_info.value.status_code == 409


@pytest.mark.asyncio
async def test_cancel_chat_turn_routes_agy_without_hermes_fallback(monkeypatch):
    from novelvideo.api.routes import chat as chat_routes

    monkeypatch.setattr(chat_service, "get_chat_backend_name", lambda: "agy")
    interrupt_calls = []

    async def fake_interrupt(username, scope_key, business_turn_id):
        interrupt_calls.append((username, scope_key, business_turn_id))
        return True

    monkeypatch.setattr(
        chat_service, "interrupt_active_codex_turn", fake_interrupt
    )

    result = await chat_routes.cancel_chat_turn(
        {"username": "alice"},
        payload=chat_routes.CancelChatTurnRequest(
            scope=chat_routes.ChatScopePayload(kind="home"),
            turn_id="biz-agy-1",
        ),
    )

    assert result == {"ok": True, "data": {"cancelled": True}}
    assert interrupt_calls == [
        ("alice", chat_service._codex_scope_key(""), "biz-agy-1")
    ]


@pytest.mark.asyncio
async def test_agy_turn_forwards_referenced_images_without_codex_image_flag(
    monkeypatch, tmp_path
):
    from PIL import Image
    from novelvideo.chat.turn_images import CODEX_IMAGE_INPUT_ENV, TURN_IMAGE_DIRNAME

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.delenv(CODEX_IMAGE_INPUT_ENV, raising=False)

    project_dir = tmp_path / "project"
    uploads = project_dir / "freezone" / "_uploads"
    uploads.mkdir(parents=True)
    source = uploads / "ref.png"
    Image.new("RGB", (64, 32), (10, 20, 30)).save(source, format="PNG")

    stream_calls = []

    class FakeAgyThread:
        async def stream(self, _prompt, **kwargs):
            stream_calls.append(kwargs)
            yield ChatBackendEvent(
                type="thread_started", thread_id="agy-img-1", turn_id="t1"
            )
            yield ChatBackendEvent(
                type="complete",
                thread_id="agy-img-1",
                turn_id="t1",
                status="completed",
                disposition="completed",
                text="ok",
            )

    class FakeAuthPort:
        async def revoke_agent_session(self, _token):
            return None

    async def fake_authorize(**_kwargs):
        return None

    async def fake_create_token(*_args, **_kwargs):
        return "agy-img-token"

    monkeypatch.setattr(chat_service, "_build_agy_thread", lambda *_a, **_kw: FakeAgyThread())
    monkeypatch.setattr(chat_service, "authorize_hermes_launch", fake_authorize)
    monkeypatch.setattr(
        chat_service, "_create_page_agent_session_token", fake_create_token
    )
    monkeypatch.setattr(chat_service, "get_auth_session_port", lambda: FakeAuthPort())
    monkeypatch.setattr(hermes_sdk, "_issue_turn_capability", lambda **_kw: None)

    async def collect(_event):
        return None

    await chat_service.stream_assistant_reply(
        "alice",
        "project-a",
        "look at this",
        collect,
        project_dir=project_dir,
        project_state_dir=tmp_path / "state" / "alice" / "project-a",
        turn_id="biz-img-1",
        backend="agy",
        image_paths=[source],
    )

    assert len(stream_calls) == 1
    assert "image_paths" in stream_calls[0]
    forwarded = stream_calls[0]["image_paths"]
    assert len(forwarded) == 1
    assert forwarded[0].parent == project_dir / TURN_IMAGE_DIRNAME
    assert forwarded[0].is_file()


@pytest.mark.asyncio
async def test_follow_active_codex_turn_skips_agy_and_preserves_state(
    monkeypatch, tmp_path
):
    from novelvideo.api.routes import chat as chat_routes
    from novelvideo.chat.store import ChatScope

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))

    token_file = tmp_path / "agy-live.token"
    token_file.write_text("live-secret", encoding="utf-8")
    scope = ChatScope(kind="project", id="project-a")
    scope_key = chat_service._codex_scope_key_for_scope(scope)
    chat_service._set_active_codex_turn(
        "alice",
        scope_key,
        {
            "backend": "agy",
            "thread_id": "agy-live-sess",
            "turn_id": "agy-live-turn",
            "business_turn_id": "biz-live-1",
            "lock_key": chat_service._chat_run_lock_key("project-a"),
            "started_at": 100.0,
            "token_file": str(token_file),
        },
    )

    monkeypatch.setattr(
        chat_service,
        "_codex_thread_runtime_options",
        lambda: pytest.fail("must not probe codex app-server for agy turn"),
    )
    monkeypatch.setattr(
        chat_service,
        "follow_codex_turn",
        lambda **_kw: pytest.fail("must not follow codex turn for agy"),
    )
    monkeypatch.setattr(
        chat_service,
        "finalize_codex_turn",
        lambda *_a, **_kw: pytest.fail("must not finalize live agy turn"),
    )

    emitted = []

    async def on_event(frame):
        emitted.append(frame)

    followed = await chat_service.follow_active_codex_turn("alice", scope, on_event)
    assert followed is False
    assert emitted == []
    assert token_file.exists()
    assert chat_service.active_codex_turn_for_scope("alice", scope)["turn_id"] == "agy-live-turn"

    # _follow_scope_turn must also skip starting bridge watchers for non-codex entries.
    monkeypatch.setattr(
        chat_routes,
        "_start_turn_watchers",
        lambda **_kw: pytest.fail("must not start bridge watchers for agy"),
    )
    monkeypatch.setattr(
        chat_routes,
        "_project_context_for_scope",
        lambda *_a, **_kw: pytest.fail("must not load project context for agy follow"),
    )
    await chat_routes._follow_scope_turn(
        websocket=object(),
        user={"username": "alice"},
        username="alice",
        scope=scope,
        send_lock=object(),
    )


@pytest.mark.asyncio
async def test_stream_assistant_reply_agy_rejects_active_persisted_codex_turn(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))

    from types import SimpleNamespace

    scope_key = chat_service._codex_scope_key("project-a")
    chat_service._set_active_codex_turn(
        "alice",
        scope_key,
        {
            "backend": "codex",
            "thread_id": "codex-thread-1",
            "turn_id": "codex-turn-1",
            "business_turn_id": "biz-codex-active",
            "lock_key": chat_service._chat_run_lock_key("project-a"),
            "started_at": 100.0,
        },
    )
    monkeypatch.setattr(
        chat_service,
        "_codex_thread_snapshot",
        lambda _tid: SimpleNamespace(status=SimpleNamespace(type="active")),
    )
    monkeypatch.setattr(
        chat_service,
        "_build_agy_thread",
        lambda *_a, **_kw: pytest.fail("must not spawn agy when codex turn is active"),
    )

    async def on_event(_event):
        return None

    with pytest.raises(chat_service.ChatTurnBusyError) as exc_info:
        await chat_service.stream_assistant_reply(
            "alice",
            "project-a",
            "overlap",
            on_event,
            project_state_dir=tmp_path / "state" / "alice" / "project-a",
            turn_id="biz-agy-overlap",
            backend="agy",
        )
    assert exc_info.value.turn_id == "biz-codex-active"


@pytest.mark.asyncio
async def test_agy_tool_only_freezone_write_receipt_records_outcome_without_empty_reply(
    monkeypatch, tmp_path
):
    import sys
    from novelvideo.chat.agy_acp_sdk import AgyAcpClient
    from novelvideo.chat.store import ChatScope

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))

    script = tmp_path / "fake_agy_write_receipt.py"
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
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "agy-write-sess"}}), flush=True)
    elif method == "session/prompt":
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "agy-write-sess",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-write-1",
                "title": "dramaclaw.freezone_create_node",
                "status": "in_progress",
                "rawInput": {"node_type": "textNode"},
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
            "sessionId": "agy-write-sess",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-write-1",
                "status": "completed",
                "rawOutput": {
                    "ok": True,
                    "applied": True,
                    "canvas_apply_status": "applied",
                    "project_id": "project-a",
                    "canvas_id": "canvas-1",
                    "revision": 2,
                },
            },
        }}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}), flush=True)
""",
        encoding="utf-8",
    )

    class FakeAuthPort:
        async def revoke_agent_session(self, _token):
            return None

    async def fake_authorize(**_kwargs):
        return None

    async def fake_create_token(*_args, **_kwargs):
        return "agy-write-token"

    notices = []

    async def fake_write_notice(username, store_scope, turn_id, kind, text):
        notices.append((kind, text))

    monkeypatch.setattr(
        chat_service,
        "_build_agy_thread",
        lambda *_a, **_kw: AgyAcpClient(
            cli_path=Path(sys.executable),
            cli_args=(str(script),),
            cwd=tmp_path,
            env={},
            mcp_servers={},
        ).thread_start(),
    )
    monkeypatch.setattr(chat_service, "authorize_hermes_launch", fake_authorize)
    monkeypatch.setattr(
        chat_service, "_create_page_agent_session_token", fake_create_token
    )
    monkeypatch.setattr(chat_service, "get_auth_session_port", lambda: FakeAuthPort())
    monkeypatch.setattr(hermes_sdk, "_issue_turn_capability", lambda **_kw: "cap-w")
    monkeypatch.setattr(chat_service, "_write_turn_notice", fake_write_notice)

    events = []

    async def on_event(event):
        events.append(event)

    await chat_service.stream_assistant_reply(
        "alice",
        "project-a",
        "create a text node",
        on_event,
        project_state_dir=tmp_path / "state" / "alice" / "project-a",
        surface="freezone",
        surface_context={"freezone_canvas_id": "canvas-1"},
        store_scope=ChatScope(kind="freezone", id="project-a", canvas_id="canvas-1"),
        turn_id="biz-write-1",
        backend="agy",
    )

    assert not any(kind == "empty_reply" for kind, _ in notices), notices
    assert any(ev.get("type") == "tool_started" and ev.get("call_id") == "tc-write-1" for ev in events)
    assert any(
        ev.get("type") == "tool_updated"
        and ev.get("call_id") == "tc-write-1"
        and ev.get("status") == "completed"
        for ev in events
    )


@pytest.mark.asyncio
async def test_agy_persists_assistant_reply_to_chat_store_for_history_reload(
    monkeypatch, tmp_path
):
    from novelvideo.api.routes import chat as chat_routes
    from novelvideo.chat.store import ChatScope, chat_store
    from novelvideo.project_context import ProjectContext

    monkeypatch.setenv("NOVELVIDEO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOVELVIDEO_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("DRAMACLAW_CHAT_BACKEND", "agy")
    monkeypatch.setattr(chat_service, "is_agy_backend_available", lambda: True)

    class FakeAuthPort:
        async def revoke_agent_session(self, _token):
            return None

    class FakeAgyThread:
        async def stream(self, _prompt, **_kwargs):
            yield ChatBackendEvent(
                type="thread_started",
                thread_id="agy-hist-sess",
                turn_id="agy-hist-turn",
            )
            yield ChatBackendEvent(
                type="item_started",
                item={"id": "msg-1", "type": "agentMessage", "text": ""},
                item_id="msg-1",
            )
            yield ChatBackendEvent(
                type="item_delta",
                item_id="msg-1",
                name="text",
                text="Xin chao, minh la Xia Director.",
            )
            yield ChatBackendEvent(
                type="item_completed",
                item={"id": "msg-1", "type": "agentMessage", "text": "Xin chao, minh la Xia Director."},
            )
            yield ChatBackendEvent(
                type="turn_completed",
                thread_id="agy-hist-sess",
                turn_id="agy-hist-turn",
                status="completed",
                disposition="completed",
                text="Xin chao, minh la Xia Director.",
            )
            yield ChatBackendEvent(
                type="complete",
                thread_id="agy-hist-sess",
                turn_id="agy-hist-turn",
                status="completed",
                disposition="completed",
                text="Xin chao, minh la Xia Director.",
            )

    async def fake_authorize(**_kwargs):
        return None

    async def fake_create_token(*_args, **_kwargs):
        return "tok-hist"

    monkeypatch.setattr(chat_service, "_build_agy_thread", lambda *_a, **_kw: FakeAgyThread())
    monkeypatch.setattr(chat_service, "authorize_hermes_launch", fake_authorize)
    monkeypatch.setattr(
        chat_service, "_create_page_agent_session_token", fake_create_token
    )
    monkeypatch.setattr(chat_service, "get_auth_session_port", lambda: FakeAuthPort())
    monkeypatch.setattr(hermes_sdk, "_issue_turn_capability", lambda **_kw: "cap-h")

    async def collect(_ev):
        return None

    # 1) Freezone scope
    fz_state = tmp_path / "state" / "alice" / "proj-a"
    fz_out = tmp_path / "output" / "alice" / "proj-a"
    fz_ctx = ProjectContext(
        project_id="ulid-1",
        project_name="proj-a",
        owner_type="user",
        owner_id="alice",
        owner_username="alice",
        requester_user_id="alice",
        requester_username="alice",
        requester_principals=("user:alice",),
        effective_role="owner",
        home_node_id="local",
        output_dir=fz_out,
        state_dir=fz_state,
        runtime_dir=tmp_path / "runtime" / "alice" / "proj-a",
        is_home_node=True,
    )
    fz_store_scope = ChatScope(
        kind="freezone",
        id="proj-a",
        surface="freezone",
        canvas_id="canvas-1",
        agent_id="main",
        state_dir=str(fz_state),
    )
    await chat_store.append_message_async(
        "alice", fz_store_scope, "user", "ban la ai?", turn_id="biz-fz-1"
    )
    await chat_service.stream_assistant_reply(
        "alice",
        "ulid-1",
        "ban la ai?",
        collect,
        project_dir=fz_out,
        project_state_dir=fz_state,
        surface="freezone",
        surface_context={"freezone_canvas_id": "canvas-1"},
        store_scope=fz_store_scope,
        turn_id="biz-fz-1",
        backend="agy",
        project_context=fz_ctx,
    )
    fz_page = await chat_routes._history(
        "alice",
        ChatScope(kind="freezone", id="proj-a", surface="freezone", canvas_id="canvas-1", agent_id="main"),
        project_ctx=fz_ctx,
    )
    assert [(m["role"], m["content"]) for m in fz_page.history] == [
        ("user", "ban la ai?"),
        ("assistant", "Xin chao, minh la Xia Director."),
    ]

    # 2) Project scope where stream_assistant_reply receives store_scope=None
    proj_store_scope = ChatScope(kind="project", id="proj-a", state_dir=str(fz_state))
    await chat_store.append_message_async(
        "alice", proj_store_scope, "user", "tom tat truyen", turn_id="biz-proj-1"
    )
    await chat_service.stream_assistant_reply(
        "alice",
        "ulid-1",
        "tom tat truyen",
        collect,
        project_dir=fz_out,
        project_state_dir=fz_state,
        store_scope=None,
        turn_id="biz-proj-1",
        backend="agy",
        project_context=fz_ctx,
    )
    proj_page = await chat_routes._history(
        "alice", ChatScope(kind="project", id="proj-a"), project_ctx=fz_ctx
    )
    assert [(m["role"], m["content"]) for m in proj_page.history] == [
        ("user", "tom tat truyen"),
        ("assistant", "Xin chao, minh la Xia Director."),
    ]


@pytest.mark.asyncio
async def test_model_gateway_config_reports_active_chat_backend(monkeypatch):
    from novelvideo.api.routes import model_gateway

    monkeypatch.setattr(model_gateway, "is_ce_effective", lambda: True)
    monkeypatch.setattr(model_gateway, "build_model_gateway_status", lambda **_kw: {"mode": "official"})
    monkeypatch.setattr(model_gateway, "build_provisioner_status", lambda: {})
    monkeypatch.setattr(model_gateway, "_media_relay_status", lambda: {})
    monkeypatch.setattr(chat_service, "get_chat_backend_name", lambda: "agy")
    monkeypatch.setattr(chat_service, "is_chat_backend_available", lambda: True)

    payload = await model_gateway.get_model_gateway_config()
    assert payload["data"]["chatBackend"] == {"backend": "agy", "available": True}



