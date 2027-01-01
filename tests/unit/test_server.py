"""Unit tests for the arkai GUI browser session server (arkai/server.py)."""

import json
import os
import socket
import threading
from email.message import Message

import pytest

import arkai.server as server
import arkai.utils as utils
import arkai.workspaces as workspaces


def _headers_message(headers: dict | None) -> Message:
    message = Message()
    for name, value in (headers or {}).items():
        message[name] = value
    return message


@pytest.fixture(autouse=True)
def _isolated_workspace_registry(tmp_path, monkeypatch):
    """Keep registry writes out of the real state directory."""
    monkeypatch.setattr(workspaces.utils, "get_pid_dir", lambda: str(tmp_path))


def test_session_child_env_light():
    env = server._session_child_env({}, None, "light")
    assert env["ARKAI_GUI"] == "1"
    assert env["TERM"] == "xterm-256color"
    assert env["ARKAI_THEME"] == "light"
    assert env["COLORFGBG"] == "0;15"


def test_session_child_env_dark():
    env = server._session_child_env({}, None, "dark")
    assert env["ARKAI_THEME"] == "dark"
    assert env["COLORFGBG"] == "15;0"


def test_session_child_env_omits_theme_keys_when_unset():
    env = server._session_child_env({}, None)
    assert "ARKAI_THEME" not in env
    assert "COLORFGBG" not in env
    assert env["ARKAI_GUI"] == "1"


def test_session_child_env_merges_credentials_and_base_env():
    env = server._session_child_env({"BASE": "base", "TERM": "screen"}, {"CRED": "secret"}, "dark")
    assert env["BASE"] == "base"
    assert env["CRED"] == "secret"
    assert env["TERM"] == "xterm-256color"


def test_config_summary_uses_project_agent(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    (project / ".arkai.yaml").write_text("agent:\n  name: codex\n")

    config_home = tmp_path / "config-home"
    config_home.mkdir()
    monkeypatch.setattr(server.arkai_config.utils, "get_config_home", lambda: str(config_home))

    summary = server.config_summary(str(project))
    assert summary["default_agent"] == "codex"
    assert "opencode" in summary["valid_agents"]
    assert "codex" in summary["valid_agents"]
    assert summary["project"] == str(project.resolve())
    # No secrets / no full config dump
    assert "api_key" not in summary
    assert "inference" not in summary


def test_config_summary_rejects_missing_dir(tmp_path):
    with pytest.raises(ValueError):
        server.config_summary("/definitely/not/here-arkai-gui")


def test_session_manager_rejects_invalid_agent(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError):
        mgr.create_session(project=str(tmp_path), agent="not-an-agent", name="")


def test_session_manager_rejects_missing_project(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError):
        mgr.create_session(project="/definitely/not/here-arkai-gui", agent="opencode", name="")


def test_session_manager_rejects_partial_winsize(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="cols and rows"):
        mgr.create_session(project=str(tmp_path), agent="opencode", name="", cols=80)
    with pytest.raises(ValueError, match="cols and rows"):
        mgr.create_session(project=str(tmp_path), agent="opencode", name="", rows=24)


def _make_create_handler(body: bytes):
    handler = server.Handler.__new__(server.Handler)
    responses = []
    handler._json = lambda code, payload: responses.append((code, payload))
    handler._read_body = lambda limit=16 * 1024 * 1024: body
    return handler, responses


def test_handle_create_terminal_requires_parent():
    handler, responses = _make_create_handler(json.dumps({"kind": "terminal"}).encode())
    handler._handle_create()
    assert responses == [(400, {"error": "parent must be a session id"})]


def test_handle_create_terminal_rejects_agent_payload():
    handler, responses = _make_create_handler(
        json.dumps({"kind": "terminal", "parent": "p1", "agent": "omp"}).encode()
    )
    handler._handle_create()
    assert responses == [(400, {"error": "terminal sessions take no project, agent, or name"})]


def test_handle_create_terminal_rejects_bad_cols_type():
    handler, responses = _make_create_handler(
        json.dumps({"kind": "terminal", "parent": "p1", "cols": "wide"}).encode()
    )
    handler._handle_create()
    assert responses == [(400, {"error": "cols and rows must be integers"})]


def test_handle_create_terminal_dispatches_to_manager(monkeypatch):
    captured = {}

    class FakeSession:
        def to_dict(self):
            return {"id": "term-1", "kind": "terminal"}

    def fake_create_terminal(parent_id, cols=None, rows=None):
        captured["parent_id"] = parent_id
        captured["cols"] = cols
        captured["rows"] = rows
        return FakeSession()

    monkeypatch.setattr(server.MANAGER, "create_terminal", fake_create_terminal)
    handler, responses = _make_create_handler(
        json.dumps({"kind": "terminal", "parent": "agent-1", "cols": 100, "rows": 30}).encode()
    )
    handler._handle_create()
    assert captured == {"parent_id": "agent-1", "cols": 100, "rows": 30}
    assert responses == [(201, {"id": "term-1", "kind": "terminal"})]


def test_handle_create_terminal_unknown_parent_is_400(monkeypatch):
    def fake_create_terminal(parent_id, cols=None, rows=None):
        raise ValueError("terminals can only be opened from an agent session")

    monkeypatch.setattr(server.MANAGER, "create_terminal", fake_create_terminal)
    handler, responses = _make_create_handler(
        json.dumps({"kind": "terminal", "parent": "term-1"}).encode()
    )
    handler._handle_create()
    assert responses[0][0] == 400
    assert "agent session" in responses[0][1]["error"]


def test_handle_create_rejects_invalid_theme():
    handler, responses = _make_create_handler(
        json.dumps({"project": "/tmp", "agent": "opencode", "theme": "banana"}).encode()
    )

    handler._handle_create()

    assert responses == [(400, {"error": "theme must be 'light' or 'dark'"})]


def test_handle_create_rejects_non_string_theme():
    handler, responses = _make_create_handler(
        json.dumps({"project": "/tmp", "agent": "opencode", "theme": 1}).encode()
    )

    handler._handle_create()

    assert responses == [(400, {"error": "theme must be 'light' or 'dark'"})]


def test_handle_create_passes_theme_to_manager(tmp_path, monkeypatch):
    captured = {}

    class FakeSession:
        def to_dict(self):
            return {"id": "fake"}

    def fake_create_session(project, agent, name="", **kw):
        captured.update(kw)
        captured["project"] = project
        captured["agent"] = agent
        captured["name"] = name
        return FakeSession()

    monkeypatch.setattr(server.MANAGER, "create_session", fake_create_session)
    handler, responses = _make_create_handler(
        json.dumps({"project": "/tmp", "agent": "opencode", "theme": "light"}).encode()
    )

    handler._handle_create()

    assert captured["theme"] == "light"
    assert responses == [(201, {"id": "fake"})]


def test_create_session_child_receives_theme_env(tmp_path, monkeypatch):
    """The forkpty child env carries ARKAI_THEME/COLORFGBG from the theme arg."""
    captured = {}

    class _ChildDone(BaseException):
        pass

    monkeypatch.setattr(server.os, "forkpty", lambda: (0, 98))  # child branch
    monkeypatch.setattr(server.os, "chdir", lambda resolved: None)
    monkeypatch.setattr(server, "set_winsize", lambda fd, cols, rows: None)
    monkeypatch.setattr(
        server.os, "execvpe", lambda file, args, env: (_ for _ in ()).throw(_ChildDone())
    )
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})

    def fake_exit(code):
        raise SystemExit(code)

    monkeypatch.setattr(server.os, "_exit", fake_exit)
    spy_holder = {}
    real_child_env = server._session_child_env

    def spy(base_env, credential_env, theme=None):
        env = real_child_env(base_env, credential_env, theme)
        spy_holder["env"] = env
        captured["theme"] = theme
        return env

    monkeypatch.setattr(server, "_session_child_env", spy)

    mgr = server.SessionManager()
    with pytest.raises(SystemExit):
        mgr.create_session(project=str(tmp_path), agent="opencode", name="", theme="light")

    assert captured["theme"] == "light"
    assert spy_holder["env"]["ARKAI_THEME"] == "light"
    assert spy_holder["env"]["COLORFGBG"] == "0;15"
    assert spy_holder["env"]["ARKAI_GUI"] == "1"


def test_session_manager_rejects_invalid_theme(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="theme must be"):
        mgr.create_session(project=str(tmp_path), agent="opencode", name="", theme="banana")


def test_session_manager_rejects_out_of_range_winsize(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="cols must be"):
        mgr.create_session(project=str(tmp_path), agent="opencode", name="", cols=1, rows=30)
    with pytest.raises(ValueError, match="cols must be"):
        mgr.create_session(project=str(tmp_path), agent="opencode", name="", cols=501, rows=30)
    with pytest.raises(ValueError, match="cols must be"):
        mgr.create_session(project=str(tmp_path), agent="opencode", name="", cols=80, rows=201)


def test_create_session_sets_requested_winsize(tmp_path, monkeypatch):
    calls = []

    def fake_set_winsize(fd, cols, rows):
        calls.append((fd, cols, rows))

    class FakeThread:
        def start(self):
            pass

    def fake_forkpty():
        return (4242, 99)

    monkeypatch.setattr(server.os, "forkpty", fake_forkpty)
    monkeypatch.setattr(server, "set_winsize", fake_set_winsize)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})
    monkeypatch.setattr(server.threading, "Thread", lambda *a, **k: FakeThread())

    mgr = server.SessionManager()
    session = mgr.create_session(
        project=str(tmp_path), agent="opencode", name="", cols=132, rows=43
    )
    assert session.status == "running"
    # Parent-side winsize call happens after fork; fd 99 is the fake master.
    assert (99, 132, 43) in calls


def test_create_session_default_winsize(tmp_path, monkeypatch):
    calls = []

    def fake_set_winsize(fd, cols, rows):
        calls.append((fd, cols, rows))

    def fake_forkpty():
        return (4243, 98)

    monkeypatch.setattr(server.os, "forkpty", fake_forkpty)
    monkeypatch.setattr(server, "set_winsize", fake_set_winsize)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})
    monkeypatch.setattr(
        server.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})()
    )

    mgr = server.SessionManager()
    mgr.create_session(project=str(tmp_path), agent="opencode", name="")
    assert (98, 120, 30) in calls


def test_agent_start_command_reset_session(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    cmd = server._agent_start_command("opencode", reset_session=True)
    assert cmd[cmd.index("agent") + 1] == "start"
    assert "-S" in cmd
    assert "--session" not in cmd


def test_agent_start_command_reset_session_with_arkai_on_path(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/local/bin/arkai")
    cmd = server._agent_start_command("omp", reset_session=True)
    assert cmd == ["/usr/local/bin/arkai", "agent", "start", "--agent", "omp", "-S"]


def test_agent_start_command_name_omits_reset(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    cmd = server._agent_start_command("opencode", name="refactor", reset_session=True)
    assert cmd[cmd.index("--session") + 1] == "refactor"
    assert "-S" not in cmd


def test_agent_start_command_default_has_neither(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    cmd = server._agent_start_command("opencode")
    assert "-S" not in cmd
    assert "--session" not in cmd


def test_create_session_rejects_reset_with_name(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="reset_session"):
        mgr.create_session(
            project=str(tmp_path), agent="opencode", name="refactor", reset_session=True
        )


def test_create_session_passes_reset_session_to_command(tmp_path, monkeypatch):
    captured = []

    class FakeThread:
        def start(self):
            pass

    monkeypatch.setattr(server.os, "forkpty", lambda: (4244, 97))
    monkeypatch.setattr(server, "set_winsize", lambda fd, cols, rows: None)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})
    monkeypatch.setattr(server.threading, "Thread", lambda *a, **k: FakeThread())

    def fake_command(agent, name, reset_session, volumes=None, **kwargs):
        captured.append((agent, name, reset_session, volumes))
        return ["arkai", "agent", "start", "--agent", agent]

    monkeypatch.setattr(server, "_agent_start_command", fake_command)

    mgr = server.SessionManager()
    mgr.create_session(project=str(tmp_path), agent="opencode", reset_session=True)
    assert captured == [("opencode", "", True, [])]


def test_agent_start_command_includes_volumes(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/local/bin/arkai")
    cmd = server._agent_start_command("omp", volumes=["/data:ro", "~/logs"])
    assert cmd == [
        "/usr/local/bin/arkai",
        "agent",
        "start",
        "--agent",
        "omp",
        "--volume",
        "/data:ro",
        "--volume",
        "~/logs",
    ]


def test_agent_start_command_omits_volumes_when_empty(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    cmd = server._agent_start_command("omp", volumes=[])
    assert "--volume" not in cmd


def test_create_session_passes_volumes_to_command(tmp_path, monkeypatch):
    captured = []

    class FakeThread:
        def start(self):
            pass

    monkeypatch.setattr(server.os, "forkpty", lambda: (4245, 96))
    monkeypatch.setattr(server, "set_winsize", lambda fd, cols, rows: None)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})
    monkeypatch.setattr(server.threading, "Thread", lambda *a, **k: FakeThread())

    def fake_command(agent, name, reset_session, volumes=None, **kwargs):
        captured.append((agent, name, reset_session, volumes))
        return ["arkai", "agent", "start", "--agent", agent]

    monkeypatch.setattr(server, "_agent_start_command", fake_command)

    mgr = server.SessionManager()
    mgr.create_session(project=str(tmp_path), agent="opencode", volumes=["/data:ro", "/logs"])
    assert captured == [("opencode", "", False, ["/data:ro", "/logs"])]


def test_create_session_rejects_invalid_volume(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="Volume path must be absolute"):
        mgr.create_session(project=str(tmp_path), agent="opencode", volumes=["relative/path"])


def test_create_session_rejects_volume_with_bad_flag(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="Unsupported volume flag"):
        mgr.create_session(project=str(tmp_path), agent="opencode", volumes=["/data:rw"])


def test_create_session_rejects_non_string_volume(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="must be a string"):
        mgr.create_session(project=str(tmp_path), agent="opencode", volumes=[123])


def test_create_session_rejects_non_list_volumes(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="volumes must be a list"):
        mgr.create_session(
            project=str(tmp_path),
            agent="opencode",
            volumes="/data:ro",  # ty: ignore[invalid-argument-type]
        )


def test_create_session_rejects_conflicting_volume_flags(tmp_path):
    mgr = server.SessionManager()
    with pytest.raises(ValueError, match="conflicting flags"):
        mgr.create_session(project=str(tmp_path), agent="opencode", volumes=["/data", "/data:ro"])


def test_clean_volumes_trims_and_drops_empty_entries():
    assert utils.clean_volumes(["  /data:ro  ", "", "   "]) == ["/data:ro"]


def test_clean_volumes_accepts_none():
    assert utils.clean_volumes(None) == []


def test_picker_command_darwin_file(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "darwin")
    cmd = server._picker_command("file")
    assert cmd[0] == "osascript"
    assert "choose file" in cmd[2]


def test_picker_command_darwin_directory(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "darwin")
    cmd = server._picker_command("directory")
    assert cmd[0] == "osascript"
    assert "choose folder" in cmd[2]


def test_picker_command_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown picker kind"):
        server._picker_command("bogus")


def test_picker_command_linux_file_uses_file_selection(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(
        server.shutil, "which", lambda name: "/usr/bin/zenity" if name == "zenity" else None
    )
    cmd = server._picker_command("file")
    assert cmd[0] == "/usr/bin/zenity"
    assert "--directory" not in cmd


def test_picker_command_linux_directory_uses_directory_flag(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(
        server.shutil, "which", lambda name: "/usr/bin/zenity" if name == "zenity" else None
    )
    cmd = server._picker_command("directory")
    assert "--directory" in cmd


def test_picker_command_kdialog_file(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(
        server.shutil, "which", lambda name: "/usr/bin/kdialog" if name == "kdialog" else None
    )
    cmd = server._picker_command("file")
    assert "--getopenfilename" in cmd


def test_picker_command_linux_without_picker_raises(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    with pytest.raises(server.DirectoryPickerUnavailable):
        server._picker_command("file")


def test_pick_file_returns_none_on_cancel(monkeypatch, tmp_path):
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server, "_picker_command", lambda kind="directory": ["fake-picker"])
    monkeypatch.setattr(server, "_run_picker_command", lambda cmd: (1, "", ""))
    assert server.pick_file() is None


def test_pick_file_returns_selected_path(monkeypatch, tmp_path):
    target = tmp_path / "mount.txt"
    target.write_text("data")
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server, "_picker_command", lambda kind="directory": ["fake-picker"])
    monkeypatch.setattr(server, "_run_picker_command", lambda cmd: (0, str(target) + "\n", ""))
    assert server.pick_file() == str(target)


def test_pick_file_rejects_nonexistent_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server, "_picker_command", lambda kind="directory": ["fake-picker"])
    monkeypatch.setattr(
        server, "_run_picker_command", lambda cmd: (0, str(tmp_path / "nope.txt") + "\n", "")
    )
    with pytest.raises(RuntimeError, match="not a file"):
        server.pick_file()


def test_pick_file_rejects_directory_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server, "_picker_command", lambda kind="directory": ["fake-picker"])
    monkeypatch.setattr(server, "_run_picker_command", lambda cmd: (0, str(tmp_path) + "\n", ""))
    with pytest.raises(RuntimeError, match="not a file"):
        server.pick_file()


def test_pick_directory_still_rejects_file_selection(monkeypatch, tmp_path):
    target = tmp_path / "mount.txt"
    target.write_text("data")
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server, "_picker_command", lambda kind="directory": ["fake-picker"])
    monkeypatch.setattr(server, "_run_picker_command", lambda cmd: (0, str(target) + "\n", ""))
    with pytest.raises(RuntimeError, match="not a directory"):
        server.pick_directory()


def test_pick_file_raises_on_picker_failure(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server, "_picker_command", lambda kind="directory": ["fake-picker"])
    monkeypatch.setattr(server, "_run_picker_command", lambda cmd: (2, "", "boom"))
    with pytest.raises(RuntimeError, match="boom"):
        server.pick_file()


def test_output_buffer_is_bounded():
    entry = workspaces.ensure_workspace("Research")
    session = server.Session(
        project="/tmp", agent="opencode", name="", pid=-1, fd=-1, workspace=entry["token"]
    )
    for i in range(2500):
        session.append_output(f"chunk-{i}")
    assert len(session.buffer) == 2000
    assert session.buffer[0] == "chunk-500"
    assert session.buffer[-1] == "chunk-2499"


def _running_state(tmp_path, monkeypatch, url):
    pid_dir = tmp_path / "pid"
    pid_dir.mkdir()
    monkeypatch.setattr(server.utils, "get_pid_dir", lambda: str(pid_dir))
    monkeypatch.setattr(server.utils, "read_pid", lambda path: 4321)
    if url is not None:
        server.utils.save_yaml(
            server.server_state_path(8765), {"port": 8765, "pid": 4321, "url": url}
        )


def test_format_running_url_terminates_line(tmp_path, monkeypatch):
    _running_state(tmp_path, monkeypatch, "http://127.0.0.1:8765/")

    line = server.format_running(8765)

    assert line.endswith("http://127.0.0.1:8765/")
    assert "token=" not in line


def test_format_running_url_ignores_state_file_contents(tmp_path, monkeypatch):
    # A stale state file from a pre-removal release may carry a token URL; never print it.
    _running_state(tmp_path, monkeypatch, "http://127.0.0.1:8765/?token=abc-DEF_123.~x")

    line = server.format_running(8765)

    assert line.endswith("http://127.0.0.1:8765/")
    assert "abc-DEF_123" not in line


def test_server_state_file_is_private_and_token_free(tmp_path, monkeypatch):
    pid_dir = tmp_path / "pid"
    pid_dir.mkdir()
    monkeypatch.setattr(server.utils, "get_pid_dir", lambda: str(pid_dir))

    server._write_server_files(8765, 12345)

    state_path = server.server_state_path(8765)
    assert os.stat(state_path).st_mode & 0o777 == 0o600
    assert server.server_pid_path(8765).endswith("server-8765.pid")
    import yaml

    with open(state_path, encoding="utf-8") as handle:
        state = yaml.safe_load(handle)
    assert "token" not in state
    assert state["url"] == "http://127.0.0.1:8765/"


def test_validate_config_rejects_bad_server_port():
    from arkai import config as arkai_config

    cfg = {"server": {"port": 1}}
    assert arkai_config.validate_config(cfg, require_model=False) is False


def test_warp_mouse_pointer_darwin_ignores_scale(monkeypatch):
    captured = []
    monkeypatch.setattr(server.sys, "platform", "darwin")
    monkeypatch.setattr(server, "_pointer_position", lambda: (100.0, 200.0))
    monkeypatch.setattr(server, "_warp_pointer", lambda x, y: captured.append((x, y)))

    server.warp_mouse_pointer(60.2, 40.3, 2.0)

    assert captured == [(160.2, 240.3)]


def test_warp_mouse_pointer_win32_scales_by_device_ratio(monkeypatch):
    captured = []
    monkeypatch.setattr(server.sys, "platform", "win32")
    monkeypatch.setattr(server, "_pointer_position", lambda: (100.0, 200.0))
    monkeypatch.setattr(server, "_warp_pointer", lambda x, y: captured.append((x, y)))

    server.warp_mouse_pointer(60.2, 40.3, 2.0)

    assert captured == [(220, 281)]


def test_warp_mouse_pointer_rejects_bad_input(monkeypatch):
    import math

    monkeypatch.setattr(server.sys, "platform", "darwin")
    monkeypatch.setattr(server, "_pointer_position", lambda: (0.0, 0.0))
    monkeypatch.setattr(server, "_warp_pointer", lambda x, y: None)

    for bad in (
        (math.nan, 10, 1.0),
        (10, math.inf, 1.0),
        (30000, 10, 1.0),
        (10, -30000, 1.0),
        (10, 10, 0),
        (10, 10, 9),
        (10, 10, math.inf),
        (True, 10, 1.0),
    ):
        with pytest.raises(ValueError):
            server.warp_mouse_pointer(*bad)

    # Negative-but-finite deltas are allowed.
    server.warp_mouse_pointer(-1200.0, -800.0, 1.0)


def test_warp_mouse_pointer_string_dx_raises_valueerror(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "darwin")
    monkeypatch.setattr(server, "_pointer_position", lambda: (0.0, 0.0))
    monkeypatch.setattr(server, "_warp_pointer", lambda x, y: None)

    with pytest.raises(ValueError):
        server.warp_mouse_pointer("not-a-number", 20, 1)


def test_warp_pointer_unsupported_platform_raises(monkeypatch):
    monkeypatch.setattr(server.sys, "platform", "plan9")

    with pytest.raises(RuntimeError, match="unsupported platform"):
        server.warp_mouse_pointer(100, 100, 1.0)


def test_warp_pointer_oserror_becomes_runtimeerror(monkeypatch):
    def fake_cg():
        raise OSError("boom")

    monkeypatch.setattr(server.sys, "platform", "darwin")
    monkeypatch.setattr(server, "_darwin_cg", fake_cg)

    with pytest.raises(RuntimeError, match="boom"):
        server.warp_mouse_pointer(100, 100, 1.0)


def test_session_credential_bindings_empty_without_cloud(tmp_path, monkeypatch):
    monkeypatch.setattr(server.arkai_config, "load_config", lambda project_dir: {})

    assert server._session_credential_bindings(str(tmp_path)) == {}


def test_session_credential_bindings_disabled_by_config(tmp_path, monkeypatch):
    cfg = {
        "server": {"cache_credentials": False},
        "agent": {
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "gw",
                    "providers": {
                        "gw": {
                            "default_model": "org/model",
                            "api_key": {
                                "source": "keychain",
                                "service": "arkai/cloud",
                                "account": "gateway",
                            },
                        }
                    },
                }
            }
        },
    }
    monkeypatch.setattr(server.arkai_config, "load_config", lambda project_dir: cfg)

    def fail_resolve(custom, timeout):
        raise AssertionError("resolve_with_deadline must not be called when caching is disabled")

    monkeypatch.setattr(server._CREDENTIAL_CACHE, "resolve_with_deadline", fail_resolve)

    assert server._session_credential_bindings(str(tmp_path)) == {}


def test_session_credential_bindings_injects_bindings(tmp_path, monkeypatch):
    cfg = {
        "agent": {
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "gw",
                    "providers": {
                        "gw": {
                            "default_model": "org/model",
                            "api_key": {
                                "source": "keychain",
                                "service": "arkai/cloud",
                                "account": "gateway",
                            },
                        }
                    },
                }
            }
        },
    }
    monkeypatch.setattr(server.arkai_config, "load_config", lambda project_dir: cfg)
    monkeypatch.setattr(
        server._CREDENTIAL_CACHE,
        "resolve_with_deadline",
        lambda custom, timeout: {"ARKAI_CUSTOM_API_KEY_GW_DEADBEEF": "k"},
    )

    assert server._session_credential_bindings(str(tmp_path)) == {
        "ARKAI_CUSTOM_API_KEY_GW_DEADBEEF": "k"
    }


def test_session_credential_bindings_normalization_errors_raise_runtime_error(
    tmp_path, monkeypatch
):
    cfg = {"agent": {"cloud": {"custom": {"providers": {}}}}}
    monkeypatch.setattr(server.arkai_config, "load_config", lambda project_dir: cfg)

    with pytest.raises(RuntimeError):
        server._session_credential_bindings(str(tmp_path))


def test_config_summary_omits_cloud_credentials(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    (project / ".arkai.yaml").write_text(
        "agent:\n"
        "  cloud:\n"
        "    custom:\n"
        "      base_url: https://gateway.example/v1\n"
        "      default_provider: gw\n"
        "      providers:\n"
        "        gw:\n"
        "          default_model: org/model\n"
        "          api_key:\n"
        "            source: environment\n"
        "            name: TEAM_GATEWAY_KEY\n"
    )

    config_home = tmp_path / "config-home"
    config_home.mkdir()
    monkeypatch.setattr(server.arkai_config.utils, "get_config_home", lambda: str(config_home))

    summary = server.config_summary(str(project))

    assert "cloud_credentials" not in summary


def test_agent_start_command_includes_sandbox_model(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    assert server._agent_start_command("omp", sandbox=True)[-1] == "--force-sandbox"
    assert server._agent_start_command("omp", sandbox=False)[-1] == "--no-sandbox"
    assert "--force-sandbox" not in server._agent_start_command("omp")
    assert "--no-sandbox" not in server._agent_start_command("omp")


def _run_create_session(tmp_path, monkeypatch, cfg, mgr=None, sandbox=None):
    """Run SessionManager.create_session with fork/exec/threads stubbed.

    `cfg` is returned by every load_config call, mirroring a single
    effective config. Pass `mgr` to reuse the manager in a later step.
    """
    captured = {}

    class FakeThread:
        def start(self):
            pass

    monkeypatch.setattr(server.os, "forkpty", lambda: (4246, 95))
    monkeypatch.setattr(server, "set_winsize", lambda fd, cols, rows: None)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server.threading, "Thread", lambda *a, **k: FakeThread())
    monkeypatch.setattr(
        server, "_session_child_env", lambda base_env, cred, theme=None: dict(base_env)
    )
    monkeypatch.setattr(server.arkai_config, "load_config", lambda project_dir: cfg)

    def fake_command(agent, name, reset_session, volumes=None, **kwargs):
        return ["arkai", "agent", "start", "--agent", agent]

    monkeypatch.setattr(server, "_agent_start_command", fake_command)

    mgr = mgr or _new_manager()
    orig_spawn = mgr._spawn

    def spy_spawn(*args, **kwargs):
        session = orig_spawn(*args, **kwargs)
        captured["session"] = session
        return session

    monkeypatch.setattr(mgr, "_spawn", spy_spawn)
    mgr.create_session(project=str(tmp_path), agent="opencode", sandbox=sandbox)
    return captured["session"]


def _new_manager():
    return server.SessionManager()


def test_create_session_sandboxed_by_default(tmp_path, monkeypatch):
    session = _run_create_session(tmp_path, monkeypatch, {})
    assert session.sandboxed is True
    assert session.to_dict()["sandboxed"] is True


def test_create_session_sandbox_override_disables(tmp_path, monkeypatch):
    session = _run_create_session(tmp_path, monkeypatch, {}, sandbox=False)
    assert session.sandboxed is False
    assert session.to_dict()["sandboxed"] is False


def test_create_session_sandbox_override_forces_on(tmp_path, monkeypatch):
    session = _run_create_session(
        tmp_path, monkeypatch, {"sandbox": {"enabled": False}}, sandbox=True
    )
    assert session.sandboxed is True
    assert session.to_dict()["sandboxed"] is True


def test_create_session_sandbox_disabled_by_config(tmp_path, monkeypatch):
    session = _run_create_session(tmp_path, monkeypatch, {"sandbox": {"enabled": False}})
    assert session.sandboxed is False
    assert session.to_dict()["sandboxed"] is False


def test_create_session_sandbox_disable_deprecated_key(tmp_path, monkeypatch):
    session = _run_create_session(tmp_path, monkeypatch, {"sandbox": {"disable": True}})
    assert session.sandboxed is False


def test_terminal_sessions_are_never_sandboxed(tmp_path, monkeypatch):
    mgr = _new_manager()
    parent = _run_create_session(tmp_path, monkeypatch, {}, mgr=mgr)
    monkeypatch.setattr(server.os, "forkpty", lambda: (4247, 94))
    terminal = mgr.create_terminal(parent.id)
    assert terminal.sandboxed is False


def test_prompt_config_summary_uses_project_agent(tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    (project / ".arkai.yaml").write_text("agent:\n  name: codex\n")

    config_home = tmp_path / "config-home"
    config_home.mkdir()
    monkeypatch.setattr(server.arkai_config.utils, "get_config_home", lambda: str(config_home))

    summary = server.prompt_config_summary(str(project))
    assert summary["default_agent"] == "codex"
    assert summary["project"] == str(project.resolve())
    assert "cloud_credentials" not in summary
    assert "api_key" not in summary


def test_prompt_config_summary_without_project_uses_defaults_and_user_config(tmp_path, monkeypatch):
    config_home = tmp_path / "config-home"
    config_home.mkdir()
    (config_home / "arkai.yaml").write_text("agent:\n  name: crush\n")
    monkeypatch.setattr(server.arkai_config.utils, "get_config_home", lambda: str(config_home))

    summary = server.prompt_config_summary(None)
    assert summary["project"] is None
    assert summary["default_agent"] == "crush"
    assert sorted(summary["valid_agents"]) == summary["valid_agents"]


def test_config_summary_without_project_uses_defaults_and_user_config(tmp_path, monkeypatch):
    config_home = tmp_path / "config-home"
    config_home.mkdir()
    (config_home / "arkai.yaml").write_text("agent:\n  name: crush\n")
    monkeypatch.setattr(server.arkai_config.utils, "get_config_home", lambda: str(config_home))

    summary = server.config_summary(None)
    assert summary["project"] is None
    assert summary["default_agent"] == "crush"
    assert sorted(summary["valid_agents"]) == summary["valid_agents"]


def test_prompt_config_summary_rejects_missing_dir(tmp_path):
    with pytest.raises(ValueError):
        server.prompt_config_summary("/definitely/not/here-arkai-gui")


# ---------- workspaces and launch payload ----------


def test_agent_start_command_appends_model_and_local(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    cmd = server._agent_start_command("opencode", model="foo", target="local")
    assert cmd[:5] == [server.sys.executable, "-m", "arkai", "agent", "start"]
    assert cmd[cmd.index("--agent") : cmd.index("--local") + 1] == [
        "--agent",
        "opencode",
        "--local",
    ]
    assert cmd[cmd.index("--model") + 1] == "foo"
    assert cmd.index("--local") < cmd.index("--model")


def test_agent_start_command_appends_cloud_service(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    cmd = server._agent_start_command("omp", model="bar", target="cloud", cloud_service="openai")
    assert "--local" not in cmd
    assert cmd[cmd.index("--cloud") + 1] == "openai"
    assert cmd.index("--cloud") < cmd.index("--model")


def test_agent_start_command_existing_callers_unchanged(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/local/bin/arkai")
    cmd = server._agent_start_command("omp", name="refactor", volumes=["/data:ro"])
    assert cmd == [
        "/usr/local/bin/arkai",
        "agent",
        "start",
        "--agent",
        "omp",
        "--session",
        "refactor",
        "--volume",
        "/data:ro",
    ]


def test_handle_create_accepts_workspace_and_returns_it(monkeypatch):
    captured = {}

    class FakeSession:
        def to_dict(self):
            return {"id": "fake", "workspace": captured.get("workspace")}

    def fake_create_session(project, agent, name="", **kw):
        captured.update(kw)
        return FakeSession()

    monkeypatch.setattr(server.MANAGER, "create_session", fake_create_session)
    handler, responses = _make_create_handler(
        json.dumps({"project": "/tmp", "agent": "opencode", "workspace": "tok-abc123"}).encode()
    )
    handler._handle_create()

    assert captured["workspace"] == "tok-abc123"
    assert responses == [(201, {"id": "fake", "workspace": "tok-abc123"})]


def test_handle_create_unknown_workspace_lists_names(tmp_path, monkeypatch):
    monkeypatch.setattr(server.workspaces.utils, "get_pid_dir", lambda: str(tmp_path))
    research = server.workspaces.ensure_workspace("Research")

    handler, responses = _make_create_handler(
        json.dumps({"project": "/tmp", "agent": "opencode", "workspace": "tok-missing"}).encode()
    )
    handler._handle_create()

    assert responses[0][0] == 400
    error = responses[0][1]["error"]
    assert "unknown workspace" in error
    assert "Research" in error
    assert research["token"] not in error


def test_handle_create_rejects_unknown_workspace_and_does_not_fork(tmp_path, monkeypatch):
    monkeypatch.setattr(server.workspaces.utils, "get_pid_dir", lambda: str(tmp_path))
    server.workspaces.ensure_workspace("Research")
    monkeypatch.setattr(
        server.os, "forkpty", lambda: (_ for _ in ()).throw(AssertionError("must not fork"))
    )
    handler, responses = _make_create_handler(
        json.dumps(
            {"project": str(tmp_path), "agent": "opencode", "workspace": "tok-nope"}
        ).encode()
    )
    handler._handle_create()
    assert responses[0][0] == 400


@pytest.mark.parametrize(
    "workspace, match",
    [
        (123, "workspace must be a string"),
        ("", "workspace must be a nonempty string"),
        ("bad\nname", "control characters"),
        ("x" * 129, "at most 128 characters"),
    ],
)
def test_handle_create_rejects_invalid_workspace(workspace, match):
    handler, responses = _make_create_handler(
        json.dumps({"project": "/tmp", "agent": "opencode", "workspace": workspace}).encode()
    )
    handler._handle_create()
    assert responses[0][0] == 400
    assert match in responses[0][1]["error"]


def test_handle_create_passes_model_target_cloud_to_manager(monkeypatch):
    captured = {}

    class FakeSession:
        def to_dict(self):
            return {"id": "fake"}

    def fake_create_session(project, agent, name="", **kw):
        captured.update(kw)
        return FakeSession()

    monkeypatch.setattr(server.MANAGER, "create_session", fake_create_session)
    handler, responses = _make_create_handler(
        json.dumps(
            {
                "project": "/tmp",
                "agent": "opencode",
                "model": "foo",
                "target": "cloud",
                "cloud_service": "vertex",
            }
        ).encode()
    )
    handler._handle_create()

    assert captured["model"] == "foo"
    assert captured["target"] == "cloud"
    assert captured["cloud_service"] == "vertex"
    assert responses[0][0] == 201


def test_handle_create_blank_model_is_omitted(monkeypatch):
    captured = {}

    class FakeSession:
        def to_dict(self):
            return {"id": "fake"}

    def fake_create_session(project, agent, name="", **kw):
        captured.update(kw)
        return FakeSession()

    monkeypatch.setattr(server.MANAGER, "create_session", fake_create_session)
    handler, responses = _make_create_handler(
        json.dumps({"project": "/tmp", "agent": "opencode", "model": "   "}).encode()
    )
    handler._handle_create()

    assert captured["model"] is None
    assert responses[0][0] == 201


def test_handle_create_rejects_invalid_target_and_cloud_service(monkeypatch):
    for body, match in [
        ({"project": "/tmp", "agent": "opencode", "target": "banana"}, "target must be one of"),
        ({"project": "/tmp", "agent": "opencode", "target": 7}, "target must be a string"),
        (
            {"project": "/tmp", "agent": "opencode", "target": "cloud"},
            "cloud_service is required",
        ),
        (
            {"project": "/tmp", "agent": "opencode", "target": "cloud", "cloud_service": "banana"},
            "cloud_service must be one of",
        ),
        (
            {"project": "/tmp", "agent": "opencode", "target": "cloud", "cloud_service": 7},
            "cloud_service must be a string",
        ),
    ]:
        handler, responses = _make_create_handler(json.dumps(body).encode())
        handler._handle_create()
        assert responses[0][0] == 400, body
        assert match in responses[0][1]["error"]


def test_handle_create_cloud_service_discarded_for_non_cloud(monkeypatch):
    captured = {}

    class FakeSession:
        def to_dict(self):
            return {"id": "fake"}

    def fake_create_session(project, agent, name="", **kw):
        captured.update(kw)
        return FakeSession()

    monkeypatch.setattr(server.MANAGER, "create_session", fake_create_session)
    handler, responses = _make_create_handler(
        json.dumps(
            {"project": "/tmp", "agent": "opencode", "target": "local", "cloud_service": "openai"}
        ).encode()
    )
    handler._handle_create()

    assert captured["cloud_service"] is None
    assert responses[0][0] == 201


def _make_workspace_handler(body: bytes | None = None, method: str = "POST"):
    handler = server.Handler.__new__(server.Handler)
    responses = []
    handler._json = lambda code, payload: responses.append((code, payload))
    handler._read_body = lambda limit=16 * 1024 * 1024: body
    return handler, responses


def _isolated_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(server.workspaces.utils, "get_pid_dir", lambda: str(tmp_path))
    monkeypatch.setattr(server.utils, "get_pid_dir", lambda: str(tmp_path))


def test_workspaces_list_reports_running_sessions(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    research = server.workspaces.ensure_workspace("Research")
    default = next(e for e in server.workspaces.list_workspaces() if e["name"] == "Workspace")
    with server.MANAGER.lock:
        running = server.Session.__new__(server.Session)
        running.id = "s1"
        running.status = "running"
        running.workspace = research["token"]
        running.kind = "agent"
        running.parent_id = None
        server.MANAGER.sessions[running.id] = running
    try:
        handler, responses = _make_workspace_handler()
        handler._handle_workspaces_list()
    finally:
        with server.MANAGER.lock:
            server.MANAGER.sessions.pop("s1", None)

    assert responses[0][0] == 200
    by_name = {e["name"]: e for e in responses[0][1]["workspaces"]}
    assert by_name["Research"]["sessions"] == 1
    assert by_name["Research"]["token"] == research["token"]
    assert by_name["Workspace"]["sessions"] == 0
    assert by_name["Workspace"]["token"] == default["token"]


def test_workspaces_open_creates_and_normalizes(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    handler, responses = _make_workspace_handler(json.dumps({"name": "  Research  "}).encode())
    handler._handle_workspace_open()
    assert responses[0][0] == 200
    entry = responses[0][1]["workspace"]
    assert entry["name"] == "Research"
    assert entry["token"]
    found = server.workspaces.find_workspace_by_token(entry["token"])
    assert found is not None and found["name"] == "Research"


def test_workspaces_open_existing_token_returns_same_workspace(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    created = server.workspaces.ensure_workspace("Research")
    handler, responses = _make_workspace_handler(json.dumps({"token": created["token"]}).encode())
    handler._handle_workspace_open()
    assert responses[0][0] == 200
    assert responses[0][1]["workspace"]["token"] == created["token"]


def test_workspaces_open_unknown_token_is_404(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    handler, responses = _make_workspace_handler(json.dumps({"token": "tok-nope"}).encode())
    handler._handle_workspace_open()
    assert responses == [(404, {"error": "unknown workspace"})]


def test_workspaces_open_default_when_body_empty(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    handler, responses = _make_workspace_handler(b"{}")
    handler._handle_workspace_open()
    assert responses[0][0] == 200
    assert responses[0][1]["workspace"]["name"] == "Workspace"


def test_workspaces_open_rejects_invalid_name(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    for body, match in [
        ({}, None),  # empty body means "default workspace", allowed
        ({"name": 42}, "workspace must be a string"),
        ({"name": ""}, "nonempty string"),
        ({"name": "x" * 81}, "at most 80"),
        ({"name": "bad\nname"}, "control characters"),
    ]:
        if match is None:
            continue
        handler, responses = _make_workspace_handler(json.dumps(body).encode())
        handler._handle_workspace_open()
        assert responses[0][0] == 400
        assert match in responses[0][1]["error"]


def test_workspaces_open_registry_error_returns_500(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)

    def boom(name):
        raise RuntimeError("invalid workspace registry /x: malformed YAML: nope")

    monkeypatch.setattr(server.workspaces, "ensure_workspace", boom)
    handler, responses = _make_workspace_handler(json.dumps({"name": "Research"}).encode())
    handler._handle_workspace_open()
    assert responses[0][0] == 500
    assert "invalid workspace registry" in responses[0][1]["error"]


def test_workspaces_rename_preserves_token_and_sessions_follow(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    entry = server.workspaces.ensure_workspace("Research")
    handler, responses = _make_workspace_handler(
        json.dumps({"token": entry["token"], "name": "Studies"}).encode()
    )
    handler._handle_workspace_update()
    assert responses[0][0] == 200
    assert responses[0][1]["workspace"]["token"] == entry["token"]
    assert responses[0][1]["workspace"]["name"] == "Studies"
    found = server.workspaces.find_workspace_by_token(entry["token"])
    assert found is not None and found["name"] == "Studies"


def test_workspaces_rename_unknown_token_is_404(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    handler, responses = _make_workspace_handler(
        json.dumps({"token": "tok-nope", "name": "Studies"}).encode()
    )
    handler._handle_workspace_update()
    assert responses == [(404, {"error": "unknown workspace"})]


def test_workspaces_rename_conflict_is_409(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    server.workspaces.ensure_workspace("Research")
    personal = server.workspaces.ensure_workspace("Personal")
    handler, responses = _make_workspace_handler(
        json.dumps({"token": personal["token"], "name": "Research"}).encode()
    )
    handler._handle_workspace_update()
    assert responses[0][0] == 409
    assert "already exists" in responses[0][1]["error"]


def test_workspaces_rename_rejects_missing_fields(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    for body, match in [
        ({}, "workspace token must be a string"),
        ({"token": 1}, "workspace token must be a string"),
        ({"token": "tok-abc"}, "workspace must be a string"),
        ({"name": "x"}, "workspace token must be a string"),
    ]:
        handler, responses = _make_workspace_handler(json.dumps(body).encode())
        handler._handle_workspace_update()
        assert responses[0][0] == 400
        assert match in responses[0][1]["error"]


def test_create_session_registers_workspace_before_fork(tmp_path, monkeypatch):
    order = []

    class FakeThread:
        def start(self):
            pass

    def tracked_forkpty():
        order.append(("forkpty", None))
        return (4246, 95)

    monkeypatch.setattr(server.os, "forkpty", tracked_forkpty)
    monkeypatch.setattr(server, "set_winsize", lambda fd, cols, rows: None)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})
    monkeypatch.setattr(server.threading, "Thread", lambda *a, **k: FakeThread())
    research = server.workspaces.ensure_workspace("Research")

    mgr = server.SessionManager()
    session = mgr.create_session(
        project=str(tmp_path), agent="opencode", workspace=research["token"]
    )

    assert order == [("forkpty", None)]
    assert session.workspace == research["token"]
    assert session.to_dict()["workspace"] == research["token"]
    assert session.to_dict()["workspace_name"] == "Research"


# ---------- loopback guard and root redirect ----------


def _guarded_handler(headers: dict | None = None):
    handler = server.Handler.__new__(server.Handler)
    responses = []

    def _json(code, payload):
        responses.append((code, payload))

    def _forbidden():
        responses.append((403, {"error": "forbidden: loopback access only"}))

    handler._json = _json
    handler._forbidden = _forbidden
    handler.headers = _headers_message(headers)
    return handler, responses


def test_is_loopback_hostname_accepts_loopback():
    for host in ["127.0.0.1", "127.1.2.3", "[::1]", "::1", "localhost", "localhost.", "LOCALHOST"]:
        assert server._is_loopback_hostname(host) is True


def test_is_loopback_hostname_rejects_others():
    for host in ["example.com", "0.0.0.0", "192.168.1.1", "[::ffff:127.0.0.1]x", "", None, 123]:
        assert server._is_loopback_hostname(host) is False


def test_urlsplit_hostname_handles_host_header_forms():
    assert server.urlsplit_hostname("127.0.0.1:8765") == "127.0.0.1"
    assert server.urlsplit_hostname("localhost") == "localhost"
    assert server.urlsplit_hostname("[::1]:8765") == "[::1]"
    assert server.urlsplit_hostname("http://127.0.0.1:8765/") == "127.0.0.1"
    assert server.urlsplit_hostname("") is None


def test_allowed_accepts_loopback_requests():
    handler, _ = _guarded_handler({"Host": "127.0.0.1:8765"})
    assert handler._allowed() is True
    handler, _ = _guarded_handler({"Host": "localhost:8765", "Origin": "http://localhost:8765"})
    assert handler._allowed() is True
    handler, _ = _guarded_handler({})  # no Host header: permitted (HTTP/1.0)
    assert handler._allowed() is True


def test_allowed_rejects_non_loopback_host():
    handler, _ = _guarded_handler({"Host": "evil.example.com"})
    assert handler._allowed() is False


def test_allowed_rejects_non_loopback_origin():
    handler, _ = _guarded_handler({"Host": "127.0.0.1:8765", "Origin": "http://evil.example.com"})
    assert handler._allowed() is False
    handler, _ = _guarded_handler(
        {"Host": "127.0.0.1:8765", "Referer": "http://evil.example.com/x"}
    )
    assert handler._allowed() is False


# ---------- mutating-request token gate ----------


class _FakeServer:
    def __init__(self, port: int):
        self.server_address = ("127.0.0.1", port)


def _authorized_handler(headers: dict | None, port: int = 8765):
    handler = server.Handler.__new__(server.Handler)
    responses = []

    def _json(code, payload):
        responses.append((code, payload))

    handler._json = _json
    handler._unauthorized = lambda: _json(401, {"error": "unauthorized"})
    handler.headers = _headers_message(headers)
    handler.server = _FakeServer(port)  # ty: ignore[invalid-assignment]
    return handler, responses


def _write_token(tmp_path, monkeypatch, port: int = 8765, token: str = "tok-abc123") -> str:
    pid_dir = tmp_path / "pid"
    pid_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(server.utils, "get_pid_dir", lambda: str(pid_dir))
    path = server.server_token_path(port)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(token)
    os.chmod(path, 0o600)
    return token


def test_authorized_accepts_matching_token(tmp_path, monkeypatch):
    token = _write_token(tmp_path, monkeypatch)
    handler, responses = _authorized_handler({"X-Arkai-Token": token})
    assert handler._authorized() is True
    assert responses == []


def test_authorized_accepts_bearer_form(tmp_path, monkeypatch):
    token = _write_token(tmp_path, monkeypatch)
    handler, _ = _authorized_handler({"X-Arkai-Token": f"Bearer {token}"})
    assert handler._authorized() is True


def test_authorized_rejects_missing_or_wrong_token(tmp_path, monkeypatch):
    _write_token(tmp_path, monkeypatch)
    for headers in ({}, {"X-Arkai-Token": "wrong"}, {"X-Arkai-Token": ""}):
        handler, _ = _authorized_handler(headers)
        assert handler._authorized() is False


def test_authorized_rejects_when_token_file_absent(tmp_path, monkeypatch):
    pid_dir = tmp_path / "pid"
    pid_dir.mkdir()
    monkeypatch.setattr(server.utils, "get_pid_dir", lambda: str(pid_dir))
    handler, _ = _authorized_handler({"X-Arkai-Token": "anything"})
    assert handler._authorized() is False


def test_write_server_files_writes_private_token(tmp_path, monkeypatch):
    pid_dir = tmp_path / "pid"
    pid_dir.mkdir()
    monkeypatch.setattr(server.utils, "get_pid_dir", lambda: str(pid_dir))

    server._write_server_files(8765, 12345)

    token_path = server.server_token_path(8765)
    assert os.stat(token_path).st_mode & 0o777 == 0o600
    token = server._read_server_token(8765)
    assert token and len(token) >= 32


def _root_handler(query_path: str, headers: dict | None = None):
    handler = server.Handler.__new__(server.Handler)
    responses = []
    handler._json = lambda code, payload: responses.append((code, payload))
    handler._static = lambda rel: responses.append((200, {"static": rel}))
    handler._redirect_default_workspace = lambda: responses.append((302, {"Location": "default"}))
    handler._allowed = lambda: True
    handler.headers = _headers_message(headers)
    handler.path = query_path
    return handler, responses


def test_do_get_root_redirects_to_default_workspace():
    handler, responses = _root_handler("/")
    handler.do_GET()
    assert responses == [(302, {"Location": "default"})]


def test_do_get_root_with_workspace_serves_index():
    handler, responses = _root_handler("/?workspace=tok-abc")
    handler.do_GET()
    assert responses == [(200, {"static": "index.html"})]


# ---------- terminal panes (sessions of kind "terminal") ----------


def _spawn_agent(tmp_path, monkeypatch, manager=None, **kwargs):
    monkeypatch.setattr(server.os, "forkpty", lambda: (4242, 90))
    monkeypatch.setattr(server, "set_winsize", lambda fd, cols, rows: None)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})
    monkeypatch.setattr(
        server.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})()
    )
    mgr = manager or server.SessionManager()
    return mgr, mgr.create_session(project=str(tmp_path), agent="opencode", name="", **kwargs)


def test_create_terminal_spawns_login_shell(tmp_path, monkeypatch):
    captured = {}

    def fake_forkpty():
        return (4242, 91)

    monkeypatch.setattr(server.os, "forkpty", fake_forkpty)
    monkeypatch.setattr(server, "set_winsize", lambda fd, cols, rows: None)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})
    monkeypatch.setattr(
        server.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})()
    )
    monkeypatch.setenv("SHELL", "/bin/zsh")

    real_spawn = server.SessionManager._spawn

    def spy_spawn(
        self,
        project,
        cmd,
        env,
        winsize,
        workspace_token,
        *,
        kind,
        agent,
        name,
        parent_id=None,
        sandboxed=False,
    ):
        captured["cmd"] = cmd
        captured["project"] = project
        captured["kind"] = kind
        captured["agent"] = agent
        captured["parent_id"] = parent_id
        captured["env"] = env
        return real_spawn(
            self,
            project,
            cmd,
            env,
            winsize,
            workspace_token,
            kind=kind,
            agent=agent,
            name=name,
            parent_id=parent_id,
            sandboxed=sandboxed,
        )

    monkeypatch.setattr(server.SessionManager, "_spawn", spy_spawn)

    mgr = server.SessionManager()
    parent = mgr.create_session(project=str(tmp_path), agent="opencode", name="")
    term = mgr.create_terminal(parent.id, cols=100, rows=40)

    assert captured["cmd"] == ["/bin/zsh", "-l", "-o", "emacs"]
    assert captured["project"] == str(tmp_path)  # resolved project dir of parent
    assert captured["kind"] == "terminal"
    assert captured["agent"] == "zsh"
    assert captured["parent_id"] == parent.id
    assert captured["env"]["TERM"] == "xterm-256color"
    assert term.kind == "terminal"
    assert term.parent_id == parent.id
    assert term.workspace == parent.workspace
    assert term.to_dict()["kind"] == "terminal"
    assert term.to_dict()["parent_id"] == parent.id


def test_create_terminal_non_zsh_gets_no_emacs_option(tmp_path, monkeypatch):
    captured = {}

    def fake_forkpty():
        return (4243, 92)

    monkeypatch.setattr(server.os, "forkpty", fake_forkpty)
    monkeypatch.setattr(server, "set_winsize", lambda fd, cols, rows: None)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    monkeypatch.setattr(server, "_session_credential_bindings", lambda project: {})
    monkeypatch.setattr(
        server.threading, "Thread", lambda *a, **k: type("T", (), {"start": lambda self: None})()
    )
    monkeypatch.setenv("SHELL", "/bin/sh")

    real_spawn = server.SessionManager._spawn

    def spy_spawn(
        self,
        project,
        cmd,
        env,
        winsize,
        workspace_token,
        *,
        kind,
        agent,
        name,
        parent_id=None,
        sandboxed=False,
    ):
        captured["cmd"] = cmd
        return real_spawn(
            self,
            project,
            cmd,
            env,
            winsize,
            workspace_token,
            kind=kind,
            agent=agent,
            name=name,
            parent_id=parent_id,
            sandboxed=sandboxed,
        )

    monkeypatch.setattr(server.SessionManager, "_spawn", spy_spawn)

    mgr = server.SessionManager()
    parent = mgr.create_session(project=str(tmp_path), agent="opencode", name="")
    mgr.create_terminal(parent.id, cols=100, rows=40)

    assert captured["cmd"] == ["/bin/sh", "-l"]


def test_create_terminal_requires_running_agent_parent(tmp_path, monkeypatch):
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    parent.status = "exited"
    with pytest.raises(ValueError, match="not running"):
        mgr.create_terminal(parent.id)
    with pytest.raises(ValueError, match="agent session"):
        mgr.create_terminal("no-such-session")


def test_create_terminal_rejects_terminal_parent(tmp_path, monkeypatch):
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    term = mgr.create_terminal(parent.id)
    with pytest.raises(ValueError, match="agent session"):
        mgr.create_terminal(term.id)


def test_create_terminal_rejects_partial_winsize(tmp_path, monkeypatch):
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="cols and rows"):
        mgr.create_terminal(parent.id, cols=80)
    with pytest.raises(ValueError, match="cols and rows"):
        mgr.create_terminal(parent.id, rows=24)
    with pytest.raises(ValueError, match="2..500"):
        mgr.create_terminal(parent.id, cols=1, rows=24)
    with pytest.raises(ValueError, match="2..500"):
        mgr.create_terminal(parent.id, cols=501, rows=24)


def test_terminals_do_not_count_as_running_sessions(tmp_path, monkeypatch):
    _isolated_registry(tmp_path, monkeypatch)
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    term = mgr.create_terminal(parent.id)
    counts = mgr.running_counts()
    assert counts.get(parent.workspace) == 1
    assert counts.get(term.workspace) == 1  # only the agent counted
    mgr._finish(term, 0)
    assert mgr.running_counts().get(parent.workspace) == 1


def test_closing_agent_cascades_to_terminals(tmp_path, monkeypatch):
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    term = mgr.create_terminal(parent.id)
    closed = []
    monkeypatch.setattr(mgr, "close", lambda sid: closed.append(sid) or 204)
    mgr._finish(parent, 0)
    assert closed == [term.id]


def test_closing_agent_cascades_only_running_terminals(tmp_path, monkeypatch):
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    term = mgr.create_terminal(parent.id)
    term.status = "exited"
    closed = []
    monkeypatch.setattr(mgr, "close", lambda sid: closed.append(sid) or 204)
    mgr._finish(parent, 0)
    assert closed == []


def test_terminal_exit_does_not_close_agent(tmp_path, monkeypatch):
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    term = mgr.create_terminal(parent.id)
    mgr._finish(term, 0)
    assert parent.status == "running"


def test_agent_start_command_unchanged(monkeypatch):
    monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/local/bin/arkai")
    cmd = server._agent_start_command("omp", name="x")
    assert cmd[:3] == ["/usr/local/bin/arkai", "agent", "start"]
    assert "--session" in cmd


def test_close_sends_sighup_to_terminal_shells(tmp_path, monkeypatch):
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    term = mgr.create_terminal(parent.id)
    signals = []

    def killpg(pid, sig):
        signals.append((pid, sig))
        if sig == server.signal.SIGHUP:
            term._finalized = True

    monkeypatch.setattr(server.os, "killpg", killpg)
    assert mgr.close(term.id) == 204
    assert signals == [(term.pid, server.signal.SIGHUP)]
    assert parent.status == "running"


def test_close_sends_sigterm_to_agent_sessions(tmp_path, monkeypatch):
    mgr, parent = _spawn_agent(tmp_path, monkeypatch)
    signals = []

    def killpg(pid, sig):
        signals.append((pid, sig))
        parent._finalized = True

    monkeypatch.setattr(server.os, "killpg", killpg)
    assert mgr.close(parent.id) == 204
    assert signals[0] == (parent.pid, server.signal.SIGTERM)


def test_reset_stale_workspaces_discards_persisted_workspaces(tmp_path, monkeypatch):
    monkeypatch.setattr(workspaces.utils, "get_pid_dir", lambda: str(tmp_path))
    workspaces.ensure_workspace("Research")
    assert os.path.exists(workspaces.workspace_path())

    server._reset_stale_workspaces()

    assert not os.path.exists(workspaces.workspace_path())
    assert [e["name"] for e in workspaces.list_workspaces()] == ["Workspace"]


def test_reset_stale_workspaces_exits_on_failure(tmp_path, monkeypatch, capsys):
    def boom():
        raise OSError("disk full")

    monkeypatch.setattr(workspaces, "reset_workspaces", boom)

    with pytest.raises(SystemExit) as excinfo:
        server._reset_stale_workspaces()

    assert excinfo.value.code == 1
    assert "failed to reset workspaces: disk full" in capsys.readouterr().err


# ---------- security headers ----------


class _ProbeHandler(server.Handler):
    """Handler for direct exercising of response helpers.

    Skips handle()/finish() from BaseHTTPRequestHandler.__init__ (no request
    parsing, no flush on construction) so tests drive the response side only.
    A real socket pair carries the bytes out, with a reader thread draining
    so a 283 KB body cannot block the writer.
    """

    requestline = ""  # send_response logs before any request was parsed

    def handle(self):
        pass

    def finish(self):
        pass


def _probe_handler():
    server_sock, client_sock = socket.socketpair()
    handler = _ProbeHandler(client_sock, ("127.0.0.1", 50000), server_sock)  # ty: ignore[invalid-argument-type]
    drained = bytearray()

    def drain():
        while True:
            chunk = server_sock.recv(65536)
            if not chunk:
                break
            drained.extend(chunk)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    return handler, server_sock, client_sock, reader, drained


def _close_probe(handler, server_sock, client_sock, reader, drained):
    handler.wfile.flush()
    server_sock.shutdown(socket.SHUT_WR)
    reader.join(timeout=5)
    server_sock.close()
    client_sock.close()
    return bytes(drained)


def test_end_headers_adds_csp_and_frame_options():
    handler, server_sock, client_sock, reader, drained = _probe_handler()
    handler.request_version = "HTTP/1.1"
    handler.end_headers()
    sent = _close_probe(handler, server_sock, client_sock, reader, drained)
    assert f"Content-Security-Policy: {server.CSP_POLICY}\r\n".encode() in sent
    assert b"X-Frame-Options: DENY\r\n" in sent


def test_csp_policy_forbids_external_scripts_and_frames():
    assert "default-src 'self'" in server.CSP_POLICY
    assert "script-src 'self'" in server.CSP_POLICY
    assert "frame-ancestors 'none'" in server.CSP_POLICY


def test_static_serves_vendored_xterm_assets():
    handler, server_sock, client_sock, reader, drained = _probe_handler()
    handler.request_version = "HTTP/1.1"
    handler._static("vendor/xterm.js")
    raw = _close_probe(handler, server_sock, client_sock, reader, drained)
    head, _, body = raw.partition(b"\r\n\r\n")
    assert b"Content-Type: application/javascript; charset=utf-8\r\n" in head
    assert f"Content-Security-Policy: {server.CSP_POLICY}\r\n".encode() in head
    assert b"X-Frame-Options: DENY" in head
    assert b"xterm" in body.lower()
