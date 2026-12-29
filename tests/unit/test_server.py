"""Unit tests for the arkai GUI browser session server (arkai/server.py)."""

import json
import os

import pytest

import arkai.server as server
import arkai.utils as utils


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

    def fake_command(agent, name, reset_session, volumes=None):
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

    def fake_command(agent, name, reset_session, volumes=None):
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
    session = server.Session(project="/tmp", agent="opencode", name="", pid=-1, fd=-1)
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
    url = "http://127.0.0.1:8765/?token=abc-DEF_123.~x"
    _running_state(tmp_path, monkeypatch, url)

    line = server.format_running(8765)

    assert line.endswith(url)


def test_format_running_url_fallback_terminates_line(tmp_path, monkeypatch):
    _running_state(tmp_path, monkeypatch, None)

    line = server.format_running(8765)

    assert line.endswith("http://127.0.0.1:8765/")


def test_server_state_file_is_private(tmp_path, monkeypatch):
    pid_dir = tmp_path / "pid"
    pid_dir.mkdir()
    monkeypatch.setattr(server.utils, "get_pid_dir", lambda: str(pid_dir))

    server._write_server_files(8765, 12345, "secret-token", False)

    state_path = server.server_state_path(8765)
    assert os.stat(state_path).st_mode & 0o777 == 0o600
    assert server.server_pid_path(8765).endswith("server-8765.pid")


def test_validate_config_rejects_bad_server_port():
    from arkai import config as arkai_config

    cfg = {"server": {"port": 1}}
    assert arkai_config.validate_config(cfg, require_model=False) is False


def test_validate_token_accepts_url_safe_chars():
    assert server._validate_token("abc-DEF_123.~test-token", "--token") == "abc-DEF_123.~test-token"


def test_validate_token_rejects_bad_values():
    for bad in ["", "   ", "a b&c=d", 'x"y', 123, True, None]:
        with pytest.raises(SystemExit):
            server._validate_token(bad, "--token")


def test_validate_config_rejects_unsafe_server_token():
    from arkai import config as arkai_config

    cfg = {"server": {"token": "bad token"}}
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

    def fail_ensure(custom):
        raise AssertionError("ensure_bindings must not be called when caching is disabled")

    monkeypatch.setattr(server._CREDENTIAL_CACHE, "ensure_bindings", fail_ensure)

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
        "ensure_bindings",
        lambda custom: {"ARKAI_CUSTOM_API_KEY_GW_DEADBEEF": "k"},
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
