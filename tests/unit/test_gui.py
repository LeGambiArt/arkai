"""Unit tests for the `arkai gui` command group (arkai/gui.py)."""

import argparse
import os

import pytest

import arkai.gui as gui
import arkai.server as server
import arkai.workspaces as workspaces


@pytest.fixture(autouse=True)
def _isolated_user_config(tmp_path, monkeypatch):
    """Keep the developer's real ~/.config/arkai/arkai.yaml out of these tests."""
    config_home = tmp_path / "user-config"
    config_home.mkdir(exist_ok=True)
    monkeypatch.setattr(gui.arkai_config.utils, "get_config_home", lambda: str(config_home))


@pytest.fixture
def pid_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(workspaces.utils, "get_pid_dir", lambda: str(tmp_path))
    monkeypatch.setattr(server.utils, "get_pid_dir", lambda: str(tmp_path))
    return tmp_path


@pytest.fixture
def running_server(pid_dir, monkeypatch):
    """Pretend a GUI server is running on port 8765 with a state file."""
    port = 8765
    monkeypatch.setattr(server, "is_server_running", lambda p: p == port)
    monkeypatch.setattr(server, "_get_running_instances", lambda: [port])
    state_path = server.server_state_path(port)
    os.makedirs(pid_dir, exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as handle:
        handle.write(f"port: {port}\npid: 12345\nurl: http://127.0.0.1:{port}/\n")
    return port


def _write_gui_token(pid_dir, token: str = "tok-secret-123", port: int = 8765) -> str:
    """Write a server token file the CLI can read, like `server start` does."""
    with open(server.server_token_path(port), "w", encoding="utf-8") as handle:
        handle.write(token)
    return token


def test_gui_request_sends_the_server_token_header(pid_dir, running_server, monkeypatch):
    token = _write_gui_token(pid_dir)
    sent = {}

    def fake_request(method, url, headers=None, json=None, timeout=None):
        sent["headers"] = headers
        return _FakeResponse(200, {"workspaces": []})

    monkeypatch.setattr(gui.requests, "request", fake_request)
    gui._gui_request(running_server, "GET", "/api/workspaces")
    assert sent["headers"].get("X-Arkai-Token") == token


def test_gui_request_omits_the_header_without_a_token_file(pid_dir, running_server, monkeypatch):
    sent = {}

    def fake_request(method, url, headers=None, json=None, timeout=None):
        sent["headers"] = headers
        return _FakeResponse(200, {"workspaces": []})

    monkeypatch.setattr(gui.requests, "request", fake_request)
    gui._gui_request(running_server, "GET", "/api/workspaces")
    assert "X-Arkai-Token" not in (sent["headers"] or {})


def test_workspace_url_carries_token_fragment_only_on_request(pid_dir, running_server):
    token = _write_gui_token(pid_dir)
    plain = gui._workspace_url(running_server, "tok-default")
    authorized = gui._workspace_url(running_server, "tok-default", with_token=True)
    assert "#token=" not in plain
    assert authorized.endswith(f"#token={token}")


def _namespace(**overrides):
    defaults = {
        "directory": ".",
        "workspace": "Workspace",
        "agent": None,
        "model": None,
        "name": None,
        "reset_session": False,
        "volumes": None,
        "theme": None,
        "cloud": None,
        "local": False,
        "no_browser": True,
        "port": None,
        "no_sandbox": False,
        "force_sandbox": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class _FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self._body = body if body is not None else {}

    def json(self):
        return self._body


def _fake_workspace_server(monkeypatch, entries):
    """Mock the HTTP boundary with a fixed registry view; return the call log."""
    calls = []

    def fake_request(method, url, headers=None, json=None, timeout=None):
        assert isinstance(json, (dict, type(None)))
        calls.append((method, url, headers, json))
        if url.endswith("/api/workspaces") and method == "GET":
            return _FakeResponse(200, {"workspaces": entries})
        if url.endswith("/api/workspaces") and method == "POST":
            if json and json.get("token") is not None:
                for entry in entries:
                    if json["token"] == entry["token"]:
                        return _FakeResponse(200, {"workspace": entry})
                return _FakeResponse(404, {"error": "unknown workspace"})
            if json and json.get("name") is not None:
                for entry in entries:
                    if json["name"] == entry["name"]:
                        return _FakeResponse(200, {"workspace": entry})
                return _FakeResponse(
                    200,
                    {
                        "workspace": {
                            "token": "tok-new",
                            "name": json["name"],
                            "created_at": 1700000000.0,
                            "last_opened_at": 1700000000.0,
                            "sessions": 0,
                        }
                    },
                )
            for entry in entries:
                if entry["name"] == "Workspace":
                    return _FakeResponse(200, {"workspace": entry})
            return _FakeResponse(404, {"error": "unknown workspace"})
        return _FakeResponse(201, {"workspace": json.get("workspace") if json else None})

    def fake_request_with_sessions(method, url, headers=None, json=None, timeout=None):
        if url.endswith("/api/sessions"):
            calls.append((method, url, headers, json))
            return _FakeResponse(
                201, {"id": "session-1", "workspace": json.get("workspace") if json else None}
            )
        return fake_request(method, url, headers=headers, json=json, timeout=timeout)

    monkeypatch.setattr(gui.requests, "request", fake_request_with_sessions)
    return calls


_WS_RESEARCH = {
    "token": "tok-research",
    "name": "Research",
    "created_at": 1700000000.0,
    "last_opened_at": 1700000000.0,
    "sessions": 4,
}
_WS_DEFAULT = {
    "token": "tok-default",
    "name": "Workspace",
    "created_at": 1700000000.0,
    "last_opened_at": 1700000000.0,
    "sessions": 0,
}

# ---------- gui list ----------


def test_gui_list_prints_names_with_running_session_counts(running_server, monkeypatch, capsys):
    _fake_workspace_server(monkeypatch, [_WS_DEFAULT, _WS_RESEARCH])
    gui.cmd_gui_list()
    assert capsys.readouterr().out == (
        f"Workspace (0 sessions) http://127.0.0.1:{running_server}/?workspace=tok-default\n"
        f"Research (4 sessions) http://127.0.0.1:{running_server}/?workspace=tok-research\n"
    )


def test_gui_list_uses_singular_for_one_session(running_server, monkeypatch, capsys):
    _fake_workspace_server(monkeypatch, [dict(_WS_RESEARCH, sessions=1)])
    gui.cmd_gui_list()
    assert capsys.readouterr().out == (
        f"Research (1 session) http://127.0.0.1:{running_server}/?workspace=tok-research\n"
    )


def test_gui_list_wraps_url_in_osc8_hyperlink_on_a_tty(running_server, monkeypatch, capsys):
    _fake_workspace_server(monkeypatch, [_WS_RESEARCH])
    monkeypatch.setattr(gui.sys.stdout, "isatty", lambda: True)
    gui.cmd_gui_list()
    url = f"http://127.0.0.1:{running_server}/?workspace=tok-research"
    assert capsys.readouterr().out == (
        f"Research (4 sessions) \033]8;;{url}\a\033[96m{url}\033[0m\033]8;;\a\n"
    )


def test_gui_list_without_server_falls_back_to_local_registry(pid_dir, monkeypatch, capsys):
    monkeypatch.setattr(server, "_get_running_instances", lambda: [])
    workspaces.ensure_workspace("Research")
    gui.cmd_gui_list()
    out = capsys.readouterr().out
    default_ws = workspaces.find_workspace_by_name("Workspace")
    research_ws = workspaces.find_workspace_by_name("Research")
    assert default_ws is not None and research_ws is not None
    assert out == (
        f"Workspace (0 sessions) http://127.0.0.1:8765/?workspace={default_ws['token']}\n"
        f"Research (0 sessions) http://127.0.0.1:8765/?workspace={research_ws['token']}\n"
    )


def test_gui_list_without_server_uses_configured_port(pid_dir, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(server, "_get_running_instances", lambda: [])
    config_home = tmp_path / "user-config"
    (config_home / "arkai.yaml").write_text("server:\n  port: 9911\n", encoding="utf-8")
    workspaces.ensure_workspace("Research")
    gui.cmd_gui_list()
    out = capsys.readouterr().out
    assert "http://127.0.0.1:9911/?workspace=" in out


def test_gui_list_registry_failure_exits_1(pid_dir, capsys):
    with open(workspaces.workspace_path(), "w", encoding="utf-8") as handle:
        handle.write("workspaces: [unclosed\n")
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_list()
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: ")
    assert workspaces.workspace_path() in err


# ---------- gui workspace ----------


def test_gui_workspace_older_server_without_workspace_api_is_actionable(
    running_server, capsys, monkeypatch
):
    """A server that predates the workspace API answers 404 'not found'."""

    def fake_request(method, url, headers=None, json=None, timeout=None):
        if url.endswith("/api/workspaces"):
            return _FakeResponse(404, {"error": "not found"})
        return _FakeResponse(200, {})

    monkeypatch.setattr(gui.requests, "request", fake_request)
    monkeypatch.setattr(gui.webbrowser, "open", lambda url: pytest.fail("browser must not open"))
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_workspace("Research", no_browser=True)
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "does not implement workspace registration" in err
    assert "arkai server stop" in err


def test_gui_workspace_prints_url_and_registers(running_server, capsys, monkeypatch):
    calls = _fake_workspace_server(monkeypatch, [_WS_DEFAULT, _WS_RESEARCH])
    monkeypatch.setattr(gui.webbrowser, "open", lambda url: pytest.fail("browser must not open"))

    gui.cmd_gui_workspace("Research", no_browser=True)

    out = capsys.readouterr().out
    assert "workspace=tok-research" in out
    assert out.startswith("Arkai GUI: ")
    method, url, headers, json = calls[0]
    assert (method, url) == ("POST", f"http://127.0.0.1:{running_server}/api/workspaces")
    assert json == {"name": "Research"}


def test_gui_workspace_defaults_to_default_workspace(running_server, capsys, monkeypatch):
    _fake_workspace_server(monkeypatch, [_WS_DEFAULT])
    gui.cmd_gui_workspace(None, no_browser=True)
    assert "workspace=tok-default" in capsys.readouterr().out


def test_gui_workspace_creates_unknown_workspace(running_server, capsys, monkeypatch):
    calls = _fake_workspace_server(monkeypatch, [_WS_DEFAULT])
    gui.cmd_gui_workspace("Fresh", no_browser=True)
    assert "workspace=tok-new" in capsys.readouterr().out
    method, url, headers, json = calls[-1]
    assert json == {"name": "Fresh"}


def test_gui_workspace_rejects_invalid_name(capsys):
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_workspace("bad\nname", no_browser=True)
    assert excinfo.value.code == 1
    assert "control characters" in capsys.readouterr().err


def test_gui_workspace_no_server_running_exits_1(pid_dir, monkeypatch, capsys):
    monkeypatch.setattr(server, "_get_running_instances", lambda: [])
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_workspace("Research", no_browser=True)
    assert excinfo.value.code == 1
    assert "arkai server start" in capsys.readouterr().err


def test_gui_workspace_multiple_servers_require_port(pid_dir, monkeypatch, capsys):
    monkeypatch.setattr(server, "_get_running_instances", lambda: [8765, 8766])
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_workspace("Research", no_browser=True)
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "multiple GUI servers" in err
    assert "8765, 8766" in err
    assert "--port" in err


def test_gui_workspace_explicit_port_selects_server(pid_dir, monkeypatch, capsys):
    monkeypatch.setattr(server, "is_server_running", lambda p: p == 8766)
    monkeypatch.setattr(server, "_get_running_instances", lambda: [8765, 8766])
    _fake_workspace_server(monkeypatch, [_WS_RESEARCH])
    gui.cmd_gui_workspace("Research", no_browser=True, port=8766)
    assert "http://127.0.0.1:8766/" in capsys.readouterr().out


def test_gui_workspace_port_not_running_exits_1(pid_dir, monkeypatch, capsys):
    monkeypatch.setattr(server, "is_server_running", lambda p: False)
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_workspace("Research", no_browser=True, port=9999)
    assert excinfo.value.code == 1
    assert "port 9999" in capsys.readouterr().err


# ---------- gui session ----------


def _mock_requests(monkeypatch, capture, body=None, entries=None):
    registry = entries if entries is not None else [_WS_DEFAULT, _WS_RESEARCH]

    def fake_request(method, url, headers=None, json=None, timeout=None):
        if url.endswith("/api/workspaces") and method == "GET":
            return _FakeResponse(200, {"workspaces": registry})
        if url.endswith("/api/workspaces") and method == "POST":
            for entry in registry:
                if json and json.get("name") == entry["name"]:
                    return _FakeResponse(200, {"workspace": entry})
            if not json:
                for entry in registry:
                    if entry["name"] == "Workspace":
                        return _FakeResponse(200, {"workspace": entry})
            return _FakeResponse(404, {"error": "unknown workspace"})
        assert isinstance(json, dict)
        capture.append((method, url, json))
        return _FakeResponse(201, body or {"id": "session-1", "workspace": json.get("workspace")})

    monkeypatch.setattr(gui.requests, "request", fake_request)


def test_gui_session_builds_full_payload(running_server, tmp_path, monkeypatch, capsys):
    capture = []
    _mock_requests(monkeypatch, capture)
    project = tmp_path / "proj"
    project.mkdir()

    gui.cmd_gui_session(
        _namespace(
            directory=str(project),
            workspace="Research",
            agent="pi",
            model="foo",
            name="refactor",
            volumes=["/data:ro", "/logs"],
            theme="dark",
            local=True,
        )
    )

    method, url, payload = capture[0]
    assert method == "POST"
    assert url == f"http://127.0.0.1:{running_server}/api/sessions"
    assert payload == {
        "project": str(project.resolve()),
        "agent": "pi",
        "name": "refactor",
        "workspace": "tok-research",
        "model": "foo",
        "volumes": ["/data:ro", "/logs"],
        "theme": "dark",
        "target": "local",
    }
    assert "reset_session" not in payload
    assert "workspace=tok-research" in capsys.readouterr().out


@pytest.mark.parametrize("flag,expected", [("no_sandbox", False), ("force_sandbox", True)])
def test_gui_session_sandbox_flags_reach_payload(
    running_server, tmp_path, monkeypatch, capsys, flag, expected
):
    capture = []
    _mock_requests(monkeypatch, capture)
    project = tmp_path / "proj"
    project.mkdir()

    gui.cmd_gui_session(_namespace(directory=str(project), workspace="Workspace", **{flag: True}))

    method, url, payload = capture[0]
    assert payload["sandbox"] is expected


def test_gui_session_unknown_workspace_fails_and_lists_available(
    running_server, tmp_path, monkeypatch, capsys
):
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.setattr(
        gui.requests,
        "request",
        lambda *a, **k: (
            _FakeResponse(200, {"workspaces": [_WS_DEFAULT, _WS_RESEARCH]})
            if k.get("timeout") is not None and a[0] == "GET"
            else pytest.fail("unknown workspace must not POST a session")
        ),
    )
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_session(_namespace(directory=str(project), workspace="Researh"))
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "workspace not found: Researh" in err
    assert "Workspace (0 sessions)" in err
    assert "Research (4 sessions)" in err


def test_gui_session_cloud_target(running_server, tmp_path, monkeypatch):
    capture = []
    _mock_requests(monkeypatch, capture)
    project = tmp_path / "proj"
    project.mkdir()

    gui.cmd_gui_session(_namespace(directory=str(project), cloud="openai"))

    payload = capture[0][2]
    assert payload["target"] == "cloud"
    assert payload["cloud_service"] == "openai"


def test_gui_session_reset_session_sends_flag(running_server, tmp_path, monkeypatch):
    capture = []
    _mock_requests(monkeypatch, capture)
    project = tmp_path / "proj"
    project.mkdir()

    gui.cmd_gui_session(_namespace(directory=str(project), reset_session=True))

    assert capture[0][2]["reset_session"] is True


def test_gui_session_omits_absent_optionals_and_defaults_workspace(
    running_server, tmp_path, monkeypatch
):
    capture = []
    _mock_requests(monkeypatch, capture)
    project = tmp_path / "proj"
    project.mkdir()

    gui.cmd_gui_session(_namespace(directory=str(project)))

    payload = capture[0][2]
    assert payload == {
        "project": str(project.resolve()),
        "agent": gui.arkai_config.DEFAULTS["agent"]["name"],
        "name": "",
        "workspace": "tok-default",
    }


def test_gui_session_rejects_missing_directory(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_session(_namespace(directory=str(tmp_path / "nope")))
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: directory is not a directory: ")


def test_gui_session_reset_with_name_rejected_before_session_post(
    running_server, tmp_path, monkeypatch, capsys
):
    project = tmp_path / "proj"
    project.mkdir()
    captured = []
    _mock_requests(monkeypatch, captured)
    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_session(_namespace(directory=str(project), reset_session=True, name="refactor"))
    assert excinfo.value.code == 1
    assert "reset_session cannot be combined with a session name" in capsys.readouterr().err
    assert not any(url.endswith("/api/sessions") for _, url, _ in captured)


def test_gui_session_http_400_prints_server_error(running_server, tmp_path, monkeypatch, capsys):
    def fake_request(method, url, headers=None, json=None, timeout=None):
        return _FakeResponse(400, {"error": "agent must be one of ..."})

    monkeypatch.setattr(gui.requests, "request", fake_request)
    project = tmp_path / "proj"
    project.mkdir()

    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_session(_namespace(directory=str(project)))
    assert excinfo.value.code == 1
    assert capsys.readouterr().err.strip() == "Error: agent must be one of ..."


def test_gui_session_http_500_prints_server_error(running_server, tmp_path, monkeypatch, capsys):
    def fake_request(method, url, headers=None, json=None, timeout=None):
        return _FakeResponse(500, {"error": "failed to start session: boom"})

    monkeypatch.setattr(gui.requests, "request", fake_request)
    project = tmp_path / "proj"
    project.mkdir()

    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_session(_namespace(directory=str(project)))
    assert excinfo.value.code == 1
    assert "failed to start session: boom" in capsys.readouterr().err


def test_gui_session_uses_agent_from_project_config(running_server, tmp_path, monkeypatch):
    project = tmp_path / "proj"
    project.mkdir()
    (project / ".arkai.yaml").write_text("agent:\n  name: codex\n")
    config_home = tmp_path / "config-home"
    config_home.mkdir()
    monkeypatch.setattr(gui.arkai_config.utils, "get_config_home", lambda: str(config_home))

    capture = []
    _mock_requests(monkeypatch, capture)

    gui.cmd_gui_session(_namespace(directory=str(project)))

    assert capture[0][2]["agent"] == "codex"


def test_gui_session_invalid_configured_agent_is_cli_error(
    running_server, tmp_path, monkeypatch, capsys
):
    project = tmp_path / "proj"
    project.mkdir()
    config_home = tmp_path / "config-home"
    config_home.mkdir()
    (config_home / "arkai.yaml").write_text("agent:\n  name: not-an-agent\n")
    monkeypatch.setattr(gui.arkai_config.utils, "get_config_home", lambda: str(config_home))

    captured = []
    _mock_requests(monkeypatch, captured)

    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_session(_namespace(directory=str(project)))
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "agent must be one of" in err
    assert "not-an-agent" in err
    assert not any(url.endswith("/api/sessions") for _, url, _ in captured)


def test_gui_session_posts_with_credential_timeout(running_server, tmp_path, monkeypatch):
    seen = []

    def fake_request(method, url, headers=None, json=None, timeout=None):
        seen.append((method, url, timeout))
        if url.endswith("/api/workspaces") and method == "GET":
            return _FakeResponse(200, {"workspaces": [_WS_DEFAULT]})
        if url.endswith("/api/workspaces") and method == "POST":
            return _FakeResponse(200, {"workspace": _WS_DEFAULT})
        return _FakeResponse(201, {"id": "session-1", "workspace": _WS_DEFAULT["token"]})

    monkeypatch.setattr(gui.requests, "request", fake_request)
    project = tmp_path / "proj"
    project.mkdir()

    gui.cmd_gui_session(_namespace(directory=str(project)))

    sessions = [t for m, url, t in seen if url.endswith("/api/sessions")]
    assert sessions == [gui.CREDENTIAL_TIMEOUT]


def test_gui_session_prints_gui_link_even_when_session_post_fails(
    running_server, tmp_path, monkeypatch, capsys
):
    """The GUI link goes to stdout regardless; failure stays on stderr with exit 1."""

    def fake_request(method, url, headers=None, json=None, timeout=None):
        if url.endswith("/api/workspaces") and method == "GET":
            return _FakeResponse(200, {"workspaces": [_WS_DEFAULT]})
        if url.endswith("/api/workspaces") and method == "POST":
            return _FakeResponse(200, {"workspace": _WS_DEFAULT})
        raise gui.requests.ReadTimeout("timed out waiting for keychain")

    monkeypatch.setattr(gui.requests, "request", fake_request)
    monkeypatch.setattr(gui.webbrowser, "open", lambda url: pytest.fail("browser must not open"))
    project = tmp_path / "proj"
    project.mkdir()

    with pytest.raises(SystemExit) as excinfo:
        gui.cmd_gui_session(_namespace(directory=str(project)))

    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert (
        captured.out.strip()
        == f"Arkai GUI: http://127.0.0.1:{running_server}/?workspace=tok-default"
    )
    assert "failed to reach Arkai GUI server" in captured.err
