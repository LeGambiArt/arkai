"""Unit tests for the arkai GUI browser session server (arkai/server.py)."""

import os

import pytest

import arkai.server as server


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


def test_output_buffer_is_bounded():
    session = server.Session(project="/tmp", agent="opencode", name="", pid=-1, fd=-1)
    for i in range(2500):
        session.append_output(f"chunk-{i}")
    assert len(session.buffer) == 2000
    assert session.buffer[0] == "chunk-500"
    assert session.buffer[-1] == "chunk-2499"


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
