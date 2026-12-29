"""Tests for opencode inline CLI configuration (OPENCODE_CLI_CONFIG_CONTENT)."""

import json
from unittest.mock import MagicMock, patch

from arkai import agent, agent_opencode


def _sessions_dir(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: sessions_dir)
    return sessions_dir


def _start_opencode(monkeypatch, tmp_path, cfg) -> dict:
    _sessions_dir(monkeypatch, tmp_path)
    process = MagicMock()
    with patch.object(agent.subprocess, "Popen", return_value=process) as popen:
        agent_opencode.start("/agent", cfg, None, False, None)
    return popen.call_args.kwargs["env"]


def test_start_opencode_passes_configured_theme_name_via_inline_cli_config(
    tmp_path, monkeypatch
) -> None:
    """agent.theme is passed as inline cli.json theme.name."""
    monkeypatch.delenv("ARKAI_THEME", raising=False)
    monkeypatch.delenv("OPENCODE_CLI_CONFIG_CONTENT", raising=False)
    sessions_dir = _sessions_dir(monkeypatch, tmp_path)

    launch_env = _start_opencode(
        monkeypatch, tmp_path, {"agent": {"theme": "orng"}, "inference": {"model": "model.gguf"}}
    )

    assert launch_env["OPENCODE_CLI_CONFIG_CONTENT"] == json.dumps({"theme": {"name": "orng"}})
    assert "OPENCODE_TUI_CONFIG" not in launch_env
    assert not (sessions_dir / "tui.json").exists()


def test_start_opencode_gui_session_uses_system_theme_without_agent_theme(
    tmp_path, monkeypatch
) -> None:
    """A GUI-launched session follows the terminal with inline theme.mode=system."""
    monkeypatch.setenv("ARKAI_THEME", "light")
    monkeypatch.delenv("OPENCODE_CLI_CONFIG_CONTENT", raising=False)

    launch_env = _start_opencode(monkeypatch, tmp_path, {"inference": {"model": "model.gguf"}})

    assert launch_env["OPENCODE_CLI_CONFIG_CONTENT"] == json.dumps({"theme": {"mode": "system"}})


def test_start_opencode_gui_session_combines_agent_theme_and_system_mode(
    tmp_path, monkeypatch
) -> None:
    """agent.theme and a GUI theme combine into one inline cli.json theme object."""
    monkeypatch.setenv("ARKAI_THEME", "light")
    monkeypatch.delenv("OPENCODE_CLI_CONFIG_CONTENT", raising=False)

    launch_env = _start_opencode(
        monkeypatch, tmp_path, {"agent": {"theme": "orng"}, "inference": {"model": "model.gguf"}}
    )

    assert launch_env["OPENCODE_CLI_CONFIG_CONTENT"] == json.dumps(
        {"theme": {"name": "orng", "mode": "system"}}
    )


def test_start_opencode_without_theme_sources_omits_inline_cli_config(
    tmp_path, monkeypatch
) -> None:
    """No inline CLI config is set when neither agent.theme nor ARKAI_THEME is set."""
    monkeypatch.delenv("ARKAI_THEME", raising=False)
    monkeypatch.delenv("OPENCODE_CLI_CONFIG_CONTENT", raising=False)
    sessions_dir = _sessions_dir(monkeypatch, tmp_path)

    launch_env = _start_opencode(monkeypatch, tmp_path, {"inference": {"model": "model.gguf"}})

    assert "OPENCODE_CLI_CONFIG_CONTENT" not in launch_env
    assert list(sessions_dir.glob("opencode-*.json")) == []


def test_start_opencode_sandbox_passes_inline_cli_config_env_arg(tmp_path, monkeypatch) -> None:
    """Sandboxed launches forward the inline CLI config via env(1) in argv."""
    monkeypatch.setenv("ARKAI_THEME", "light")
    _sessions_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(agent, "_build_sandbox_cmd", lambda *a, **k: ["arapuca", "run", "--"])
    monkeypatch.setattr(agent, "_sandbox_env_binary", lambda: "/usr/bin/env")

    content = json.dumps({"theme": {"name": "orng", "mode": "system"}})
    spec = agent_opencode.build_launch_spec(
        "/agent",
        {"agent": {"theme": "orng"}, "inference": {"model": "model.gguf"}},
        None,
        True,
        str(tmp_path),
    )

    # Sandboxed launches use env(1) VAR=value pairs right before the agent path.
    env_index = spec.command.index(f"OPENCODE_CLI_CONFIG_CONTENT={content}")
    agent_index = spec.command.index("/agent")
    assert spec.command.index("/usr/bin/env") < env_index < agent_index
    assert "OPENCODE_TUI_CONFIG" not in spec.command
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_start_opencode_removes_config_when_creation_fails(tmp_path, monkeypatch) -> None:
    """A partially-created config is removed when config generation fails."""
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: sessions_dir)

    def fail_model_lookup(cfg: dict) -> str:
        raise RuntimeError("model lookup failed")

    monkeypatch.setattr(agent, "_get_model_name", fail_model_lookup)

    try:
        agent_opencode.start(
            "/agent",
            {"inference": {"model": "model.gguf"}},
            None,
            False,
            None,
        )
    except RuntimeError as error:
        assert str(error) == "model lookup failed"
    else:
        raise AssertionError("expected model lookup failure")

    assert list(sessions_dir.glob("opencode-*.json")) == []
