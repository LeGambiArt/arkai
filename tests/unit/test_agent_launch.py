"""Tests for agent launch specification construction and execution."""

import json
import os
import shutil
import sqlite3
import stat
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from arkai import (
    agent,
    agent_claude,
    agent_codex,
    agent_crush,
    agent_omp,
    agent_opencode,
    agent_pi,
    cloud_provider,
)


def _cfg() -> dict:
    """Return a minimal configuration shared by launch-spec tests."""
    return {"inference": {"model": "model.gguf", "port": 8123}}


def _custom_cloud_cfg() -> dict:
    """Return a generic custom provider configuration for launch-spec tests."""
    return {
        "agent": {
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "api_key": {"source": "environment", "name": "TEAM_MODEL_KEY"},
                    "default_provider": "arkai-custom",
                    "providers": {
                        "arkai-custom": {
                            "name": "Example Gateway",
                            "default_model": "org/model-one",
                            "models": [
                                {
                                    "id": "org/model-one",
                                    "name": "Model One",
                                    "context_window": 65536,
                                    "max_output_tokens": 8192,
                                    "reasoning": True,
                                },
                                {"id": "org/model-two", "name": "Model Two"},
                            ],
                        },
                        "openai": {
                            "name": "OpenAI-compatible endpoint",
                            "base_url": "https://openai-gateway.example/v1",
                            "api_key": {
                                "source": "environment",
                                "name": "OPENAI_GATEWAY_KEY",
                            },
                            "models": [{"id": "gpt-model-id", "name": "GPT model"}],
                        },
                        "anthropic": {
                            "base_url": "https://anthropic-gateway.example/v1",
                            "models": [{"id": "claude-model-id", "name": "Claude model"}],
                        },
                    },
                }
            }
        },
        "inference": {"model": "local.gguf", "port": 8123},
    }


def test_opencode_builds_configuration_without_starting_process(
    tmp_path: Path, monkeypatch
) -> None:
    """OpenCode configuration is created before the generic process runner is called."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))

    with patch.object(agent.subprocess, "Popen") as popen:
        spec = agent_opencode.build_launch_spec("/agent", _cfg(), 8124, False, None)

    popen.assert_not_called()
    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    assert json.loads(config_path.read_text())["model"] == "local-llm/model"
    assert spec.command == ["/agent", "--standalone"]
    config_path.unlink()


def test_opencode_uses_mlx_default_model_alias(tmp_path: Path, monkeypatch) -> None:
    """OpenCode sends MLX-LM's mapped default model ID instead of a HF short name."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))
    cfg = {"inference": {"backend": "mlx", "model": "hf:mlx-community/Qwen3-4B-4bit"}}

    spec = agent_opencode.build_launch_spec("/agent", cfg, None, False, None)

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    assert config_data["model"] == "local-llm/default_model"
    assert "default_model" in config_data["provider"]["local-llm"]["models"]
    assert config_data["provider"]["local-llm"]["models"]["default_model"]["name"] == (
        "Qwen3-4B-4bit"
    )
    config_path.unlink()


def test_opencode_cloud_uses_native_openai_provider_and_api_key(
    tmp_path: Path, monkeypatch
) -> None:
    """OpenCode cloud config leaves provider/model selection to OpenCode itself."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))

    spec = agent_opencode.build_launch_spec(
        "/agent", _cfg(), None, False, None, cloud_services=["OPENAI"], cloud_api_key="secret"
    )

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    assert config_data == {"$schema": "https://opencode.ai/config.json"}
    assert spec.environment["OPENAI_API_KEY"] == "secret"
    assert spec.command == ["/agent", "--standalone"]
    config_path.unlink()


def test_opencode_cloud_model_overrides_agent_model(tmp_path: Path, monkeypatch) -> None:
    """A cloud model override is written to OpenCode config, not local inference config."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))

    spec = agent_opencode.build_launch_spec(
        "/agent",
        _cfg(),
        None,
        False,
        None,
        cloud_services=["openai"],
        cloud_model="openai/cloud-only-model",
    )

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    assert json.loads(config_path.read_text())["model"] == "openai/cloud-only-model"
    config_path.unlink()


def test_opencode_custom_provider_uses_configured_endpoint_and_models(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-anthropic-secret")

    spec = agent_opencode.build_launch_spec(
        "/agent", _custom_cloud_cfg(), None, False, None, cloud_services=["custom"]
    )

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    provider = config_data["providers"]["arkai-custom"]
    openai_provider = config_data["providers"]["openai"]
    anthropic_provider = config_data["providers"]["anthropic"]
    assert config_data["model"] == "arkai-custom/org/model-one"
    assert provider["package"] == "@opencode/ai/providers/openai-compatible"
    assert provider["env"] == ["TEAM_MODEL_KEY"]
    assert provider["settings"] == {"baseURL": "https://gateway.example/v1"}
    assert provider["models"]["org/model-one"] == {
        "name": "Model One",
        "limit": {"context": 65536, "output": 8192},
    }
    assert provider["models"]["org/model-two"] == {
        "name": "Model Two",
        "limit": {"context": 262144},
    }
    assert openai_provider["env"] == ["OPENAI_GATEWAY_KEY"]
    assert openai_provider["settings"] == {"baseURL": "https://openai-gateway.example/v1"}
    assert openai_provider["models"]["gpt-model-id"] == {
        "name": "GPT model",
        "limit": {"context": 262144},
    }
    assert anthropic_provider["env"] == ["TEAM_MODEL_KEY"]
    assert "package" not in anthropic_provider
    assert anthropic_provider["settings"] == {"baseURL": "https://anthropic-gateway.example/v1"}
    assert anthropic_provider["models"]["claude-model-id"] == {
        "name": "Claude model",
        "limit": {"context": 262144},
    }
    assert "provider-secret" not in config_path.read_text()
    assert spec.environment["TEAM_MODEL_KEY"] == "provider-secret"
    assert spec.environment["OPENAI_GATEWAY_KEY"] == "openai-secret"
    assert "OPENAI_API_KEY" not in spec.environment
    assert "ANTHROPIC_API_KEY" not in spec.environment
    config_path.unlink()


def test_opencode_expands_discovered_custom_provider_models(tmp_path: Path, monkeypatch) -> None:
    """OpenCode registers gateway-discovered models alongside the default model."""
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    monkeypatch.setattr(
        cloud_provider,
        "discover_provider_models",
        lambda provider, api_key: [{"id": "org/discovered-model", "name": "org/discovered-model"}],
    )
    cfg = _custom_cloud_cfg()
    custom = cfg["agent"]["cloud"]["custom"]
    custom["discover_models"] = True
    custom["providers"]["arkai-custom"].pop("models")

    spec = agent_opencode.build_launch_spec(
        "/agent", cfg, None, False, None, cloud_services=["custom"]
    )

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    models = config_data["providers"]["arkai-custom"]["models"]
    # The default model is registered even without a configured list...
    assert models["org/model-one"] == {"name": "org/model-one", "limit": {"context": 262144}}
    # ...and the discovered entry joins it with the cloud-default window.
    assert models["org/discovered-model"] == {
        "name": "org/discovered-model",
        "limit": {"context": 262144},
    }
    assert config_data["model"] == "arkai-custom/org/model-one"
    config_path.unlink()


def test_opencode_custom_keychain_uses_runtime_environment_binding(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: tmp_path)
    cfg = _custom_cloud_cfg()
    custom = cfg["agent"]["cloud"]["custom"]
    custom.pop("api_key")
    custom["providers"]["arkai-custom"]["api_key"] = {
        "source": "keychain",
        "service": "arkai/cloud",
        "account": "gateway",
    }
    normalized = agent_opencode.cloud_config_utils.normalize_custom_cloud_config(custom)
    runtime_name = normalized["providers"]["arkai-custom"]["api_key_environment_name"]
    resolved_environment = {
        runtime_name: "keychain-secret",
        "OPENAI_GATEWAY_KEY": "openai-secret",
    }

    spec = agent_opencode.build_launch_spec(
        "/agent",
        cfg,
        None,
        False,
        None,
        cloud_services=["custom"],
        cloud_config=normalized,
        cloud_api_environment=resolved_environment,
    )

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    assert config_data["providers"]["arkai-custom"]["env"] == [runtime_name]
    assert spec.environment[runtime_name] == "keychain-secret"
    assert "keychain-secret" not in config_path.read_text()
    config_path.unlink()


def test_opencode_custom_cli_model_overrides_default_and_is_registered(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-anthropic-secret")

    spec = agent_opencode.build_launch_spec(
        "/agent",
        _custom_cloud_cfg(),
        None,
        False,
        None,
        cloud_services=["custom"],
        cloud_model="openai/gpt-model-id",
    )

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    assert config_data["model"] == "openai/gpt-model-id"
    assert config_data["providers"]["openai"]["models"]["gpt-model-id"] == {
        "name": "GPT model",
        "limit": {"context": 262144},
    }
    config_path.unlink()


def test_opencode_custom_sandbox_allows_only_configured_endpoint(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: tmp_path)
    monkeypatch.setattr(agent_opencode.platform, "system", lambda: "Linux")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-anthropic-secret")
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_opencode.build_launch_spec(
            "/agent",
            _custom_cloud_cfg(),
            None,
            True,
            str(tmp_path),
            cloud_services=["custom"],
        )

    assert build.call_args.kwargs["allow_inference"] is False
    assert build.call_args.kwargs["extra_hosts"] == [
        "gateway.example:443",
        "openai-gateway.example:443",
        "anthropic-gateway.example:443",
    ]
    assert build.call_args.args[6]["TEAM_MODEL_KEY"] == "provider-secret"
    assert build.call_args.args[6]["OPENAI_GATEWAY_KEY"] == "openai-secret"
    assert "OPENAI_API_KEY" not in build.call_args.args[6]
    assert "ANTHROPIC_API_KEY" not in build.call_args.args[6]
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_opencode_cloud_sandbox_allows_openai_only(tmp_path: Path, monkeypatch) -> None:
    """Cloud sandbox allows OpenAI endpoints but does not grant local inference access."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))
    monkeypatch.setattr(agent_opencode.platform, "system", lambda: "Linux")
    with patch.object(
        agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]
    ) as build_sandbox:
        spec = agent_opencode.build_launch_spec(
            "/agent",
            _cfg(),
            None,
            True,
            str(tmp_path),
            cloud_services=["openai"],
            cloud_api_key="secret",
        )

    assert build_sandbox.call_args.kwargs["allow_network"] is False
    assert build_sandbox.call_args.kwargs["allow_inference"] is False
    assert build_sandbox.call_args.kwargs["extra_hosts"] == [
        "*.openai.com:443",
        "api.openai.com:443",
    ]
    assert build_sandbox.call_args.args[6]["OPENAI_API_KEY"] == "secret"
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_opencode_vertex_sandbox_passes_adc_and_allows_vertex_hosts(
    tmp_path: Path, monkeypatch
) -> None:
    """OpenCode Vertex runs receive ADC settings and Vertex HTTPS access in the sandbox."""
    sessions = tmp_path / "sessions"
    credentials = tmp_path / "adc.json"
    credentials.write_text("{}")
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))
    monkeypatch.setattr(agent_opencode.platform, "system", lambda: "Linux")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials))
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_opencode.build_launch_spec(
            "/agent", _cfg(), None, True, str(tmp_path), cloud_services=["vertex"]
        )

    assert build.call_args.kwargs["allow_inference"] is False
    assert build.call_args.kwargs["extra_hosts"] == [
        "*-aiplatform.googleapis.com:443",
        "aiplatform.googleapis.com:443",
        "oauth2.googleapis.com:443",
    ]
    assert build.call_args.args[6]["GOOGLE_CLOUD_PROJECT"] == "test-project"
    assert build.call_args.args[5] == [f"{credentials}:ro"]
    assert spec.environment["GOOGLE_APPLICATION_CREDENTIALS"] == str(credentials)
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_run_launch_spec_owns_popen_and_cleanup(tmp_path: Path, monkeypatch) -> None:
    """The shared runner starts the process and removes module-created files."""
    temporary_dir = tmp_path / "session"
    temporary_dir.mkdir()
    temporary = temporary_dir / "agent.json"
    temporary.write_text("{}")
    process = MagicMock()
    process.communicate.return_value = (b"answer\n", None)
    process.returncode = 0
    spec = agent.AgentLaunchSpec(
        ["/agent"], {"PATH": "/bin"}, [temporary, temporary_dir], working_directory=str(tmp_path)
    )

    with patch.object(agent.subprocess, "Popen", return_value=process) as popen:
        result = agent.run_launch_spec(spec, capture_stdout=True)

    assert result == "answer\n"
    popen.assert_called_once_with(
        ["/agent"],
        stdin=agent.subprocess.DEVNULL,
        stdout=agent.subprocess.PIPE,
        stderr=None,
        cwd=str(tmp_path),
        env={"PATH": "/bin"},
    )
    assert not temporary.exists()
    assert not temporary_dir.exists()


def test_run_launch_spec_suppresses_selected_stderr_prefixes(capsys) -> None:
    """Selected child warnings are suppressed while other diagnostics are retained."""
    spec = agent.AgentLaunchSpec(
        ["/agent"],
        {"PATH": "/bin"},
        suppress_stderr_prefixes=("MCP: Project servers blocked:",),
    )
    process = MagicMock()
    process.communicate.return_value = (
        b"answer\n",
        b"MCP: Project servers blocked: wtmcp (blocked)\nOther diagnostic\n",
    )
    process.returncode = 0

    with patch.object(agent.subprocess, "Popen", return_value=process) as popen:
        result = agent.run_launch_spec(spec, capture_stdout=True)

    assert result == "answer\n"
    assert capsys.readouterr().err == "Other diagnostic\n"
    assert popen.call_args.kwargs["stderr"] == agent.subprocess.PIPE


def test_run_launch_spec_reports_nonzero_exit_and_cleans_up(tmp_path: Path) -> None:
    """A failed agent launch is reported after its temporary files are removed."""
    temporary = tmp_path / "agent.json"
    temporary.write_text("{}")
    process = MagicMock()
    process.wait.return_value = 127
    spec = agent.AgentLaunchSpec(["/agent"], {}, [temporary])

    with patch.object(agent.subprocess, "Popen", return_value=process):
        with pytest.raises(RuntimeError, match="exited with status 127"):
            agent.run_launch_spec(spec)

    assert not temporary.exists()


def test_run_launch_spec_cleans_up_when_popen_fails(tmp_path: Path) -> None:
    """Temporary configuration is removed when the executable cannot be started."""
    temporary = tmp_path / "agent.json"
    temporary.write_text("{}")
    spec = agent.AgentLaunchSpec(["/missing-agent"], {}, [temporary])

    with patch.object(agent.subprocess, "Popen", side_effect=FileNotFoundError("missing")):
        with pytest.raises(SystemExit) as error:
            agent.run_launch_spec(spec)

    assert error.value.code == 3
    assert not temporary.exists()


def test_codex_builds_a_temporary_local_profile_without_touching_user_config(
    tmp_path: Path, monkeypatch
) -> None:
    """Codex local config uses a unique profile and preserves its base config."""
    codex_home = tmp_path / "codex"
    codex_home.mkdir()
    base_config = codex_home / "config.toml"
    base_config.write_text('approval_policy = "on-request"\n')
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    spec = agent_codex.build_launch_spec("/bin/codex", _cfg(), 8124, False, None)

    profile_path = spec.cleanup_paths[0]
    profile_name = profile_path.name.removesuffix(".config.toml")
    profile = profile_path.read_text()
    assert profile_name.startswith("arkai-")
    assert 'model = "model"' in profile
    assert 'model_provider = "arkai"' in profile
    assert 'web_search = "disabled"' in profile
    assert 'sandbox_mode = "danger-full-access"' not in profile
    assert 'base_url = "http://127.0.0.1:8123/v1"' in profile
    assert 'wire_api = "responses"' in profile
    assert "requires_openai_auth = false" in profile
    assert "[mcp_servers.wtmcp]" in profile
    assert 'url = "http://127.0.0.1:8124/mcp"' in profile
    assert base_config.read_text() == 'approval_policy = "on-request"\n'
    assert spec.command == ["/bin/codex", "--no-daemon", "--profile", profile_name]
    assert spec.environment["CODEX_HOME"] == str(codex_home.resolve())

    profile_path.unlink()


def test_codex_openai_cloud_uses_codex_openai_provider(tmp_path: Path, monkeypatch) -> None:
    """Codex OpenAI cloud runs select its built-in OpenAI provider and model."""
    codex_home = tmp_path / "codex"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    spec = agent_codex.build_launch_spec(
        "/bin/codex",
        _cfg(),
        None,
        False,
        None,
        cloud_services=["openai"],
        cloud_model="gpt-5.6-codex",
    )

    profile = spec.cleanup_paths[0].read_text()
    assert 'model = "gpt-5.6-codex"' in profile
    assert 'model_provider = "openai"' in profile
    assert 'openai_base_url = "https://api.openai.com/v1"' in profile
    assert 'model_provider = "arkai"' not in profile
    assert "[model_providers.arkai]" not in profile
    assert "127.0.0.1" not in profile
    assert spec.command[0:3] == ["/bin/codex", "--no-daemon", "--profile"]
    spec.cleanup_paths[0].unlink()


def test_codex_openai_cloud_sandbox_allows_provider_and_passes_api_key(
    tmp_path: Path, monkeypatch
) -> None:
    """Cloud Codex runs pass an available API key and allow OpenAI HTTPS access."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setattr(agent_codex.platform, "system", lambda: "Linux")
    certificate = tmp_path / "ca.pem"
    certificate.write_text("test ca")
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_codex.build_launch_spec(
            "/bin/codex", _cfg(), None, True, str(tmp_path), cloud_services=["openai"]
        )

    assert build.call_args.kwargs["allow_inference"] is False
    assert build.call_args.kwargs["extra_hosts"] == ["*.openai.com:443", "api.openai.com:443"]
    assert build.call_args.args[6]["CODEX_API_KEY"] == "secret"
    assert build.call_args.args[6]["SSL_CERT_FILE"] == str(certificate.resolve())
    assert f"{certificate.resolve()}:ro" in build.call_args.args[5]
    spec.cleanup_paths[0].unlink()


def test_codex_openai_cloud_allows_mac_keychain_in_arakuca(tmp_path: Path, monkeypatch) -> None:
    """macOS Codex cloud profiles may access Keychain certificate/auth data."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr(agent_codex.platform, "system", lambda: "Darwin")

    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_codex.build_launch_spec(
            "/bin/codex", _cfg(), None, True, str(tmp_path), cloud_services=["openai"]
        )

    assert build.call_args.kwargs["allow_keychain"] is True
    spec.cleanup_paths[0].unlink()


def test_codex_openai_cloud_skips_mac_keychain_when_api_key_is_supplied(
    tmp_path: Path, monkeypatch
) -> None:
    """A provided API key avoids redundant child-process Keychain access on macOS."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("OPENAI_API_KEY", "provided-secret")
    monkeypatch.setattr(agent_codex.platform, "system", lambda: "Darwin")

    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_codex.build_launch_spec(
            "/bin/codex", _cfg(), None, True, str(tmp_path), cloud_services=["openai"]
        )

    assert build.call_args.kwargs["allow_keychain"] is False
    assert build.call_args.args[6]["CODEX_API_KEY"] == "provided-secret"
    spec.cleanup_paths[0].unlink()


def test_codex_prompt_uses_exec_with_a_unique_profile(tmp_path: Path, monkeypatch) -> None:
    """Codex prompt mode uses exec while interactive mode leaves the TUI command default."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))

    spec = agent_codex.build_launch_spec(
        "/bin/codex", _cfg(), None, False, None, prompt="summarize this project"
    )

    profile_name = spec.cleanup_paths[0].name.removesuffix(".config.toml")
    assert spec.command == [
        "/bin/codex",
        "--no-daemon",
        "--profile",
        profile_name,
        "exec",
        "summarize this project",
    ]
    spec.cleanup_paths[0].unlink()


def test_codex_prompt_allows_a_non_git_working_directory(tmp_path: Path, monkeypatch) -> None:
    """Non-repository prompt runs opt out of Codex's Git repository startup check."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    workdir = tmp_path / "scratch"
    workdir.mkdir()

    with patch.object(
        agent_codex.subprocess,
        "run",
        return_value=MagicMock(returncode=128, stdout="", stderr="not a git repository"),
    ) as git_status:
        spec = agent_codex.build_launch_spec(
            "/bin/codex", _cfg(), None, False, str(workdir), prompt="answer briefly"
        )

    assert git_status.call_args.args[0] == [
        "git",
        "-C",
        str(workdir),
        "rev-parse",
        "--is-inside-work-tree",
    ]
    assert "--skip-git-repo-check" in spec.command
    spec.cleanup_paths[0].unlink()


def test_codex_prompt_in_a_git_worktree_keeps_the_startup_check(
    tmp_path: Path, monkeypatch
) -> None:
    """A prompt run inside a Git worktree keeps Codex's repository startup check."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    workdir = tmp_path / "checkout"
    workdir.mkdir()

    with patch.object(
        agent_codex.subprocess,
        "run",
        return_value=MagicMock(returncode=0, stdout="true\n", stderr=""),
    ):
        spec = agent_codex.build_launch_spec(
            "/bin/codex", _cfg(), None, False, str(workdir), prompt="answer briefly"
        )

    assert "--skip-git-repo-check" not in spec.command
    spec.cleanup_paths[0].unlink()


def test_codex_git_worktree_check_treats_a_missing_git_as_no_repository(
    tmp_path: Path,
) -> None:
    """A host without Git, or a hung Git, must not block the prompt launch."""
    import subprocess as subprocess_module

    def missing_git(command: list[str], **_kwargs) -> None:
        raise FileNotFoundError

    with patch.object(agent_codex.subprocess, "run", side_effect=missing_git):
        assert agent_codex._is_git_repository(str(tmp_path)) is False

    with patch.object(
        agent_codex.subprocess,
        "run",
        side_effect=subprocess_module.TimeoutExpired(cmd="git", timeout=5),
    ):
        assert agent_codex._is_git_repository(str(tmp_path)) is False


def test_codex_sandbox_mounts_codex_home_and_allocates_tty(tmp_path: Path, monkeypatch) -> None:
    """Codex's profile and auth home are visible to the sandboxed CLI."""
    codex_home = tmp_path / "codex"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_codex.build_launch_spec("/bin/codex", _cfg(), 8124, True, str(tmp_path))

    profile_name = spec.cleanup_paths[0].name.removesuffix(".config.toml")
    assert build.call_args.args[2] == str(codex_home.resolve())
    assert build.call_args.kwargs["tty"] is True
    assert build.call_args.args[6]["CODEX_HOME"] == str(codex_home.resolve())
    assert 'sandbox_mode = "danger-full-access"' in spec.cleanup_paths[0].read_text()
    assert spec.command == [
        "arapuca",
        "run",
        "--",
        "/bin/codex",
        "--no-daemon",
        "--profile",
        profile_name,
    ]
    spec.cleanup_paths[0].unlink()


def test_opencode_interactive_sandbox_requests_tty(tmp_path: Path, monkeypatch) -> None:
    """Interactive OpenCode sessions allocate a terminal inside the sandbox."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))

    with patch.object(
        agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--tty", "--"]
    ) as build_sandbox:
        spec = agent_opencode.build_launch_spec("/agent", _cfg(), None, True, None)

    assert spec.command[:4] == ["arapuca", "run", "--tty", "--"]
    assert build_sandbox.call_args.kwargs["tty"] is True
    assert build_sandbox.call_args.kwargs["allow_network_listeners"] is True
    assert "OPENCODE_DISABLE_PROJECT_CONFIG=true" in spec.command
    assert spec.command[-1] == "--standalone"
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("prompt", "expected_tty"),
    [(None, True), ("do the task", False)],
)
def test_crush_sandbox_requests_tty_only_for_interactive_sessions(
    tmp_path: Path, monkeypatch, prompt: str | None, expected_tty: bool
) -> None:
    """Interactive Crush sessions allocate a TTY; prompt runs remain non-interactive."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)

    with patch.object(
        agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]
    ) as build_sandbox:
        spec = agent_crush.build_launch_spec("/agent", _cfg(), None, True, None, prompt=prompt)

    assert build_sandbox.call_args.kwargs["tty"] is expected_tty
    assert any(arg.startswith("CRUSH_GLOBAL_CONFIG=") for arg in spec.command)
    config_env = next(arg for arg in spec.command if arg.startswith("CRUSH_GLOBAL_CONFIG="))
    config_dir = Path(config_env.split("=", 1)[1])
    assert f"CRUSH_GLOBAL_DATA={config_dir}" in spec.command
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_selects_and_registers_local_inference(tmp_path: Path, monkeypatch) -> None:
    """Crush config and data roots both use Arkai's isolated local config."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)

    spec = agent_crush.build_launch_spec("/agent", _cfg(), None, False, None)

    crush_config_dir = Path(spec.environment["CRUSH_GLOBAL_CONFIG"])
    config_data = json.loads((crush_config_dir / "crush.json").read_text())
    provider = config_data["providers"]["local-llm"]
    assert provider["type"] == "openai-compat"
    assert provider["base_url"] == "http://127.0.0.1:8123/v1"
    assert provider["models"] == [{"id": "model", "name": "Arkai Local Inference"}]
    assert config_data["models"] == {
        "large": {"model": "model", "provider": "local-llm"},
        "small": {"model": "model", "provider": "local-llm"},
    }
    assert "CRUSH_CONFIG" not in spec.environment
    assert spec.environment["CRUSH_GLOBAL_DATA"] == str(crush_config_dir)
    assert spec.command == ["/agent"]

    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_openai_cloud_uses_native_provider_and_key(tmp_path: Path, monkeypatch) -> None:
    """Crush cloud runs configure OpenAI without registering local inference."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)

    spec = agent_crush.build_launch_spec(
        "/agent",
        _cfg(),
        None,
        False,
        None,
        cloud_services=["openai"],
        cloud_api_key="secret",
    )

    crush_config_dir = Path(spec.environment["CRUSH_GLOBAL_CONFIG"])
    config_data = json.loads((crush_config_dir / "crush.json").read_text())
    assert config_data["providers"]["openai"] == {
        "id": "openai",
        "name": "OpenAI",
        "type": "openai",
        "api_key": "$OPENAI_API_KEY",
    }
    assert "local-llm" not in config_data["providers"]
    assert "models" not in config_data
    assert spec.environment["OPENAI_API_KEY"] == "secret"
    assert spec.command == ["/agent"]
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_cloud_model_selects_large_and_small_models(tmp_path: Path, monkeypatch) -> None:
    """A cloud -m override becomes Crush's large and small model selection."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)

    spec = agent_crush.build_launch_spec(
        "/agent",
        _cfg(),
        None,
        False,
        None,
        cloud_services=["openai"],
        cloud_api_key="secret",
        cloud_model="openai/gpt-cloud",
    )

    crush_config_dir = Path(spec.environment["CRUSH_GLOBAL_CONFIG"])
    config_data = json.loads((crush_config_dir / "crush.json").read_text())
    assert config_data["models"] == {
        "large": {"model": "gpt-cloud", "provider": "openai"},
        "small": {"model": "gpt-cloud", "provider": "openai"},
    }
    assert config_data["providers"]["openai"]["models"] == [
        {"id": "gpt-cloud", "name": "gpt-cloud"}
    ]
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_vertex_cloud_passes_adc_and_provider_environment(
    tmp_path: Path, monkeypatch
) -> None:
    """Crush Vertex runs get native provider config, Vertex env aliases, and ADC mount."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    credentials = tmp_path / "adc.json"
    credentials.write_text("{}")
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)
    monkeypatch.setattr(agent_crush.platform, "system", lambda: "Linux")
    for name in (
        "VERTEXAI_PROJECT",
        "VERTEXAI_LOCATION",
        "GOOGLE_VERTEX_PROJECT",
        "GOOGLE_VERTEX_LOCATION",
        "GCLOUD_PROJECT",
        "VERTEX_LOCATION",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials))
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_crush.build_launch_spec(
            "/agent", _cfg(), None, True, str(tmp_path), cloud_services=["vertex"]
        )

    crush_config_dir = Path(
        next(arg for arg in spec.command if arg.startswith("CRUSH_GLOBAL_CONFIG=")).split("=", 1)[1]
    )
    config_data = json.loads((crush_config_dir / "crush.json").read_text())
    assert config_data["providers"]["vertexai"]["type"] == "google-vertex"
    assert config_data["models"] == {
        "large": {"model": "claude-sonnet-4-5@20250929", "provider": "vertexai"},
        "small": {"model": "claude-haiku-4-5@20251001", "provider": "vertexai"},
    }
    assert {model["id"] for model in config_data["providers"]["vertexai"]["models"]} == {
        "claude-sonnet-4-5@20250929",
        "claude-haiku-4-5@20251001",
    }
    assert build.call_args.args[5] == [f"{credentials}:ro"]
    sandbox_env = build.call_args.args[6]
    assert sandbox_env["VERTEXAI_PROJECT"] == "test-project"
    assert sandbox_env["VERTEXAI_LOCATION"] == "us-central1"
    assert sandbox_env["GOOGLE_APPLICATION_CREDENTIALS"] == str(credentials)
    assert build.call_args.kwargs["allow_inference"] is False
    assert build.call_args.kwargs["extra_hosts"] == [
        "*-aiplatform.googleapis.com:443",
        "aiplatform.googleapis.com:443",
        "oauth2.googleapis.com:443",
    ]
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_custom_cloud_translates_providers_and_keys(tmp_path: Path, monkeypatch) -> None:
    """Crush custom cloud runs map Arkai providers onto Crush's native format."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("TEAM_MODEL_KEY", "secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "gateway-secret")
    cfg = _custom_cloud_cfg()

    spec = agent_crush.build_launch_spec(
        "/agent", cfg, None, False, None, cloud_services=["custom"]
    )

    crush_config_dir = Path(spec.environment["CRUSH_GLOBAL_CONFIG"])
    config_data = json.loads((crush_config_dir / "crush.json").read_text())
    assert config_data["providers"]["arkai-custom"] == {
        "id": "arkai-custom",
        "name": "Example Gateway",
        "type": "openai-compat",
        "base_url": "https://gateway.example/v1",
        "discover_models": False,
        "api_key": "$TEAM_MODEL_KEY",
        "models": [
            {
                "id": "org/model-one",
                "name": "Model One",
                "context_window": 65536,
                "default_max_tokens": 8192,
                "can_reason": True,
            },
            {"id": "org/model-two", "name": "Model Two", "context_window": 262144},
        ],
    }
    assert config_data["providers"]["openai"]["type"] == "openai-responses-v1"
    assert config_data["providers"]["openai"]["api_key"] == "$OPENAI_GATEWAY_KEY"
    assert config_data["providers"]["anthropic"]["type"] == "messages"
    assert config_data["providers"]["anthropic"]["base_url"] == "https://anthropic-gateway.example"
    assert config_data["options"] == {"disable_default_providers": True}
    assert config_data["providers"]["anthropic"]["models"] == [
        {"id": "claude-model-id", "name": "Claude model", "context_window": 262144}
    ]
    assert config_data["models"] == {
        "large": {"model": "org/model-one", "provider": "arkai-custom"},
        "small": {"model": "org/model-one", "provider": "arkai-custom"},
    }
    assert "local-llm" not in config_data["providers"]
    assert spec.environment["TEAM_MODEL_KEY"] == "secret"
    assert spec.environment["OPENAI_GATEWAY_KEY"] == "gateway-secret"
    assert "OPENAI_API_KEY" not in spec.environment
    assert "ANTHROPIC_API_KEY" not in spec.environment
    assert spec.command == ["/agent"]
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_custom_cloud_sandbox_allows_provider_hosts(tmp_path: Path, monkeypatch) -> None:
    """Sandboxed Crush custom runs allow only the configured provider hosts."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)
    monkeypatch.setattr(agent_crush.platform, "system", lambda: "Linux")
    monkeypatch.setenv("TEAM_MODEL_KEY", "secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "gateway-secret")
    cfg = _custom_cloud_cfg()

    with patch.object(
        agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]
    ) as build_sandbox:
        spec = agent_crush.build_launch_spec(
            "/agent", cfg, None, True, None, cloud_services=["custom"]
        )

    assert build_sandbox.call_args.kwargs["extra_hosts"] == [
        "gateway.example:443",
        "openai-gateway.example:443",
        "anthropic-gateway.example:443",
    ]
    assert build_sandbox.call_args.kwargs["allow_inference"] is False
    assert build_sandbox.call_args.args[6]["TEAM_MODEL_KEY"] == "secret"
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_custom_cloud_skips_host_allowlist_off_linux(tmp_path: Path, monkeypatch) -> None:
    """--allow-host is Linux-only; non-Linux Crush custom runs pass no extra hosts."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)
    monkeypatch.setattr(agent_crush.platform, "system", lambda: "Darwin")
    monkeypatch.setenv("TEAM_MODEL_KEY", "secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "gateway-secret")

    with patch.object(
        agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]
    ) as build_sandbox:
        spec = agent_crush.build_launch_spec(
            "/agent", _custom_cloud_cfg(), None, True, None, cloud_services=["custom"]
        )

    assert build_sandbox.call_args.kwargs["extra_hosts"] is None
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_custom_cloud_discovers_models_for_modelless_providers(
    tmp_path: Path, monkeypatch
) -> None:
    """Modelless providers are populated from their listing or Crush discovery."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)
    monkeypatch.setenv("TEAM_MODEL_KEY", "secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "gateway-secret")
    cfg = _custom_cloud_cfg()
    cfg["agent"]["cloud"]["custom"]["providers"]["openai"].pop("models")
    cfg["agent"]["cloud"]["custom"]["providers"]["anthropic"].pop("models")

    with (
        patch.object(
            cloud_provider,
            "discover_provider_models",
            return_value=[{"id": "claude-model-id", "name": "claude-model-id"}],
        ) as discover,
        patch.object(
            cloud_provider,
            "anthropic_catalog_models",
            return_value=[
                {
                    "id": "claude-haiku-4-5-20251001",
                    "name": "Claude Haiku 4.5",
                    "context_window": 200000,
                    "reasoning": True,
                }
            ],
        ),
    ):
        spec = agent_crush.build_launch_spec(
            "/agent", cfg, None, False, None, cloud_services=["custom"]
        )
    config_data = json.loads(
        (Path(spec.environment["CRUSH_GLOBAL_CONFIG"]) / "crush.json").read_text()
    )
    # Messages providers fetch their listing through Arkai (Crush would probe
    # the wrong URL because the base URL is the origin) and merge the Anthropic
    # catalog: gateways route stable Claude IDs without listing them.
    discover.assert_called_once()
    assert config_data["providers"]["anthropic"]["models"] == [
        {"id": "claude-model-id", "name": "claude-model-id", "context_window": 262144},
        {
            "id": "claude-haiku-4-5-20251001",
            "name": "Claude Haiku 4.5",
            "context_window": 200000,
            "can_reason": True,
        },
    ]
    assert config_data["providers"]["anthropic"]["discover_models"] is False
    # OpenAI-completions providers let Crush discover models itself.
    assert config_data["providers"]["openai"]["discover_models"] is True
    assert "models" not in config_data["providers"]["openai"]
    assert config_data["models"]["large"] == {"model": "org/model-one", "provider": "arkai-custom"}
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_normalizes_vertex_claude_api_date_model_ids(tmp_path: Path, monkeypatch) -> None:
    """Anthropic-style dated model IDs are converted to Vertex's `@` syntax."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)

    spec = agent_crush.build_launch_spec(
        "/agent",
        _cfg(),
        None,
        False,
        None,
        cloud_services=["vertex"],
        cloud_model="vertexai/claude-haiku-4-5-20251001",
    )

    config_data = json.loads(
        (Path(spec.environment["CRUSH_GLOBAL_CONFIG"]) / "crush.json").read_text()
    )
    assert config_data["models"] == {
        "large": {"model": "claude-haiku-4-5@20251001", "provider": "vertexai"},
        "small": {"model": "claude-haiku-4-5@20251001", "provider": "vertexai"},
    }
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_crush_prompt_runs_quietly(tmp_path: Path, monkeypatch) -> None:
    """Non-interactive Crush runs suppress their status output."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)

    spec = agent_crush.build_launch_spec("/agent", _cfg(), None, False, None, prompt="do the task")

    assert spec.command == ["/agent", "run", "--quiet", "do the task"]
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_omp_builds_local_model_and_mcp_configuration(tmp_path: Path, monkeypatch) -> None:
    """OMP uses Arkai's local inference endpoint and an isolated MCP config."""
    agent_dir = tmp_path / "omp-agent"
    omp_path = tmp_path / "bin" / "omp"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: agent_dir)
    cfg = {
        "inference": {
            "backend": "llama-cpp",
            "model": "/models/test.gguf",
            "port": 8123,
            "context_size": 32768,
        }
    }

    spec = agent_omp.build_launch_spec(str(omp_path), cfg, 8124, False, None)

    models = agent.utils.load_yaml(str(agent_dir / "models.yml"))
    provider = models["providers"]["local-llm"]
    assert provider["baseUrl"] == "http://127.0.0.1:8123/v1"
    assert provider["api"] == "openai-completions"
    assert provider["models"][0]["id"] == "test"
    assert provider["models"][0]["contextWindow"] == 32768
    settings = agent.utils.load_yaml(str(agent_dir / "config.yml"))
    assert settings["modelRoles"]["default"] == "local-llm/test"
    assert settings["startup"] == {"quiet": True, "setupWizard": False}
    assert settings["spelling"] == {"typoDetection": True, "autocomplete": True}
    spelling_config = Path(spec.command[spec.command.index("--config") + 1])
    assert agent.utils.load_yaml(str(spelling_config)) == {
        "spelling": {"typoDetection": True, "autocomplete": True}
    }
    assert spelling_config in spec.cleanup_paths
    mcp = json.loads((agent_dir / "mcp.json").read_text())
    assert mcp["mcpServers"]["wtmcp"] == {
        "type": "http",
        "url": "http://127.0.0.1:8124/mcp",
    }
    assert spec.environment["PI_CODING_AGENT_DIR"] == str(agent_dir)
    assert spec.environment["PI_CONFIG_DIR"] == agent_omp.OMP_CONFIG_DIR
    assert spec.environment["OMP_SKIP_SETUP"] == "1"
    assert spec.command == [
        str(omp_path.resolve()),
        "--profile",
        "default",
        "--config",
        str(spelling_config),
        "--model",
        "local-llm/test",
    ]


def test_omp_prompt_runs_without_session_and_cleans_stale_mcp(tmp_path: Path, monkeypatch) -> None:
    """OMP prompt mode is one-shot text output and removes stale MCP configuration."""
    agent_dir = tmp_path / "omp-agent"
    omp_path = tmp_path / "bin" / "omp"
    agent_dir.mkdir()
    (agent_dir / "mcp.json").write_text("{}")
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: agent_dir)
    cfg = {"inference": {"model": "model.gguf", "port": 8123}}

    spec = agent_omp.build_launch_spec(str(omp_path), cfg, None, False, None, prompt="do the task")

    spelling_config = Path(spec.command[spec.command.index("--config") + 1])
    assert agent.utils.load_yaml(str(spelling_config)) == {
        "spelling": {"typoDetection": True, "autocomplete": True}
    }
    assert spec.command == [
        str(omp_path.resolve()),
        "--profile",
        "default",
        "--config",
        str(spelling_config),
        "--model",
        "local-llm/model",
        "-p",
        "--no-session",
        "--mode",
        "text",
        "do the task",
    ]
    assert not (agent_dir / "mcp.json").exists()


def test_omp_sandbox_mounts_binary_and_sets_agent_dir(tmp_path: Path, monkeypatch) -> None:
    """Sandboxed OMP receives its isolated config path and read-only executable mount."""
    agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent, "_sandbox_env_binary", lambda: "/usr/bin/env")
    monkeypatch.setattr(agent_omp.platform, "system", lambda: "Darwin")
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_omp.build_launch_spec("/opt/omp/bin/omp", _cfg(), None, True, None)

    assert "/opt/omp/bin:ro" in build.call_args.args[5]
    assert build.call_args.kwargs["allow_xpc_services"] == ["mul-xpc (Apple)_OpenStep"]
    assert spec.command[:8] == [
        "arapuca",
        "run",
        "--",
        "/usr/bin/env",
        f"PI_CONFIG_DIR={agent_omp.OMP_CONFIG_DIR}",
        f"PI_CODING_AGENT_DIR={agent_dir}",
        "OMP_SKIP_SETUP=1",
        "/opt/omp/bin/omp",
    ]


@pytest.mark.parametrize(
    "launcher",
    [
        ("claude", agent_claude),
        ("crush", agent_crush),
        ("omp", agent_omp),
        ("opencode", agent_opencode),
    ],
)
def test_sandboxed_launch_uses_absolute_env_path_despite_local_env_directory(
    tmp_path: Path, monkeypatch, launcher
) -> None:
    """A project-local env/ directory must not shadow env(1) in the sandbox target."""
    name, module = launcher
    (tmp_path / "env").mkdir()
    monkeypatch.chdir(tmp_path)
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_claude, "_get_config_dir", lambda: sessions)
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: sessions)
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: sessions)

    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]):
        spec = module.build_launch_spec("/agent", _cfg(), None, True, str(tmp_path))

    target = spec.command[spec.command.index("--") + 1]
    assert Path(target).is_absolute() and target.endswith("/env"), (
        f"{name} sandbox target {target!r} is not an absolute env(1) path"
    )


def test_omp_xpc_service_is_limited_to_interactive_macos(tmp_path: Path, monkeypatch) -> None:
    """OMP enables text-checking lookup for its macOS TUI, not print-mode prompts."""
    agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_omp.platform, "system", lambda: "Darwin")
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        agent_omp.build_launch_spec("/opt/omp/bin/omp", _cfg(), None, True, None)

    assert build.call_args.kwargs["allow_xpc_services"] == ["mul-xpc (Apple)_OpenStep"]

    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        agent_omp.build_launch_spec(
            "/opt/omp/bin/omp", _cfg(), None, True, None, prompt="check spelling"
        )

    assert build.call_args.kwargs["allow_xpc_services"] == []

    cfg = _cfg()
    cfg["agent"] = {"omp": {"text_checking": False}}
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_omp.build_launch_spec("/opt/omp/bin/omp", cfg, None, True, None)

    assert build.call_args.kwargs["allow_xpc_services"] == []
    spelling_config = Path(spec.command[spec.command.index("--config") + 1])
    assert agent.utils.load_yaml(str(spelling_config)) == {
        "spelling": {"typoDetection": False, "autocomplete": False}
    }


def test_pi_cloud_uses_global_auth_and_openai_provider(tmp_path: Path, monkeypatch) -> None:
    """Pi cloud launch reads global credentials without replacing global models."""
    agent_dir = tmp_path / "pi-agent"
    agent_dir.mkdir()
    auth_file = agent_dir / "auth.json"
    models_file = agent_dir / "models.json"
    settings_file = agent_dir / "settings.json"
    auth_file.write_text('{"openai":{"type":"api_key","key":"stored"}}')
    models_file.write_text('{"providers":{"custom":{}}}')
    settings_file.write_text('{"defaultProvider":"openai","defaultModel":"gpt-model"}')
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)

    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", _cfg(), None, False, str(tmp_path), cloud_services=["OPENAI"]
        )

    assert spec.command == ["/bin/pi", "--models", "openai/*"]
    assert spec.environment["PI_CODING_AGENT_DIR"] == str(agent_dir)
    assert auth_file.read_text() == '{"openai":{"type":"api_key","key":"stored"}}'
    assert models_file.read_text() == '{"providers":{"custom":{}}}'
    assert settings_file.read_text() == '{"defaultProvider":"openai","defaultModel":"gpt-model"}'


def test_pi_cloud_model_override_is_passed_to_agent(tmp_path: Path, monkeypatch) -> None:
    """Pi receives an explicit provider model without changing the local model config."""
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: tmp_path / "pi-agent")
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            _cfg(),
            None,
            False,
            str(tmp_path),
            cloud_services=["openai"],
            cloud_model="openai/cloud-only-model",
        )

    assert spec.command == [
        "/bin/pi",
        "--models",
        "openai/*",
        "--model",
        "openai/cloud-only-model",
    ]


def test_pi_custom_provider_registers_models_and_selects_default(
    tmp_path: Path, monkeypatch
) -> None:
    agent_dir = tmp_path / "pi-agent"
    agent_dir.mkdir()
    models_path = agent_dir / "models.json"
    original_models = json.dumps({"providers": {"existing": {"models": []}}})
    models_path.write_text(original_models)
    auth_path = agent_dir / "auth.json"
    original_auth = json.dumps({"existing": {"type": "api_key", "key": "other-secret"}})
    auth_path.write_text(original_auth)
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-anthropic-secret")
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            _custom_cloud_cfg(),
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
            cloud_api_environment={
                "TEAM_MODEL_KEY": "provider-secret",
                "OPENAI_GATEWAY_KEY": "openai-secret",
            },
        )

    runtime_agent_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
    runtime_models_path = runtime_agent_dir / "models.json"
    models = json.loads(runtime_models_path.read_text())
    provider = models["providers"]["arkai-custom"]
    openai_provider = models["providers"]["openai"]
    anthropic_provider = models["providers"]["anthropic"]
    assert set(models["providers"]) == {
        "arkai-custom",
        "openai",
        "anthropic",
    }
    assert provider["baseUrl"] == "https://gateway.example/v1"
    assert provider["api"] == "openai-completions"
    assert [model["id"] for model in provider["models"]] == [
        "org/model-one",
        "org/model-two",
    ]
    assert provider["models"][0]["contextWindow"] == 65536
    assert provider["models"][0]["maxTokens"] == 8192
    assert provider["models"][1]["contextWindow"] == 262144
    assert openai_provider["models"][0]["contextWindow"] == 262144
    assert anthropic_provider["models"][0]["contextWindow"] == 262144
    assert provider["models"][0]["cost"] == {
        "input": 0,
        "output": 0,
        "cacheRead": 0,
        "cacheWrite": 0,
    }
    assert openai_provider["baseUrl"] == "https://openai-gateway.example/v1"
    assert [model["id"] for model in openai_provider["models"]] == ["gpt-model-id"]
    assert anthropic_provider["baseUrl"] == "https://anthropic-gateway.example"
    assert anthropic_provider["api"] == "anthropic-messages"
    assert [model["id"] for model in anthropic_provider["models"]] == ["claude-model-id"]
    extension_path = runtime_agent_dir / ".arkai" / "gemini-thought-signature.js"
    assert extension_path.is_file()
    assert spec.command == [
        "/bin/pi",
        "--extension",
        str(extension_path),
        "--models",
        "arkai-custom/org/model-one,arkai-custom/org/model-two,"
        "openai/gpt-model-id,anthropic/claude-model-id",
        "--model",
        "arkai-custom/org/model-one",
    ]
    assert spec.environment["TEAM_MODEL_KEY"] == "provider-secret"
    assert spec.environment["OPENAI_GATEWAY_KEY"] == "openai-secret"
    assert "OPENAI_API_KEY" not in spec.environment
    assert "ANTHROPIC_API_KEY" not in spec.environment
    assert runtime_models_path.stat().st_mode & 0o777 == 0o600
    assert models_path.read_text() == original_models
    assert auth_path.read_text() == original_auth
    private_auth_path = runtime_agent_dir / "auth.json"
    assert json.loads(private_auth_path.read_text()) == {
        "arkai-custom": {"type": "api_key", "key": "provider-secret"},
        "openai": {"type": "api_key", "key": "openai-secret"},
        "anthropic": {"type": "api_key", "key": "provider-secret"},
    }
    assert private_auth_path.stat().st_mode & 0o777 == 0o600
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_pi_custom_sandbox_passes_key_and_exact_endpoint_allowlist(
    tmp_path: Path, monkeypatch
) -> None:
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    monkeypatch.setattr(agent_pi, "_resolve_node_path", lambda: "/usr/bin/node")
    monkeypatch.setattr(agent_pi.platform, "system", lambda: "Linux")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-anthropic-secret")
    with (
        patch("arkai.wtmcp.is_wtmcp_running", return_value=False),
        patch.object(agent_pi, "_create_node_path_preload", return_value=tmp_path / "preload.cjs"),
        patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build,
    ):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            _custom_cloud_cfg(),
            None,
            True,
            str(tmp_path),
            cloud_services=["custom"],
        )

    assert build.call_args.kwargs["allow_inference"] is False
    assert build.call_args.kwargs["extra_hosts"] == [
        "gateway.example:443",
        "openai-gateway.example:443",
        "anthropic-gateway.example:443",
    ]
    assert build.call_args.args[6]["TEAM_MODEL_KEY"] == "provider-secret"
    assert build.call_args.args[6]["OPENAI_GATEWAY_KEY"] == "openai-secret"
    assert "OPENAI_API_KEY" not in build.call_args.args[6]
    assert "ANTHROPIC_API_KEY" not in build.call_args.args[6]
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_pi_custom_stages_gemini_thought_signature_extension(tmp_path: Path, monkeypatch) -> None:
    """Custom cloud launches bundle Arkai's Gemini thought-signature extension."""
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: tmp_path / "pi-agent")
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            _custom_cloud_cfg(),
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
        )

    runtime_agent_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
    extension_path = runtime_agent_dir / ".arkai" / "gemini-thought-signature.js"
    assert str(extension_path) in spec.command
    assert spec.command.index("--extension") < spec.command.index("--models")
    source = extension_path.read_text(encoding="utf-8")
    assert "provider_stream_event" in source
    assert "gemini-thought-signature" in source
    assert extension_path.stat().st_mode & 0o777 == 0o600
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_pi_custom_gemini_extension_cleanup_removes_staged_file(
    tmp_path: Path, monkeypatch
) -> None:
    """The staged Gemini extension is removed with the private agent directory."""
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: tmp_path / "pi-agent")
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            _custom_cloud_cfg(),
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
        )

    runtime_agent_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
    extension_path = runtime_agent_dir / ".arkai" / "gemini-thought-signature.js"
    assert extension_path.is_file()
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    assert not extension_path.exists()


def test_pi_custom_fails_when_gemini_extension_source_is_missing(
    tmp_path: Path, monkeypatch
) -> None:
    """A missing bundled Gemini extension fails the launch instead of silently dropping it."""
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: tmp_path / "pi-agent")
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    original = Path.is_file

    def missing_extension(path: Path) -> bool:
        if path.name == "pi_gemini_thought_signature.js":
            return False
        return original(path)

    monkeypatch.setattr(Path, "is_file", missing_extension)
    with (
        patch("arkai.wtmcp.is_wtmcp_running", return_value=False),
        pytest.raises(RuntimeError, match="Arkai Pi extension is missing"),
    ):
        agent_pi.build_launch_spec(
            "/bin/pi",
            _custom_cloud_cfg(),
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
        )


def test_pi_openai_cloud_does_not_stage_gemini_extension(tmp_path: Path, monkeypatch) -> None:
    """The managed Gemini extension is only staged for custom cloud launches."""
    agent_dir = tmp_path / "pi-agent"
    agent_dir.mkdir()
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", _cfg(), None, False, str(tmp_path), cloud_services=["openai"]
        )

    assert "--extension" not in spec.command
    assert not (agent_dir / ".arkai" / "gemini-thought-signature.js").exists()


def test_pi_custom_model_override_selects_provider_alias(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: tmp_path / "pi-agent")
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            _custom_cloud_cfg(),
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
            cloud_model="openai/gpt-model-id",
        )

    assert spec.command[spec.command.index("--models") + 1] == (
        "arkai-custom/org/model-one,arkai-custom/org/model-two,"
        "openai/gpt-model-id,anthropic/claude-model-id"
    )
    assert spec.command[spec.command.index("--model") + 1] == "openai/gpt-model-id"
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_pi_custom_provider_ids_are_lowercased_for_native_registry(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = _custom_cloud_cfg()
    custom = cfg["agent"]["cloud"]["custom"]
    custom["providers"]["TeamGateway"] = custom["providers"].pop("arkai-custom")
    custom["default_provider"] = "TeamGateway"
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: tmp_path / "pi-agent")
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", cfg, None, False, str(tmp_path), cloud_services=["custom"]
        )

    runtime_agent_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
    models = json.loads((runtime_agent_dir / "models.json").read_text())
    assert "teamgateway" in models["providers"]
    assert "TeamGateway" not in models["providers"]
    assert set(spec.command[spec.command.index("--models") + 1].split(",")) == {
        "teamgateway/org/model-one",
        "teamgateway/org/model-two",
        "openai/gpt-model-id",
        "anthropic/claude-model-id",
    }
    assert spec.command[spec.command.index("--model") + 1] == "teamgateway/org/model-one"
    auth = json.loads((runtime_agent_dir / "auth.json").read_text())
    assert auth["teamgateway"]["key"] == "provider-secret"
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_pi_cloud_mcp_config_allows_project_servers(tmp_path: Path, monkeypatch) -> None:
    """Cloud Pi runs put the project-server policy in their selected MCP config."""
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)

    with patch("arkai.wtmcp.is_wtmcp_running", return_value=True):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", _cfg(), 8080, False, str(tmp_path), cloud_services=["openai"]
        )

    mcp_config_path = Path(spec.command[spec.command.index("--mcp-config") + 1])
    assert json.loads(mcp_config_path.read_text()) == {
        "settings": {"projectServers": "allow"},
        "mcpServers": {"wtmcp": {"url": "http://127.0.0.1:8080/mcp"}},
    }
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_pi_no_mcp_prompt_omits_config_and_suppresses_project_warning(
    tmp_path: Path, monkeypatch
) -> None:
    """No-MCP prompts neither pass Arkai MCP config nor show Pi's discovery warning."""
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_agent_dir", lambda: agent_dir)

    spec = agent_pi.build_launch_spec("/bin/pi", _cfg(), None, False, str(tmp_path), prompt="hello")

    assert "--mcp-config" not in spec.command
    assert spec.suppress_stderr_prefixes == ("MCP: Project servers blocked:",)
    assert not (agent_dir / "mcp.json").exists()


def test_pi_sandbox_allows_active_wtmcp_port(tmp_path: Path, monkeypatch) -> None:
    """Pi's sandbox configuration receives the active host MCP port."""
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_agent_dir", lambda: agent_dir)
    node_path = tmp_path / "node"
    node_path.touch()

    with (
        patch("arkai.wtmcp.is_wtmcp_running", return_value=True),
        patch.object(agent_pi, "_resolve_node_path", return_value=str(node_path)),
        patch.object(agent.utils, "resolve_binary", return_value="/bin/arapuca"),
        patch.object(agent.platform, "system", return_value="Linux"),
    ):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", _cfg(), 8080, True, str(tmp_path), prompt="use MCP"
        )

    allow_hosts = [
        spec.command[index + 1]
        for index, argument in enumerate(spec.command[:-1])
        if argument == "--allow-host"
    ]
    assert allow_hosts == ["127.0.0.1:8123", "127.0.0.1:8080"]
    assert "PI_MCP_CONFIG_MODE=exclusive" in spec.command
    assert "--mcp-config" in spec.command
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_pi_sandbox_no_mcp_does_not_set_exclusive_mcp_mode(tmp_path: Path, monkeypatch) -> None:
    """No-MCP prompt launches leave Pi's normal MCP settings untouched."""
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_agent_dir", lambda: agent_dir)
    node_path = tmp_path / "node"
    node_path.touch()

    with (
        patch.object(agent_pi, "_resolve_node_path", return_value=str(node_path)),
        patch.object(
            agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]
        ) as build_sandbox,
    ):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", _cfg(), None, True, str(tmp_path), prompt="hello"
        )

    assert "PI_MCP_CONFIG_MODE" not in build_sandbox.call_args.args[6]
    assert "--mcp-config" not in spec.command
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_pi_vertex_cloud_registers_anthropic_catalog_and_scopes_picker(
    tmp_path: Path, monkeypatch
) -> None:
    """Pi Vertex launch exposes Anthropic model families through its native adapter."""
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)
    package_json = tmp_path / "pi-package" / "package.json"
    package_json.parent.mkdir()
    package_json.write_text('{"name":"@earendil-works/pi-coding-agent"}')
    monkeypatch.setattr(agent_pi, "_find_pi_package_json", lambda _: str(package_json))
    models_dev = {
        "google-vertex-anthropic": {
            "models": {
                "claude-haiku-4-5@20251001": {
                    "id": "claude-haiku-4-5@20251001",
                    "name": "Claude Haiku 4.5",
                    "reasoning": True,
                    "modalities": {"input": ["text", "image"]},
                    "limit": {"context": 200000, "output": 64000},
                    "cost": {"input": 1, "output": 5, "cache_read": 0.1, "cache_write": 1.25},
                },
                "claude-sonnet-5@default": {
                    "id": "claude-sonnet-5@default",
                    "name": "Claude Sonnet 5",
                    "reasoning": True,
                    "modalities": {"input": ["text"]},
                    "limit": {"context": 1000000, "output": 128000},
                    "cost": {"input": 2, "output": 10, "cache_read": 0.2, "cache_write": 2.5},
                },
            }
        }
    }
    response = MagicMock()
    response.json.return_value = models_dev
    with (
        patch("arkai.wtmcp.is_wtmcp_running", return_value=False),
        patch.object(agent_pi.requests, "get", return_value=response),
    ):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", _cfg(), None, False, str(tmp_path), cloud_services=["vertex"]
        )

    assert spec.command == [
        "/bin/pi",
        "--extension",
        str(agent_dir / ".arkai" / "google-vertex-anthropic.js"),
        "--models",
        "google-vertex/*,google-vertex-anthropic/*",
    ]
    assert spec.environment["PI_CODING_AGENT_DIR"] == str(agent_dir)
    assert spec.environment["ARKAI_PI_PACKAGE_JSON"] == str(package_json)
    models = json.loads((agent_dir / "models.json").read_text())
    vertex_models = models["providers"]["google-vertex-anthropic"]["models"]
    assert [model["id"] for model in vertex_models] == [
        "claude-haiku-4-5@20251001",
        "claude-sonnet-5@default",
    ]
    assert all(model["api"] == "anthropic-messages" for model in vertex_models)
    assert (agent_dir / ".arkai" / "google-vertex-anthropic.js").is_file()


def test_pi_vertex_catalog_merge_preserves_existing_models(tmp_path: Path) -> None:
    """Refreshing the Vertex catalog preserves existing Pi model configuration."""
    agent_dir = tmp_path / "pi-agent"
    agent_dir.mkdir()
    existing = {
        "$schema": "custom-schema",
        "providers": {
            "custom": {"models": [{"id": "custom-model"}]},
            "google-vertex-anthropic": {
                "api": "anthropic-messages",
                "models": [{"id": "existing-vertex-anthropic-model"}],
            },
        },
        "other": "keep-me",
    }
    models_path = agent_dir / "models.json"
    models_path.write_text(json.dumps(existing))

    catalog_models = [
        {"id": "claude-opus-5@default", "name": "Claude Opus 5", "api": "anthropic-messages"},
        {"id": "claude-sonnet-5@default", "name": "Claude Sonnet 5", "api": "anthropic-messages"},
    ]
    agent_pi._merge_vertex_anthropic_models(agent_dir, catalog_models)
    agent_pi._merge_vertex_anthropic_models(agent_dir, catalog_models)

    updated = json.loads(models_path.read_text())
    assert updated["$schema"] == "custom-schema"
    assert updated["other"] == "keep-me"
    assert updated["providers"]["custom"] == existing["providers"]["custom"]
    vertex_models = updated["providers"]["google-vertex-anthropic"]["models"]
    assert [model["id"] for model in vertex_models] == [
        "existing-vertex-anthropic-model",
        "claude-opus-5@default",
        "claude-sonnet-5@default",
    ]


def test_pi_vertex_sandbox_mounts_provider_runtime(tmp_path: Path, monkeypatch) -> None:
    """The sandbox mounts Pi's provider dependencies and Vertex ADC for extension calls."""
    agent_dir = tmp_path / "pi-agent"
    package_json = tmp_path / "pi-package" / "package.json"
    package_json.parent.mkdir()
    package_json.write_text('{"name":"@earendil-works/pi-coding-agent"}')
    credentials = tmp_path / "adc.json"
    credentials.write_text("{}")
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_pi, "_find_pi_package_json", lambda _: str(package_json))
    monkeypatch.setattr(agent_pi, "_resolve_node_path", lambda: "/runtime/bin/node")
    monkeypatch.setattr(agent_pi, "get_runtime_volumes", lambda *_: [])
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials))
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east5")
    response = MagicMock()
    response.json.return_value = {
        "google-vertex-anthropic": {
            "models": {
                "claude-haiku-4-5@20251001": {
                    "id": "claude-haiku-4-5@20251001",
                    "name": "Claude Haiku 4.5",
                    "reasoning": True,
                    "modalities": {"input": ["text"]},
                    "limit": {"context": 200000, "output": 64000},
                    "cost": {"input": 1, "output": 5},
                }
            }
        }
    }
    with (
        patch("arkai.wtmcp.is_wtmcp_running", return_value=False),
        patch.object(agent_pi.requests, "get", return_value=response),
        patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build,
    ):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", _cfg(), None, True, str(tmp_path), cloud_services=["vertex"]
        )

    assert f"{package_json.parent}:ro" in build.call_args.args[5]
    assert f"{credentials}:ro" in build.call_args.args[5]
    assert build.call_args.args[6]["ARKAI_PI_PACKAGE_JSON"] == str(package_json)
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_pi_cloud_sandbox_mounts_global_agent_data_and_allows_openai_hosts(
    tmp_path: Path, monkeypatch
) -> None:
    """Pi cloud sandbox mounts its global auth directory and narrowly allows OpenAI."""
    agent_dir = tmp_path / "pi-agent"
    agent_dir.mkdir()
    monkeypatch.setattr(agent_pi.platform, "system", lambda: "Linux")
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_pi, "_resolve_node_path", lambda: "/runtime/bin/node")
    monkeypatch.setattr(agent_pi, "get_runtime_volumes", lambda *_: [])
    with (
        patch("arkai.wtmcp.is_wtmcp_running", return_value=False),
        patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build,
    ):
        spec = agent_pi.build_launch_spec(
            "/runtime/bin/pi",
            _cfg(),
            None,
            True,
            str(tmp_path / "project"),
            cloud_services=["openai"],
        )

    assert build.call_args.args[2] == str(agent_dir)
    assert build.call_args.kwargs["allow_network"] is False
    assert build.call_args.kwargs["allow_inference"] is False
    assert build.call_args.kwargs["extra_hosts"] == [
        "*.openai.com:443",
        "chatgpt.com:443",
        "*.chatgpt.com:443",
    ]
    assert spec.command[-2:] == ["--models", "openai/*"]


def test_opencode_prompt_uses_private_server(tmp_path: Path, monkeypatch) -> None:
    """Prompt runs use a per-invocation private OpenCode server."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))

    spec = agent_opencode.build_launch_spec("/agent", _cfg(), None, False, None, prompt="hello")

    assert spec.command == ["/agent", "run", "--standalone", "hello"]
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_omp_cloud_uses_global_auth_and_does_not_overwrite_local_settings(
    tmp_path: Path, monkeypatch
) -> None:
    """OMP cloud launch preserves the user's model/auth files and selects OpenAI."""
    agent_dir = tmp_path / "omp-agent"
    agent_dir.mkdir()
    config_file = agent_dir / "config.yml"
    models_file = agent_dir / "models.yml"
    auth_file = agent_dir / "agent.db"
    config_file.write_text("modelRoles:\n  default: openai/gpt-model\n")
    models_file.write_text("providers: {}\n")
    auth_file.write_bytes(b"saved auth data")
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.delenv("PI_CONFIG_DIR", raising=False)

    spec = agent_omp.build_launch_spec(
        "/bin/omp", _cfg(), None, False, str(tmp_path), cloud_services=["OPENAI"]
    )

    assert spec.environment["PI_CODING_AGENT_DIR"] == str(agent_dir)
    assert "PI_CONFIG_DIR" not in spec.environment
    assert "--provider" in spec.command
    assert "openai" in spec.command
    assert "--model" not in spec.command
    assert config_file.read_text() == "modelRoles:\n  default: openai/gpt-model\n"
    assert models_file.read_text() == "providers: {}\n"
    assert auth_file.read_bytes() == b"saved auth data"
    spelling_config = Path(spec.command[spec.command.index("--config") + 1])
    assert agent.utils.load_yaml(str(spelling_config)) == {
        "spelling": {"typoDetection": True, "autocomplete": True}
    }
    assert spelling_config in spec.cleanup_paths


def test_omp_cloud_sandbox_mounts_global_agent_dir_and_wtmcp_config(
    tmp_path: Path, monkeypatch
) -> None:
    """OMP cloud sandbox mounts global data and creates only a temporary MCP overlay."""
    agent_dir = tmp_path / "omp-agent"
    agent_dir.mkdir()
    workdir = tmp_path / "project"
    workdir.mkdir()
    monkeypatch.setattr(agent_omp.platform, "system", lambda: "Linux")
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: agent_dir)
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_omp.build_launch_spec(
            "/opt/omp/bin/omp", _cfg(), 8123, True, str(workdir), cloud_services=["openai"]
        )

    assert build.call_args.args[2] == str(agent_dir)
    assert build.call_args.kwargs["allow_inference"] is False
    assert build.call_args.kwargs["extra_hosts"] == [
        "*.openai.com:443",
        "chatgpt.com:443",
        "*.chatgpt.com:443",
    ]
    mcp_overlay = workdir / ".omp" / "mcp.json"
    assert json.loads(mcp_overlay.read_text())["mcpServers"]["wtmcp"]["url"] == (
        "http://127.0.0.1:8123/mcp"
    )
    assert mcp_overlay in spec.cleanup_paths
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_omp_vertex_cloud_selects_google_vertex_provider(tmp_path: Path, monkeypatch) -> None:
    """OMP Vertex launches select OMP's native Google Vertex provider."""
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: tmp_path / "omp-agent")

    spec = agent_omp.build_launch_spec(
        "/bin/omp", _cfg(), None, False, str(tmp_path), cloud_services=["vertex"]
    )

    assert spec.command[spec.command.index("--provider") + 1] == "google-vertex"
    assert "--model" not in spec.command


def test_omp_custom_provider_registers_models_and_selects_default(
    tmp_path: Path, monkeypatch
) -> None:
    agent_dir = tmp_path / "omp-agent"
    agent_dir.mkdir()
    models_path = agent_dir / "models.yml"
    original_models = "providers:\n  existing:\n    api: openai-completions\n"
    models_path.write_text(original_models)
    config_path = agent_dir / "config.yml"
    config_path.write_text("startup:\n  quiet: true\n")
    original_config = config_path.read_text()
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: tmp_path / "arkai-omp")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-anthropic-secret")

    spec = agent_omp.build_launch_spec(
        "/bin/omp",
        _custom_cloud_cfg(),
        None,
        False,
        str(tmp_path),
        cloud_services=["custom"],
        cloud_api_environment={
            "TEAM_MODEL_KEY": "provider-secret",
            "OPENAI_GATEWAY_KEY": "openai-secret",
        },
    )

    runtime_agent_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
    runtime_models_path = runtime_agent_dir / "models.yml"
    models = agent.utils.load_yaml(str(runtime_models_path))
    provider = models["providers"]["arkai-custom"]
    openai_provider = models["providers"]["arkai-openai"]
    anthropic_provider = models["providers"]["arkai-anthropic"]
    assert set(models["providers"]) == {
        "arkai-custom",
        "arkai-openai",
        "arkai-anthropic",
    }
    assert provider["baseUrl"] == "https://gateway.example/v1"
    assert provider["api"] == "openai-completions"
    assert [model["id"] for model in provider["models"]] == [
        "org/model-one",
        "org/model-two",
    ]
    assert provider["models"][0]["contextWindow"] == 65536
    assert provider["models"][1]["contextWindow"] == 262144
    assert openai_provider["models"][0]["contextWindow"] == 262144
    assert anthropic_provider["models"][0]["contextWindow"] == 262144
    assert openai_provider["baseUrl"] == "https://openai-gateway.example/v1"
    assert [model["id"] for model in openai_provider["models"]] == ["gpt-model-id"]
    assert anthropic_provider["baseUrl"] == "https://anthropic-gateway.example/v1"
    assert anthropic_provider["api"] == "anthropic-messages"
    assert anthropic_provider["headers"] == {"X-Api-Key": "TEAM_MODEL_KEY"}
    assert [model["id"] for model in anthropic_provider["models"]] == ["claude-model-id"]
    assert "--provider" not in spec.command
    assert "--model" not in spec.command
    runtime_config = agent.utils.load_yaml(
        str(Path(spec.environment["PI_CODING_AGENT_DIR"]) / "config.yml")
    )
    assert runtime_config["modelRoles"]["default"] == "arkai-custom/org/model-one"
    assert runtime_config["startup"] == {"quiet": True}
    assert runtime_config["spelling"] == {"typoDetection": True, "autocomplete": True}
    assert spec.environment["TEAM_MODEL_KEY"] == "provider-secret"
    assert spec.environment["OPENAI_GATEWAY_KEY"] == "openai-secret"
    assert "OPENAI_API_KEY" not in spec.environment
    assert "ANTHROPIC_API_KEY" not in spec.environment
    assert runtime_models_path.stat().st_mode & 0o777 == 0o600
    assert models_path.read_text() == original_models
    assert config_path.read_text() == original_config
    assert models["providers"]["arkai-custom"]["apiKey"] == "provider-secret"
    assert models["providers"]["arkai-openai"]["apiKey"] == "openai-secret"
    assert models["providers"]["arkai-anthropic"]["apiKey"] == "provider-secret"
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_omp_custom_sandbox_passes_key_and_exact_endpoint_allowlist(
    tmp_path: Path, monkeypatch
) -> None:
    agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: tmp_path / "arkai-omp")
    monkeypatch.setattr(agent_omp.platform, "system", lambda: "Linux")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unrelated-anthropic-secret")
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        spec = agent_omp.build_launch_spec(
            "/bin/omp",
            _custom_cloud_cfg(),
            None,
            True,
            str(tmp_path),
            cloud_services=["custom"],
            cloud_model="openai/gpt-model-id",
        )

    assert build.call_args.kwargs["allow_inference"] is False
    assert build.call_args.kwargs["extra_hosts"] == [
        "gateway.example:443",
        "openai-gateway.example:443",
        "anthropic-gateway.example:443",
    ]
    assert build.call_args.args[6]["TEAM_MODEL_KEY"] == "provider-secret"
    assert build.call_args.args[6]["OPENAI_GATEWAY_KEY"] == "openai-secret"
    assert "OPENAI_API_KEY" not in build.call_args.args[6]
    assert "ANTHROPIC_API_KEY" not in build.call_args.args[6]
    assert "--provider" not in spec.command
    assert "--model" not in spec.command
    runtime_config = agent.utils.load_yaml(
        str(Path(spec.environment["PI_CODING_AGENT_DIR"]) / "config.yml")
    )
    assert runtime_config["modelRoles"]["default"] == "arkai-openai/gpt-model-id"
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_omp_custom_provider_discovers_models_for_modelless_providers(
    tmp_path: Path, monkeypatch
) -> None:
    """Modelless OMP custom providers get their models from discovery."""
    agent_dir = tmp_path / "omp-agent"
    agent_dir.mkdir()
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: tmp_path / "arkai-omp")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    cfg = _custom_cloud_cfg()
    cfg["agent"]["cloud"]["custom"]["providers"]["openai"].pop("models")
    cfg["agent"]["cloud"]["custom"]["providers"]["anthropic"].pop("models")

    with (
        patch.object(
            cloud_provider,
            "discover_provider_models",
            side_effect=lambda provider, key: (
                [{"id": "gateway-claude-id", "name": "gateway-claude-id"}]
                if provider["protocol"] == "anthropic-messages"
                else [{"id": "gpt-model-id", "name": "GPT model"}]
            ),
        ) as discover,
        patch.object(
            cloud_provider,
            "anthropic_catalog_models",
            return_value=[
                {
                    "id": "claude-haiku-4-5-20251001",
                    "name": "Claude Haiku 4.5",
                    "context_window": 200000,
                    "reasoning": True,
                }
            ],
        ),
    ):
        spec = agent_omp.build_launch_spec(
            "/bin/omp",
            cfg,
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
        )

    models = agent.utils.load_yaml(
        str(Path(spec.environment["PI_CODING_AGENT_DIR"]) / "models.yml")
    )
    assert discover.call_count == 2
    # The Messages provider merges the gateway listing with the Anthropic
    # catalog (gateways route stable Claude IDs without listing them).
    assert [model["id"] for model in models["providers"]["arkai-anthropic"]["models"]] == [
        "gateway-claude-id",
        "claude-haiku-4-5-20251001",
    ]
    assert models["providers"]["arkai-anthropic"]["models"][0]["contextWindow"] == 262144
    assert models["providers"]["arkai-anthropic"]["models"][1]["contextWindow"] == 200000
    # The completions provider uses its own listing.
    assert [model["id"] for model in models["providers"]["arkai-openai"]["models"]] == [
        "gpt-model-id"
    ]
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_omp_custom_prompt_pins_provider_and_model(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: tmp_path / "omp-agent")
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: tmp_path / "arkai-omp")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")

    spec = agent_omp.build_launch_spec(
        "/bin/omp",
        _custom_cloud_cfg(),
        None,
        False,
        str(tmp_path),
        prompt="summarize this project",
        cloud_services=["custom"],
        cloud_model="openai/gpt-model-id",
    )

    assert spec.command[spec.command.index("--provider") + 1] == "arkai-openai"
    assert spec.command[spec.command.index("--model") + 1] == "gpt-model-id"
    assert spec.command[-1] == "summarize this project"
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_omp_model_protocol_overrides_provider_api(tmp_path: Path, monkeypatch) -> None:
    """A model protocol override becomes that model's API in OMP's catalog."""
    agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: tmp_path / "arkai-omp")
    cfg = _custom_cloud_cfg()
    cfg["agent"]["cloud"]["custom"]["providers"]["arkai-custom"]["models"][0]["protocol"] = (
        "openai-responses"
    )

    spec = agent_omp.build_launch_spec(
        "/bin/omp",
        cfg,
        None,
        False,
        str(tmp_path),
        cloud_services=["custom"],
        cloud_api_environment={
            "TEAM_MODEL_KEY": "provider-secret",
            "OPENAI_GATEWAY_KEY": "openai-secret",
        },
    )

    runtime_models_path = Path(spec.environment["PI_CODING_AGENT_DIR"]) / "models.yml"
    models = agent.utils.load_yaml(str(runtime_models_path))
    provider = models["providers"]["arkai-custom"]
    assert provider["api"] == "openai-completions"
    assert [model["api"] for model in provider["models"]] == [
        "openai-responses",
        "openai-completions",
    ]
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_omp_openai_responses_provider_uses_responses_api(tmp_path: Path, monkeypatch) -> None:
    """An openai-responses custom provider keeps its API in OMP's model catalog."""
    agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: tmp_path / "arkai-omp")
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")

    spec = agent_omp.build_launch_spec(
        "/bin/omp",
        _custom_cloud_cfg(),
        None,
        False,
        str(tmp_path),
        cloud_services=["custom"],
        cloud_model="openai/gpt-model-id",
    )

    models = agent.utils.load_yaml(
        str(Path(spec.environment["PI_CODING_AGENT_DIR"]) / "models.yml")
    )
    provider = models["providers"]["arkai-openai"]
    assert provider["api"] == "openai-responses"
    assert provider["baseUrl"] == "https://openai-gateway.example/v1"
    assert [model["id"] for model in provider["models"]] == ["gpt-model-id"]
    # The chat-completions reasoning-effort suppression must not leak into
    # Responses providers; the Responses API takes reasoning via `reasoning`.
    assert "compat" not in provider or "omitReasoningEffort" not in provider["compat"]
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_pi_openai_responses_provider_uses_responses_api(tmp_path: Path, monkeypatch) -> None:
    """An openai-responses custom provider keeps its API in Pi's model catalog."""
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            _custom_cloud_cfg(),
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
            cloud_model="openai/gpt-model-id",
            cloud_api_environment={
                "TEAM_MODEL_KEY": "provider-secret",
                "OPENAI_GATEWAY_KEY": "openai-secret",
            },
        )

    models = json.loads((Path(spec.environment["PI_CODING_AGENT_DIR"]) / "models.json").read_text())
    provider = models["providers"]["openai"]
    assert provider["api"] == "openai-responses"
    assert provider["baseUrl"] == "https://openai-gateway.example/v1"
    assert provider["models"][0]["api"] == "openai-responses"
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_pi_model_protocol_overrides_provider_api(tmp_path: Path, monkeypatch) -> None:
    """A model protocol override becomes that model's API in Pi's catalog."""
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_global_agent_dir", lambda: agent_dir)
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: tmp_path / "arkai-pi")
    cfg = _custom_cloud_cfg()
    cfg["agent"]["cloud"]["custom"]["providers"]["arkai-custom"]["models"][0]["protocol"] = (
        "openai-responses"
    )
    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            cfg,
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
            cloud_api_environment={
                "TEAM_MODEL_KEY": "provider-secret",
                "OPENAI_GATEWAY_KEY": "openai-secret",
            },
        )

    models = json.loads((Path(spec.environment["PI_CODING_AGENT_DIR"]) / "models.json").read_text())
    provider = models["providers"]["arkai-custom"]
    assert provider["api"] == "openai-completions"
    assert [model["api"] for model in provider["models"]] == [
        "openai-responses",
        "openai-completions",
    ]
    for path in spec.cleanup_paths:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


def test_opencode_rejects_model_protocol_that_differs_from_provider(
    tmp_path: Path, monkeypatch
) -> None:
    """OpenCode cannot express per-model protocols and refuses the launch."""
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    cfg = _custom_cloud_cfg()
    cfg["agent"]["cloud"]["custom"]["providers"]["arkai-custom"]["models"][0]["protocol"] = (
        "openai-responses"
    )

    with pytest.raises(RuntimeError, match="per-model protocols"):
        agent_opencode.build_launch_spec(
            "/agent",
            cfg,
            None,
            False,
            None,
            cloud_services=["custom"],
        )


def test_crush_rejects_model_protocol_that_differs_from_provider(
    tmp_path: Path, monkeypatch
) -> None:
    """Crush cannot express per-model protocols and refuses the launch."""
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    cfg = _custom_cloud_cfg()
    cfg["agent"]["cloud"]["custom"]["providers"]["arkai-custom"]["models"][0]["protocol"] = (
        "openai-responses"
    )

    with pytest.raises(RuntimeError, match="per-model protocols"):
        agent_crush.build_launch_spec(
            "/bin/crush",
            cfg,
            None,
            False,
            str(tmp_path),
            cloud_services=["custom"],
        )


def test_opencode_openai_responses_provider_uses_native_package(
    tmp_path: Path, monkeypatch
) -> None:
    """OpenCode maps openai-responses custom providers to its Responses client."""
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")

    spec = agent_opencode.build_launch_spec(
        "/agent",
        _custom_cloud_cfg(),
        None,
        False,
        None,
        cloud_services=["custom"],
        cloud_model="openai/gpt-model-id",
    )

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    provider = config_data["providers"]["openai"]
    assert config_data["model"] == "openai/gpt-model-id"
    # The native openai provider talks the Responses API without a package
    # override; a non-native ID falls back to openai-compatible-responses.
    assert "package" not in provider
    assert provider["settings"] == {"baseURL": "https://openai-gateway.example/v1"}
    config_path.unlink()


def test_opencode_custom_responses_fallback_package(tmp_path: Path, monkeypatch) -> None:
    """Non-native openai-responses providers use the Responses compat package."""
    monkeypatch.setattr(agent_opencode, "_get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "openai-secret")
    cfg = _custom_cloud_cfg()
    cfg["agent"]["cloud"]["custom"]["providers"]["arkai-custom"]["protocol"] = "openai-responses"

    spec = agent_opencode.build_launch_spec(
        "/agent", cfg, None, False, None, cloud_services=["custom"]
    )

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    provider = config_data["providers"]["arkai-custom"]
    assert provider["package"] == "@opencode/ai/providers/openai-compatible-responses"
    config_path.unlink()


def test_crush_openai_responses_provider_maps_responses_type(tmp_path: Path, monkeypatch) -> None:
    """Crush maps openai-responses custom providers to its Responses client type."""
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: sessions)
    monkeypatch.setenv("TEAM_MODEL_KEY", "provider-secret")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "gateway-secret")

    spec = agent_crush.build_launch_spec(
        "/agent",
        _custom_cloud_cfg(),
        None,
        False,
        None,
        cloud_services=["custom"],
        cloud_model="openai/gpt-model-id",
    )

    crush_config_dir = Path(spec.environment["CRUSH_GLOBAL_CONFIG"])
    config_data = json.loads((crush_config_dir / "crush.json").read_text())
    assert config_data["providers"]["openai"]["type"] == "openai-responses-v1"
    assert config_data["providers"]["openai"]["base_url"] == "https://openai-gateway.example/v1"
    assert config_data["models"]["large"] == {
        "model": "gpt-model-id",
        "provider": "openai",
    }
    for path in spec.cleanup_paths:
        if path.is_dir():
            path.rmdir()
        else:
            path.unlink(missing_ok=True)


def test_omp_cloud_model_override_is_passed_to_agent(tmp_path: Path, monkeypatch) -> None:
    """OMP receives the requested cloud model alongside its native provider selection."""
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: tmp_path / "omp-agent")

    spec = agent_omp.build_launch_spec(
        "/bin/omp",
        _cfg(),
        None,
        False,
        str(tmp_path),
        cloud_services=["vertex"],
        cloud_model="google-vertex/gemini-cloud-only",
    )

    assert spec.command[spec.command.index("--provider") + 1] == "google-vertex"
    assert spec.command[spec.command.index("--model") + 1] == "google-vertex/gemini-cloud-only"


def test_sandbox_mounts_read_write_paths_without_rw_suffix(tmp_path: Path, monkeypatch) -> None:
    """Arapuca defaults volume mounts to read-write; :rw breaks older CLIs."""
    workdir = str(tmp_path / "project")
    config_dir = str(tmp_path / "sessions")
    monkeypatch.setattr(agent.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(agent.utils, "resolve_binary", lambda _: "/arapuca")

    command = agent._build_sandbox_cmd(
        {
            "inference": {"port": 8123},
            "sandbox": {"volume": ["/extra:ro"]},
        },
        workdir,
        config_dir,
        None,
        allow_network_listeners=True,
    )

    mounts = [command[index + 1] for index, arg in enumerate(command[:-1]) if arg == "-v"]
    assert mounts == [workdir, config_dir, "/extra:ro"]
    assert f"{workdir}:rw" not in command
    assert f"{config_dir}:rw" not in command
    assert "--allow-network-listeners" in command


def test_sandbox_forwards_colorfgbg(tmp_path: Path, monkeypatch) -> None:
    """COLORFGBG reaches the sandboxed agent so background detectors see it."""
    monkeypatch.setattr(agent.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(agent.utils, "resolve_binary", lambda _: "/arapuca")
    monkeypatch.setenv("COLORFGBG", "0;15")

    command = agent._build_sandbox_cmd(
        {"inference": {"port": 8123}, "sandbox": {}},
        str(tmp_path),
        None,
        None,
    )

    env_index = command.index("COLORFGBG=0;15")
    assert command[env_index - 1] == "--env"


def test_sandbox_omits_colorfgbg_when_unset(tmp_path: Path, monkeypatch) -> None:
    """COLORFGBG is not forwarded when the GUI did not set it."""
    monkeypatch.setattr(agent.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(agent.utils, "resolve_binary", lambda _: "/arapuca")
    monkeypatch.delenv("COLORFGBG", raising=False)

    command = agent._build_sandbox_cmd(
        {"inference": {"port": 8123}, "sandbox": {}},
        str(tmp_path),
        None,
        None,
    )

    assert not any(arg.startswith("COLORFGBG=") for arg in command)


def test_sandbox_expands_home_prefixes_in_volumes_and_environment(
    tmp_path: Path, monkeypatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr(agent.Path, "home", lambda: home)
    monkeypatch.setattr(agent.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(agent.utils, "resolve_binary", lambda _: "/arapuca")
    cfg = {
        "inference": {"port": 8123},
        "sandbox": {
            "volume": ["~/profile-tools:ro"],
            "environment": {
                "PROFILE_CACHE": "~/profile-cache",
                "PATH": "~/bin:/usr/bin",
            },
        },
    }

    command = agent._build_sandbox_cmd(
        cfg,
        None,
        None,
        None,
        cli_volumes=["~/cli-tools"],
        cli_environment={"CLI_CACHE": "~/cli-cache", "LITERAL": "~other/cache"},
    )

    volumes = [command[index + 1] for index, arg in enumerate(command[:-1]) if arg == "-v"]
    environment = {
        key: value
        for index, arg in enumerate(command[:-1])
        if arg == "--env"
        for key, _, value in [command[index + 1].partition("=")]
    }
    assert volumes[-2:] == [f"{home}/profile-tools:ro", f"{home}/cli-tools"]
    assert environment["PROFILE_CACHE"] == f"{home}/profile-cache"
    assert environment["CLI_CACHE"] == f"{home}/cli-cache"
    assert environment["PATH"] == f"{home}/bin:/usr/bin"
    assert environment["LITERAL"] == "~other/cache"


def _write_opencode_db(
    db_path: Path,
    rows: Sequence[tuple[str, str | None, int | None]],
    table: str = "session_v2",
) -> None:
    """Create a minimal OpenCode SQLite database with the requested session rows."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            f"CREATE TABLE {table} (id TEXT PRIMARY KEY, parent_id TEXT, time_archived INTEGER)"
        )
        conn.executemany(
            f"INSERT INTO {table} (id, parent_id, time_archived) VALUES (?, ?, ?)",
            rows,
        )


def test_opencode_session_uses_persistent_data_home_and_continues(
    tmp_path: Path, monkeypatch
) -> None:
    """OpenCode stores each Arkai session separately and resumes its last thread."""
    config_dir = tmp_path / "arkai-config"
    native_dir = tmp_path / "native"
    _write_opencode_db(
        native_dir / "opencode" / "opencode.db",
        [("ses_active123", None, None)],
    )

    def get_config_dir() -> Path:
        config_dir.mkdir(parents=True, exist_ok=True)
        return config_dir

    monkeypatch.setattr(agent_opencode, "_get_config_dir", get_config_dir)

    spec = agent_opencode.build_launch_spec(
        "/agent",
        _cfg(),
        None,
        False,
        str(tmp_path),
        session_dir=str(native_dir),
        resume_session=True,
    )

    assert spec.environment["XDG_DATA_HOME"] == str(native_dir)
    assert spec.command == ["/agent", "--continue", "--standalone"]
    assert native_dir.is_dir()
    assert native_dir not in spec.cleanup_paths
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_opencode_withholds_continue_without_stored_native_state(
    tmp_path: Path, monkeypatch
) -> None:
    """OpenCode omits --continue when its native store has no resumable sessions."""
    config_dir = tmp_path / "arkai-config"
    native_dir = tmp_path / "native"
    (native_dir / "omp-sessions").mkdir(parents=True)
    (native_dir / "omp-sessions" / "2026-12-09T00-00-00_omp-id.jsonl").write_text("{}\n")
    (native_dir / "opencode" / "log").mkdir(parents=True)
    (native_dir / "opencode" / "log" / "2026-12-09.log").write_text("startup\n")

    def get_config_dir() -> Path:
        config_dir.mkdir(parents=True, exist_ok=True)
        return config_dir

    monkeypatch.setattr(agent_opencode, "_get_config_dir", get_config_dir)

    spec = agent_opencode.build_launch_spec(
        "/agent",
        _cfg(),
        None,
        False,
        str(tmp_path),
        session_dir=str(native_dir),
        resume_session=True,
    )

    assert spec.environment["XDG_DATA_HOME"] == str(native_dir)
    assert spec.command == ["/agent", "--standalone"]
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_opencode_withholds_continue_when_database_has_no_resumable_sessions(
    tmp_path: Path, monkeypatch
) -> None:
    """An empty, archived-only, child-only, or corrupt opencode.db never triggers --continue."""
    config_dir = tmp_path / "arkai-config"

    def get_config_dir() -> Path:
        config_dir.mkdir(parents=True, exist_ok=True)
        return config_dir

    monkeypatch.setattr(agent_opencode, "_get_config_dir", get_config_dir)

    cases = [
        ("empty", []),
        ("archived-only", [("ses_archived", None, 1_700_000_000)]),
        ("child-only", [("ses_child", "ses_parent", None)]),
    ]
    for label, rows in cases:
        native_dir = tmp_path / label
        _write_opencode_db(native_dir / "opencode" / "opencode.db", rows)
        spec = agent_opencode.build_launch_spec(
            "/agent",
            _cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            resume_session=True,
        )
        assert spec.command == ["/agent", "--standalone"], label
        for path in spec.cleanup_paths:
            path.unlink(missing_ok=True)

    corrupt_dir = tmp_path / "corrupt"
    (corrupt_dir / "opencode").mkdir(parents=True)
    (corrupt_dir / "opencode" / "opencode.db").write_bytes(b"not a sqlite db")
    corrupt_spec = agent_opencode.build_launch_spec(
        "/agent",
        _cfg(),
        None,
        False,
        str(tmp_path),
        session_dir=str(corrupt_dir),
        resume_session=True,
    )
    assert corrupt_spec.command == ["/agent", "--standalone"]
    for path in corrupt_spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_opencode_detects_v1_sqlite_and_legacy_json_sessions(tmp_path: Path) -> None:
    """OpenCode session detection supports both v1 SQLite and legacy JSON storage."""
    v1_dir = tmp_path / "v1-sqlite"
    _write_opencode_db(
        v1_dir / "opencode" / "opencode.db",
        [("ses_v1", None, None)],
        table="session",
    )
    assert agent_opencode._has_stored_sessions(v1_dir) is True

    legacy_dir = tmp_path / "v1-json"
    session_file = legacy_dir / "opencode" / "storage" / "session" / "proj" / "ses_legacy.json"
    session_file.parent.mkdir(parents=True)
    session_file.write_text("{}\n")
    assert agent_opencode._has_stored_sessions(legacy_dir) is True


def test_claude_uses_stable_native_id_for_start_and_resume() -> None:
    """Claude receives the Arkai UUID on creation and its native resume flag later."""
    session_id = "550e8400-e29b-41d4-a716-446655440000"
    new_spec = agent_claude.build_launch_spec(
        "/claude", _cfg(), None, False, None, native_session_id=session_id
    )
    resumed_spec = agent_claude.build_launch_spec(
        "/claude",
        _cfg(),
        None,
        False,
        None,
        native_session_id=session_id,
        resume_session=True,
    )

    assert new_spec.command[:3] == ["/claude", "--session-id", session_id]
    assert resumed_spec.command[:3] == ["/claude", "--resume", session_id]


def test_crush_keeps_session_data_and_resumes_native_session(tmp_path: Path, monkeypatch) -> None:
    """Crush's persisted native data survives while its generated config is temporary."""
    monkeypatch.setattr(agent_crush, "_get_config_dir", lambda: tmp_path / "arkai-config")
    native_dir = tmp_path / "native"
    native_id = "crush-session-123"

    spec = agent_crush.build_launch_spec(
        "/crush",
        _cfg(),
        None,
        False,
        str(tmp_path),
        session_dir=str(native_dir),
        resume_session=True,
        native_session_id=native_id,
    )

    crush_data = native_dir / "crush"
    assert spec.environment["CRUSH_GLOBAL_DATA"] == str(crush_data)
    assert spec.command[-2:] == ["--session", native_id]
    assert crush_data.is_dir()
    assert crush_data not in spec.cleanup_paths
    assert all(path.name != "crush" for path in spec.cleanup_paths)
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_codex_uses_session_home_and_reuses_user_auth(tmp_path: Path, monkeypatch) -> None:
    """Codex session files are isolated while the user auth file remains shared."""
    global_home = tmp_path / "codex-home"
    global_home.mkdir()
    auth = global_home / "auth.json"
    auth.write_text('{"auth": true}')
    user_config = global_home / "config.toml"
    user_config.write_text('model = "user-model"\n')
    monkeypatch.setenv("CODEX_HOME", str(global_home))
    native_dir = tmp_path / "native"
    session_id = "550e8400-e29b-41d4-a716-446655440000"

    spec = agent_codex.build_launch_spec(
        "/codex",
        _cfg(),
        None,
        False,
        str(tmp_path),
        session_dir=str(native_dir),
        resume_session=True,
        session_id=session_id,
    )

    session_home = native_dir / "codex-home"
    assert spec.environment["CODEX_HOME"] == str(session_home)
    assert (session_home / "auth.json").is_symlink()
    assert (session_home / "auth.json").resolve() == auth.resolve()
    assert (session_home / "config.toml").is_symlink()
    assert (session_home / "config.toml").resolve() == user_config.resolve()
    assert spec.command[-2:] == ["resume", "--last"]
    assert spec.working_directory == str(tmp_path)
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_pi_and_omp_resume_from_persistent_session_directories(tmp_path: Path, monkeypatch) -> None:
    """Pi-family agents receive isolated native storage and their resume controls."""
    native_dir = tmp_path / "native"
    pi_session_dir = native_dir / "pi-sessions"
    pi_session_dir.mkdir(parents=True)
    (pi_session_dir / "2026-10-22T00-00-00_pi-native-id.jsonl").write_text("{}\n")
    monkeypatch.setattr(agent_pi, "get_agent_dir", lambda: tmp_path / "pi-agent")
    pi_spec = agent_pi.build_launch_spec(
        "/pi", _cfg(), None, False, str(tmp_path), session_dir=str(native_dir), resume_session=True
    )
    assert pi_spec.command[pi_spec.command.index("--session-dir") + 1] == str(pi_session_dir)
    assert "--continue" in pi_spec.command

    omp_agent_dir = tmp_path / "omp-agent"
    omp_session_dir = native_dir / "omp-sessions"
    omp_session_dir.mkdir(parents=True)
    (omp_session_dir / "2026-10-22T00-00-00_omp-native-id.jsonl").write_text("{}\n")
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: omp_agent_dir)
    omp_spec = agent_omp.build_launch_spec(
        "/omp",
        _cfg(),
        None,
        False,
        str(tmp_path),
        session_dir=str(native_dir),
        resume_session=True,
        native_session_id="omp-native-id",
    )
    assert omp_spec.command[omp_spec.command.index("--session-dir") + 1] == str(omp_session_dir)
    assert "--resume" in omp_spec.command
    assert omp_spec.command[omp_spec.command.index("--resume") + 1] == "omp-native-id"
    assert omp_session_dir.is_dir()


def test_pi_and_omp_withhold_resume_flags_without_stored_native_state(
    tmp_path: Path, monkeypatch
) -> None:
    """A shared record without native state for the agent starts a fresh thread."""
    native_dir = tmp_path / "native"
    (native_dir / "pi-sessions" / "empty-subdir").mkdir(parents=True)
    (native_dir / "pi-sessions" / ".session.jsonl.lock").write_text("")
    monkeypatch.setattr(agent_pi, "get_agent_dir", lambda: tmp_path / "pi-agent")
    pi_spec = agent_pi.build_launch_spec(
        "/pi", _cfg(), None, False, str(tmp_path), session_dir=str(native_dir), resume_session=True
    )
    assert pi_spec.command[pi_spec.command.index("--session-dir") + 1] == str(
        native_dir / "pi-sessions"
    )
    assert "--continue" not in pi_spec.command

    omp_agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: omp_agent_dir)
    omp_spec = agent_omp.build_launch_spec(
        "/omp",
        _cfg(),
        None,
        False,
        str(tmp_path),
        session_dir=str(native_dir),
        resume_session=True,
        native_session_id=None,
    )
    assert omp_spec.command[omp_spec.command.index("--session-dir") + 1] == str(
        native_dir / "omp-sessions"
    )
    assert "--resume" not in omp_spec.command

    stale_spec = agent_omp.build_launch_spec(
        "/omp",
        _cfg(),
        None,
        False,
        str(tmp_path),
        session_dir=str(native_dir),
        resume_session=True,
        native_session_id="removed-session-id",
    )
    assert "--resume" not in stale_spec.command


def test_omp_starts_fresh_and_recovers_when_cached_session_was_removed(
    tmp_path: Path, monkeypatch
) -> None:
    """Missing cached OMP sessions warn, omit --resume, and record the new session ID."""
    native_dir = tmp_path / "native"
    omp_agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: omp_agent_dir)
    session_record: dict = {"native_session_id": "01a24d03-1293-7642-bdff-ba037abe2591"}

    def finish_fresh_session(spec, capture_stdout=False):
        assert "--resume" not in spec.command
        session_dir = Path(spec.command[spec.command.index("--session-dir") + 1])
        (session_dir / "2026-12-09T14-00-00Z_new-omp-id.jsonl").write_text(
            '{"type":"session","id":"new-omp-id"}\n'
        )
        return None

    with (
        patch.object(agent_omp, "run_launch_spec", side_effect=finish_fresh_session),
        patch.object(agent_omp.utils, "warn") as warn,
    ):
        agent_omp.start(
            "/omp",
            _cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            resume_session=True,
            native_session_id=session_record["native_session_id"],
            session_record=session_record,
        )

    warn.assert_called_once()
    assert "01a24d03-1293-7642-bdff-ba037abe2591" in warn.call_args.args[0]
    assert "starting a new OMP session" in warn.call_args.args[0]
    assert session_record["native_session_id"] == "new-omp-id"


def test_omp_clears_stale_native_session_id_if_fallback_exits_without_session(
    tmp_path: Path, monkeypatch
) -> None:
    """A stale OMP native_session_id is cleared even when the fallback run fails early."""
    native_dir = tmp_path / "native"
    omp_agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: omp_agent_dir)
    session_record: dict = {"native_session_id": "stale-omp-id"}

    with (
        patch.object(agent_omp, "run_launch_spec", side_effect=RuntimeError("interrupted")),
        patch.object(agent_omp.utils, "warn"),
        pytest.raises(RuntimeError, match="interrupted"),
    ):
        agent_omp.start(
            "/omp",
            _cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            resume_session=True,
            native_session_id="stale-omp-id",
            session_record=session_record,
        )

    assert session_record["native_session_id"] is None


def test_omp_falls_back_to_surviving_cached_session_when_recorded_id_missing(
    tmp_path: Path, monkeypatch
) -> None:
    """When the recorded OMP session is gone but another survives, resume the surviving one."""
    native_dir = tmp_path / "native"
    omp_session_dir = native_dir / "omp-sessions"
    omp_session_dir.mkdir(parents=True)
    (omp_session_dir / "2026-12-09T14-00-00Z_surviving-id.jsonl").write_text(
        '{"type":"session","id":"surviving-id"}\n'
    )
    omp_agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: omp_agent_dir)
    session_record: dict = {"native_session_id": "deleted-id"}

    with (
        patch.object(agent_omp, "run_launch_spec", return_value=None) as run,
        patch.object(agent_omp.utils, "warn") as warn,
    ):
        agent_omp.start(
            "/omp",
            _cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            resume_session=True,
            native_session_id="deleted-id",
            session_record=session_record,
        )

    command = run.call_args.args[0].command
    assert command[command.index("--resume") + 1] == "surviving-id"
    assert session_record["native_session_id"] == "surviving-id"
    warn.assert_called_once()
    assert "deleted-id" in warn.call_args.args[0]
    assert "surviving-id" in warn.call_args.args[0]


def test_omp_ignores_sidecar_and_orphaned_artifact_jsonl_files(tmp_path: Path) -> None:
    """Sidecar changes.jsonl, subagent artifacts, and lockfiles are never treated as sessions."""
    omp_session_dir = tmp_path / "omp-sessions"
    main_stem = "2026-12-09T13-09-07-667Z_main-session-id"
    main_file = omp_session_dir / f"{main_stem}.jsonl"
    artifact_dir = omp_session_dir / main_stem
    orphaned_artifact_dir = omp_session_dir / "2026-12-08T10-00-00-000Z_deleted-session-id"
    artifact_dir.mkdir(parents=True)
    orphaned_artifact_dir.mkdir(parents=True)
    main_file.write_text('{"type":"session","id":"main-session-id"}\n')
    os.utime(main_file, (1_700_000_000, 1_700_000_000))

    # Write newer non-session files that must be ignored.
    changes_file = artifact_dir / "changes.jsonl"
    subagent_file = artifact_dir / "Run_Subagent.jsonl"
    orphan_subagent_file = orphaned_artifact_dir / "Run_Orphan.jsonl"
    hidden_file = omp_session_dir / ".2026-12-09T13-09-07-667Z_hidden-id.jsonl"
    for extra in (changes_file, subagent_file, orphan_subagent_file, hidden_file):
        extra.write_text("{}\n")
        os.utime(extra, (1_800_000_000, 1_800_000_000))

    assert agent_omp._latest_native_session_id(omp_session_dir) == "main-session-id"
    assert agent_omp._has_native_session(omp_session_dir, "main-session-id") is True
    assert agent_omp._has_native_session(omp_session_dir, "Subagent") is False
    assert agent_omp._has_native_session(omp_session_dir, "Orphan") is False
    assert agent_omp._has_native_session(omp_session_dir, "hidden-id") is False
    assert agent_omp._has_native_session(omp_session_dir, "deleted-session-id") is False


def test_omp_artifact_detection_preserves_dots_in_directory_names(tmp_path: Path) -> None:
    """Dotted directory names are matched literally rather than rewritten with with_suffix."""
    omp_session_dir = tmp_path / "omp-sessions"

    # Dotted session stem whose sidecar directory matches `<name>.jsonl`, not `<before-dot>.jsonl`.
    dotted_stem = "v1.2_dotted-session-id"
    dotted_file = omp_session_dir / f"{dotted_stem}.jsonl"
    dotted_artifact_dir = omp_session_dir / dotted_stem
    dotted_artifact_dir.mkdir(parents=True)
    dotted_file.write_text('{"type":"session","id":"dotted-session-id"}\n')
    dotted_subagent = dotted_artifact_dir / "Run_DottedSubagent.jsonl"
    dotted_subagent.write_text("{}\n")
    os.utime(dotted_file, (1_700_000_000, 1_700_000_000))
    os.utime(dotted_subagent, (1_800_000_000, 1_800_000_000))

    # Dotted bucket directory alongside an unrelated `project.jsonl` must still be scanned.
    (omp_session_dir / "project.jsonl").write_text("{}\n")
    dotted_bucket = omp_session_dir / "project.v1"
    dotted_bucket.mkdir(parents=True)
    bucket_session = dotted_bucket / "2026-12-09T14-00-00.500Z_bucket-session-id.jsonl"
    bucket_session.write_text('{"type":"session","id":"bucket-session-id"}\n')
    os.utime(bucket_session, (1_750_000_000, 1_750_000_000))

    assert agent_omp._has_native_session(omp_session_dir, "dotted-session-id") is True
    assert agent_omp._has_native_session(omp_session_dir, "DottedSubagent") is False
    assert agent_omp._has_native_session(omp_session_dir, "bucket-session-id") is True
    assert agent_omp._latest_native_session_id(omp_session_dir) == "bucket-session-id"


def test_omp_captures_native_session_id_after_interactive_exit(tmp_path: Path, monkeypatch) -> None:
    """The Arkai record keeps OMP's generated ID for an exact later resume."""
    native_dir = tmp_path / "native"
    omp_agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: omp_agent_dir)
    session_record: dict = {}

    def finish_session(spec, capture_stdout=False):
        session_dir = Path(spec.command[spec.command.index("--session-dir") + 1])
        bucket = session_dir / "project"
        bucket.mkdir(parents=True)
        (bucket / "2026-10-22T00-00-00_omp-native-id.jsonl").write_text(
            '{"type":"session","id":"omp-native-id"}\n'
        )
        return None

    with patch.object(agent_omp, "run_launch_spec", side_effect=finish_session):
        agent_omp.start(
            "/omp",
            _cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            session_record=session_record,
        )

    assert session_record["native_session_id"] == "omp-native-id"

    with patch.object(agent_omp, "run_launch_spec", return_value=None) as run:
        agent_omp.start(
            "/omp",
            _cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            resume_session=True,
            session_record=session_record,
        )

    resumed_command = run.call_args.args[0].command
    assert resumed_command[resumed_command.index("--resume") + 1] == "omp-native-id"


def _write_history(path: Path, marker: str) -> None:
    """Write marker bytes standing in for OMP's history database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(marker.encode())


def _history_marker(path: Path) -> str | None:
    """Return the marker bytes of a history stand-in, or None when absent."""
    try:
        return path.read_bytes().decode()
    except FileNotFoundError:
        return None


def test_omp_local_run_persists_prompt_history_in_session_record(
    tmp_path: Path, monkeypatch
) -> None:
    """Local runs seed the session's history and save live prompts back to it."""
    native_dir = tmp_path / "native"
    omp_agent_dir = tmp_path / "omp-agent"
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: omp_agent_dir)

    def run_and_write_prompt(spec, capture_stdout=False):
        live_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
        _write_history(live_dir / "history.db", "first-prompt-history")
        return None

    with patch.object(agent_omp, "run_launch_spec", side_effect=run_and_write_prompt):
        agent_omp.start("/omp", _cfg(), None, False, str(tmp_path), session_dir=str(native_dir))

    persisted = native_dir / "omp-history" / "history.db"
    assert _history_marker(persisted) == "first-prompt-history"
    assert stat.S_IMODE((native_dir / "omp-history").stat().st_mode) == 0o700

    # A later run in the same session restores the prompts into the live dir.
    def run_and_extend_prompt(spec, capture_stdout=False):
        live_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
        assert _history_marker(live_dir / "history.db") == "first-prompt-history"
        _write_history(live_dir / "history.db", "second-prompt-history")
        return None

    with patch.object(agent_omp, "run_launch_spec", side_effect=run_and_extend_prompt):
        agent_omp.start(
            "/omp",
            _cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            resume_session=True,
        )

    assert _history_marker(persisted) == "second-prompt-history"


def test_omp_custom_cloud_run_keeps_prompt_history_across_temp_dirs(
    tmp_path: Path, monkeypatch
) -> None:
    """Custom cloud runs persist history from the throwaway agent dir."""
    native_dir = tmp_path / "native"
    global_agent_dir = tmp_path / "global-agent"
    _write_history(global_agent_dir / "history.db", "stale-global-history")
    monkeypatch.setenv("OPENAI_GATEWAY_KEY", "gateway-secret")
    monkeypatch.setenv("TEAM_MODEL_KEY", "secret")
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: global_agent_dir)
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: tmp_path / "install")

    def run_and_write_prompt(spec, capture_stdout=False):
        live_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
        assert live_dir != global_agent_dir
        # The session record has no history yet, so the private copy of the
        # stale global history must not be inherited: only the prompt typed
        # during this run exists.
        assert _history_marker(live_dir / "history.db") is None
        _write_history(live_dir / "history.db", "session-history")
        return None

    with patch.object(agent_omp, "run_launch_spec", side_effect=run_and_write_prompt):
        agent_omp.start(
            "/omp",
            _custom_cloud_cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            cloud_services=["custom"],
        )

    persisted = native_dir / "omp-history" / "history.db"
    assert _history_marker(persisted) == "session-history"

    # The next run restores the session's prompts instead of the global stale
    # copy, and the previous private dir was removed after its history was
    # persisted.
    def run_and_check_seed(spec, capture_stdout=False):
        live_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
        assert _history_marker(live_dir / "history.db") == "session-history"
        return None

    with patch.object(agent_omp, "run_launch_spec", side_effect=run_and_check_seed):
        agent_omp.start(
            "/omp",
            _custom_cloud_cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            cloud_services=["custom"],
        )


def test_omp_openai_cloud_run_leaves_global_history_untouched(tmp_path: Path, monkeypatch) -> None:
    """OpenAI cloud runs keep omp's native global history behavior."""
    native_dir = tmp_path / "native"
    global_agent_dir = tmp_path / "global-agent"
    _write_history(global_agent_dir / "history.db", "global-history")
    monkeypatch.setattr(agent_omp, "get_global_agent_dir", lambda: global_agent_dir)
    monkeypatch.setattr(
        agent_omp.cloud_auth, "ensure_openai_api_key", lambda *args, **kwargs: "key"
    )

    def run_and_write_prompt(spec, capture_stdout=False):
        assert Path(spec.environment["PI_CODING_AGENT_DIR"]) == global_agent_dir
        return None

    with patch.object(agent_omp, "run_launch_spec", side_effect=run_and_write_prompt):
        agent_omp.start(
            "/omp",
            _cfg(),
            None,
            False,
            str(tmp_path),
            session_dir=str(native_dir),
            cloud_services=["openai"],
        )

    assert not (native_dir / "omp-history").exists()
    assert _history_marker(global_agent_dir / "history.db") == "global-history"


def test_other_agents_only_build_launch_specs() -> None:
    """Each agent module exposes configuration and command construction separately."""
    assert hasattr(agent_claude, "build_launch_spec")
    assert hasattr(agent_crush, "build_launch_spec")
    assert hasattr(agent_omp, "build_launch_spec")
