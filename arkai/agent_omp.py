"""oh-my-pi-specific paths, installation, configuration, and launch construction."""

import json
import os
import platform
import re
import shutil
import tempfile
from pathlib import Path

import yaml

from arkai import cloud_auth, config, utils
from arkai import cloud_provider as cloud_config_utils
from arkai.agent import AgentLaunchSpec, run_launch_spec

OMP_INSTALLER_URL = "https://omp.sh/install"
OMP_CONFIG_DIR = ".local/state/arkai/omp"
_MACOS_TEXT_CHECKING_SERVICE = "mul-xpc (Apple)_OpenStep"
_OMP_SESSION_STEM_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}T[^_]+_")
_OMP_BUNDLED_PROVIDERS = frozenset(
    """
    aihubmix alibaba-singapore alibaba-us anthropic atlascloud avian azure baseten
    bedrock bedrock-europe cerebras chutes cloudflare-ai-gateway cloudflare-workers-ai
    copilot coralbricks cortecs deepseek fireworks gemini github-copilot google
    google-vertex groq huggingface ionet kimi-coding meta minimax minimax-cn
    minimax-china moonshot moonshotai moonshotai-cn nebius neuralwatt nvidia ollama
    openai openai-codex opencode opencode-go opencode-zen openrouter pareto
    qwen-token-plan qiniucloud radius scaleway synthetic together
    vercel-ai-gateway xai xiaomi zai zai-coding-cn zhipu zhipu-coding
    """.split()
)


def _omp_runtime_provider_id(provider_id: str) -> str:
    """Namespace a custom provider ID that collides with an OMP built-in."""
    if provider_id in _OMP_BUNDLED_PROVIDERS:
        return f"arkai-{provider_id}"
    return provider_id


def _omp_spelling_settings(text_checking: bool) -> dict:
    """Build matching OMP typo detection and autocomplete settings."""
    return {"typoDetection": text_checking, "autocomplete": text_checking}


def _set_omp_text_checking(settings: dict, text_checking: bool) -> None:
    """Set both spelling controls to the selected OMP text-checking value."""
    spelling = settings.get("spelling")
    if not isinstance(spelling, dict):
        spelling = {}
    spelling.update(_omp_spelling_settings(text_checking))
    settings["spelling"] = spelling


def _omp_text_checking_enabled(cfg: dict) -> bool:
    """Return the validated OMP text-checking setting, defaulting to enabled."""
    value = config.get_config_value(cfg, "agent.omp.text_checking", True)
    if not isinstance(value, bool):
        raise RuntimeError("agent.omp.text_checking must be a boolean")
    return value


def get_install_dir() -> Path:
    """Return the root directory for Arkai-managed OMP files."""
    return Path(os.path.expanduser("~/.local/state/arkai/omp"))


def get_core_dir() -> Path:
    """Return the directory containing Arkai's OMP executable."""
    return get_install_dir() / "bin"


def get_agent_dir() -> Path:
    """Return the directory containing OMP's Arkai-managed configuration and data."""
    return get_install_dir() / "agent"


def _write_launch_config_overlay(
    agent_dir: Path, skills_dirs: list[str], text_checking: bool
) -> Path:
    """Write a private one-shot OMP config for per-launch overrides.

    Carries the spelling settings and, when configured, ``skills.customDirectories``
    pointing at the user's skill directories.
    """
    overlay: dict = {"spelling": _omp_spelling_settings(text_checking)}
    if skills_dirs:
        overlay["skills"] = {"customDirectories": list(skills_dirs)}
    descriptor, filename = tempfile.mkstemp(
        prefix="arkai-omp-launch-", suffix=".yml", dir=agent_dir
    )
    overlay_path = Path(filename)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as overlay_file:
            os.fchmod(overlay_file.fileno(), 0o600)
            yaml.safe_dump(
                overlay,
                overlay_file,
                sort_keys=False,
            )
    except Exception:
        overlay_path.unlink(missing_ok=True)
        raise
    return overlay_path


def get_global_agent_dir() -> Path:
    """Return OMP's user-level agent directory, including its stored credentials."""
    configured_dir = os.environ.get("PI_CODING_AGENT_DIR")
    if configured_dir:
        return Path(configured_dir).expanduser().resolve()
    config_root = os.environ.get("PI_CONFIG_DIR") or ".omp"
    config_root_path = Path(config_root).expanduser()
    if not config_root_path.is_absolute():
        config_root_path = Path.home() / config_root_path
    return (config_root_path / "agent").resolve()


def _write_project_mcp_config(workdir: str | None, port: int) -> Path | None:
    """Add a temporary project-level WTMCP entry without replacing user MCP config."""
    project_dir = Path(workdir or os.getcwd())
    candidates = [
        project_dir / ".omp" / "mcp.json",
        project_dir / ".omp" / ".mcp.json",
        project_dir / "mcp.json",
        project_dir / ".mcp.json",
    ]
    mcp_config = next((candidate for candidate in candidates if not candidate.exists()), None)
    if mcp_config is None:
        utils.warn("Skipping Arkai's WTMCP config; all OMP project MCP config paths already exist")
        return None
    mcp_config.parent.mkdir(parents=True, exist_ok=True)
    mcp_config.write_text(
        json.dumps(
            {"mcpServers": {"wtmcp": {"type": "http", "url": f"http://127.0.0.1:{port}/mcp"}}},
            indent=2,
        )
    )
    return mcp_config


def get_agent_path(cfg: dict) -> str:
    """Resolve OMP's configured executable or Arkai-managed default."""
    configured_path = config.get_config_value(cfg, "agent.path")
    agent_path = configured_path or str(get_core_dir() / "omp")
    return utils.resolve_binary(agent_path)


def _prepare_agent_dir(cfg: dict, wtmcp_port: int | None, text_checking: bool) -> Path:
    """Write OMP's Arkai-local model and optional MCP configuration."""
    from arkai.agent import _get_agent_model_id, _get_model_name

    agent_dir = get_agent_dir()
    agent_dir.mkdir(parents=True, exist_ok=True)

    inference_port = config.get_config_value(cfg, "inference.port", 8081)
    model_id = _get_agent_model_id(cfg)
    model_name = _get_model_name(cfg)
    context_size = config.get_config_value(cfg, "inference.context_size", 65536)

    models = {
        "providers": {
            "local-llm": {
                "baseUrl": f"http://127.0.0.1:{inference_port}/v1",
                "api": "openai-completions",
                "apiKey": "local",
                "models": [
                    {
                        "id": model_id,
                        "name": model_name,
                        "reasoning": False,
                        "contextWindow": context_size,
                        "maxTokens": min(8192, context_size),
                        "compat": {
                            "supportsDeveloperRole": False,
                            "supportsReasoningEffort": False,
                        },
                    }
                ],
            }
        }
    }
    settings = {
        "modelRoles": {"default": f"local-llm/{model_id}"},
        "startup": {"quiet": True, "setupWizard": False},
        "spelling": _omp_spelling_settings(text_checking),
    }

    utils.save_yaml(str(agent_dir / "models.yml"), models)
    utils.save_yaml(str(agent_dir / "config.yml"), settings)

    mcp_config = agent_dir / "mcp.json"
    if wtmcp_port is not None:
        mcp_config.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "wtmcp": {
                            "type": "http",
                            "url": f"http://127.0.0.1:{wtmcp_port}/mcp",
                        }
                    }
                },
                indent=2,
            )
        )
    else:
        mcp_config.unlink(missing_ok=True)

    return agent_dir


def _merge_custom_providers(
    agent_dir: Path,
    custom_cloud_config: dict,
    selected_provider_id: str,
    selected_model: str,
    custom_api_environment: dict[str, str] | None = None,
) -> None:
    """Merge all user-configured providers into OMP's model catalog."""
    paths = [agent_dir / "models.yml", agent_dir / "models.yaml"]
    models_path = next((path for path in paths if path.exists()), paths[0])
    try:
        models = (utils.load_yaml(str(models_path)) or {}) if models_path.exists() else {}
    except Exception as error:
        raise RuntimeError(f"Could not read OMP model configuration: {models_path}") from error
    if not isinstance(models, dict):
        raise RuntimeError(f"OMP model configuration must contain a mapping: {models_path}")
    providers = models.setdefault("providers", {})
    if not isinstance(providers, dict):
        raise RuntimeError(f"Invalid providers section in OMP model configuration: {models_path}")
    for provider_id, provider in custom_cloud_config["providers"].items():
        provider_config = providers.setdefault(provider_id, {})
        if not isinstance(provider_config, dict):
            raise RuntimeError(f"Invalid custom provider configuration in {models_path}")
        provider_config["baseUrl"] = provider["base_url"]
        provider_config["api"] = provider["protocol"]
        if provider["protocol"] == "anthropic-messages" and provider.get(
            "api_key_environment_name"
        ):
            # OMP's Anthropic client authenticates Claude-Code style with an
            # `Authorization: Bearer` header; Anthropic-compatible gateways
            # that require `X-Api-Key` reject it. Header values resolve as
            # environment variable names (not `$VAR` templates), so the bare
            # name keeps the secret out of models.yml while OMP interpolates
            # it from the launch environment.
            provider_config.setdefault("headers", {})["X-Api-Key"] = provider[
                "api_key_environment_name"
            ]
        if provider["protocol"] == "openai-completions":
            # OMP inherits model metadata from its bundled catalog by ID and
            # resolves wire compat per provider; a gateway model that matches
            # a bundled ID would send `reasoning_effort` with tools, which
            # chat-completions gateways commonly reject. Suppress the effort
            # parameter for the whole custom provider.
            compat = provider_config.setdefault("compat", {})
            compat.setdefault("supportsReasoningEffort", False)
            compat.setdefault("omitReasoningEffort", True)
        provider_models = provider_config.setdefault("models", [])
        if not isinstance(provider_models, list):
            raise RuntimeError(f"Invalid model list for provider {provider_id} in {models_path}")
        selected_id = selected_model if provider_id == selected_provider_id else None
        configured = {
            model.get("id"): model for model in provider_models if isinstance(model, dict)
        }
        provider_catalog = cloud_config_utils.custom_cloud_models(provider)
        if not provider_catalog:
            # OMP's picker only offers models present in its catalog. With no
            # model list configured, populate it from the provider's /models
            # listing; Anthropic Messages gateways get the Claude catalog
            # merged in as well because their listing rarely names them.
            api_key = (custom_api_environment or {}).get(
                provider.get("api_key_environment_name") or ""
            )
            if provider["protocol"] == "anthropic-messages":
                provider_catalog = cloud_config_utils.discover_anthropic_provider_models(
                    provider, api_key
                )
            else:
                provider_catalog = (
                    cloud_config_utils.discover_provider_models(provider, api_key) or []
                )
        if (
            selected_id
            and provider_catalog
            and selected_id not in {model["id"] for model in provider_catalog}
        ):
            provider_catalog = provider_catalog + [{"id": selected_id, "name": selected_id}]
        for model in provider_catalog:
            model_protocol = cloud_config_utils.custom_cloud_model_protocol(provider, model)
            model_entry: dict = {
                "id": model["id"],
                "name": model.get("name", model["id"]),
                "api": model_protocol,
                "reasoning": model.get("reasoning", False),
                "contextWindow": model.get(
                    "context_window", cloud_config_utils.DEFAULT_CUSTOM_CLOUD_CONTEXT_WINDOW
                ),
                "maxTokens": model.get("max_output_tokens", 8192),
                "compat": {"supportsDeveloperRole": model.get("supports_developer_role", False)},
            }
            # A model that does not reason carries no thinking config at all
            # (OMP's schema rejects both null and {enabled: false}); the
            # explicit reasoning: false replaces any inherited thinking
            # metadata from a bundled model with the same ID.
            if model["id"] in configured:
                configured[model["id"]].update(model_entry)
            else:
                provider_models.append(model_entry)

    descriptor, filename = tempfile.mkstemp(prefix="arkai-custom-models-", dir=agent_dir)
    temporary_path = Path(filename)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as models_file:
            yaml.safe_dump(models, models_file, sort_keys=False)
        os.replace(temporary_path, models_path)
        models_path.chmod(0o600)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _set_custom_default_model(agent_dir: Path, model_reference: str, text_checking: bool) -> None:
    """Set OMP's startup role without restricting the interactive provider picker."""
    config_path = agent_dir / "config.yml"
    try:
        settings = (utils.load_yaml(str(config_path)) or {}) if config_path.exists() else {}
    except Exception as error:
        raise RuntimeError(f"Could not read OMP configuration: {config_path}") from error
    if not isinstance(settings, dict):
        raise RuntimeError(f"OMP configuration must contain a mapping: {config_path}")
    _set_omp_text_checking(settings, text_checking)
    model_roles = settings.setdefault("modelRoles", {})
    if not isinstance(model_roles, dict):
        raise RuntimeError(f"OMP modelRoles must contain a mapping: {config_path}")
    model_roles["default"] = model_reference

    descriptor, filename = tempfile.mkstemp(prefix="arkai-custom-config-", dir=agent_dir)
    temporary_path = Path(filename)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as config_file:
            yaml.safe_dump(settings, config_file, sort_keys=False)
        os.replace(temporary_path, config_path)
        config_path.chmod(0o600)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def build_launch_spec(
    agent_path: str,
    cfg: dict,
    wtmcp_port: int | None,
    use_sandbox: bool,
    workdir: str | None,
    sandbox_profile: str | None = None,
    cli_volumes: list | None = None,
    cli_environment: dict | None = None,
    prompt: str | None = None,
    cloud_services: list[str] | None = None,
    cloud_model: str | None = None,
    session_dir: str | None = None,
    resume_session: bool = False,
    native_session_id: str | None = None,
    cloud_config: dict | None = None,
    cloud_api_environment: dict[str, str] | None = None,
) -> AgentLaunchSpec:
    """Create OMP configuration and return its process launch specification."""
    from arkai.agent import _build_sandbox_cmd, _sandbox_env_binary

    text_checking = _omp_text_checking_enabled(cfg)
    cloud_services = list(dict.fromkeys(service.lower() for service in cloud_services or []))
    is_cloud = bool(cloud_services)
    from arkai.agent import _cloud_provider

    cloud_provider = _cloud_provider(cloud_services)
    custom_cloud_config = None
    selected_custom_model = None
    selected_provider_id = None
    selected_custom_model_reference = None
    custom_api_environment: dict[str, str] = {}
    if cloud_provider == "custom":
        source_config = cloud_config or cloud_config_utils.prepare_custom_cloud_config(cfg)
        assert source_config is not None
        # OMP merges models.yml providers with its bundled catalog by provider
        # ID. A custom provider that reuses a bundled ID (e.g. "anthropic")
        # would also offer OMP's built-in models, whose IDs the gateway does
        # not route. Namespace colliding IDs so only the gateway's models are
        # offered.
        remapped_providers: dict[str, dict] = {
            _omp_runtime_provider_id(provider_id): dict(
                provider, provider_id=_omp_runtime_provider_id(provider_id)
            )
            for provider_id, provider in source_config["providers"].items()
        }
        custom_cloud_config: dict | None = {
            "default_provider": _omp_runtime_provider_id(source_config["default_provider"]),
            "providers": remapped_providers,
        }
        selected_custom_model_reference = cloud_config_utils.select_custom_cloud_model(
            source_config, cloud_model
        )
        selected_provider, selected_custom_model = cloud_config_utils.custom_cloud_model_provider(
            source_config, selected_custom_model_reference
        )
        selected_provider_id = _omp_runtime_provider_id(selected_provider["provider_id"])
        assert isinstance(selected_provider_id, str)
        selected_custom_model_reference = (
            f"{selected_provider_id}/{selected_custom_model}"
            if selected_custom_model
            else selected_provider_id
        )
        custom_api_environment = (
            dict(cloud_api_environment)
            if cloud_api_environment is not None
            else cloud_config_utils.custom_cloud_environment(source_config)
        )
    custom_agent_volumes: list[str] = []
    native_session_dir = Path(session_dir) / "omp-sessions" if session_dir else None
    if native_session_dir is not None:
        native_session_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        native_session_dir.chmod(0o700)
    if is_cloud:
        if cloud_provider == "custom":
            assert selected_custom_model is not None
            assert custom_cloud_config is not None
            agent_dir, custom_agent_volumes = cloud_config_utils.create_private_agent_dir(
                get_global_agent_dir(),
                get_install_dir(),
                "arkai-omp-custom-",
                excluded_entries={"agent.db", "auth.json", "models.yml", "models.yaml"},
            )
            try:
                for provider in custom_cloud_config["providers"].values():
                    cloud_auth.ensure_custom_api_key(
                        "omp",
                        agent_dir,
                        provider["provider_id"],
                        cloud_config_utils.custom_cloud_resolved_api_key(
                            provider, custom_api_environment
                        ),
                    )
                assert selected_provider_id is not None
                _merge_custom_providers(
                    agent_dir,
                    custom_cloud_config,
                    selected_provider_id,
                    selected_custom_model,
                    custom_api_environment,
                )
                assert selected_custom_model_reference is not None
                _set_custom_default_model(agent_dir, selected_custom_model_reference, text_checking)
            except Exception:
                shutil.rmtree(agent_dir, ignore_errors=True)
                raise
        else:
            agent_dir = get_global_agent_dir()
            agent_dir.mkdir(parents=True, exist_ok=True)
        cleanup_paths = [agent_dir] if cloud_provider == "custom" else []
        try:
            mcp_config = _write_project_mcp_config(workdir, wtmcp_port) if wtmcp_port else None
        except Exception:
            for path in cleanup_paths:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            raise
        if mcp_config is not None:
            cleanup_paths.append(mcp_config)
    else:
        agent_dir = _prepare_agent_dir(cfg, wtmcp_port, text_checking)
        mcp_config = None
        cleanup_paths = []

    try:
        spelling_config = _write_launch_config_overlay(
            agent_dir, config.get_skills_directories(cfg), text_checking
        )
    except Exception:
        for path in cleanup_paths:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        raise
    cleanup_paths.append(spelling_config)

    environment = os.environ.copy()
    if cloud_provider == "custom" and custom_cloud_config is not None:
        for native_key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            if native_key not in custom_api_environment:
                environment.pop(native_key, None)
        environment.update(custom_api_environment)
    if not is_cloud:
        environment["PI_CONFIG_DIR"] = OMP_CONFIG_DIR
        environment["PI_CODING_AGENT_DIR"] = str(agent_dir)
    else:
        environment["PI_CODING_AGENT_DIR"] = str(agent_dir)
    environment["OMP_SKIP_SETUP"] = "1"

    command: list[str]
    if use_sandbox:
        resolved_agent_path = str(Path(agent_path).resolve())
        binary_dir = str(Path(resolved_agent_path).parent)
        volumes = list(cli_volumes or [])
        volumes.extend(custom_agent_volumes)
        if native_session_dir is not None:
            volumes.append(str(native_session_dir))
        binary_volume = f"{binary_dir}:ro"
        if binary_volume not in volumes:
            volumes.append(binary_volume)
        sandbox_environment = dict(cli_environment or {})
        sandbox_environment["PI_CODING_AGENT_DIR"] = str(agent_dir)
        sandbox_environment["OMP_SKIP_SETUP"] = "1"
        if cloud_provider == "custom" and custom_cloud_config is not None:
            for native_key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
                if native_key not in custom_api_environment:
                    sandbox_environment.pop(native_key, None)
            sandbox_environment.update(custom_api_environment)
        if cloud_provider == "vertex":
            volumes, sandbox_environment = cloud_auth.vertex_sandbox_settings(
                volumes, sandbox_environment
            )
        if is_cloud and "PI_CONFIG_DIR" in os.environ:
            sandbox_environment["PI_CONFIG_DIR"] = os.environ["PI_CONFIG_DIR"]
        try:
            sandbox_prefix = _build_sandbox_cmd(
                cfg,
                workdir,
                str(agent_dir),
                wtmcp_port,
                sandbox_profile,
                volumes,
                sandbox_environment,
                tty=prompt is None,
                allow_network=False,
                allow_inference=not is_cloud,
                allow_xpc_services=(
                    [_MACOS_TEXT_CHECKING_SERVICE]
                    if prompt is None and platform.system() == "Darwin" and text_checking
                    else []
                ),
                extra_hosts=(
                    list(
                        dict.fromkeys(
                            provider["host"]
                            for provider in custom_cloud_config["providers"].values()
                        )
                    )
                    if cloud_provider == "custom"
                    and custom_cloud_config is not None
                    and platform.system() == "Linux"
                    else ["*.openai.com:443", "chatgpt.com:443", "*.chatgpt.com:443"]
                    if cloud_provider == "openai" and platform.system() == "Linux"
                    else [
                        "*-aiplatform.googleapis.com:443",
                        "aiplatform.googleapis.com:443",
                        "oauth2.googleapis.com:443",
                    ]
                    if cloud_provider == "vertex" and platform.system() == "Linux"
                    else None
                ),
            )
        except Exception:
            for path in cleanup_paths:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            raise
        env_args = [_sandbox_env_binary()]
        if not is_cloud or "PI_CONFIG_DIR" in os.environ:
            config_root = OMP_CONFIG_DIR if not is_cloud else os.environ["PI_CONFIG_DIR"]
            env_args.append(f"PI_CONFIG_DIR={config_root}")
        env_args.extend(
            [
                f"PI_CODING_AGENT_DIR={agent_dir}",
                "OMP_SKIP_SETUP=1",
                resolved_agent_path,
            ]
        )
        command = sandbox_prefix + env_args
    else:
        command = [str(Path(agent_path).resolve())]

    if native_session_dir is not None:
        command.extend(["--session-dir", str(native_session_dir)])
        if (
            resume_session
            and native_session_id
            and _has_native_session(native_session_dir, native_session_id)
        ):
            command.extend(["--resume", native_session_id])
    command.append("--profile")
    command.append("default")
    command.extend(["--config", str(spelling_config)])
    if is_cloud:
        if cloud_provider == "custom":
            assert selected_provider_id is not None
            provider_name = selected_provider_id
        elif cloud_provider == "vertex":
            provider_name = "google-vertex"
        else:
            provider_name = "openai"
        if cloud_provider != "custom" or prompt is not None:
            command.extend(["--provider", provider_name])
            selected_cloud_model = selected_custom_model or cloud_model
            if selected_cloud_model is not None:
                command.extend(["--model", selected_cloud_model])
    else:
        from arkai.agent import _get_agent_model_id

        command.extend(["--model", f"local-llm/{_get_agent_model_id(cfg)}"])
    if prompt is not None:
        command.extend(["-p", "--no-session", "--mode", "text", prompt])

    return AgentLaunchSpec(command, environment, cleanup_paths, working_directory=workdir)


def _is_session_artifact(path: Path, session_dir: Path) -> bool:
    """Return whether a file lives inside an OMP session's sidecar artifact directory."""
    parent = path.parent
    while parent != session_dir and parent != parent.parent:
        if parent.with_name(f"{parent.name}.jsonl").is_file() or _OMP_SESSION_STEM_PREFIX.match(
            parent.name
        ):
            return True
        parent = parent.parent
    return False


def _stored_native_sessions(session_dir: Path) -> list[tuple[Path, str]]:
    """Return ``(path, session_id)`` pairs for OMP sessions stored in ``session_dir``."""
    sessions: list[tuple[Path, str]] = []
    try:
        candidates = list(session_dir.rglob("*.jsonl"))
    except OSError:
        return sessions
    for path in candidates:
        if not path.is_file() or path.name.startswith("."):
            continue
        if _is_session_artifact(path, session_dir):
            continue
        prefix, separator, session_id = path.stem.rpartition("_")
        if prefix and separator and session_id:
            sessions.append((path, session_id))
    return sessions


def _has_native_session(session_dir: Path, native_session_id: str) -> bool:
    """Return whether ``native_session_id`` has a stored session file in ``session_dir``."""
    return any(
        session_id == native_session_id for _, session_id in _stored_native_sessions(session_dir)
    )


def _latest_native_session_id(session_dir: Path) -> str | None:
    """Return the newest OMP session ID stored in an Arkai-isolated directory."""
    sessions = _stored_native_sessions(session_dir)
    if not sessions:
        return None
    try:
        _, session_id = max(sessions, key=lambda item: item[0].stat().st_mtime_ns)
    except OSError:
        return None
    return session_id


def _session_history_dir(session_dir: str | None) -> Path | None:
    """Return the session-scoped directory holding OMP's persisted history."""
    if not session_dir:
        return None
    return Path(session_dir) / "omp-history"


def _seed_agent_history(agent_dir: Path, history_dir: Path) -> None:
    """Make the agent dir's prompt history mirror the session record.

    A session with persisted history restores it; a session without any
    (including a new record) starts from an empty history instead of
    inheriting whatever the agent dir currently holds.
    """
    persisted = history_dir / "history.db"
    if not persisted.is_file():
        for suffix in ("", "-wal", "-shm"):
            live = agent_dir / f"history.db{suffix}"
            try:
                live.unlink()
            except FileNotFoundError:
                pass
        return
    for suffix in ("", "-wal", "-shm"):
        source = persisted.with_name(persisted.name + suffix)
        if source.is_file():
            shutil.copy2(source, agent_dir / source.name)


def _persist_agent_history(agent_dir: Path, history_dir: Path) -> None:
    """Copy the live prompt history into the session record after a run."""
    history_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    history_dir.chmod(0o700)
    live = agent_dir / "history.db"
    if not live.is_file():
        return
    for suffix in ("-wal", "-shm"):
        stale = history_dir / f"history.db{suffix}"
        try:
            stale.unlink()
        except FileNotFoundError:
            pass
    shutil.copy2(live, history_dir / "history.db")
    for suffix in ("-wal", "-shm"):
        sidecar = agent_dir / f"history.db{suffix}"
        if sidecar.is_file():
            shutil.copy2(sidecar, history_dir / sidecar.name)


def start(
    agent_path: str,
    cfg: dict,
    wtmcp_port: int | None,
    use_sandbox: bool,
    workdir: str | None,
    sandbox_profile: str | None = None,
    cli_volumes: list | None = None,
    cli_environment: dict | None = None,
    prompt: str | None = None,
    capture_stdout: bool = False,
    cloud_services: list[str] | None = None,
    cloud_model: str | None = None,
    session_dir: str | None = None,
    resume_session: bool = False,
    native_session_id: str | None = None,
    session_record: dict | None = None,
    cloud_config: dict | None = None,
    cloud_api_environment: dict[str, str] | None = None,
) -> str | None:
    """Build and run OMP's launch specification."""
    if cloud_services and any(service.lower() == "openai" for service in cloud_services):
        cloud_auth.ensure_openai_api_key("omp", get_global_agent_dir(), agent_path)
    native_session_dir = Path(session_dir) / "omp-sessions" if session_dir else None
    if native_session_dir is not None:
        native_session_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        native_session_dir.chmod(0o700)
        if resume_session:
            if native_session_id and not _has_native_session(native_session_dir, native_session_id):
                fallback_id = _latest_native_session_id(native_session_dir)
                if fallback_id:
                    utils.warn(
                        f"Cached OMP session '{native_session_id}' was not found; "
                        f"resuming '{fallback_id}' instead."
                    )
                else:
                    utils.warn(
                        f"Cached OMP session '{native_session_id}' was not found; "
                        "starting a new OMP session."
                    )
                native_session_id = fallback_id
                if session_record is not None:
                    session_record["native_session_id"] = native_session_id
            elif not native_session_id:
                native_session_id = _latest_native_session_id(native_session_dir)
                if native_session_id and session_record is not None:
                    session_record["native_session_id"] = native_session_id
    resumed_native = bool(resume_session and native_session_dir is not None and native_session_id)
    from arkai.agent import _cloud_provider

    provider = _cloud_provider(cloud_services)
    history_dir = _session_history_dir(session_dir)
    # OMP keeps prompt history in the agent dir. Custom cloud runs stage a
    # temporary copy of the user's global dir and delete it after the run,
    # which would reset history to that copy on every launch; local runs use
    # Arkai's persistent dir shared by all sessions. In both cases the
    # session's recorded history is restored before launch and saved back
    # after it, so prompt history follows the Arkai session. OpenAI and
    # Vertex runs use the user's own global agent dir and keep omp's native
    # behavior.
    scoped_history = history_dir is not None and provider in (None, "custom")
    spec = build_launch_spec(
        agent_path,
        cfg,
        wtmcp_port,
        use_sandbox,
        workdir,
        sandbox_profile,
        cli_volumes,
        cli_environment,
        prompt,
        cloud_services,
        cloud_model,
        session_dir,
        resumed_native,
        native_session_id,
        cloud_config,
        cloud_api_environment,
    )
    agent_dir = Path(spec.environment["PI_CODING_AGENT_DIR"])
    if scoped_history:
        _seed_agent_history(agent_dir, history_dir)
        # Keep the run's cleanup from deleting the private agent dir before
        # its history has been persisted.
        spec.cleanup_paths = [path for path in spec.cleanup_paths if path != agent_dir]
    try:
        result = run_launch_spec(spec, capture_stdout)
    finally:
        if scoped_history:
            _persist_agent_history(agent_dir, history_dir)
            if provider == "custom":
                shutil.rmtree(agent_dir, ignore_errors=True)
        if native_session_dir is not None and session_record is not None:
            if not resumed_native or (
                native_session_id and not _has_native_session(native_session_dir, native_session_id)
            ):
                captured_id = _latest_native_session_id(native_session_dir)
                if captured_id is not None:
                    session_record["native_session_id"] = captured_id
                elif "native_session_id" in session_record:
                    session_record["native_session_id"] = None
    return result


def install() -> None:
    """Compatibility wrapper; use ``arkai tools install omp`` instead."""
    from arkai import tools

    utils.warn("agent_omp.install() is deprecated; use 'arkai tools install omp'.")
    tools.cmd_tools_install("omp")
