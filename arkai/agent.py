"""Agent and prompt execution."""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from arkai import agent_session, cloud_provider, config, inference, utils


def exec_cmd(args: argparse.Namespace | None = None) -> None:
    """Select 'agent' command to execute."""
    agent_env = (
        {k: v for e in getattr(args, "environment", None) or [] for k, _, v in [e.partition("=")]}
        if getattr(args, "environment", None)
        else None
    )
    match args.agent_cmd:  # ty: ignore[missing-union-attribute]
        case "start":
            if args.list_session:  # ty: ignore[missing-union-attribute]
                cmd_agent_list_sessions(args.agent, args.cwd)  # ty: ignore[missing-union-attribute]
                return
            cmd_agent(
                args.agent,  # ty: ignore[missing-union-attribute]
                args.model,  # ty: ignore[missing-union-attribute]
                args.no_inference,  # ty: ignore[missing-union-attribute]
                args.no_mcp,  # ty: ignore[missing-union-attribute]
                args.no_sandbox,  # ty: ignore[missing-union-attribute]
                args.cwd,  # ty: ignore[missing-union-attribute]
                args.sandbox,  # ty: ignore[missing-union-attribute]
                args.volumes,  # ty: ignore[missing-union-attribute]
                agent_env,
                args.port,  # ty: ignore[missing-union-attribute]
                args.backend,  # ty: ignore[missing-union-attribute]
                cloud_services=getattr(args, "cloud", None),
                local_inference=getattr(args, "local", False),
                force_sandbox=args.force_sandbox,  # ty: ignore[missing-union-attribute]
                session_name=args.session_name,  # ty: ignore[missing-union-attribute]
                reset_session=args.reset_session,  # ty: ignore[missing-union-attribute]
            )
        case "prompt":
            cmd_agent_prompt(
                args.prompt_text,  # ty: ignore[missing-union-attribute]
                args.agent,  # ty: ignore[missing-union-attribute]
                args.model,  # ty: ignore[missing-union-attribute]
                args.no_inference,  # ty: ignore[missing-union-attribute]
                args.no_mcp,  # ty: ignore[missing-union-attribute]
                args.no_sandbox,  # ty: ignore[missing-union-attribute]
                args.cwd,  # ty: ignore[missing-union-attribute]
                args.sandbox,  # ty: ignore[missing-union-attribute]
                args.volumes,  # ty: ignore[missing-union-attribute]
                agent_env,
                args.output,  # ty: ignore[missing-union-attribute]
                args.port,  # ty: ignore[missing-union-attribute]
                args.backend,  # ty: ignore[missing-union-attribute]
                cloud_services=getattr(args, "cloud", None),
                local_inference=getattr(args, "local", False),
                force_sandbox=args.force_sandbox,  # ty: ignore[missing-union-attribute]
            )
        case "install":
            cmd_agent_install(args.agent_name)  # ty: ignore[missing-union-attribute]


def _add_agent_common_args(parser: argparse.ArgumentParser) -> None:
    """Add CLI arguments shared by agent start and agent prompt.

    Args:
        parser: The argparse subparser to add arguments to
    """
    parser.add_argument("-a", "--agent", help="Override agent")
    parser.add_argument("-m", "--model", help="Override model")
    parser.add_argument("--port", type=int, help="Use a separate inference server port")
    parser.add_argument(
        "-I",
        "--no-inference",
        action="store_true",
        help="Do not start inference engine server",
    )
    parser.add_argument("-M", "--no-mcp", action="store_true", help="Skip wtmcp initialization")
    sandbox_mode = parser.add_mutually_exclusive_group()
    sandbox_mode.add_argument("--no-sandbox", action="store_true", help="Skip arapuca sandbox")
    sandbox_mode.add_argument(
        "--force-sandbox",
        action="store_true",
        help="Require the arapuca sandbox even if the configuration disables it",
    )
    parser.add_argument(
        "-s",
        "--sandbox",
        metavar="PROFILE",
        help="Use specific sandbox profile for this run",
    )
    parser.add_argument(
        "-v",
        "--volume",
        action="append",
        dest="volumes",
        help="Mount a volume in the sandbox (format: /path or ~/path, optionally :ro)",
    )
    parser.add_argument(
        "-e",
        "--env",
        action="append",
        dest="environment",
        metavar="KEY=VALUE",
        help="Set an environment variable in the sandbox (KEY=VALUE). Can be used multiple times",
    )
    parser.add_argument(
        "--cwd",
        metavar="PATH",
        help="Override the directory mounted as cwd in the sandbox (defaults to os.getcwd())",
    )


def ingest_cli_options(subparsers: argparse._SubParsersAction) -> None:
    """Create command subparser.

    Args:
        parser: The argparse subparser to add arguments to
    """
    agent_parser = subparsers.add_parser("agent", help="Manage interactive agent")
    agent_subparsers = agent_parser.add_subparsers(dest="agent_cmd", required=True)
    agent_start_parser = agent_subparsers.add_parser("start", help="Start interactive agent")
    _add_agent_common_args(agent_start_parser)
    session_options = agent_start_parser.add_mutually_exclusive_group()
    session_options.add_argument(
        "--list-session",
        action="store_true",
        help="List Arkai-managed sessions and exit",
    )
    session_options.add_argument(
        "--session",
        nargs="?",
        const="",
        dest="session_name",
        metavar="NAME",
        help="Resume a session by name/ID, create it if NAME is new, or choose one if omitted",
    )
    session_options.add_argument(
        "-S",
        "--reset-session",
        action="store_true",
        help="Delete the directory's current session (including transcripts and prompt "
        "history) and start a new one",
    )
    agent_start_parser.add_argument(
        "--cloud",
        nargs="+",
        action="extend",
        type=str.lower,
        choices=config.CLOUD_SERVICES,
        metavar="SERVICE",
        help="Use a cloud AI provider instead of local inference",
    )
    agent_start_parser.add_argument(
        "--local",
        action="store_true",
        help="Force local inference, overriding agent.mode",
    )
    agent_start_parser.add_argument(
        "-b", "--backend", help="Override inference backend from config"
    )
    agent_prompt_parser = agent_subparsers.add_parser(
        "prompt", help="Run agent with a prompt non-interactively"
    )
    _add_agent_common_args(agent_prompt_parser)
    agent_prompt_parser.add_argument(
        "--cloud",
        nargs=1,
        action="extend",
        type=str.lower,
        choices=config.CLOUD_SERVICES,
        metavar="SERVICE",
        help="Use a cloud AI provider instead of local inference",
    )
    agent_prompt_parser.add_argument(
        "--local",
        action="store_true",
        help="Force local inference, overriding agent.mode",
    )
    agent_prompt_parser.add_argument(
        "-b", "--backend", help="Override inference backend from config"
    )
    agent_prompt_parser.add_argument(
        "-o", "--output", metavar="FILE", help="Write agent output to file instead of stdout"
    )
    agent_prompt_parser.add_argument(
        "prompt_text", nargs="*", help="Prompt text (reads from stdin if not provided)"
    )
    agent_install_parser = agent_subparsers.add_parser(
        "install",
        help="Deprecated alias for 'arkai tools install'",
    )
    agent_install_parser.add_argument(
        "agent_name",
        nargs="?",
        help="Agent to install (deprecated; use 'arkai tools install')",
    )


@dataclass
class AgentContext:
    """Shared state for agent infrastructure setup and teardown."""

    cfg: dict = field(default_factory=dict)
    agent_name: str = ""
    agent_path: str = ""
    use_mcp: bool = False
    use_sandbox: bool = False
    workdir: str | None = None
    wtmcp_port: int | None = None
    no_start_inference: bool = False
    sandbox_profile: str | None = None
    sandbox_volume: list | None = None
    sandbox_environment: dict | None = None
    cloud_services: list[str] = field(default_factory=list)
    cloud_model: str | None = None
    cloud_config: dict | None = None
    cloud_api_environment: dict[str, str] = field(default_factory=dict, repr=False)


@dataclass
class AgentLaunchSpec:
    """Command and resources prepared for one agent process."""

    command: list[str]
    environment: dict[str, str] = field(repr=False)
    cleanup_paths: list[Path] = field(default_factory=list)
    suppress_stderr_prefixes: tuple[str, ...] = ()
    working_directory: str | None = None


def _cloud_provider(cloud_services: list[str] | None) -> str | None:
    """Return the single selected cloud provider, if any."""
    providers = list(dict.fromkeys(service.lower() for service in cloud_services or []))
    if len(providers) > 1:
        raise RuntimeError("Only one --cloud provider can be selected at a time")
    if providers and providers[0] not in {"openai", "vertex", "custom"}:
        raise RuntimeError(f"Unsupported cloud service: {providers[0]}")
    return providers[0] if providers else None


def run_launch_spec(spec: AgentLaunchSpec, capture_stdout: bool = False) -> str | None:
    """Run an agent launch specification and clean up its temporary paths."""
    capture_stderr = capture_stdout and bool(spec.suppress_stderr_prefixes)
    try:
        # Arkai has already consumed prompt input; don't expose the caller's TTY to the agent.
        process = subprocess.Popen(
            spec.command,
            stdin=subprocess.DEVNULL if capture_stdout else sys.stdin,
            stdout=subprocess.PIPE if capture_stdout else None,
            stderr=subprocess.PIPE if capture_stderr else None,
            cwd=spec.working_directory,
            env=spec.environment,
        )
        if capture_stdout:
            stdout_data, stderr_data = process.communicate()
            return_code = process.returncode
            if stderr_data:
                stderr_text = stderr_data.decode("utf-8", errors="replace")
                visible_stderr = "".join(
                    line
                    for line in stderr_text.splitlines(keepends=True)
                    if not any(line.startswith(prefix) for prefix in spec.suppress_stderr_prefixes)
                )
                if visible_stderr:
                    sys.stderr.write(visible_stderr)
        else:
            return_code = process.wait()
            stdout_data = None
        if isinstance(return_code, int) and return_code != 0:
            raise RuntimeError(f"Agent process exited with status {return_code}")
    except FileNotFoundError as error:
        utils.error(str(error), 3)
        sys.exit(3)
    finally:
        for path in spec.cleanup_paths:
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except FileNotFoundError:
                pass

    if capture_stdout and stdout_data is not None:
        return stdout_data.decode("utf-8", errors="replace")
    return None


def _select_agent_name(agent_name: str | None) -> str:
    """Select the CLI agent override or the configured agent name."""
    if agent_name:
        return agent_name
    cfg = config.load_config()
    return config.get_config_value(cfg, "agent.name", "opencode")


@contextmanager
def _agent_context(
    agent_name: str,
    model: str | None = None,
    port: int | None = None,
    no_start_inference: bool = False,
    no_mcp: bool = False,
    no_sandbox: bool = False,
    sandbox_cwd: str | None = None,
    sandbox_profile: str | None = None,
    sandbox_volume: list | None = None,
    sandbox_environment: dict | None = None,
    backend: str | None = None,
    cloud_services: list[str] | None = None,
    local_inference: bool = False,
    force_sandbox: bool = False,
) -> Generator[AgentContext, None, None]:
    """Set up and tear down agent infrastructure.

    Loads config, starts inference and wtmcp servers, resolves agent binary,
    and yields an AgentContext. On exit, stops services unless keep flags are set.

    Args:
        agent_name: Selected agent name
        model: Override model from config
        port: Override inference server port from config. An explicit port allows a
            separate inference server to run alongside an existing one.
        no_start_inference: Do not start inference engine
        no_mcp: Skip wtmcp initialization regardless of config
        no_sandbox: Skip arapuca sandbox regardless of config
        force_sandbox: Require the sandbox even if the configuration disables it
        sandbox_cwd: Override the directory mounted and set as cwd in the sandbox
        sandbox_profile: Use specific sandbox profile for this run
        sandbox_volume: List of volumes to mount in the sandbox
        sandbox_environment: Dict of environment variables to set in the sandbox
        backend: Override inference backend from config
        local_inference: Force local inference, overriding agent.mode

    Yields:
        AgentContext with all infrastructure ready

    Raises:
        RuntimeError: If config invalid or services fail to start
    """
    cfg = config.load_config()

    agent_mode = config.get_config_value(cfg, "agent.mode", "local")
    if agent_mode not in config.AGENT_MODES:
        raise RuntimeError(f"agent.mode must be one of {', '.join(config.AGENT_MODES)}")
    if local_inference:
        cloud_services = []
    if cloud_services is None:
        if agent_mode == "cloud":
            configured_cloud = config.get_config_value(cfg, "agent.cloud.default")
            if configured_cloud is None:
                cloud_config = config.get_config_value(cfg, "agent.cloud", {})
                configured_clouds = [
                    service
                    for service in config.CLOUD_SERVICES
                    if isinstance(cloud_config, dict) and cloud_config.get(service) is not None
                ]
                if len(configured_clouds) == 1:
                    configured_cloud = configured_clouds[0]
                else:
                    raise RuntimeError(
                        "agent.mode is 'cloud' but agent.cloud.default is not configured"
                    )
            if not isinstance(configured_cloud, str) or configured_cloud.lower() not in (
                config.CLOUD_SERVICES
            ):
                raise RuntimeError(
                    f"agent.cloud.default must be one of {', '.join(config.CLOUD_SERVICES)}"
                )
            cloud_services = [configured_cloud]
        else:
            cloud_services = []

    cloud_services = list(dict.fromkeys(service.lower() for service in cloud_services))
    unsupported_clouds = sorted(set(cloud_services) - set(config.CLOUD_SERVICES))
    if unsupported_clouds:
        raise RuntimeError(f"Unsupported cloud service(s): {', '.join(unsupported_clouds)}")
    if len(set(cloud_services)) > 1:
        raise RuntimeError("Only one --cloud provider can be selected at a time")
    use_cloud = bool(cloud_services)
    custom_cloud_config = None
    cloud_api_environment: dict[str, str] = {}
    cloud_model = model if use_cloud else None
    if "custom" in cloud_services:
        custom_cloud_config = cloud_provider.prepare_custom_cloud_config(cfg)
        if agent_name not in {"crush", "opencode", "pi", "omp"}:
            raise RuntimeError(
                "--cloud custom currently supports only the crush, opencode, pi, and omp agents"
            )
        cloud_model = cloud_provider.select_custom_cloud_model(custom_cloud_config, model)
        cloud_api_environment = cloud_provider.custom_cloud_environment(custom_cloud_config)
    if agent_name == "codex" and "vertex" in cloud_services:
        raise RuntimeError(
            "Codex does not support --cloud vertex: Codex requires the Responses API, "
            "which Vertex's OpenAI-compatible endpoint does not currently provide"
        )
    if use_cloud and agent_name not in {"crush", "opencode", "pi", "omp", "codex"}:
        raise RuntimeError(
            "--cloud currently supports only the crush, opencode, pi, omp, and codex agents"
        )
    cfg["agent"]["name"] = agent_name
    if model and not use_cloud:
        cfg["inference"]["model"] = model
    if port is not None:
        cfg["inference"]["port"] = port
    if backend is not None:
        cfg["inference"]["backend"] = backend

    inference_running = (
        False
        if use_cloud
        else (
            inference.is_inference_running(port)
            if port is not None
            else inference.is_inference_running()
        )
    )
    inference_port = (
        port if port is not None else config.get_config_value(cfg, "inference.port", 8081)
    )
    if not use_cloud and not inference_running:
        inference_running = inference.is_inference_server_available(inference_port)
    require_model = not use_cloud and not inference_running
    config.validate_config(
        cfg,
        require_model=require_model,
        warn_missing_model=not use_cloud,
    )

    if agent_name not in config.VALID_AGENTS:
        utils.error(
            f"Unsupported agent: {agent_name} "
            f"(supported: {', '.join(sorted(config.VALID_AGENTS))})",
            2,
        )
        sys.exit(2)

    use_mcp = (
        bool(config.get_config_value(cfg, "wtmcp.enabled", True))
        and bool(config.get_config_value(cfg, "agent.mcp", True))
        and not no_mcp
    )
    use_sandbox = (
        (
            bool(config.get_config_value(cfg, "sandbox.enabled", True))
            and not bool(config.get_config_value(cfg, "sandbox.disable", False))
        )
        or force_sandbox
    ) and not no_sandbox
    use_inference = (
        bool(config.get_config_value(cfg, "inference.enabled", True)) and not no_start_inference
    )

    launcher_modules = {
        "opencode": "arkai.agent_opencode",
        "crush": "arkai.agent_crush",
        "claude": "arkai.agent_claude",
        "codex": "arkai.agent_codex",
        "pi": "arkai.agent_pi",
        "omp": "arkai.agent_omp",
    }
    module = __import__(launcher_modules[agent_name], fromlist=["get_agent_path"])
    agent_path: str = module.get_agent_path(cfg)

    # Validate arapuca binary early, before starting any servers.
    if use_sandbox:
        sandbox_profile_obj = _resolve_sandbox_profile(cfg, sandbox_profile)
        arapuca_bin = sandbox_profile_obj.get("path", "arapuca")
        try:
            utils.resolve_binary(arapuca_bin)
        except RuntimeError as e:
            raise RuntimeError(
                f"arapuca not found: {e}. Install arapuca or use --no-sandbox"
            ) from e

    if sandbox_cwd:
        workdir = os.path.abspath(sandbox_cwd)
    else:
        workdir = os.getcwd()

    errors = []
    wtmcp_port, wtmcp_started = (None, False)
    engine_started: bool = False
    try:
        if not use_cloud and not inference_running:
            if not use_inference:
                raise RuntimeError("Inference engine is not running.")
            if port is None:
                if backend is None:
                    inference.cmd_inference_start(model=model)  # may raise RuntimeError
                else:
                    inference.cmd_inference_start(model=model, backend=backend)
            else:
                if backend is None:
                    inference.cmd_inference_start(model=model, port=port)
                else:
                    inference.cmd_inference_start(model=model, port=port, backend=backend)
            engine_started = True

        if not use_cloud:
            active_model = inference.get_inference_model(inference_port)
            cfg.setdefault("inference", {})["model"] = active_model
            _sync_running_inference_backend(cfg, port)

        if use_mcp:
            wtmcp_port, wtmcp_started = _start_wtmcp_server(cfg)
            if wtmcp_port is None:
                use_mcp = False

        ctx = AgentContext(
            cfg=cfg,
            agent_name=agent_name,
            agent_path=agent_path,
            use_mcp=use_mcp,
            use_sandbox=use_sandbox,
            workdir=workdir,
            wtmcp_port=wtmcp_port,
            no_start_inference=no_start_inference,
            sandbox_profile=sandbox_profile,
            sandbox_volume=sandbox_volume,
            sandbox_environment=sandbox_environment,
            cloud_services=cloud_services,
            cloud_model=cloud_model,
            cloud_config=custom_cloud_config,
            cloud_api_environment=cloud_api_environment,
        )

        yield ctx  # may raise from execution
    except Exception as ex:
        errors.append(ex)
    finally:
        # Cloud credentials are kept only for the lifetime of this agent run.
        cloud_api_environment.clear()
        from arkai import wtmcp

        if wtmcp_started and wtmcp.is_wtmcp_running(wtmcp_port):
            try:
                wtmcp.cmd_wtmcp_stop(wtmcp_port)
            except Exception as ex:
                errors.append(ex)

        if engine_started and inference.is_inference_running(port):
            try:
                if port is None:
                    inference.cmd_inference_stop()
                else:
                    inference.cmd_inference_stop(port)
            except Exception as ex:
                errors.append(ex)
        if errors:
            if len(errors) > 1:
                error_list = "\n- ".join(str(e) for e in errors)
                raise RuntimeError(rf"Multiple errors starting agent:\s{error_list}")
            else:
                raise errors[0] from None


def _merge_volumes(profile_volumes: list, cli_volumes: list | None = None) -> list:
    """Merge profile and CLI volumes with deduplication.

    Args:
        profile_volumes: Volumes from the resolved profile
        cli_volumes: Volumes from CLI arguments (optional)

    Returns:
        Merged and deduplicated volume list

    Raises:
        RuntimeError: If same path appears with different flags
    """
    from arkai import sandbox as sandbox_module

    merged = list(profile_volumes) if profile_volumes else []
    if cli_volumes:
        merged.extend(cli_volumes)

    merged = [
        utils.expand_home_volume(volume) if isinstance(volume, str) else volume for volume in merged
    ]
    return sandbox_module._deduplicate_volumes(merged)


def _merge_environment(profile_env: dict | None, cli_env: dict | None) -> dict:
    """Merge profile and CLI environment variables; CLI values override profile.

    Args:
        profile_env: Environment variables from the resolved profile
        cli_env: Environment variables from CLI arguments (optional)

    Returns:
        Merged environment dict
    """
    merged = dict(profile_env) if profile_env else {}
    if cli_env:
        merged.update(cli_env)
    for key, value in merged.items():
        if isinstance(value, str):
            merged[key] = utils.expand_home_path(value)
    return merged


def _resolve_sandbox_profile(cfg: dict, profile_name: str | None = None) -> dict:
    """Resolve active sandbox profile from CLI, config, or defaults.

    Priority: CLI --sandbox flag > config sandbox.active_profile > defaults

    Args:
        cfg: Loaded configuration
        profile_name: Profile name from --sandbox CLI flag (highest priority)

    Returns:
        Resolved profile dict with keys: path, memory_mb, cpus, pids, timeout

    Raises:
        RuntimeError: If specified profile does not exist
    """
    from arkai import sandbox as sandbox_module

    # Priority 1: CLI flag
    if profile_name:
        profile = sandbox_module._get_profile(cfg, profile_name)
        if not profile:
            raise RuntimeError(f"Sandbox profile not found: {profile_name}")
        return profile

    # Priority 2: Config active_profile
    active_profile_name = config.get_config_value(cfg, "sandbox.active_profile")
    if active_profile_name:
        profile = sandbox_module._get_profile(cfg, active_profile_name)
        if not profile:
            raise RuntimeError(
                f"Sandbox active_profile '{active_profile_name}' not found in config"
            )
        return profile

    # Priority 3: Defaults
    return sandbox_module._get_default_profile(cfg)


def _get_model_name(cfg: dict) -> str:
    """Extract model name from config, with fallback for running inference service.

    Returns the model name from config, or a generic name if no model configured
    but an inference service is running.
    """
    model_file = config.get_config_value(cfg, "inference.model")

    if model_file and model_file.startswith(("hf:", "ollama:")):
        model_reference = model_file.split(":", 1)[1]
        model_name = model_reference.rsplit(":", 1)[0].split("/")[-1]
        return model_name.replace("-GGUF", "").replace("-gguf", "")
    elif model_file:
        model_path = Path(model_file)
        if model_path.suffix.lower() in {".gguf", ".ggml", ".bin", ".safetensors"}:
            return model_path.stem
        return model_file
    return "local-model"


def _get_agent_model_id(cfg: dict) -> str:
    """Return the model ID agent clients should send to the inference server."""
    inference_backend = config.get_config_value(cfg, "inference.backend", "llama-cpp")
    if inference_backend == "mlx":
        return "default_model"
    if inference_backend == "splash":
        # Splash validates the OpenAI-compatible request's model against its
        # full Hugging Face repository ID, unlike the local GGUF servers that
        # accept Arkai's shortened display name.
        model = config.get_config_value(cfg, "inference.model")
        if isinstance(model, str) and model.startswith("hf:"):
            return model.split(":", 1)[1].split(":", 1)[0]
        if isinstance(model, str) and model:
            return model
    return _get_model_name(cfg)


def _sync_running_inference_backend(cfg: dict, port: int | None = None) -> None:
    """Use the backend recorded by the running inference instance when available."""
    state_path = inference.get_inference_state_path(port)
    try:
        state = utils.load_yaml(state_path)
    except FileNotFoundError:
        return

    backend = state.get("backend")
    if isinstance(backend, str) and backend:
        cfg.setdefault("inference", {})["backend"] = backend


def _start_wtmcp_server(cfg: dict) -> tuple[int | None, bool]:
    """Start wtmcp server and return port. Assumes inference server is running."""
    from arkai import wtmcp

    wtmcp_port = config.get_config_value(cfg, "wtmcp.port", 8080)

    wtmcp_started = False
    if not wtmcp.is_wtmcp_running(wtmcp_port):
        try:
            wtmcp.cmd_wtmcp_start(port=wtmcp_port)
            wtmcp_started = True
        except RuntimeError as e:
            if str(e).startswith("wtmcp binary not found"):
                utils.warn("wtmcp binary not found; starting agent without MCP.")
                return None, False
            raise

    return wtmcp_port, wtmcp_started


def _gui_theme() -> str | None:
    """Return the resolved GUI theme passed via ARKAI_THEME, or None."""
    theme = os.environ.get("ARKAI_THEME")
    return theme if theme in ("light", "dark") else None


def _sandbox_env_binary() -> str:
    """Resolve env(1) to an absolute path for sandboxed commands.

    Arapuca resolves a bare target name against the working directory
    before PATH, so a project-local ``env`` directory or file would
    shadow /usr/bin/env and break the sandboxed launch. The absolute
    path also survives Arapuca's minimal sandbox PATH.
    """
    return utils.resolve_binary("env")


def _build_sandbox_cmd(
    cfg: dict,
    workdir: str | None,
    config_dir: str | None,
    wtmcp_port: int | None,
    sandbox_profile: str | None = None,
    cli_volumes: list | None = None,
    cli_environment: dict | None = None,
    tty: bool = False,
    allow_network: bool = False,
    allow_inference: bool = True,
    extra_hosts: list[str] | None = None,
    allow_network_listeners: bool = False,
    allow_keychain: bool = False,
    allow_xpc_services: list[str] | None = None,
) -> list:
    """Build the arapuca sandbox command prefix for an agent invocation.

    Args:
        cfg: Loaded configuration
        workdir: Directory to mount read-write and use as --cwd.
            Defaults to the current directory at the call site.
        config_dir: Directory containing agent config files; mounted separately when not
            already covered by workdir. Pass None when the agent has no config file.
        wtmcp_port: wtmcp port to allow on Linux, or None if MCP is disabled
        allow_network: Leave network access enabled on Linux for cloud providers.
        allow_inference: Allow the configured local inference host on Linux.
        extra_hosts: Additional HTTPS destinations permitted by the sandbox.
        allow_network_listeners: Allow sandboxed processes to bind network listeners.
        allow_keychain: Allow access to macOS Keychain and preserve the user's HOME.
        allow_xpc_services: Exact macOS Mach service names permitted for XPC lookup.

    Returns:
        List of command tokens ending with "--", ready for the agent command to be appended

    Raises:
        RuntimeError: If arapuca binary cannot be found
    """
    # Resolve the active sandbox profile
    profile = _resolve_sandbox_profile(cfg, sandbox_profile)

    arapuca_bin = profile.get("path", "arapuca")
    try:
        arapuca_path = utils.resolve_binary(arapuca_bin)
    except RuntimeError as e:
        raise RuntimeError(f"arapuca not found: {e}. Install arapuca or use --no-sandbox") from e

    memory = profile.get("memory_mb", 2048)
    cpus_value = profile.get("cpus", 2)
    pids = profile.get("pids", 256)
    timeout = profile.get("timeout", 0)
    inference_port = config.get_config_value(cfg, "inference.port", 8081)

    # Merge profile and CLI volumes
    profile_volumes = profile.get("volume", [])
    try:
        volumes = _merge_volumes(profile_volumes, cli_volumes)
        skills_directories = config.get_skills_directories(cfg)
        mounted_paths = {volume.partition(":")[0] for volume in volumes if isinstance(volume, str)}
        for skills_dir in skills_directories:
            mount = f"{skills_dir}:ro"
            if skills_dir not in mounted_paths:
                volumes.append(mount)
                mounted_paths.add(skills_dir)
    except RuntimeError as e:
        raise RuntimeError(f"Volume configuration error: {e}") from e

    # Merge profile and CLI environment variables
    profile_environment = profile.get("environment")
    environment = _merge_environment(profile_environment, cli_environment)

    cmd: list = [arapuca_path, "run"]

    if workdir:
        # Arapuca volumes are read-write by default; only read-only mounts
        # need an explicit suffix. Older Arapuca releases treat ":rw" as
        # part of the path, which leaves --cwd outside the mounted workspace.
        cmd += ["-v", workdir]
    else:
        cmd += ["-v", f"{os.getcwd()}:ro"]

    # Mount config_dir separately when it is not already covered by the workdir mount
    if config_dir:
        config_dir_abs = os.path.abspath(config_dir)
        workdir_abs = os.path.abspath(workdir) if workdir else None
        if not workdir_abs or not config_dir_abs.startswith(workdir_abs + os.sep):
            cmd += ["-v", config_dir_abs]

    # Add profile and CLI volumes
    for vol in volumes:
        cmd += ["-v", vol]

    hosts = list(extra_hosts or [])
    if allow_network_listeners:
        cmd += ["--allow-network-listeners"]
    if allow_keychain:
        cmd += ["--allow-keychain"]
    if platform.system() == "Darwin":
        for service in allow_xpc_services or []:
            cmd += ["--allow-xpc", service]

    if platform.system() == "Linux":
        if allow_inference:
            hosts.append(f"127.0.0.1:{inference_port}")
        if wtmcp_port is not None:
            hosts.append(f"127.0.0.1:{wtmcp_port}")
        for host in hosts:
            cmd += ["--allow-host", host]
        # --deny-network is Arapuca's DNS-capture mode and is mutually
        # exclusive with --allow-host and --allow-network-listeners. Any
        # of those grants already activates the isolated network
        # namespace with no direct egress, so deny mode is only valid
        # when no egress or listener is granted at all.
        if not allow_network and not hosts and not allow_network_listeners:
            cmd += ["--deny-network"]
    else:
        cmd += ["--seccomp", "baseline"]

    cmd += ["--memory", str(memory), "--cpus", str(cpus_value * 100), "--pids", str(pids)]

    if workdir:
        cmd += ["--cwd", workdir]

    term = os.environ.get("TERM")
    if term:
        cmd += ["--env", f"TERM={term}"]
    colorterm = os.environ.get("COLORTERM")
    if colorterm:
        cmd += ["--env", f"COLORTERM={colorterm}"]
    colorfgbg = os.environ.get("COLORFGBG")
    if colorfgbg:
        cmd += ["--env", f"COLORFGBG={colorfgbg}"]

    for env_key, env_val in environment.items():
        cmd += ["--env", f"{env_key}={env_val}"]

    if timeout and int(timeout) > 0:
        cmd += ["--timeout", str(timeout)]

    if tty:
        cmd += ["--tty"]

    cmd += ["--"]
    return cmd


def _dispatch_agent(
    ctx: AgentContext,
    prompt: str | None = None,
    capture_stdout: bool = False,
    session: dict | None = None,
    resume_session: bool = False,
) -> str | None:
    """Dispatch to the appropriate agent start function.

    Args:
        ctx: Agent infrastructure context
        prompt: If set, run non-interactively with this prompt
        capture_stdout: If True, capture and return stdout

    Returns:
        Captured stdout when capture_stdout is True, None otherwise
    """
    launcher_modules = {
        "opencode": "arkai.agent_opencode",
        "crush": "arkai.agent_crush",
        "claude": "arkai.agent_claude",
        "codex": "arkai.agent_codex",
        "pi": "arkai.agent_pi",
        "omp": "arkai.agent_omp",
    }
    module_name = launcher_modules.get(ctx.agent_name)
    if module_name:
        module = __import__(module_name, fromlist=["start"])
        launch_args = (
            ctx.agent_path,
            ctx.cfg,
            ctx.wtmcp_port,
            ctx.use_sandbox,
            ctx.workdir,
            ctx.sandbox_profile,
            ctx.sandbox_volume,
            ctx.sandbox_environment,
            prompt,
            capture_stdout,
        )
        if ctx.agent_name in {"crush", "opencode", "pi", "omp", "codex"}:
            launch_options = {
                "cloud_services": ctx.cloud_services,
                "cloud_model": ctx.cloud_model,
                "session_dir": (
                    str(agent_session.get_session_dir(session["id"]) / "native")
                    if session is not None
                    else None
                ),
                "resume_session": resume_session,
                "native_session_id": session.get("native_session_id") if session else None,
                "session_record": session,
            }
            if ctx.cloud_config is not None:
                launch_options["cloud_config"] = ctx.cloud_config
                launch_options["cloud_api_environment"] = ctx.cloud_api_environment
            return module.start(
                *launch_args,
                **launch_options,
            )
        return module.start(
            *launch_args,
            session_dir=(
                str(agent_session.get_session_dir(session["id"]) / "native")
                if session is not None
                else None
            ),
            resume_session=resume_session,
            native_session_id=session.get("native_session_id") if session else None,
            session_record=session,
        )
    return None


def cmd_agent_install(agent_name: str | None = None) -> None:
    """Deprecated compatibility alias for ``arkai tools install``.

    Args:
        agent_name: Agent to install. If omitted, print the installable agents.
    """
    supported_agents = ("pi", "omp", "opencode")
    if agent_name is not None and agent_name not in supported_agents:
        raise ValueError(
            f"Agent '{agent_name}' is not supported for installation. "
            f"Supported agents: {', '.join(supported_agents)}"
        )

    utils.warn("'arkai agent install' is deprecated; use 'arkai tools install' instead.")
    from arkai import tools

    tools.cmd_tools_install(agent_name)


def cmd_agent(
    agent_name: str | None = None,
    model: str | None = None,
    no_start_inference: bool = False,
    no_mcp: bool = False,
    no_sandbox: bool = False,
    sandbox_cwd: str | None = None,
    sandbox_profile: str | None = None,
    sandbox_volume: list | None = None,
    sandbox_environment: dict | None = None,
    port: int | None = None,
    backend: str | None = None,
    cloud_services: list[str] | None = None,
    force_sandbox: bool = False,
    local_inference: bool = False,
    session_name: str | None = None,
    reset_session: bool = False,
) -> None:
    """Start interactive agent session (requires TTY).

    Args:
        agent_name: Override agent from config
        model: Override model from config
        port: Use a separate inference server on this port
        backend: Override inference backend from config
        no_start_inference: Do not start inference engine
        no_mcp: Skip wtmcp initialization regardless of config
        no_sandbox: Skip arapuca sandbox regardless of config
        force_sandbox: Require the sandbox even if the configuration disables it
        sandbox_cwd: Override the directory mounted and set as cwd in the sandbox
        sandbox_profile: Use specific sandbox profile for this run
        sandbox_volume: List of volumes to mount in the sandbox
        local_inference: Force local inference, overriding agent.mode
        reset_session: Delete the directory's current session and start a new one

    Raises:
        RuntimeError: If not in TTY or config invalid
    """
    if not sys.stdin.isatty():
        utils.error("agent start requires a TTY (interactive terminal)", 1)
        sys.exit(1)

    initial_workdir = os.path.abspath(sandbox_cwd or os.getcwd())
    session: dict | None = None
    record_resume = False
    auto_agent: str | None = None
    requested_name = session_name
    if requested_name == "":
        session = _choose_session(initial_workdir, agent_name)
        record_resume = session is not None
    elif requested_name:
        session = agent_session.find_session(
            requested_name,
            agents=_lookup_agent_set(agent_name),
            working_directory=initial_workdir,
        )
        if session is None and agent_name and agent_name not in agent_session.SHARED_SESSION_AGENTS:
            session_for_other_agent = agent_session.find_session(
                requested_name,
                working_directory=initial_workdir,
            )
            if session_for_other_agent is not None:
                raise RuntimeError(
                    f"Session {requested_name!r} belongs to agent "
                    f"{session_for_other_agent.get('agent')}; cannot resume it with {agent_name}"
                )
        record_resume = session is not None
    else:
        # No --session: recover the directory's most recent shared session.
        auto_agent = _select_agent_name(agent_name)
        if auto_agent in agent_session.SHARED_SESSION_AGENTS:
            if reset_session:
                current = agent_session.find_latest_session(
                    _lookup_agent_set(auto_agent), initial_workdir
                )
                if current is not None:
                    agent_session.delete_session(current["id"])
                    utils.info(
                        "Deleted session "
                        f"{current.get('name') or current['id'][:8]} for {initial_workdir}."
                    )
            else:
                session = agent_session.find_latest_session(
                    _lookup_agent_set(auto_agent), initial_workdir
                )
                record_resume = session is not None

    if record_resume and session is not None:
        session_agent = session.get("agent")
        if not isinstance(session_agent, str):
            raise RuntimeError("Session metadata is missing its agent")
        if (
            agent_name
            and agent_name != session_agent
            and not (
                agent_name in agent_session.SHARED_SESSION_AGENTS
                and session_agent in agent_session.SHARED_SESSION_AGENTS
            )
        ):
            raise RuntimeError(
                f"Session {requested_name!r} belongs to agent {session_agent}; "
                f"cannot resume it with {agent_name}"
            )
        if auto_agent is not None:
            selected_agent_name = auto_agent
        else:
            selected_agent_name = agent_name or session_agent
        # Records created before cross-agent sharing recorded a single agent;
        # that agent is exactly who has native state in the record.
        session.setdefault("agents_used", [session_agent])
        saved_options = session.get("launch_options", {})
        no_start_inference = no_start_inference or saved_options.get("no_start_inference", False)
        no_mcp = no_mcp or saved_options.get("no_mcp", False)
        no_sandbox = no_sandbox or saved_options.get("no_sandbox", False)
        force_sandbox = force_sandbox or saved_options.get("force_sandbox", False)
        saved_workdir = session.get("working_directory")
        if not isinstance(saved_workdir, str):
            raise RuntimeError("Session metadata is missing its working directory")
        if sandbox_cwd and os.path.realpath(sandbox_cwd) != os.path.realpath(saved_workdir):
            raise RuntimeError(
                f"Session belongs to {saved_workdir}; omit --cwd to resume in its original "
                "directory"
            )
        sandbox_cwd = saved_workdir
        sandbox_profile = sandbox_profile or saved_options.get("sandbox_profile")
        sandbox_volume = sandbox_volume or saved_options.get("sandbox_volume")
        if not local_inference:
            cloud_services = cloud_services or saved_options.get("cloud_services")
        recorded_environment = set(saved_options.get("environment_keys", []))
        provided_environment = set(sandbox_environment or {})
        missing_environment = sorted(recorded_environment - provided_environment)
        if missing_environment:
            utils.warn(
                "This session used sandbox environment overrides that were not saved. "
                "Re-supply them with --env: " + ", ".join(missing_environment)
            )
    else:
        selected_agent_name = _select_agent_name(agent_name)
        if requested_name and _looks_like_session_id(requested_name):
            raise RuntimeError(f"Arkai session not found: {requested_name}")
        workdir = initial_workdir
        session = agent_session.create_session(
            selected_agent_name,
            requested_name or None,
            workdir,
            {
                "model": model,
                "no_start_inference": no_start_inference,
                "no_mcp": no_mcp,
                "no_sandbox": no_sandbox,
                "force_sandbox": force_sandbox,
                "sandbox_profile": sandbox_profile,
                "sandbox_volume": sandbox_volume,
                "port": port,
                "backend": backend,
                "cloud_services": cloud_services,
                "environment_keys": sorted((sandbox_environment or {}).keys()),
            },
        )

    assert session is not None
    native_resume = record_resume and selected_agent_name in session.get("agents_used", [])
    session["status"] = "starting"
    agent_session.save_session(session)

    try:
        with _agent_context(
            agent_name=selected_agent_name,
            model=model,
            port=port,
            no_start_inference=no_start_inference,
            no_mcp=no_mcp,
            no_sandbox=no_sandbox,
            sandbox_cwd=sandbox_cwd,
            sandbox_profile=sandbox_profile,
            sandbox_volume=sandbox_volume,
            sandbox_environment=sandbox_environment,
            backend=backend,
            cloud_services=cloud_services,
            local_inference=local_inference,
            force_sandbox=force_sandbox,
        ) as ctx:
            launch_options = session.setdefault("launch_options", {})
            launch_options["no_mcp"] = no_mcp or not ctx.use_mcp
            launch_options["no_sandbox"] = no_sandbox or not ctx.use_sandbox
            launch_options["force_sandbox"] = bool(force_sandbox and ctx.use_sandbox)
            launch_options["cloud_services"] = list(ctx.cloud_services)
            launch_options["sandbox_profile"] = sandbox_profile or config.get_config_value(
                ctx.cfg, "sandbox.active_profile"
            )
            session["status"] = "active"
            agent_session.save_session(session)
            _dispatch_agent(ctx, session=session, resume_session=native_resume)
    except BaseException:
        session["status"] = "interrupted"
        agent_session.save_session(session)
        raise
    session["agent"] = selected_agent_name
    used = session.setdefault("agents_used", [])
    if selected_agent_name not in used:
        used.append(selected_agent_name)
    session["status"] = "paused"
    agent_session.save_session(session)


def _looks_like_session_id(value: str) -> bool:
    """Return whether a reference has the form of a UUID session ID."""
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


def _format_sessions(sessions: list[dict]) -> str:
    """Format session catalog rows for terminal output."""
    if not sessions:
        return "No Arkai-managed sessions found."
    rows = [
        "ID                                   NAME                 AGENT     STATUS    "
        "UPDATED              DIRECTORY"
    ]
    for session in sessions:
        updated = str(session.get("updated_at", "")).replace("T", " ")[:19]
        name = session.get("name") or "-"
        directory = session.get("working_directory", "")
        rows.append(
            f"{session['id']}  {name[:20]:20} {session.get('agent', ''):9} "
            f"{session.get('status', ''):9} {updated:20} {directory}"
        )
    return "\n".join(rows)


def _lookup_agent_set(agent_name: str | None) -> list[str] | None:
    """Return the agent filter for session lookups; shared agents match as a group."""
    if agent_name is None:
        return None
    if agent_name in agent_session.SHARED_SESSION_AGENTS:
        return list(agent_session.SHARED_SESSION_AGENTS)
    return [agent_name]


def cmd_agent_list_sessions(agent_name: str | None = None, cwd: str | None = None) -> None:
    """List Arkai-managed sessions without starting agent infrastructure."""
    sessions = agent_session.list_sessions(
        agents=_lookup_agent_set(agent_name),
        working_directory=os.path.abspath(cwd) if cwd else None,
    )
    print(_format_sessions(sessions))


def _choose_session(working_directory: str, agent_name: str | None = None) -> dict | None:
    """Prompt for an existing project session; return None when there are none."""
    sessions = agent_session.list_sessions(
        agents=_lookup_agent_set(agent_name),
        working_directory=working_directory,
    )
    if not sessions:
        utils.info("No saved sessions for this directory; starting a new session.")
        return None
    print("Saved sessions:")
    for index, session in enumerate(sessions, start=1):
        label = session.get("name") or session["id"][:8]
        print(f"{index}. {label} ({session.get('agent')}) [{session['id']}]")
    try:
        selection = input("Resume session by number or full ID: ").strip()
    except EOFError as error:
        raise RuntimeError("An interactive terminal is required to choose a session") from error
    if not selection:
        raise RuntimeError("No session selected")
    if selection.isdigit() and 1 <= int(selection) <= len(sessions):
        return sessions[int(selection) - 1]
    session = agent_session.find_session(
        selection,
        agents=_lookup_agent_set(agent_name),
        working_directory=working_directory,
    )
    if session is None:
        raise RuntimeError(f"Session not found: {selection}")
    return session


def cmd_agent_prompt(
    prompt_args: list | None = None,
    agent_name: str | None = None,
    model: str | None = None,
    no_start_inference: bool = False,
    no_mcp: bool = False,
    no_sandbox: bool = False,
    sandbox_cwd: str | None = None,
    sandbox_profile: str | None = None,
    sandbox_volume: list | None = None,
    sandbox_environment: dict | None = None,
    output_file: str | None = None,
    port: int | None = None,
    backend: str | None = None,
    cloud_services: list[str] | None = None,
    force_sandbox: bool = False,
    local_inference: bool = False,
) -> None:
    """Run agent non-interactively with a prompt.

    The prompt is taken from CLI positional arguments if provided,
    otherwise read from stdin. Agent stdout is captured and either
    written to output_file or printed to stdout with markers on stderr.

    Args:
        prompt_args: Prompt text from CLI positional arguments
        agent_name: Override agent from config
        model: Override model from config
        port: Use a separate inference server on this port
        backend: Override inference backend from config
        no_start_inference: Do not start inference engine
        no_mcp: Skip wtmcp initialization regardless of config
        no_sandbox: Skip arapuca sandbox regardless of config
        force_sandbox: Require the sandbox even if the configuration disables it
        sandbox_cwd: Override the directory mounted and set as cwd in the sandbox
        sandbox_profile: Use specific sandbox profile for this run
        sandbox_volume: List of volumes to mount in the sandbox
        sandbox_environment: Dict of environment variables to set in the sandbox
        local_inference: Force local inference, overriding agent.mode

    Raises:
        RuntimeError: If no prompt provided or config invalid
    """
    prompt: str | None = None

    if prompt_args:
        prompt = " ".join(prompt_args).strip()

    if not prompt:
        if sys.stdin.isatty():
            utils.error(
                "No prompt provided. Usage: arkai agent prompt 'your prompt'"
                " or echo 'prompt' | arkai agent prompt",
                1,
            )
            sys.exit(1)
        prompt = sys.stdin.read().strip()

    if not prompt:
        utils.error("Empty prompt", 1)
        sys.exit(1)

    selected_agent_name = _select_agent_name(agent_name)
    with _agent_context(
        agent_name=selected_agent_name,
        model=model,
        port=port,
        no_start_inference=no_start_inference,
        no_mcp=no_mcp,
        no_sandbox=no_sandbox,
        sandbox_cwd=sandbox_cwd,
        sandbox_profile=sandbox_profile,
        sandbox_volume=sandbox_volume,
        sandbox_environment=sandbox_environment,
        backend=backend,
        cloud_services=cloud_services,
        local_inference=local_inference,
        force_sandbox=force_sandbox,
    ) as ctx:
        result = _dispatch_agent(ctx, prompt, capture_stdout=True)

    answer = result.rstrip("\n") if result else ""

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(answer)
            f.write("\n")
        utils.info(f"Output written to {output_file}")
    else:
        print("====== Answer ======", file=sys.stderr)
        print(answer, flush=True)
        print("====================", file=sys.stderr)
