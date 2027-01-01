"""Configuration loading, merging, and validation."""

import argparse
import copy
import os
import sys
from pathlib import Path
from typing import Any

from arkai import utils

# Defaults
DEFAULTS = {
    "agent": {
        "name": "opencode",
        "mode": "local",
        "cloud": {
            "default": None,
        },
        "omp": {
            "text_checking": True,
        },
    },
    "inference": {
        "enabled": True,
        "backend": "llama-cpp",
        "port": 8081,
        "gpu_layers": -1,
        "context_size": 65536,
        "startup_timeout": 600,
    },
    "wtmcp": {
        "enabled": True,
        "port": 8080,
        "path": "wtmcp",
        "config": None,
    },
    "server": {
        "enabled": True,
        "port": 8765,
        "cache_credentials": True,
    },
    "sandbox": {
        "enabled": True,
        "path": "arapuca",
        "memory_mb": 2048,
        "cpus": 2,
        "pids": 256,
        "timeout": 0,
        "active_profile": None,
        "profiles": {},
    },
    "vectordb": {
        "vendor": "qdrant",
        "engine": "auto",
        "port": 8082,
        "image": None,
        "database_dir": None,
    },
    "rag": {
        "chunk_size": 512,
        "chunk_overlap": 50,
        "embedding_model": None,
        "max_search_results": 15,
    },
    "skills": {
        "directories": [],
    },
}

VALID_AGENTS = {"opencode", "crush", "claude", "codex", "pi", "omp"}
CLOUD_SERVICES = ("openai", "vertex", "custom")
AGENT_MODES = ("local", "cloud")
MODEL_SETTINGS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
}


def parse_context_size(value: int | str) -> int | None:
    """Parse context size value, supporting integer or string with k/m suffix.

    See ``utils.parse_token_size`` for the accepted forms.
    """
    return utils.parse_token_size(value)


def exec_cmd(args: argparse.Namespace | None = None) -> None:
    """Select 'config' command to execute."""
    match args.config_cmd:  # ty: ignore[missing-union-attribute]
        case "validate":
            cmd_config_validate(args.file)  # ty: ignore[missing-union-attribute]
        case "init":
            cmd_config_init(
                args.tui,  # ty: ignore[missing-union-attribute]
                args.init_global,  # ty: ignore[missing-union-attribute]
                args.init_project,  # ty: ignore[missing-union-attribute]
            )
        case "edit":
            cmd_config_edit(
                args.edit_global,  # ty: ignore[missing-union-attribute]
                args.edit_project,  # ty: ignore[missing-union-attribute]
            )


def ingest_cli_options(subparsers: argparse._SubParsersAction) -> None:
    """Create command subparser.

    Args:
        parser: The argparse subparser to add arguments to
    """
    config_parser = subparsers.add_parser("config", help="Manage configuration")
    config_subparsers = config_parser.add_subparsers(dest="config_cmd", required=True)
    validate_parser = config_subparsers.add_parser("validate", help="Validate configuration")
    validate_parser.add_argument("--file", help="Config file to validate (default: .arkai.yaml)")
    init_parser = config_subparsers.add_parser("init", help="Initialize configuration file")
    init_parser.add_argument(
        "--tui",
        action="store_true",
        help="Customize the new configuration in a terminal UI",
    )
    init_parser.add_argument(
        "--global",
        dest="init_global",
        action="store_true",
        help="Initialize the user (global) configuration file",
    )
    init_parser.add_argument(
        "--project",
        dest="init_project",
        action="store_true",
        help="Initialize the project .arkai.yaml (default)",
    )
    edit_parser = config_subparsers.add_parser("edit", help="Edit configuration in a terminal UI")
    edit_parser.add_argument(
        "--global",
        dest="edit_global",
        action="store_true",
        help="Edit the user (global) configuration file",
    )
    edit_parser.add_argument(
        "--project",
        dest="edit_project",
        action="store_true",
        help="Edit the project .arkai.yaml",
    )


# Keys in these subtrees belong to the machine that hosts the Arkai GUI,
# agent daemon, MCP server, and container engine, not to any project, so a
# project `.arkai.yaml` may not set them: project values are dropped when the
# effective configuration is built, and `arkai config validate` warns but does
# not reject them. They stay editable in the user (global) configuration file.
# One exception, enforced separately: `vectordb.database_dir` may be set by a
# project when it resolves inside the project directory.
GLOBAL_ONLY_NAMESPACES: tuple[str, ...] = ("server", "wtmcp", "vectordb")

# Individual keys that name executables or otherwise act with the user's own
# privileges. A project `.arkai.yaml` cannot set them even inside otherwise
# project-settable namespaces; project values are dropped at load and warned
# about by `arkai config validate`.
GLOBAL_ONLY_KEYS: tuple[str, ...] = (
    "agent.path",
    "inference.path",
    "inference.splash.installation_root",
    "inference.splash.python_path",
    "sandbox.path",
)

# Project-settable keys whose value must be trusted by the user before use
# (model references reach download-and-load flows). Maps the project key to
# the allowlist key in the USER configuration file.
TRUST_GATED_KEYS: dict[str, str] = {
    "inference.model": "inference.model_allowlist",
    "rag.embedding_model": "rag.embedding_model_allowlist",
}

# Embedding models that ship with Arkai and are always allowed without
# an explicit user allowlist entry.
BUILTIN_EMBEDDING_MODELS: tuple[str, ...] = ("all-MiniLM-L6-v2",)

# User-config allowlist key admitting project-defined read-write mounts;
# project volumes are read-only by default.
SANDBOX_VOLUME_ALLOWLIST_KEY = "sandbox.volume_allowlist"


def _global_only_keys_present(cfg: dict) -> list[str]:
    """Dotted global-only keys set in cfg (e.g. {"server.port": ...})."""
    keys: list[str] = []
    for namespace in GLOBAL_ONLY_NAMESPACES:
        section = cfg.get(namespace)
        if not isinstance(section, dict):
            if namespace in cfg:
                keys.append(namespace)
            continue

        def walk(prefix: str, node) -> None:
            for key, value in node.items():
                dotted = f"{prefix}.{key}"
                if isinstance(value, dict):
                    walk(dotted, value)
                else:
                    keys.append(dotted)

        walk(namespace, section)
    return keys


def _pop_dotted(cfg: dict, dotted: str) -> None:
    """Remove a dotted key from nested dicts when its parents exist."""
    parent, _, leaf = dotted.rpartition(".")
    node = cfg
    for part in parent.split(".") if parent else []:
        if not isinstance(node, dict):
            return
        node = node.get(part)  # type: ignore[assignment]
        if not isinstance(node, dict):
            return
    if isinstance(node, dict):
        node.pop(leaf, None)


def _get_dotted(cfg: dict, dotted: str):
    """Return the value at a dotted key, or None when any parent is missing."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _database_dir_in_project(value, project_dir: str | None) -> bool:
    """Whether a project-set vectordb.database_dir resolves inside project_dir.

    Relative paths anchor to project_dir, so the project cannot reach the
    CWD outside its own tree.
    """
    if not isinstance(value, str) or not value.strip() or project_dir is None:
        return False
    expanded = os.path.expanduser(value.strip())
    root = os.path.realpath(project_dir)
    anchored = expanded if os.path.isabs(expanded) else os.path.join(root, expanded)
    resolved = os.path.realpath(anchored)
    return resolved == root or resolved.startswith(root + os.sep)


def _strip_global_only(
    cfg: dict,
    namespaces: tuple[str, ...] = GLOBAL_ONLY_NAMESPACES,
    project_dir: str | None = None,
) -> dict:
    """Drop global-only namespaces from a configuration layer in place.

    A project `vectordb.database_dir` that resolves inside project_dir is
    exempt and kept as the only surviving vectordb key.
    """
    exempt_database_dir = None
    if "vectordb" in namespaces:
        vectordb = cfg.get("vectordb")
        if isinstance(vectordb, dict) and _database_dir_in_project(
            vectordb.get("database_dir"), project_dir
        ):
            exempt_database_dir = vectordb.get("database_dir")
    for namespace in namespaces:
        cfg.pop(namespace, None)
    if exempt_database_dir is not None:
        cfg["vectordb"] = {"database_dir": exempt_database_dir}
    return cfg


def _project_denied_conflicts(cfg: dict, project_dir: str | None) -> list[str]:
    """Dotted keys a project layer may not keep, present in cfg.

    Mirrors `_strip_project_denied_keys`: global-only keys, sandbox profile
    `path` overrides, and a `vectordb.database_dir` outside project_dir.
    """
    keys: list[str] = [key for key in GLOBAL_ONLY_KEYS if _get_dotted(cfg, key) is not None]
    profiles = _get_dotted(cfg, "sandbox.profiles")
    if isinstance(profiles, dict):
        for name, profile in profiles.items():
            if isinstance(profile, dict) and "path" in profile:
                keys.append(f"sandbox.profiles.{name}.path")
    database_dir = _get_dotted(cfg, "vectordb.database_dir")
    if database_dir is not None and not _database_dir_in_project(database_dir, project_dir):
        keys.append("vectordb.database_dir")
    return keys


def _strip_project_denied_keys(cfg: dict, project_dir: str | None) -> dict:
    """Drop project-forbidden keys from a project layer in place.

    Removes GLOBAL_ONLY_KEYS, the `path` override of every sandbox profile,
    and a `vectordb.database_dir` that does not resolve inside project_dir.
    """
    for dotted in GLOBAL_ONLY_KEYS:
        _pop_dotted(cfg, dotted)
    sandbox = cfg.get("sandbox")
    profiles = sandbox.get("profiles") if isinstance(sandbox, dict) else None
    if isinstance(profiles, dict):
        for profile in profiles.values():
            if isinstance(profile, dict):
                profile.pop("path", None)
    if not _database_dir_in_project(_get_dotted(cfg, "vectordb.database_dir"), project_dir):
        _pop_dotted(cfg, "vectordb.database_dir")
    return cfg


def _user_config_path() -> str:
    """Path of the user (global) configuration file."""
    return os.path.join(utils.get_config_home(), "arkai.yaml")


def load_user_config() -> dict:
    """Load the user (global) configuration file; empty dict when absent."""
    path = _user_config_path()
    if not os.path.exists(path):
        return {}
    loaded = utils.load_yaml(path) or {}
    return loaded if isinstance(loaded, dict) else {}


def _user_config_value(user_config: dict, dotted: str):
    """Read a dotted key from a user config layer of unknown shape."""
    node: Any = user_config
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _persist_to_user_allowlist(allowlist_key: str, value: str) -> None:
    """Append value to an allowlist in the user config file.

    Reads the user file fresh and writes back only that allowlist entry, so
    concurrent edits to other keys are preserved.
    """
    from arkai import utils as _utils

    path = _user_config_path()
    fresh = load_user_config()
    parent, _, leaf = allowlist_key.rpartition(".")
    node = fresh
    for part in parent.split(".") if parent else []:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    entries = node.get(leaf)
    if not isinstance(entries, list):
        entries = []
    if value not in entries:
        entries.append(value)
    node[leaf] = entries
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _utils.save_yaml(path, fresh)


def _prompt_trust(message: str) -> bool:
    """Ask the user for a persistent trust decision; False when non-interactive."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return False
    try:
        answer = input(f"{message} [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def is_model_value_allowed(
    user_config: dict,
    allowlist_key: str,
    value: str,
    builtin: tuple[str, ...] | None = None,
) -> bool:
    """Whether a project-selected model value is trusted by the user config.

    Trusted when the value is in the user allowlist for the key, equals the
    user config's own value for that key, or is one of the built-in models.
    """
    if not isinstance(user_config, dict):
        return False
    if builtin and value in builtin:
        return True
    entries = _user_config_value(user_config, allowlist_key)
    if isinstance(entries, list) and value in entries:
        return True
    own = _user_config_value(user_config, allowlist_key[: -len("_allowlist")])
    return own == value


def _apply_trust_gates(project_config: dict, user_config: dict, project_dir: str | None) -> dict:
    """Enforce TRUST_GATED_KEYS on a project layer in place.

    A project-selected model value is kept when trusted by the user config
    (allowlist, own value, or builtin); otherwise the user is prompted once
    and a persistent approval is saved to the user allowlist. Untrusted and
    unapproved values are dropped with a warning.
    """
    project_path = os.path.join(project_dir, ".arkai.yaml") if project_dir else ".arkai.yaml"
    for key, allowlist_key in TRUST_GATED_KEYS.items():
        value = _user_config_value(project_config, key)
        if not isinstance(value, str) or not value.strip():
            continue
        builtin = BUILTIN_EMBEDDING_MODELS if key == "rag.embedding_model" else None
        if is_model_value_allowed(user_config, allowlist_key, value, builtin):
            continue
        if _prompt_trust(
            f"The project configuration at {project_path} selects {key} '{value}'.\n"
            f"Allow this selection permanently (added to {allowlist_key} in the user config)?"
        ):
            _persist_to_user_allowlist(allowlist_key, value)
            continue
        utils.warn(f"{key} value from the project .arkai.yaml is not trusted; it is ignored")
        _pop_dotted(project_config, key)
    return project_config


def _gate_project_volumes(project_config: dict, user_config: dict, project_dir: str | None) -> dict:
    """Demote untrusted read-write project volumes to read-only mounts.

    `:ro` entries pass unchanged. An rw entry is kept only when the exact
    entry is trusted by the user config (sandbox.volume_allowlist or one of
    the user's own sandbox.volume entries) or approved at a one-time prompt;
    otherwise it is demoted to `<path>:ro` with a warning.
    """
    project_path = os.path.join(project_dir, ".arkai.yaml") if project_dir else ".arkai.yaml"
    allowlist = _user_config_value(user_config, SANDBOX_VOLUME_ALLOWLIST_KEY)
    allowlist = allowlist if isinstance(allowlist, list) else []
    user_volumes = _user_config_value(user_config, "sandbox.volume")
    user_volumes = user_volumes if isinstance(user_volumes, list) else []

    def gate(entries) -> None:
        if not isinstance(entries, list):
            return
        for index, entry in enumerate(entries):
            if not isinstance(entry, str):
                continue
            path, separator, flag = entry.partition(":")
            if separator and flag == "ro":
                continue
            if entry in allowlist or entry in user_volumes:
                continue
            if _prompt_trust(
                f"The project configuration at {project_path} mounts {entry} read-write.\n"
                f"Allow this mount permanently (added to {SANDBOX_VOLUME_ALLOWLIST_KEY} "
                "in the user config)?"
            ):
                _persist_to_user_allowlist(SANDBOX_VOLUME_ALLOWLIST_KEY, entry)
                continue
            utils.warn(
                f"{entry} from the project .arkai.yaml is not trusted read-write; "
                "mounting it read-only"
            )
            entries[index] = f"{path}:ro"

    sandbox = project_config.get("sandbox")
    if isinstance(sandbox, dict):
        gate(sandbox.get("volume"))
        profiles = sandbox.get("profiles")
        if isinstance(profiles, dict):
            for profile in profiles.values():
                if isinstance(profile, dict):
                    gate(profile.get("volume"))
    return project_config


def load_config(project_dir: str | None = ".") -> dict:
    """Load configuration from user and project, merge, return combined config.

    Precedence: defaults < user config < project config. If project_dir is None,
    project configuration is ignored. Global-only namespaces (`server`,
    `wtmcp`, `vectordb`), global-only keys (executable paths), and trust-gated
    model selections are enforced on the project layer: untrusted project
    values are dropped (or demoted, for read-write volumes) with a warning,
    and the user config and defaults prevail.
    """
    # Start with defaults (deep copy to prevent mutation of module-level DEFAULTS)
    config = copy.deepcopy(DEFAULTS)

    # Load user config if exists
    user_config: dict = {}
    user_config_path = _user_config_path()
    if os.path.exists(user_config_path):
        user_config = utils.load_yaml(user_config_path) or {}
        if not isinstance(user_config, dict):
            user_config = {}
        config = utils.merge_configs(config, user_config)

    # Load project config if exists
    if project_dir is not None:
        project_config_path = os.path.join(project_dir, ".arkai.yaml")
        if os.path.exists(project_config_path):
            project_config = utils.load_yaml(project_config_path) or {}
            if isinstance(project_config, dict):
                project_config = _strip_global_only(
                    copy.deepcopy(project_config), project_dir=project_dir
                )
                project_config = _strip_project_denied_keys(project_config, project_dir)
                project_config = _gate_project_volumes(project_config, user_config, project_dir)
                project_config = _apply_trust_gates(project_config, user_config, project_dir)
            config = utils.merge_configs(config, project_config)

    return config


def validate_config(
    config: dict,
    require_model: bool = True,
    warn_missing_model: bool = True,
    allow_global_only: bool = True,
    project_dir: str | None = None,
) -> bool:
    """Validate config schema, required fields, mutual exclusivity.

    Args:
        config: Configuration dictionary to validate
        require_model: If True, require inference.model.
            If False, allow missing model when inference service is available.
        warn_missing_model: If True, warn when inference.model is absent but optional.
        allow_global_only: If False, project-scope validation: global-only
            namespaces and keys present in the file are reported as warnings
            and ignored (never valid config); used when validating a project
            `.arkai.yaml`.
        project_dir: Directory of the file being validated; used to judge a
            project-set `vectordb.database_dir`. Only read in project scope.

    Returns:
        True if valid, False if any errors found (errors printed to stderr).
    """
    valid = True

    if not allow_global_only:
        namespace_keys = [
            key
            for key in _global_only_keys_present(config)
            # An in-project database_dir is exempt from the vectordb strip;
            # report only the remaining vectordb keys via the conflicts list.
            if key != "vectordb.database_dir"
            or not _database_dir_in_project(
                _get_dotted(config, "vectordb.database_dir"), project_dir
            )
        ]
        for key in namespace_keys + _project_denied_conflicts(config, project_dir):
            utils.warn(
                f"{key} is a global setting; it is ignored in the project "
                ".arkai.yaml and taken from the user config file"
            )

    # Check agent name
    agent_name = get_config_value(config, "agent.name")
    if not agent_name:
        utils.warn(f"agent.name is not defined. Using {get_config_value(DEFAULTS, 'agent.name')}")
    elif agent_name not in VALID_AGENTS:
        utils.error(f"agent.name must be one of {VALID_AGENTS}, got {agent_name}")
        valid = False

    agent_config = config.get("agent", {})
    cloud_config = agent_config.get("cloud", {}) if isinstance(agent_config, dict) else {}
    agent_mode = agent_config.get("mode", "local") if isinstance(agent_config, dict) else None
    if agent_mode not in AGENT_MODES:
        utils.error(f"agent.mode must be one of {', '.join(AGENT_MODES)}")
        valid = False

    omp_config = agent_config.get("omp", {}) if isinstance(agent_config, dict) else {}
    if omp_config is None:
        omp_config = {}
    if not isinstance(omp_config, dict):
        utils.error("agent.omp must be a mapping")
        valid = False
    elif "text_checking" in omp_config:
        text_checking = omp_config["text_checking"]
        if text_checking is not None and not isinstance(text_checking, bool):
            utils.error("agent.omp.text_checking must be a boolean")
            valid = False

    if cloud_config is None:
        cloud_config = {}
    if not isinstance(cloud_config, dict):
        utils.error("agent.cloud must be a mapping")
        valid = False
    else:
        cloud_service = cloud_config.get("default")
        if cloud_service is not None and (
            not isinstance(cloud_service, str) or cloud_service.lower() not in CLOUD_SERVICES
        ):
            utils.error(f"agent.cloud.default must be one of {', '.join(CLOUD_SERVICES)}")
            valid = False

        if cloud_config.get("custom") is not None:
            from arkai.cloud_provider import normalize_custom_cloud_config

            try:
                normalize_custom_cloud_config(cloud_config["custom"])
            except ValueError as error:
                utils.error(str(error))
                valid = False

    # Check inference config
    inference_backend = get_config_value(config, "inference.backend", "llama-cpp")
    from arkai.inference_backend import get_backend_names

    supported_backends = get_backend_names()
    if inference_backend not in supported_backends:
        utils.error(
            f"inference.backend must be one of {supported_backends}, got {inference_backend}"
        )
        valid = False

    model = get_config_value(config, "inference.model")
    inference = config.get("inference", {})
    if not isinstance(inference, dict):
        inference = {}
    if not _validate_sampling_settings("inference", inference):
        valid = False
    if "splash" in inference:
        from arkai.model_splash import splash_options

        try:
            splash_options(config)
        except ValueError as error:
            utils.error(str(error))
            valid = False

    profiles = get_config_value(config, "inference.profiles", {})
    if profiles and not isinstance(profiles, dict):
        utils.error("inference.profiles must be a mapping of names to model settings")
        valid = False
    elif isinstance(profiles, dict):
        for model_name, model_settings in profiles.items():
            if not isinstance(model_settings, dict) or not model_settings.get("model"):
                utils.error(f"inference.profiles.{model_name}.model is required")
                valid = False
            elif not _validate_sampling_settings(
                f"inference.profiles.{model_name}", model_settings
            ):
                valid = False

    if isinstance(profiles, dict) and profiles and not model:
        model = next(iter(profiles))

    if inference_backend == "strata":
        from arkai.model_strata import strata_model_parts

        model_candidates = [model] if model else []
        if isinstance(profiles, dict):
            model_candidates.extend(
                settings.get("model") for settings in profiles.values() if settings
            )
        for candidate in model_candidates:
            if not isinstance(candidate, str) or not candidate:
                continue
            try:
                strata_model_parts(candidate)
            except ValueError as error:
                utils.error(f"inference.model: {error}")
                valid = False

    if not model:
        if require_model:
            utils.error("inference.model is required to start inference server")
            valid = False
        elif warn_missing_model:
            utils.warn("No model configured; will use available inference service")

    # Check server config
    server = config.get("server")
    if server is not None and not isinstance(server, dict):
        utils.error("server must be a mapping")
        valid = False
    else:
        server_section = server or {}
        server_enabled = server_section.get("enabled", True)
        if not isinstance(server_enabled, bool):
            utils.error(f"server.enabled must be a boolean, got {server_enabled!r}")
            valid = False
        server_cache_credentials = server_section.get("cache_credentials", True)
        if not isinstance(server_cache_credentials, bool):
            utils.error(
                f"server.cache_credentials must be a boolean, got {server_cache_credentials!r}"
            )
            valid = False
        server_port = get_config_value(config, "server.port", 8765)
        if not isinstance(server_port, int) or isinstance(server_port, bool):
            utils.error(f"server.port must be an integer 1024-65535, got {server_port!r}")
            valid = False
        elif not (1024 <= server_port <= 65535):
            utils.error(f"server.port must be 1024-65535, got {server_port}")
            valid = False

    # Check port ranges
    inference_port = get_config_value(config, "inference.port", 8081)
    wtmcp_port = get_config_value(config, "wtmcp.port", 8080)
    vectordb_port = get_config_value(config, "vectordb.port", 8082)

    if not (1024 <= inference_port <= 65535):
        utils.error(f"inference.port must be 1024-65535, got {inference_port}")
        valid = False
    if not (1024 <= wtmcp_port <= 65535):
        utils.error(f"wtmcp.port must be 1024-65535, got {wtmcp_port}")
        valid = False
    if not (1024 <= vectordb_port <= 65535):
        utils.error(f"vectordb.port must be 1024-65535, got {vectordb_port}")
        valid = False

    # Check vectordb vendor and engine
    vectordb_vendor = get_config_value(config, "vectordb.vendor", "qdrant")
    if vectordb_vendor not in ("chromadb", "qdrant"):
        utils.error(f"vectordb.vendor must be 'chromadb' or 'qdrant', got {vectordb_vendor}")
        valid = False

    vectordb_engine = get_config_value(config, "vectordb.engine", "auto")
    if vectordb_engine not in ("auto", "podman", "apple", "docker"):
        utils.error(
            f"vectordb.engine must be 'auto', 'podman', 'apple' or 'docker', got {vectordb_engine}"
        )
        valid = False

    # Check RAG configuration
    chunk_size = get_config_value(config, "rag.chunk_size", 512)
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        utils.error(f"rag.chunk_size must be positive integer, got {chunk_size}")
        valid = False

    chunk_overlap = get_config_value(config, "rag.chunk_overlap", 50)
    if not isinstance(chunk_overlap, int) or chunk_overlap < 0:
        utils.error(f"rag.chunk_overlap must be non-negative integer, got {chunk_overlap}")
        valid = False

    if chunk_overlap >= chunk_size:
        utils.error(
            f"rag.chunk_overlap ({chunk_overlap}) must be less than rag.chunk_size ({chunk_size})"
        )
        valid = False

    # Check numeric fields
    gpu_layers = get_config_value(config, "inference.gpu_layers", -1)
    if gpu_layers != -1 and not isinstance(gpu_layers, int):
        utils.error(f"inference.gpu_layers must be integer or -1, got {gpu_layers}")
        valid = False

    context_size = get_config_value(config, "inference.context_size", 65536)
    parsed = parse_context_size(context_size)
    if parsed is None:
        utils.error(f"inference.context_size must be positive integer, got {context_size}")
        valid = False
    else:
        # Replace string value with parsed int for consistency
        if isinstance(context_size, str):
            config.setdefault("inference", {})["context_size"] = parsed

    startup_timeout = get_config_value(config, "inference.startup_timeout", 600)
    if not isinstance(startup_timeout, int) or startup_timeout <= 0:
        utils.error(f"inference.startup_timeout must be a positive integer, got {startup_timeout}")
        valid = False

    # Validate skills directories
    try:
        get_skills_directories(config)
    except RuntimeError as error:
        utils.error(str(error))
        valid = False

    # Validate sandbox volumes at root level
    root_volumes = get_config_value(config, "sandbox.volume", [])
    if root_volumes:
        err = utils.validate_volumes(root_volumes)
        if err:
            utils.error(f"sandbox.volume: {err}")
            valid = False

    # Validate sandbox environment at root level
    root_env = get_config_value(config, "sandbox.environment")
    if root_env is not None:
        err = utils.validate_environment(root_env)
        if err:
            utils.error(f"sandbox.environment: {err}")
            valid = False

    # Validate volumes and environment in each sandbox profile
    profiles = get_config_value(config, "sandbox.profiles", {})
    if profiles:
        for profile_name, profile in profiles.items():
            if not isinstance(profile, dict):
                continue
            profile_vols = profile.get("volume", [])
            if profile_vols:
                err = utils.validate_volumes(profile_vols)
                if err:
                    utils.error(f"sandbox.profiles.{profile_name}.volume: {err}")
                    valid = False
            profile_env = profile.get("environment")
            if profile_env is not None:
                err = utils.validate_environment(profile_env)
                if err:
                    utils.error(f"sandbox.profiles.{profile_name}.environment: {err}")
                    valid = False

    return valid


def _validate_sampling_settings(path: str, settings: dict) -> bool:
    """Validate sampling settings at a configuration path."""
    valid = True
    for setting in settings:
        if setting in MODEL_SETTINGS and not isinstance(settings[setting], (int, float)):
            utils.error(f"{path}.{setting} must be numeric")
            valid = False
    return valid


def resolve_model(config: dict) -> tuple[str, dict[str, float | int]]:
    """Resolve the selected model reference and its backend sampling settings."""
    selected = get_config_value(config, "inference.model")
    inference = config.get("inference", {})
    defaults = (
        {key: inference[key] for key in MODEL_SETTINGS if key in inference}
        if isinstance(inference, dict)
        else {}
    )
    profiles = get_config_value(config, "inference.profiles", {})
    if isinstance(profiles, dict) and profiles:
        if selected is None:
            selected = next(iter(profiles))
        settings = profiles.get(selected)
        if isinstance(settings, dict):
            model = settings.get("model")
            if model:
                defaults.update({key: settings[key] for key in MODEL_SETTINGS if key in settings})
                return model, defaults
    if not selected:
        raise RuntimeError("inference.model is required to start inference server")
    return selected, defaults


def get_skills_directories(cfg: dict) -> list[str]:
    """Resolve the configured skill directories to absolute paths.

    Reads ``skills.directories`` from the merged configuration. Entries may be
    absolute, ``~``-relative, or relative to the current working directory.
    ``~`` is expanded, relative paths are resolved against ``os.getcwd()``,
    duplicates are removed preserving order, and every entry must be an
    existing directory.

    Returns:
        Absolute paths of the configured skill directories.

    Raises:
        RuntimeError: If the value is not a list of non-empty strings or a
            directory does not exist. The message names the offending path.
    """
    skills = cfg.get("skills", {})
    if skills is None:
        return []
    if not isinstance(skills, dict):
        raise RuntimeError(f"skills must be a mapping, got {skills!r}")
    directories = skills.get("directories", [])
    if directories is None:
        return []
    if not isinstance(directories, list):
        raise RuntimeError(f"skills.directories must be a list, got {directories!r}")
    resolved: list[str] = []
    for entry in directories:
        if not isinstance(entry, str) or not entry.strip():
            raise RuntimeError(
                f"skills.directories entries must be non-empty strings, got {entry!r}"
            )
        expanded = utils.expand_home_path(entry.strip())
        if not os.path.isabs(expanded):
            expanded = os.path.join(os.getcwd(), expanded)
        expanded = str(Path(expanded).resolve())
        if expanded not in resolved:
            resolved.append(expanded)
    for path in resolved:
        if not os.path.isdir(path):
            raise RuntimeError(f"skills.directories: directory does not exist: {path}")
    return resolved


def get_config_value(config: dict, key: str, default: Any = None) -> Any:
    """Get nested config value using dot notation (e.g., 'inference.port')."""
    parts = key.split(".")
    value = config
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part)
        else:
            return default
    return value if value is not None else default


def cmd_config_validate(config_file: str | None = None) -> None:
    """Validate configuration file.

    Args:
        config_file: Optional path to config file (default: .arkai.yaml)
    """
    global_path = os.path.join(utils.get_config_home(), "arkai.yaml")
    if config_file is None:
        config_file = ".arkai.yaml"
    is_project_scope = os.path.realpath(config_file) != os.path.realpath(global_path)

    cfg = utils.load_yaml(config_file)
    if not validate_config(
        cfg,
        require_model=False,
        allow_global_only=not is_project_scope,
        project_dir=os.path.dirname(os.path.abspath(config_file)) if is_project_scope else None,
    ):
        sys.exit(2)
    utils.info(f"Configuration valid: {config_file}")


def cmd_config_init(
    tui: bool = False, init_global: bool = False, init_project: bool = False
) -> None:
    """Initialize a new configuration file.

    Default scope is the project ``.arkai.yaml``; ``--global`` targets the
    user configuration file. Fails if the target file already exists.

    Args:
        tui: Customize the new configuration in a terminal UI before writing.
        init_global: Initialize the user (global) configuration file.
        init_project: Initialize the project .arkai.yaml (default).
    """
    if init_global and init_project:
        raise RuntimeError("--global and --project are mutually exclusive")

    if init_global:
        config_file = os.path.join(utils.get_config_home(), "arkai.yaml")
    else:
        config_file = ".arkai.yaml"

    if os.path.exists(config_file):
        raise RuntimeError(f"Configuration file already exists: {config_file}")

    # Create default config
    default_config = {
        "agent": {
            "name": "opencode",
        },
        "inference": {
            "enabled": True,
            "backend": "llama-cpp",
            "port": 8081,
            "gpu_layers": -1,
            "context_size": 65536,
        },
        "wtmcp": {
            "port": 8080,
        },
        "sandbox": {
            "enabled": True,
            "memory_mb": 2048,
            "cpus": 200,
            "pids": 256,
            "timeout": 0,
        },
    }

    if tui:
        from arkai import config_editor

        global_path = os.path.join(utils.get_config_home(), "arkai.yaml")
        if init_global:
            user = {}
            project = utils.load_yaml(".arkai.yaml") or {} if os.path.exists(".arkai.yaml") else {}
        else:
            user = utils.load_yaml(global_path) or {} if os.path.exists(global_path) else {}
            project = {}
        project = _strip_global_only(copy.deepcopy(project))
        merged = utils.merge_configs(utils.merge_configs(copy.deepcopy(DEFAULTS), user), project)
        if not config_editor.run_editor(default_config, merged, user, project, config_file):
            utils.warn("Initialization cancelled; no configuration file written")
            return

    utils.save_yaml(config_file, default_config)
    utils.info(f"Configuration initialized: {config_file}")


def cmd_config_edit(edit_global: bool = False, edit_project: bool = False) -> None:
    """Edit configuration in the terminal field editor.

    Default target is the project ``.arkai.yaml`` when it exists, else the
    user configuration file. The global file is created on save if missing.
    """
    if edit_global and edit_project:
        raise RuntimeError("--global and --project are mutually exclusive")

    global_path = os.path.join(utils.get_config_home(), "arkai.yaml")
    project_path = ".arkai.yaml"

    if edit_project:
        if not os.path.exists(project_path):
            raise RuntimeError(
                "No project configuration file found; run 'arkai config init' or use --global"
            )
        target_path = project_path
    elif edit_global:
        target_path = global_path
    else:
        target_path = project_path if os.path.exists(project_path) else global_path

    if target_path == global_path:
        user = utils.load_yaml(global_path) or {} if os.path.exists(global_path) else {}
        project = {}
    else:
        user = utils.load_yaml(global_path) or {} if os.path.exists(global_path) else {}
        project = utils.load_yaml(project_path) or {} if os.path.exists(project_path) else {}
    if target_path == global_path:
        merged_project = project
    else:
        merged_project = _strip_global_only(copy.deepcopy(project))
    target = user if target_path == global_path else project
    merged = utils.merge_configs(utils.merge_configs(copy.deepcopy(DEFAULTS), user), merged_project)

    from arkai import config_editor

    if config_editor.run_editor(target, merged, user, project, target_path):
        utils.save_yaml(target_path, target)
        utils.info(f"Configuration saved: {target_path}")
