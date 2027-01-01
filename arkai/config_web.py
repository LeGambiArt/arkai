"""Server-side logic for the GUI global (user-scope) configuration editor.

Pure-ish helpers behind the ``GET/PUT /api/global-config`` endpoints. No HTTP
types live here; ``server.py`` translates to and from HTTP. Validators are
reused from ``config_editor``, ``cloud_provider``, ``sandbox`` and ``config``;
only small adapters are added on top.
"""

import contextlib
import copy
import hashlib
import io
import json
import os
import re
from typing import Any

import yaml

from arkai import config as arkai_config
from arkai import config_editor, utils
from arkai.cloud_provider import (
    _SUPPORTED_CUSTOM_PROTOCOLS,
    _normalize_api_key,
    _normalize_base_url,
)
from arkai.config import DEFAULTS, GLOBAL_ONLY_NAMESPACES, MODEL_SETTINGS
from arkai.config_editor import (
    _MISSING,
    ALL_FIELDS,
    COLLECTIONS,
    Field,
    nested_delete,
    nested_get,
    nested_set,
)


class GlobalConfigError(Exception):
    """Save/load failure carrying structured field errors."""

    def __init__(self, errors: list[dict], conflict: bool = False, current_hash: str | None = None):
        self.errors = errors
        self.conflict = conflict
        self.current_hash = current_hash
        message = errors[0]["message"] if errors else "global configuration error"
        super().__init__(message)


def global_config_path() -> str:
    """Return the user-scope (global) configuration file path."""
    return os.path.join(utils.get_config_home(), "arkai.yaml")


def compute_hash(user_config: dict) -> str:
    """Return a stable semantic hash of a parsed user configuration."""
    try:
        dumped = yaml.safe_dump(user_config, sort_keys=True)
    except TypeError:
        # Mixed-type mapping keys cannot be sorted; hash in document order.
        dumped = yaml.safe_dump(user_config, sort_keys=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


# --- partition ------------------------------------------------------------

_MANAGED_PREFIXES = tuple(spec.prefix for spec in COLLECTIONS)
_SKILLS_FIELD = Field("skills.directories", "Skills directories", "str")
_EXTRA_MANAGED_KEYS = {"skills.directories"}


def _is_global_only_key(dotted: str) -> bool:
    root = str(dotted).split(".", 1)[0]
    if root in GLOBAL_ONLY_NAMESPACES or any(
        str(dotted).startswith(ns + ".") for ns in GLOBAL_ONLY_NAMESPACES
    ):
        return True
    return any(
        str(dotted) == key or str(dotted).startswith(key + ".")
        for key in arkai_config.GLOBAL_ONLY_KEYS
    )


def _managed_keys(scope: str = "global") -> set[str]:
    keys = {field.key for field in ALL_FIELDS} | _EXTRA_MANAGED_KEYS | set(_MANAGED_PREFIXES)
    if scope == "project":
        keys = {k for k in keys if not _is_global_only_key(k)}
    return keys


def partition(user: dict, scope: str = "global") -> tuple[dict, list[dict]]:
    """Split a user config into managed keys and unmanaged (custom) entries.

    Returns ``(managed, custom_keys)`` where ``managed`` keeps every key the
    GUI manages (its whole subtree) and ``custom_keys`` lists every unmanaged
    subtree as ``{"key": dotted, "yaml": <YAML text>}``. In the project scope,
    global-only namespaces (``server``) are reported as custom keys flagged
    ``global_only`` so the editor can hide them; they are dropped on save.
    """
    managed: dict = {}
    custom: list[dict] = []
    managed_keys = _managed_keys(scope)

    def is_parent_of_managed(d: str) -> bool:
        prefix = d + "."
        return any(k.startswith(prefix) for k in managed_keys)

    def walk(node: dict, path: str) -> None:
        for key, value in node.items():
            part = str(key)
            d = f"{path}.{part}" if path else part
            if d in managed_keys:
                nested_set(managed, d, value)
                continue
            if isinstance(value, dict) and is_parent_of_managed(d):
                walk(value, d)
                continue
            text = yaml.safe_dump(value, default_flow_style=False).strip()
            entry = {"key": d, "yaml": text}
            if scope == "project" and _is_global_only_key(d):
                entry["global_only"] = True
            custom.append(entry)

    walk(user, "")
    return managed, custom


def _iter_leaves(node: Any, path: str = ""):
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{path}.{key}" if path else str(key)
            yield from _iter_leaves(value, child)
    else:
        yield path, node


def _check_json_representable(managed: dict) -> None:
    for key, value in _iter_leaves(managed):
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            raise GlobalConfigError(
                [
                    {
                        "key": key,
                        "message": "value is not JSON-representable; edit with `arkai config edit`",
                    }
                ]
            ) from None


# --- schema ---------------------------------------------------------------

_WIDGET_BY_KIND = {
    "bool": "tribool",
    "choice": "select",
    "protocol": "select",
    "int": "int",
    "float": "float",
    "context": "context",
    "str": "text",
    "url": "text",
    "api_key": "api_key",
}


def _field_json(field: Field) -> dict:
    data: dict[str, Any] = {
        "key": field.key,
        "label": field.label,
        "kind": field.kind,
        "minimum": field.minimum,
        "maximum": field.maximum,
        "default": nested_get(DEFAULTS, field.key),
        "widget": _WIDGET_BY_KIND.get(field.kind, "text"),
    }
    if data["default"] is _MISSING:
        data["default"] = None
    if field.kind == "choice":
        data["choices"] = list(config_editor.field_choices(field))
        data["allows_unset"] = True
    elif field.kind == "protocol":
        data["kind"] = "choice"
        data["raw_kind"] = "protocol"
        data["choices"] = sorted(_SUPPORTED_CUSTOM_PROTOCOLS)
        data["allows_unset"] = True
    elif field.kind == "bool":
        data["allows_unset"] = True
    elif field.kind == "api_key":
        data["allows_unset"] = True
    return data


def _skills_field_json() -> dict:
    return {
        "key": "skills.directories",
        "label": "Directories",
        "kind": "str",
        "minimum": None,
        "maximum": None,
        "default": nested_get(DEFAULTS, "skills.directories"),
        "widget": "string_list",
        "note": "list of directories",
    }


def _collection_kind(prefix: str) -> str:
    return {
        "inference.profiles": "inference_profiles",
        "sandbox.profiles": "sandbox_profiles",
        "agent.cloud.custom.providers": "cloud_providers",
    }[prefix]


def _collection_json(spec) -> dict:
    members: list[dict] = []
    for member in spec.members:
        data = {
            "key": member.key,
            "label": member.label,
            "kind": member.kind,
            "minimum": member.minimum,
            "maximum": member.maximum,
            "widget": _WIDGET_BY_KIND.get(member.kind, "text"),
        }
        if member.kind == "protocol":
            data["kind"] = "choice"
            data["choices"] = sorted(_SUPPORTED_CUSTOM_PROTOCOLS)
            data["allows_unset"] = True
        if member.kind == "bool":
            data["allows_unset"] = True
        if spec.prefix == "inference.profiles" and member.key == "model":
            data["required"] = True
        members.append(data)
    if spec.prefix == "sandbox.profiles":
        members.append({"key": "volume", "label": "Volume", "kind": "str", "widget": "volume_list"})
        members.append(
            {"key": "environment", "label": "Environment", "kind": "str", "widget": "env_map"}
        )
    if spec.prefix == "agent.cloud.custom.providers":
        members.append(
            {"key": "api_key", "label": "Api key", "kind": "api_key", "widget": "api_key"}
        )
        members.append(
            {"key": "models", "label": "Models", "kind": "models", "widget": "models_table"}
        )
        members.append({"key": "__id", "label": "Provider id", "kind": "str", "widget": "readonly"})
    return {
        "title": spec.title,
        "prefix": spec.prefix,
        "kind": _collection_kind(spec.prefix),
        "required": list(spec.required),
        "extra_keys": list(config_editor.collection_extra_keys(spec)),
        "members": members,
    }


def build_schema(scope: str = "global") -> dict:
    """Return the serialized field registry consumed by the GUI dialog.

    The project scope omits global-only namespaces (``server``); the user's
    machine hosts the GUI, so those keys may only live in the global file.
    """
    groups = []
    for name, fields in config_editor.FIELD_GROUPS.items():
        if scope == "project" and _global_only_fields(fields):
            continue
        project_fields = [
            field for field in fields if scope != "project" or not _is_global_only_key(field.key)
        ]
        if not project_fields:
            continue
        groups.append({"name": name, "fields": [_field_json(field) for field in project_fields]})
    groups.append({"name": "Skills", "fields": [_skills_field_json()]})
    collections = [_collection_json(spec) for spec in COLLECTIONS]
    return {"groups": groups, "collections": collections}


def _global_only_fields(fields) -> bool:
    return bool(fields) and all(
        field.key.split(".", 1)[0] in GLOBAL_ONLY_NAMESPACES for field in fields
    )


# --- load -----------------------------------------------------------------


def _read_yaml_dict(path: str) -> dict:
    """Read a YAML mapping from path; {} when missing. Raises GlobalConfigError otherwise."""
    if not os.path.exists(path):
        return {}
    try:
        user = utils.load_yaml(path)
    except FileNotFoundError:
        return {}
    except Exception as error:
        raise GlobalConfigError([{"key": path, "message": str(error)}]) from None
    if not isinstance(user, dict):
        raise GlobalConfigError(
            [{"key": path, "message": "top-level YAML value must be a mapping"}]
        )
    return user


def global_user_config() -> dict:
    """Return the raw (unmanaged-partitioned) global user configuration mapping."""
    return _read_yaml_dict(global_config_path())


def load_global_config() -> dict:
    """Return the GET /api/global-config payload."""
    path = global_config_path()
    user = _read_yaml_dict(path)
    managed, custom = partition(user, scope="global")
    _check_json_representable(managed)
    return {
        "path": path,
        "hash": compute_hash(user),
        "config": managed,
        "custom_keys": custom,
        "schema": build_schema("global"),
    }


def project_config_path(project_dir: str) -> str:
    """Return the path of the project-scope configuration file for project_dir."""
    return os.path.join(project_dir, ".arkai.yaml")


def load_project_config(project_dir: str) -> dict:
    """Return the GET /api/project-config payload for project_dir."""
    path = project_config_path(project_dir)
    user = _read_yaml_dict(path)
    managed, custom = partition(user, scope="project")
    _check_json_representable(managed)
    return {
        "path": path,
        "hash": compute_hash(user),
        "config": managed,
        "custom_keys": custom,
        "schema": build_schema("project"),
        "project": project_dir,
    }


# --- save: field validation -----------------------------------------------

_CONTEXT_PATTERN = re.compile(r"^[0-9]+[km]?$", re.IGNORECASE)
_MODEL_ENTRY_SIZE_FIELDS = {"context_window", "max_output_tokens"}


def _error(key: str, message: str) -> dict:
    return {"key": key, "message": message}


def _validate_managed_fields(config: dict) -> list[dict]:
    """Validate scalar managed keys in place; deletions happen here."""
    errors: list[dict] = []

    # skills.directories: list of strings; empty list deletes the key.
    skills_value = nested_get(config, "skills.directories")
    if skills_value is not _MISSING:
        if skills_value is None:
            nested_delete(config, "skills.directories")
        elif not isinstance(skills_value, list):
            errors.append(_error("skills.directories", "must be a list of strings"))
        else:
            bad = next(
                (e for e in skills_value if not isinstance(e, str) or not e.strip()),
                None,
            )
            if bad is not None:
                errors.append(_error("skills.directories", "entries must be non-empty strings"))
            elif skills_value:
                nested_set(config, "skills.directories", [e.strip() for e in skills_value])
            else:
                nested_delete(config, "skills.directories")

    for field in ALL_FIELDS:
        value = nested_get(config, field.key)
        if value is _MISSING:
            continue
        if value is None:
            nested_delete(config, field.key)
            continue
        if field.kind == "bool":
            if not isinstance(value, bool):
                errors.append(_error(field.key, "must be a boolean"))
            continue
        if field.kind in ("int", "float"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(_error(field.key, "must be a number"))
                continue
            ok, message, parsed = config_editor.validate_input(field, str(value))
            if not ok:
                errors.append(_error(field.key, message))
                continue
            nested_set(config, field.key, int(parsed) if field.kind == "int" else float(parsed))
            continue
        if field.kind == "context":
            if isinstance(value, bool):
                errors.append(_error(field.key, "must be a token size like 65536 or 64k"))
                continue
            if isinstance(value, int):
                if value <= 0:
                    errors.append(_error(field.key, "must be a positive integer"))
                continue
            if not isinstance(value, str) or not _CONTEXT_PATTERN.fullmatch(value.strip()):
                errors.append(_error(field.key, "must be a token size like 65536 or 64k"))
                continue
            ok, message, parsed = config_editor.validate_input(field, value.strip())
            if not ok:
                errors.append(_error(field.key, message))
            continue
        if field.kind == "choice":
            if not isinstance(value, str):
                errors.append(_error(field.key, "must be a string"))
                continue
            if value == "":
                nested_delete(config, field.key)
            continue
        if field.kind in ("protocol", "url"):
            if not isinstance(value, str):
                errors.append(_error(field.key, "must be a string"))
                continue
            if value == "":
                nested_delete(config, field.key)
                continue
            raw = value.strip() if field.kind == "url" else value
            ok, message, parsed = config_editor.validate_provider_field(field, raw)
            if not ok:
                errors.append(_error(field.key, message))
                continue
            if field.kind == "url":
                nested_set(config, field.key, parsed)
            continue
        if field.kind == "str":
            if not isinstance(value, str):
                errors.append(_error(field.key, "must be a string"))
                continue
            if value == "":
                nested_delete(config, field.key)
            continue
        if field.kind == "api_key":
            try:
                normalized = _normalize_api_key(value, field.key)
            except ValueError as error:
                errors.append(_error(field.key, str(error).replace(f"{field.key} ", "", 1)))
                continue
            nested_set(config, field.key, normalized)
            continue
    return errors


def _validate_model_entry(entry: Any, prefix: str, model_ids: set[str]) -> list[dict]:
    errors: list[dict] = []
    if not isinstance(entry, dict):
        return [_error(prefix, "model entries must be mappings")]
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        errors.append(_error(f"{prefix}.id", "id is required"))
    else:
        model_id = model_id.strip()
        if model_id in model_ids:
            errors.append(_error(f"{prefix}.id", f"duplicate model id {model_id!r}"))
        model_ids.add(model_id)
    for key, value in entry.items():
        entry_path = f"{prefix}.{key}"
        if key == "id":
            continue
        if key == "name":
            if not isinstance(value, str) or not value.strip():
                errors.append(_error(entry_path, "must be a non-empty string"))
        elif key == "protocol":
            if value not in _SUPPORTED_CUSTOM_PROTOCOLS:
                errors.append(
                    _error(
                        entry_path,
                        "must be 'openai-completions', 'openai-responses', or 'anthropic-messages'",
                    )
                )
        elif key in _MODEL_ENTRY_SIZE_FIELDS:
            if utils.parse_token_size(value) is None:
                errors.append(_error(entry_path, "must be a positive integer or size like 64k"))
        elif key in {"reasoning", "supports_developer_role"}:
            if not isinstance(value, bool):
                errors.append(_error(entry_path, "must be a boolean"))
        # Unknown keys pass through.
    return errors


def _validate_api_key_member(value: Any, key: str) -> list[dict]:
    try:
        _normalize_api_key(value, key)
    except ValueError as error:
        return [_error(key, str(error).replace(f"{key} ", "", 1))]
    return []


def _validate_collections(config: dict) -> list[dict]:
    errors: list[dict] = []

    # --- inference.profiles ---
    profiles = nested_get(config, "inference.profiles")
    if profiles is not _MISSING:
        if not isinstance(profiles, dict):
            errors.append(
                _error("inference.profiles", "must be a mapping of names to model settings")
            )
        else:
            for name, value in profiles.items():
                prefix = f"inference.profiles.{name}"
                problem = config_editor.validate_profile_name([], name)
                if problem:
                    errors.append(_error(prefix, problem))
                    continue
                if not isinstance(value, dict):
                    errors.append(_error(prefix, "must be a mapping"))
                    continue
                model = value.get("model")
                if not isinstance(model, str) or not model.strip():
                    errors.append(_error(f"{prefix}.model", "model is required"))
                for setting in MODEL_SETTINGS:
                    setting_value = value.get(setting, _MISSING)
                    if setting_value is _MISSING:
                        continue
                    if isinstance(setting_value, bool) or not isinstance(
                        setting_value, (int, float)
                    ):
                        errors.append(_error(f"{prefix}.{setting}", "must be a number"))
                    elif setting_value < 0:
                        errors.append(_error(f"{prefix}.{setting}", "must be >= 0"))

    # --- sandbox.profiles ---
    sandbox_profiles = nested_get(config, "sandbox.profiles")
    if sandbox_profiles is not _MISSING:
        if not isinstance(sandbox_profiles, dict):
            errors.append(_error("sandbox.profiles", "must be a mapping of names to profiles"))
        else:
            for name, value in sandbox_profiles.items():
                prefix = f"sandbox.profiles.{name}"
                problem = config_editor.validate_profile_name([], name)
                if problem:
                    errors.append(_error(prefix, problem))
                    continue
                if not isinstance(value, dict):
                    errors.append(_error(prefix, "must be a mapping"))
                    continue
                for member, minimum in (("memory_mb", 1), ("cpus", 1), ("pids", 1), ("timeout", 0)):
                    member_value = value.get(member, _MISSING)
                    if member_value is _MISSING:
                        continue
                    if isinstance(member_value, bool) or not isinstance(member_value, int):
                        errors.append(_error(f"{prefix}.{member}", "must be an integer"))
                    elif member_value < minimum:
                        errors.append(_error(f"{prefix}.{member}", f"must be >= {minimum}"))
                path_value = value.get("path", _MISSING)
                if path_value is not _MISSING:
                    if not isinstance(path_value, str):
                        errors.append(_error(f"{prefix}.path", "must be a string"))
                    elif path_value == "":
                        del value["path"]
                volume_value = value.get("volume", _MISSING)
                if volume_value is not _MISSING:
                    problem_message = None
                    if not isinstance(volume_value, list) or not all(
                        isinstance(entry, str) for entry in volume_value
                    ):
                        problem_message = "must be a list of strings"
                    else:
                        problem_message = utils.validate_volumes(volume_value)
                    if problem_message:
                        errors.append(_error(f"{prefix}.volume", problem_message))
                environment_value = value.get("environment", _MISSING)
                if environment_value is not _MISSING:
                    problem_message = utils.validate_environment(environment_value)
                    if problem_message:
                        errors.append(_error(f"{prefix}.environment", problem_message))

    # --- agent.cloud.custom.providers ---
    custom_cloud = nested_get(config, "agent.cloud.custom")
    if custom_cloud is _MISSING:
        return errors
    if not isinstance(custom_cloud, dict):
        errors.append(_error("agent.cloud.custom", "must be a mapping"))
        return errors
    providers = custom_cloud.get("providers", _MISSING)
    if providers is _MISSING:
        return errors
    if not isinstance(providers, dict):
        errors.append(
            _error("agent.cloud.custom.providers", "must be a mapping of ids to providers")
        )
        return errors
    for provider_id, provider in providers.items():
        prefix = f"agent.cloud.custom.providers.{provider_id}"
        problem = config_editor.validate_provider_id([], provider_id)
        if problem:
            errors.append(_error(prefix, problem))
            continue
        if not isinstance(provider, dict):
            errors.append(_error(prefix, "must be a mapping"))
            continue
        name = provider.get("name", _MISSING)
        if name is not _MISSING:
            if not isinstance(name, str):
                errors.append(_error(f"{prefix}.name", "must be a string"))
            elif name == "":
                del provider["name"]
            elif not name.strip():
                errors.append(_error(f"{prefix}.name", "must be a non-empty string"))
        protocol = provider.get("protocol", _MISSING)
        if protocol is not _MISSING:
            if protocol == "":
                del provider["protocol"]
            elif protocol not in _SUPPORTED_CUSTOM_PROTOCOLS:
                errors.append(
                    _error(
                        f"{prefix}.protocol",
                        "must be 'openai-completions', 'openai-responses', or 'anthropic-messages'",
                    )
                )
        base_url = provider.get("base_url", _MISSING)
        if base_url is not _MISSING:
            if not isinstance(base_url, str):
                errors.append(_error(f"{prefix}.base_url", "must be a string"))
            elif base_url == "":
                del provider["base_url"]
            else:
                try:
                    normalized, _host = _normalize_base_url(base_url.strip(), f"{prefix}.base_url")
                    provider["base_url"] = normalized
                except ValueError as error:
                    errors.append(
                        _error(
                            f"{prefix}.base_url", str(error).replace(f"{prefix}.base_url ", "", 1)
                        )
                    )
        default_model = provider.get("default_model", _MISSING)
        if default_model is not _MISSING:
            if not isinstance(default_model, str):
                errors.append(_error(f"{prefix}.default_model", "must be a string"))
            elif default_model == "":
                del provider["default_model"]
            elif not default_model.strip():
                errors.append(_error(f"{prefix}.default_model", "must be a non-empty string"))
        discover_models = provider.get("discover_models", _MISSING)
        if discover_models is not _MISSING and not isinstance(discover_models, bool):
            errors.append(_error(f"{prefix}.discover_models", "must be a boolean"))
        api_key = provider.get("api_key", _MISSING)
        if api_key is not _MISSING:
            errors.extend(_validate_api_key_member(api_key, f"{prefix}.api_key"))
        models = provider.get("models", _MISSING)
        if models is not _MISSING:
            if not isinstance(models, list):
                errors.append(_error(f"{prefix}.models", "must be a list"))
            else:
                model_ids: set[str] = set()
                for index, entry in enumerate(models):
                    errors.extend(
                        _validate_model_entry(entry, f"{prefix}.models[{index}]", model_ids)
                    )
    return errors


def _apply_custom_keys(final: dict, custom_keys: Any, scope: str = "global") -> list[dict]:
    errors: list[dict] = []
    if not isinstance(custom_keys, list):
        return [_error("custom_keys", "must be a list of {key, yaml} entries")]
    if len(custom_keys) > 1000:
        return [_error("custom_keys", "too many custom keys (max 1000)")]
    managed_keys = _managed_keys(scope)

    def clobbers_managed(d: str) -> bool:
        prefix = d + "."
        return any(k.startswith(prefix) for k in managed_keys)

    for entry in custom_keys:
        if not isinstance(entry, dict):
            errors.append(_error("custom_keys", "entries must be mappings with key and yaml"))
            continue
        key = entry.get("key")
        yaml_text = entry.get("yaml")
        if not isinstance(key, str):
            errors.append(_error("custom_keys", "entry key must be a string"))
            continue
        key = key.strip()
        if scope == "project" and _is_global_only_key(key):
            if entry.get("global_only") is True:
                # Inert key carried over from the existing project file: drop it.
                continue
            errors.append(_error(key, f"{key} is a global setting; set it in the user config file"))
            continue
        problem = config_editor.validate_custom_key(key)
        if problem:
            errors.append(_error(key, problem))
            continue
        if clobbers_managed(key):
            errors.append(_error(key, "key is a prefix of a managed key; edit the group instead"))
            continue
        if yaml_text is None or (isinstance(yaml_text, str) and yaml_text.strip() == ""):
            continue  # empty YAML text: key omitted from the file
        if not isinstance(yaml_text, str):
            errors.append(_error(key, "yaml must be a string"))
            continue
        try:
            parsed = yaml.safe_load(yaml_text)
        except yaml.YAMLError as error:
            first = str(error).splitlines()[0] if str(error) else "invalid YAML"
            errors.append(_error(key, f"invalid YAML: {first}"))
            continue
        nested_set(final, key, parsed)
    return errors


def _validate_merged(merged: dict) -> list[dict]:
    captured = io.StringIO()
    with contextlib.redirect_stderr(captured):
        arkai_config.validate_config(merged, require_model=False, warn_missing_model=False)
    errors: list[dict] = []
    for line in captured.getvalue().splitlines():
        line = line.rstrip()
        if line.startswith("Error: "):
            errors.append(_error("", line[len("Error: ") :]))
    return errors


def _merged_validation_errors(final_user: dict) -> list[dict]:
    merged = utils.merge_configs(copy.deepcopy(DEFAULTS), final_user)
    return _validate_merged(merged)


# --- save -----------------------------------------------------------------


def save_global_config(body: dict) -> dict:
    """Validate and persist the user-scope configuration file."""
    if not isinstance(body, dict):
        raise GlobalConfigError([_error("", "request body must be a JSON object")])
    body_hash = body.get("hash")
    config = body.get("config")
    custom_keys = body.get("custom_keys", [])
    if not isinstance(body_hash, str) or not body_hash:
        raise GlobalConfigError([_error("hash", "hash must be a non-empty string")])
    if not isinstance(config, dict):
        raise GlobalConfigError([_error("config", "config must be a JSON object")])

    path = global_config_path()
    current = _read_yaml_dict(path)
    current_hash = compute_hash(current)
    if current_hash != body_hash:
        raise GlobalConfigError(
            [_error(path, "file changed on disk; reload and re-apply your edits")],
            conflict=True,
            current_hash=current_hash,
        )

    working = copy.deepcopy(config)
    errors = _validate_managed_fields(working)
    errors.extend(_validate_collections(working))
    if errors:
        raise GlobalConfigError(errors)

    final = working
    errors.extend(_apply_custom_keys(final, custom_keys))
    if errors:
        raise GlobalConfigError(errors)

    errors.extend(_merged_validation_errors(final))
    if errors:
        raise GlobalConfigError(errors)

    utils.save_yaml(path, final)
    return {"path": path, "hash": compute_hash(final), "written": True}


def save_project_config(body: dict, project_dir: str) -> dict:
    """Validate and persist the project-scope `<project_dir>/.arkai.yaml` file.

    The project file is validated as an overlay on top of the global user
    configuration; an unreadable global file fails the save.
    """
    if not isinstance(body, dict):
        raise GlobalConfigError([_error("", "request body must be a JSON object")])
    body_hash = body.get("hash")
    config = body.get("config")
    custom_keys = body.get("custom_keys", [])
    if not isinstance(body_hash, str) or not body_hash:
        raise GlobalConfigError([_error("hash", "hash must be a non-empty string")])
    if not isinstance(config, dict):
        raise GlobalConfigError([_error("config", "config must be a JSON object")])

    path = project_config_path(project_dir)
    current = _read_yaml_dict(path)
    current_hash = compute_hash(current)
    if current_hash != body_hash:
        raise GlobalConfigError(
            [_error(path, "file changed on disk; reload and re-apply your edits")],
            conflict=True,
            current_hash=current_hash,
        )

    working = copy.deepcopy(config)
    # Drop global-only namespaces and keys outright: a project file may not
    # carry them. Sandbox profiles may not override their `path` either, and a
    # project `vectordb.database_dir` must resolve inside the project.
    for namespace in GLOBAL_ONLY_NAMESPACES:
        nested_delete(working, namespace)
    for key in arkai_config.GLOBAL_ONLY_KEYS:
        nested_delete(working, key)
    sandbox = working.get("sandbox")
    profiles = sandbox.get("profiles") if isinstance(sandbox, dict) else None
    if isinstance(profiles, dict):
        for name, profile in profiles.items():
            if isinstance(profile, dict):
                profile.pop("path", None)
    database_dir = (
        working.get("vectordb", {}).get("database_dir")
        if isinstance(working.get("vectordb"), dict)
        else None
    )
    if not arkai_config._database_dir_in_project(database_dir, project_dir):
        if isinstance(working.get("vectordb"), dict):
            working["vectordb"].pop("database_dir", None)
    errors = _validate_managed_fields(working)
    errors.extend(_validate_collections(working))
    if errors:
        raise GlobalConfigError(errors)

    final = working
    errors.extend(_apply_custom_keys(final, custom_keys, scope="project"))
    if errors:
        raise GlobalConfigError(errors)

    if not final:
        current_had_global_only = isinstance(current, dict) and any(
            k in current for k in GLOBAL_ONLY_NAMESPACES
        )
        if body.get("delete") and current:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            return {"path": path, "hash": compute_hash({}), "written": True, "deleted": True}
        if current_had_global_only:
            # Save strips inert global-only keys: the project file is
            # rewritten without them (an empty mapping if nothing else
            # remains), never silently left in place.
            scrubbed = {k: v for k, v in current.items() if k not in GLOBAL_ONLY_NAMESPACES}
            utils.save_yaml(path, scrubbed)
            return {"path": path, "hash": compute_hash(scrubbed), "written": True}
        return {"path": path, "hash": compute_hash(current), "written": False}

    merged = utils.merge_configs(copy.deepcopy(DEFAULTS), global_user_config())
    merged = utils.merge_configs(merged, final)
    errors.extend(_validate_merged(merged))
    if errors:
        raise GlobalConfigError(errors)

    utils.save_yaml(path, final)
    return {"path": path, "hash": compute_hash(final), "written": True}
