"""Shared registry for Arkai GUI workspaces.

Workspaces are named views over the local GUI server. They are
URL-scoped (``?workspace=<token>``) and persisted in a YAML registry under the
runtime state directory. Each entry has a stable opaque ``token`` minted at
creation; the token — not the name — is the identity of a workspace. Sessions
store the token, so renaming a workspace (changing only ``name``) never
orphans sessions or open tabs.

Exactly one entry is the default workspace (``Workspace``): the entry named
``Workspace``. A legacy (pre-v2) or absent registry is initialized with a
default workspace; selecting the default via ``ensure_workspace(None)``
mints one if missing. It sorts first and is selected when no workspace is
named. Renaming it keeps the entry's identity and its sessions, but the
renamed workspace is no longer the default; selecting the default afterwards
mints a fresh entry. Passive reads never create it. GUI server sessions are
not restored across restarts, so a server start discards the registry via
``reset_workspaces()``; the next access re-initializes a fresh registry with
only the default workspace. This module owns validation and atomic persistence
of that registry; it is shared by ``arkai.server`` and ``arkai.gui``.
"""

import os
import secrets
import tempfile
import time
from contextlib import contextmanager

import yaml

from arkai import utils

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None

DEFAULT_WORKSPACE = "Workspace"
WORKSPACE_MAX_LENGTH = 80
WORKSPACE_TOKEN_BYTES = 16
MAX_TOKEN_LENGTH = 128


class WorkspaceNotFound(Exception):
    """Raised when a workspace token does not exist in the registry."""


class WorkspaceConflict(Exception):
    """Raised when a workspace name is already taken by another workspace."""


def _new_default_entry(tokens: set[str], now: float) -> dict:
    return {
        "token": _unique_token(tokens),
        "name": DEFAULT_WORKSPACE,
        "created_at": now,
        "last_opened_at": now,
    }


def workspace_path() -> str:
    """Return the path of the workspace registry file."""
    return os.path.join(utils.get_pid_dir(), "workspaces.yaml")


def normalize_workspace(value: object | None, source: str = "workspace") -> str:
    """Validate and normalize a workspace name.

    ``None`` yields the default workspace. An explicit empty string is
    rejected. A string is stripped, must be 1-80 characters, and must not
    contain control characters.
    """
    if value is None:
        return DEFAULT_WORKSPACE
    if not isinstance(value, str):
        raise ValueError(f"{source} must be a string, got {type(value).__name__}")
    name = value.strip()
    if not name:
        raise ValueError(f"{source} must be a nonempty string")
    if len(name) > WORKSPACE_MAX_LENGTH:
        raise ValueError(f"{source} must be at most {WORKSPACE_MAX_LENGTH} characters")
    for ch in name:
        if ord(ch) < 32 or ord(ch) == 127:
            raise ValueError(f"{source} must not contain control characters")
    return name


def normalize_workspace_token(value: object | None, source: str = "workspace") -> str:
    """Validate a workspace token (identity used by URLs and sessions)."""
    if value is None:
        raise ValueError(f"{source} must be a nonempty string")
    if not isinstance(value, str):
        raise ValueError(f"{source} must be a string, got {type(value).__name__}")
    token = value.strip()
    if not token:
        raise ValueError(f"{source} must be a nonempty string")
    if len(token) > MAX_TOKEN_LENGTH:
        raise ValueError(f"{source} must be at most {MAX_TOKEN_LENGTH} characters")
    for ch in token:
        if ord(ch) < 32 or ord(ch) == 127:
            raise ValueError(f"{source} must not contain control characters")
    return token


def _registry_error(path: str, problem: str) -> RuntimeError:
    return RuntimeError(f"invalid workspace registry {path}: {problem}")


def _read_registry(path: str) -> dict:
    """Read and validate the registry; return its metadata and entries.

    Returns ``{"version": int, "entries": list[dict]}``. Legacy entries
    without a ``token`` are returned with ``token=None``; the caller is
    responsible for minting tokens and writing the result back.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as e:
        raise _registry_error(path, f"malformed YAML: {e}") from e
    except OSError as e:
        raise _registry_error(path, f"could not read file: {e}") from e

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise _registry_error(path, "root must be a mapping")

    registry_version = data.get("version", 1)
    if not isinstance(registry_version, int) or isinstance(registry_version, bool):
        raise _registry_error(path, "'version' must be an integer")

    entries = data.get("workspaces", [])
    if not isinstance(entries, list):
        raise _registry_error(path, "'workspaces' must be a list")

    normalized: list[dict] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise _registry_error(path, f"entry {index} must be a mapping")
        name = entry.get("name")
        try:
            name = normalize_workspace(name)
        except ValueError as e:
            raise _registry_error(path, f"entry {index}: {e}") from e
        token = entry.get("token")
        if token is not None:
            try:
                token = normalize_workspace_token(token)
            except ValueError as e:
                raise _registry_error(path, f"entry {index} ({name!r}): {e}") from e
        created_at = entry.get("created_at")
        last_opened_at = entry.get("last_opened_at")
        fields = (("created_at", created_at), ("last_opened_at", last_opened_at))
        for field, field_value in fields:
            if not isinstance(field_value, (int, float)) or isinstance(field_value, bool):
                raise _registry_error(path, f"entry {index} ({name!r}): '{field}' must be a number")
        normalized.append(
            {
                "token": token,
                "name": name,
                "created_at": float(created_at),
                "last_opened_at": float(last_opened_at),
            }
        )
    return {"version": registry_version, "entries": normalized}


def _write_registry(path: str, entries: list[dict]) -> None:
    """Atomically write the registry with mode 0600 (as ``entries``)."""
    document = {"version": 2, "workspaces": entries}
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.path.dirname(path),
            prefix="workspaces.",
            delete=False,
        ) as tmp:
            tmp_name = tmp.name
            yaml.safe_dump(document, tmp)
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
        tmp_name = None
    except BaseException:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


@contextmanager
def _locked(path: str):
    """Hold the registry lock (POSIX flock when available) around the body."""
    lock_path = path + ".lock"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock_file = None
    try:
        lock_file = open(lock_path, "a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if lock_file is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            finally:
                lock_file.close()


def _unique_token(used: set[str]) -> str:
    for _ in range(100):
        token = secrets.token_urlsafe(WORKSPACE_TOKEN_BYTES)
        if token not in used:
            return token
    raise RuntimeError("could not mint a unique workspace token")


def _prepare_entries(path: str, *, ensure_default: bool) -> tuple[list[dict], bool, float]:
    """Load and migrate the registry; return (entries, changed, now).

    Mints tokens for legacy entries, validates that workspace names are
    unique, and — when ``ensure_default`` is set (or the registry is absent
    or pre-v2) — creates the default workspace if missing. Callers must hold
    the lock.
    """
    if os.path.exists(path):
        registry = _read_registry(path)
        entries = registry["entries"]
        needs_default = registry["version"] < 2
    else:
        entries = []
        needs_default = True
    changed = False
    ensure_default = ensure_default or needs_default

    names = [entry["name"] for entry in entries]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise _registry_error(path, f"duplicate workspace name(s): {', '.join(duplicates)}")

    tokens = {entry["token"] for entry in entries if entry["token"]}
    for entry in entries:
        if entry["token"] is None:
            entry["token"] = _unique_token(tokens)
            tokens.add(entry["token"])
            changed = True

    now = time.time()
    if ensure_default and not any(entry["name"] == DEFAULT_WORKSPACE for entry in entries):
        entries.append(_new_default_entry(tokens, now))
        changed = True

    return entries, changed, now


def _sorted(entries: list[dict]) -> list[dict]:
    """Workspace named as the default sorts first, the rest by name."""
    default = [entry for entry in entries if entry["name"] == DEFAULT_WORKSPACE]
    rest = sorted(
        (entry for entry in entries if entry["name"] != DEFAULT_WORKSPACE),
        key=lambda entry: entry["name"],
    )
    return [*default, *rest]


def _public(entry: dict) -> dict:
    return {
        "token": entry["token"],
        "name": entry["name"],
        "created_at": entry["created_at"],
        "last_opened_at": entry["last_opened_at"],
    }


def list_workspaces() -> list[dict]:
    """Return the registered workspaces (default first, rest by name).

    Ensures the registry file exists, mints tokens for legacy entries and
    creates the default workspace if it is missing. A malformed registry
    raises ``RuntimeError``.
    """
    path = workspace_path()
    with _locked(path):
        entries, changed, _ = _prepare_entries(path, ensure_default=False)
        if changed:
            _write_registry(path, entries)
    return [_public(entry) for entry in _sorted(entries)]


def find_workspace_by_token(token: object) -> dict | None:
    """Return the workspace with ``token``, or ``None``."""
    token = normalize_workspace_token(token)
    path = workspace_path()
    with _locked(path):
        entries, changed, _ = _prepare_entries(path, ensure_default=False)
        if changed:
            _write_registry(path, entries)
    for entry in entries:
        if entry["token"] == token:
            return _public(entry)
    return None


def find_workspace_by_name(name: object) -> dict | None:
    """Return the workspace named ``name``, or ``None``."""
    normalized = normalize_workspace(name)
    path = workspace_path()
    with _locked(path):
        entries, changed, _ = _prepare_entries(path, ensure_default=False)
        if changed:
            _write_registry(path, entries)
    for entry in entries:
        if entry["name"] == normalized:
            return _public(entry)
    return None


def ensure_workspace(name: object) -> dict:
    """Register ``name`` (or return the existing entry); return the entry.

    ``None`` yields the default workspace. Bumps ``last_opened_at`` for
    existing entries.
    """
    normalized = normalize_workspace(name)
    path = workspace_path()
    with _locked(path):
        entries, _, now = _prepare_entries(path, ensure_default=normalized == DEFAULT_WORKSPACE)
        found = None
        for entry in entries:
            if entry["name"] == normalized:
                entry["last_opened_at"] = now
                found = entry
                break
        if found is None:
            used = {entry["token"] for entry in entries}
            found = {
                "token": _unique_token(used),
                "name": normalized,
                "created_at": now,
                "last_opened_at": now,
            }
            entries.append(found)
        entries = _sorted(entries)
        _write_registry(path, entries)
    return _public(found)


def open_workspace(token: object) -> dict:
    """Bump the ``last_opened_at`` of the workspace with ``token`` and return it."""
    token = normalize_workspace_token(token)
    path = workspace_path()
    with _locked(path):
        entries, _, now = _prepare_entries(path, ensure_default=False)
        found = None
        for entry in entries:
            if entry["token"] == token:
                entry["last_opened_at"] = now
                found = entry
                break
        if found is None:
            raise WorkspaceNotFound("unknown workspace")
        _write_registry(path, entries)
    return _public(found)


def reset_workspaces() -> None:
    """Drop every registered workspace by removing the registry file.

    Used when a GUI server starts without restoring sessions: the
    persisted workspaces outlive their sessions, so they are discarded
    along with them. The next access re-initializes a fresh registry
    holding only the default workspace. The lock file is kept in place;
    removing it would let a concurrent holder of the unlinked file and a
    new opener of a freshly created lock file exclude each other from
    nothing. A malformed registry is removed rather than migrated.
    """
    path = workspace_path()
    with _locked(path):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def rename_workspace(token: object, new_name: object) -> dict:
    """Rename the workspace with ``token`` to ``new_name``; return the entry.

    Only ``name`` changes; the token (and therefore the identity of the
    workspace and its sessions) is preserved. Raises ``WorkspaceNotFound``
    when ``token`` is unknown and ``WorkspaceConflict`` when ``new_name`` is
    taken by another workspace.
    """
    token = normalize_workspace_token(token)
    normalized = normalize_workspace(new_name)
    path = workspace_path()
    with _locked(path):
        entries, changed, now = _prepare_entries(path, ensure_default=False)
        target = None
        for entry in entries:
            if entry["token"] == token:
                target = entry
                break
        if target is None:
            raise WorkspaceNotFound("unknown workspace")
        if target["name"] != normalized:
            for entry in entries:
                if entry["token"] != token and entry["name"] == normalized:
                    raise WorkspaceConflict(f"workspace already exists: {normalized}")
            target["name"] = normalized
            target["last_opened_at"] = now
            changed = True
        if changed:
            _write_registry(path, entries)
    return _public(target)
