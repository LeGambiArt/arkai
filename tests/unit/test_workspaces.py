"""Unit tests for the shared workspace registry (arkai/workspaces.py)."""

import os

import pytest
import yaml

import arkai.workspaces as workspaces


@pytest.fixture
def pid_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(workspaces.utils, "get_pid_dir", lambda: str(tmp_path))
    return tmp_path


def _read_entries():
    with open(workspaces.workspace_path(), encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data["workspaces"]


def test_missing_registry_creates_default_only(pid_dir):
    entries = workspaces.list_workspaces()
    assert [e["name"] for e in entries] == ["Workspace"]
    default = entries[0]
    assert default["token"]
    assert os.path.exists(workspaces.workspace_path())


def test_passive_read_after_default_rename_does_not_create_ghost(pid_dir):
    default = next(e for e in workspaces.list_workspaces() if e["name"] == "Workspace")
    workspaces.rename_workspace(default["token"], "Primary")
    found = workspaces.find_workspace_by_token(default["token"])
    assert found is not None and found["name"] == "Primary"
    assert [e["name"] for e in workspaces.list_workspaces()] == ["Primary"]
    assert workspaces.find_workspace_by_name("Workspace") is None


def test_ensure_workspace_mints_token_and_updates_last_opened(pid_dir):
    research = workspaces.ensure_workspace("Research")
    personal = workspaces.ensure_workspace("Personal")

    assert research["token"] != personal["token"]
    default = next(e for e in workspaces.list_workspaces() if e["name"] == "Workspace")
    assert research["name"] == "Research"

    created_before = {e["name"]: e["created_at"] for e in _read_entries()}
    again = workspaces.ensure_workspace("Research")
    entries = {e["name"]: e for e in _read_entries()}
    assert again["token"] == research["token"]
    assert entries["Research"]["created_at"] == created_before["Research"]
    assert entries["Research"]["last_opened_at"] >= entries["Personal"]["created_at"]
    assert entries["Workspace"]["name"] == default["name"]


def test_ensure_workspace_preserves_entries_added_manually(pid_dir):
    workspaces.ensure_workspace("Research")
    workspaces.ensure_workspace("Research")
    names = [e["name"] for e in _read_entries()]
    assert names.count("Research") == 1


def test_open_workspace_bumps_last_opened_and_returns_entry(pid_dir):
    entry = workspaces.ensure_workspace("Research")
    before = entry["last_opened_at"]
    again = workspaces.open_workspace(entry["token"])
    assert again["token"] == entry["token"]
    assert again["name"] == "Research"
    assert again["last_opened_at"] >= before


def test_open_workspace_unknown_token_raises(pid_dir):
    with pytest.raises(workspaces.WorkspaceNotFound):
        workspaces.open_workspace("no-such-token")


def test_find_workspace_by_token_and_name(pid_dir):
    entry = workspaces.ensure_workspace("Research")
    by_token = workspaces.find_workspace_by_token(entry["token"])
    by_name = workspaces.find_workspace_by_name("Research")
    assert by_token is not None and by_token["name"] == "Research"
    assert by_name is not None and by_name["token"] == entry["token"]
    assert workspaces.find_workspace_by_token("missing") is None
    assert workspaces.find_workspace_by_name("missing") is None


def test_rename_workspace_preserves_token(pid_dir):
    entry = workspaces.ensure_workspace("Research")
    renamed = workspaces.rename_workspace(entry["token"], "Studies")
    assert renamed["token"] == entry["token"]
    assert renamed["name"] == "Studies"
    renamed_entry = workspaces.find_workspace_by_token(entry["token"])
    assert renamed_entry is not None and renamed_entry["name"] == "Studies"


def test_rename_workspace_unknown_token_raises(pid_dir):
    with pytest.raises(workspaces.WorkspaceNotFound):
        workspaces.rename_workspace("no-such-token", "Studies")


def test_rename_workspace_conflict_raises(pid_dir):
    workspaces.ensure_workspace("Research")
    personal = workspaces.ensure_workspace("Personal")
    with pytest.raises(workspaces.WorkspaceConflict):
        workspaces.rename_workspace(personal["token"], "Research")


def test_rename_default_workspace_keeps_identity_and_demotes_default(pid_dir):
    default = next(e for e in workspaces.list_workspaces() if e["name"] == "Workspace")
    renamed = workspaces.rename_workspace(default["token"], "Primary")
    assert renamed["name"] == "Primary"
    assert renamed["token"] == default["token"]

    # Passive reads must not resurrect a ghost default or duplicate entries.
    after = workspaces.list_workspaces()
    assert [e["name"] for e in after] == ["Primary"]
    entries = _read_entries()
    assert [e["name"] for e in entries] == ["Primary"]
    assert entries[0]["token"] == default["token"]

    # The renamed workspace is no longer the default: selecting the default
    # mints a fresh entry with a new token.
    refreshed = workspaces.ensure_workspace(None)
    assert refreshed["name"] == "Workspace"
    assert refreshed["token"] != default["token"]


@pytest.mark.parametrize(
    "value, match",
    [
        (123, "workspace must be a string, got int"),
        (True, "workspace must be a string, got bool"),
        ("", "workspace must be a nonempty string"),
        ("   ", "workspace must be a nonempty string"),
        ("x" * 81, "workspace must be at most 80 characters"),
        ("bad\nname", "workspace must not contain control characters"),
        ("bad\x7fname", "workspace must not contain control characters"),
        ("bad\x00name", "workspace must not contain control characters"),
    ],
)
def test_normalize_workspace_rejects_invalid(value, match):
    with pytest.raises(ValueError, match=match):
        workspaces.normalize_workspace(value)


def test_normalize_workspace_strips_and_defaults():
    assert workspaces.normalize_workspace(None) == workspaces.DEFAULT_WORKSPACE
    assert workspaces.normalize_workspace("  Research  ") == "Research"


def test_normalize_workspace_uses_source_in_message():
    with pytest.raises(ValueError, match="project workspace must be a string"):
        workspaces.normalize_workspace(1, source="project workspace")


@pytest.mark.parametrize(
    "value, match",
    [
        (123, "workspace must be a string, got int"),
        ("", "workspace must be a nonempty string"),
        ("   ", "workspace must be a nonempty string"),
        ("bad\ntoken", "workspace must not contain control characters"),
        ("x" * 129, "workspace must be at most 128 characters"),
    ],
)
def test_normalize_workspace_token_rejects_invalid(value, match):
    with pytest.raises(ValueError, match=match):
        workspaces.normalize_workspace_token(value)


def test_malformed_registry_raises_and_does_not_overwrite(pid_dir):
    path = workspaces.workspace_path()
    os.makedirs(pid_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("workspaces: [unclosed\n")
    before = open(path).read()

    with pytest.raises(RuntimeError) as excinfo:
        workspaces.list_workspaces()
    assert path in str(excinfo.value)
    assert open(path).read() == before


def test_non_mapping_root_raises(pid_dir):
    path = workspaces.workspace_path()
    os.makedirs(pid_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("- just\n- a\n- list\n")
    with pytest.raises(RuntimeError, match="root must be a mapping"):
        workspaces.list_workspaces()


def test_non_list_workspaces_member_raises(pid_dir):
    path = workspaces.workspace_path()
    os.makedirs(pid_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("version: 1\nworkspaces: nope\n")
    with pytest.raises(RuntimeError, match="'workspaces' must be a list"):
        workspaces.list_workspaces()


def test_malformed_entry_raises(pid_dir):
    path = workspaces.workspace_path()
    os.makedirs(pid_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(
            "version: 2\nworkspaces:\n  - name: 42\n    created_at: 1.0\n    last_opened_at: 2.0\n"
        )
    with pytest.raises(RuntimeError, match="entry 0"):
        workspaces.list_workspaces()


def test_invalid_persisted_name_raises(pid_dir):
    path = workspaces.workspace_path()
    os.makedirs(pid_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {
                "version": 2,
                "workspaces": [{"name": "bad\x01name", "created_at": 1.0, "last_opened_at": 2.0}],
            },
            handle,
        )
    with pytest.raises(RuntimeError, match="control characters"):
        workspaces.list_workspaces()


def test_duplicate_names_raise(pid_dir):
    path = workspaces.workspace_path()
    os.makedirs(pid_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {
                "version": 2,
                "workspaces": [
                    {"name": "Research", "token": "a", "created_at": 1.0, "last_opened_at": 2.0},
                    {"name": "Research", "token": "b", "created_at": 1.0, "last_opened_at": 2.0},
                ],
            },
            handle,
        )
    with pytest.raises(RuntimeError, match="duplicate workspace name"):
        workspaces.list_workspaces()


def test_legacy_registry_is_migrated_with_tokens(pid_dir):
    path = workspaces.workspace_path()
    os.makedirs(pid_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {
                "version": 1,
                "workspaces": [
                    {"name": "Research", "created_at": 1.0, "last_opened_at": 2.0},
                ],
            },
            handle,
        )
    entries = workspaces.list_workspaces()
    assert {e["name"] for e in entries} == {"Workspace", "Research"}
    tokens = [e["token"] for e in entries]
    assert all(tokens)
    assert len(set(tokens)) == len(tokens)
    # Migration is idempotent.
    again = workspaces.list_workspaces()
    assert [e["token"] for e in again] == tokens


def test_registry_file_is_created_with_0600(pid_dir):
    workspaces.ensure_workspace("Research")
    assert os.stat(workspaces.workspace_path()).st_mode & 0o777 == 0o600


def test_reset_workspaces_removes_registry_and_recreates_default_only(pid_dir):
    workspaces.ensure_workspace("Research")
    workspaces.ensure_workspace("Primary")
    assert os.path.exists(workspaces.workspace_path())

    workspaces.reset_workspaces()

    assert not os.path.exists(workspaces.workspace_path())
    entries = workspaces.list_workspaces()
    assert [e["name"] for e in entries] == ["Workspace"]


def test_reset_workspaces_without_registry_is_a_noop(pid_dir):
    assert not os.path.exists(workspaces.workspace_path())
    workspaces.reset_workspaces()
    assert not os.path.exists(workspaces.workspace_path())


def test_reset_workspaces_discards_malformed_registry(pid_dir):
    os.makedirs(pid_dir, exist_ok=True)
    with open(workspaces.workspace_path(), "w", encoding="utf-8") as handle:
        handle.write("not: [valid")
    workspaces.reset_workspaces()
    assert not os.path.exists(workspaces.workspace_path())
    entries = workspaces.list_workspaces()
    assert [e["name"] for e in entries] == ["Workspace"]


def test_reset_workspaces_keeps_lock_file(pid_dir):
    workspaces.ensure_workspace("Research")
    lock_path = workspaces.workspace_path() + ".lock"
    assert os.path.exists(lock_path)
    workspaces.reset_workspaces()
    assert os.path.exists(lock_path)
