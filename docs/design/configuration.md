# Design: configuration

## Scope

The configuration feature loads, layers, validates, and resolves Arkai's
YAML settings for CLI commands. It is intentionally a small Python
implementation rather than a separate schema service.

## Loading and precedence

`arkai.config.load_config` deep-copies built-in defaults, merges the user
file at `~/.config/arkai/arkai.yaml`, then merges `.arkai.yaml` in the
selected project directory. Merge behavior is provided by
`arkai.utils.merge_configs`. Command handlers apply their supported CLI
overrides after loading.

## Project-layer security policy

A project `.arkai.yaml` is treated as untrusted input (it ships inside any
cloned repository). `load_config` applies three mechanisms to the project
layer before merging; dropped values are warned about by
`arkai config validate` for the project file:

- **Global-only namespaces** (`GLOBAL_ONLY_NAMESPACES`: `server`, `wtmcp`,
  `vectordb`) are removed from the project layer wholesale. Exception: a
  project may set `vectordb.database_dir` when the path resolves inside the
  project directory (`_database_dir_in_project`).
- **Global-only keys** (`GLOBAL_ONLY_KEYS`: `agent.path`, `inference.path`,
  `inference.splash.installation_root`, `inference.splash.python_path`,
  `sandbox.path`) plus the `path` override of every `sandbox.profiles`
  entry are removed from the project layer
  (`_strip_project_denied_keys`).
- **Trust-gated keys** (`TRUST_GATED_KEYS`: `inference.model`,
  `rag.embedding_model`) are kept only when the value is trusted by the
  user configuration: it appears in the matching `*_allowlist`, equals the
  user configuration's own value, or is a built-in embedding model
  (`BUILTIN_EMBEDDING_MODELS`). Otherwise the user is prompted once (TTY
  only) and a persistent approval is written to the user allowlist
  (`_persist_to_user_allowlist`); declined or non-interactive values are
  dropped with a warning (`_apply_trust_gates`).
- **Volume read-write gate** — project-defined `sandbox.volume` and profile
  volume entries are read-only by default; a read-write entry survives only
  when trusted (`sandbox.volume_allowlist`, a user-config `sandbox.volume`
  entry, or the interactive prompt), otherwise it is demoted to `:ro` with
  a warning (`_gate_project_volumes`).

The field editors mirror the same policy: project-scope schemas and
saves drop or reject the global-only namespaces and keys
(`config_editor._is_global_only_key`, `config_web.save_project_config`).

## Validation and resolution

Validation checks agent and backend names, model/profile shape, sampling
values, ports, RAG chunk settings, context size, and sandbox volume and
environment declarations. Custom cloud settings are validated by
`arkai.cloud_provider`. Validation can allow a missing model when a
healthy inference service is already available; otherwise local inference
startup requires a model.

`resolve_model` selects the configured profile and merges profile
sampling values over inference-level defaults. Commands that accept a
model override apply it before validation.

## Interactive field editor

The interactive field editor (`arkai/config_editor.py`) is schema-driven: a
`Field` registry (`FIELD_GROUPS`) lists every editable scalar key with its
kind, choices, and bounds. Collection editors for `inference.profiles`,
`sandbox.profiles`, and `agent.cloud.custom.providers` are declared via
`CollectionSpec` (title, prefix, member `Field`s, required member keys) in
`COLLECTIONS`; the field-list rows open a profile-list modal
(add/delete/edit), and a member modal per profile.
Profile-name validation reuses `arkai.sandbox._is_valid_profile_name` so the
TUI and the runtime share one rule; custom provider IDs are validated with
`arkai.cloud_provider._PROVIDER_ID_PATTERN`, protocols against the supported
protocol set, and `base_url` through `_normalize_base_url`; volume and
environment entries are validated with
`utils.validate_volumes`/`validate_environment`; member source tags reuse the
same layer precedence. Cloud provider members inherit the
`agent.cloud.custom` root defaults exactly as sandbox members inherit root
`sandbox` values, and the `api_key` member opens a source picker that writes
the same `{source, ...}` declaration the loader validates. A "Custom keys"
section lists every file key outside the managed registry; `a` adds a dotted
key with a YAML-parsed value stored without schema validation, so model- or
plugin-specific settings round-trip untouched. Keys inside profile
collections never appear there: each profile member modal lists the
profile's unmanaged keys (via `_profile_custom_keys`, which skips the
member keys and modal extras declared in `collection_extra_keys`) below its
member rows and offers the same add/edit/delete, with
`validate_profile_custom_key` rejecting member-key collisions. The curses UI is
isolated in `run_editor` behind a pure-logic/pure-UI split: `cmd_config_edit`
and `cmd_config_init --tui` both drive the same editor (edit loads an
existing target dict; init passes the seed dict and writes only on save),
and file writes happen only in those two command handlers. If
`validate_config` gains new scalar constraints, the registry entries must be
updated in the same change so the editor cannot write values validation
would reject.

## Evolution rules

- Keep defaults and validation in `arkai/config.py` aligned with the
  example configuration and the user-facing configuration guide. Every new
  configuration key must be documented with its default in
  `docs/arkai-full-config.yaml`.
- CLI options remain the source of truth for per-command overrides; avoid
  claiming that every option is a persistent YAML setting.
- Add or update unit tests for normalization and validation edge cases.
  Add Behave scenarios for user-visible CLI and configuration behavior.
- Unknown keys are not currently rejected by a strict external schema, so
  examples should use only keys consumed by the implementation.

## Implementation map

- Loading, defaults, validation, and model profile resolution:
  `arkai/config.py`
- Interactive field editor: `arkai/config_editor.py`
- YAML merge and filesystem paths: `arkai/utils.py`
- Unit coverage: `tests/unit/test_config.py`, `tests/unit/test_config_editor.py`
- CLI behavior: `features/config.feature`
- User instructions: [Configuration](../guides/configuration.md)
