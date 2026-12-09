# Design: model management

## Scope

Model management provides a common CLI for downloading, listing,
resolving, removing, converting, and (for supported stores) pruning
locally available models. The model reference and storage behavior depend
on the selected provider or inference backend.

## Storage paths

- Provider downloads are cached by `arkai.providers`; local GGUF files
  are stored under Arkai's model data directory.
- Strata selections are addressed by family and size
  (`strata:family:size`, or `family:size` when the backend is Strata;
  a bare catalog ID remains the legacy form). The Strata store
  (`arkai/model_strata.py`) delegates to Strata's CLI: listing parses
  `strata models list`, downloading reports the launch plan and
  provisions directly through a transient launch (Strata's own `--yes`
  consent), and removal is refused because Strata owns its model
  store. Inference start keeps its separate provisioning gate.

## Safety properties

Listing and resolution do not start inference or download a model. Splash
removal unlinks the selected installation and its pins while preserving
shared source files. Pruning is limited to recognized, unreferenced data
in the default Arkai-owned caches; custom or external caches are not
pruned. A dry-run is available to preview candidate paths.

Conversion is a separate GGUF operation for source models that require it,
it is not part of Splash's native install flow.

## Implementation map

- CLI and common model operations: `arkai/model.py`
- Provider cache: `arkai/providers.py`
- Splash store and inventory: `arkai/model_splash.py`,
  `arkai/model_store.py`, `arkai/splash_bridge.py`
- Strata store and references: `arkai/model_strata.py`
- Unit/BDD coverage: `tests/unit/test_model.py`,
  `tests/unit/test_providers.py`, `tests/unit/test_splash_models.py`,
  `tests/unit/test_model_strata.py`, `features/model.feature`
- User instructions: [Models and
inference](../guides/models-and-inference.md)
