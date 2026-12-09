# Models and inference

Arkai can download model references into its local cache, start an
OpenAI-compatible inference server, and manage local inference backends.
The default backend is `llama-cpp` and uses `llama-server`.

## Download and inspect models

Model downloads use a provider-qualified reference. Hugging Face
references start with `hf:`; Ollama references start with `ollama:`:

```bash
arkai model download hf:ibm-granite/granite-4.1-8b-GGUF
arkai model download ollama:llama3.2:latest
arkai model list
arkai model resolve hf:ibm-granite/granite-4.1-8b-GGUF
```

GGUF files are stored under `~/.local/share/arkai/models/`. Some
repositories can be served directly; convert only models that the
selected backend cannot load in their source format:

```bash
arkai model convert hf:owner/model -q Q6_K
```

Other model operations include `arkai model remove`, `arkai model prune
--backend splash --dry-run`, and `arkai model resolve --backend splash`.
Strata selections download through `arkai model download --backend strata
strata:<family>:<size>`. Use `arkai model --help` for the complete syntax.
Splash model pruning is limited to unreferenced data in Arkai's default
managed caches; review the dry run before removing anything.

## Start and manage inference

```bash
arkai inference start
arkai inference status
arkai inference stop
```

Set `inference.model` in configuration or pass `--model`. The server
defaults to port `8081`; use `--backend`, `--port`, `--gpu-layers`,
`--context`, or `--allow-provisioning` when appropriate. `arkai agent
start` starts the configured local inference service automatically if one
is not already available. A running service can be kept warm between
sessions.

## Backends

- **llama.cpp:** default backend; install `llama-server`. Accepts local
  models and supported provider references.
- **MLX-LM:** optional on Apple Silicon. Install Arkai's extra with
  `python -m pip install 'arkai[mlx]'` (or `python -m pip install -e
  '.[mlx]'` from a checkout), then select `inference.backend: mlx`.
- **Splash:** install Splash 1.x with `arkai tools install splash` (or
  separately) and select `inference.backend: splash`. Arkai uses Splash's
  native model metadata and manages downloads through the supported
  installer interface; models are not converted to GGUF.
- **Strata:** install with `arkai tools install strata` or follow
  Strata's official instructions. Strata selects models by family and
  size, and Arkai uses `strata:<family>:<size>` as the model reference,
  or `<family>:<size>` when the backend is Strata; a bare catalog ID
  such as `q2_0` remains supported. Downloading a selection provisions
  directly through Strata's launch plan: `arkai model download --backend
  strata strata:qwen:iq2_xs` prints the plan summary, runs the
  provisioning launch with Strata's own consent flag, and stops the
  transient profile. Strata owns its model store, so `model remove` is
  refused for Strata selections. A first setup may exceed
  the API readiness timeout; increase `inference.startup_timeout`.
  Arkai reuses only a matching Strata profile and does not stop
  profiles it did not start.

When no `inference.path` is configured, an Arkai-managed Splash or Strata
install is preferred over a `PATH`-discovered executable.

Splash model downloads and serving use the same Hub and weight-cache
locations. Defaults are `~/.local/share/arkai/models/splash/hub` and
`~/.local/share/arkai/models/splash/weights`;
`inference.splash.hub_cache` and `inference.splash.weight_cache` can
override them. Native Splash selections remain in Splash's installation
directory, and existing downloads are not moved automatically. Stop
Splash servers and provisioning operations before removing or pruning
models. Pruning is limited to recognized, unreferenced data in the
default Arkai-owned caches; external and custom caches are not pruned.

Backend-specific flags can be unsupported or rejected instead of silently
ignored. See the [inference backend
design](../design/inference-backends.md) and [model management
design](../design/model-management.md) for the implementation and
lifecycle details.
