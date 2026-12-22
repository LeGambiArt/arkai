# Design: cloud providers

## Scope

Cloud provider support configures supported agents to use an external
model service instead of Arkai-managed local inference. Agent-specific
adapters translate provider settings into each agent's native format.
Authentication and custom-provider normalization are separate from the
orchestration flow.

## Provider paths

- Built-in selections include OpenAI and Vertex AI, subject to each agent
  adapter's capabilities.
- Custom providers describe HTTPS endpoints using either the OpenAI Chat
  Completions or Anthropic Messages protocol.
- A custom provider declares model metadata and an API-key source.
  Secrets are referenced from an environment variable or supported system
  keychain; they are not stored as values in Arkai YAML. Token-limit
  metadata (`context_window`, `max_output_tokens`) accepts plain counts or
  `k`/`m` size-unit strings, normalized to integer token counts at
  configuration load by the shared parser in `arkai/utils.py`.
- Multiple keychain-backed providers can use a versioned credential bundle
  in one OS keyring item. Arkai resolves that item once per launch, then
  keeps the decoded credentials in the launch environment until the agent
  exits. Legacy per-provider keyring items remain supported as a fallback.
- Provider configuration can inherit endpoint, protocol, and key-source
  defaults, with per-provider overrides. A default provider is required
  when more than one provider is configured.
- Providers may set `discover_models` (a root default with per-provider
  overrides). `prepare_custom_cloud_config` in `arkai/cloud_provider.py`
  fetches `{base_url}/models` once per launch for each enabled provider,
  appends unknown IDs after configured metadata, and warns and continues
  with configured models when the listing is unreachable.
- A model entry may declare its own `protocol`, resolved from the model
  declaration or inherited from its provider, which in turn defaults to
  `openai-completions`. The `pi` and `omp` adapters honor it as per-model
  API selection; Crush and OpenCode reject model protocols that differ
  from their provider's because their configuration cannot express them.

## Security and boundaries

Custom endpoints are validated as HTTPS URLs without embedded
credentials, query strings, or fragments. The resolved endpoint host is
supplied to sandbox-aware adapters for network policy. API keys are
resolved on the host; they are not exposed to the sandbox as a general
host keychain. Keychain bundle contents and resolved API keys are never
written to a plaintext cache or logged; the per-launch environment is
cleared when the agent exits. The GUI server may additionally cache
resolved keys in process memory for its lifetime (cleared on restart or
its forget action); the never-written-to-disk boundary is unchanged. On macOS, Codex is granted native keychain
access only when no API key is already supplied through the environment.

Provider launch configuration is staged using the agent's native
configuration mechanisms. Adapters may use private temporary files for
credentials and must remove temporary material after launch. Built-in
providers can use their own native login stores.

## Implementation map

- Custom provider validation and normalization: `arkai/cloud_provider.py`
- Credential resolution: `arkai/cloud_auth.py`
- Provider wiring: `arkai/agent.py` and `arkai/agent_*.py`
- Unit coverage: `tests/unit/test_cloud_provider.py`,
  `tests/unit/test_cloud_auth.py`
- User instructions: [Cloud providers](../guides/cloud-providers.md)
