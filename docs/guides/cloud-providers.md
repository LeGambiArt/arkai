# Cloud providers

Agent launches can use a cloud service instead of local inference:

```bash
arkai agent start --agent opencode --cloud openai
arkai agent prompt --agent codex --cloud openai "Summarize this project"
arkai agent start --agent pi --cloud vertex
```

To make both `agent start` and `agent prompt` use cloud inference by default,
set `agent.mode` to `cloud` and choose a service with `agent.cloud.default`.
The default mode is `local`; passing `--cloud` selects cloud inference for
that invocation and overrides `agent.cloud.default`.
Passing `--local` forces local inference for that invocation and
overrides `agent.mode`, even when it is set to `cloud` or a session
was previously launched with a cloud provider.
When exactly one cloud configuration is present, Arkai uses it automatically.
If several are configured, set `agent.cloud.default` to choose one.

The built-in choices are `openai`, `vertex`, and `custom`. Cloud launches
do not start the local inference backend. Each agent adapter translates
the provider selection into that agent's native configuration and
authentication format; provider support can vary by agent. Codex does not
currently support `--cloud vertex`, and Claude does not support cloud
launches. Crush, OpenCode, Pi, and OMP support all three cloud services.

## OpenAI

Configure credentials in the agent's native setup or export
`OPENAI_API_KEY`. Some adapters can prompt for a key and save it in the
agent's normal credential store. Codex uses its existing Codex login or
API-key setup.

## Vertex AI

Authenticate with Google Application Default Credentials, for example:

```bash
gcloud auth application-default login
```

Alternatively set `GOOGLE_APPLICATION_CREDENTIALS`, and configure the
project and location using the variables required by the selected agent.
Sandboxed launches mount an available ADC credential file read-only and
allow the Vertex and OAuth endpoints needed by the provider.

## Custom endpoints

Custom providers use an HTTPS endpoint and one of the OpenAI Chat
Completions, OpenAI Responses, or Anthropic Messages protocols. API keys
are referenced from an environment variable or system keychain; do not put
secret values in Arkai YAML. Prefer `openai-responses` for gateways that
serve OpenAI reasoning models (such as GPT-6) — the Responses API accepts
function tools with reasoning models, while Chat Completions endpoints
reject tool calls that omit an explicit `reasoning_effort`. A provider
whose ID is exactly `openai` defaults to `openai-responses`.

```yaml
agent:
  mode: cloud
  cloud:
    default: custom
    custom:
      default_provider: gateway
      protocol: openai-completions
      base_url: https://gateway.example/v1
      api_key:
        source: environment
        name: TEAM_MODEL_KEY
      providers:
        gateway:
          name: Team gateway
          default_model: org/model-id
          models:
            - id: org/model-id
              name: Example model
              context_window: 65536
              max_output_tokens: 8192
```

Models without an explicit `context_window` default to 262144 tokens
(256k) instead of the agent's smaller built-in default. Both
`context_window` and `max_output_tokens` accept a token count or a size
unit string with a `k` (`*1024`) or `m` (`*1024*1024`) suffix, so
`context_window: 64k` and `max_output_tokens: 8K` mean 65536 and 8192
tokens.

Set `discover_models: true` (at the custom root or per provider) to fetch
the gateway's OpenAI-style model listing from `{base_url}/models` at each
launch and add unknown IDs to the provider's list, so agent model pickers
see the full catalog without hardcoded entries. Configured entries keep
precedence: a listed ID that matches a configured entry keeps its metadata
(context window, reasoning flags, and so on). An unreachable listing warns
and falls back to the configured models. Providers using the
`anthropic-messages` protocol also merge the Claude catalog on top of the
listing. Discovered lists are never cached between launches.

A model can override the provider protocol with its own `protocol` key,
which is useful when a gateway serves, for example, one model over the
Responses API and the rest over Chat Completions. Omitted protocols
inherit the provider's. Per-model protocols are supported by the `pi` and
`omp` agents; Crush and OpenCode reject a configuration whose model
protocol differs from its provider's.

Gemini models served behind an OpenAI-compatible gateway additionally
require the gateway to return the Gemini thought signature on tool calls,
which the Chat Completions API carries as a non-standard
`extra_content.google.thought_signature` field. Pi drops that field, so
Gemini rejects replayed tool calls. For `--agent pi --cloud custom`
launches Arkai bundles a managed Pi extension that captures the signature
from the stream and re-attaches it to outgoing requests, staged in the
private agent directory under `.arkai/gemini-thought-signature.js` and
passed to Pi with `--extension`. It is a no-op for providers that speak
other protocols and for gateways that emit the signature elsewhere. The
extension is bundled with Arkai; no separate installation is needed.

Export the variable before launching, then select the provider with
`--cloud custom`. If several providers are configured, `default_provider`
is required; `--model` can select a model or `provider-id/model-id`. For
keychain storage, install the optional extra:

```bash
python -m pip install 'arkai[keychain]'
keyring set arkai/cloud gateway
```

Configure `api_key` with `source: keychain`, `service`, and `account` as
shown below; the values must match the `keyring set` arguments.

For example, a keychain source can be declared as:

```yaml
api_key:
  source: keychain
  service: arkai/cloud
  account: gateway
```

If several custom providers use keychain credentials, store them in one
system-keychain item to minimize unlock and access prompts. Run:

```bash
keyring set arkai/credential-cache v1
```

At the hidden password prompt, paste a one-line JSON bundle, replacing the
example keys with the matching service/account pairs and API keys:

```json
{"version":1,"credentials":[{"service":"arkai/cloud","account":"gateway","key":"..."},{"service":"arkai/cloud","account":"private","key":"..."}]}
```

The bundle is stored by the OS keychain (macOS Keychain or Linux Secret
Service). Arkai reads it once per launch and keeps resolved keys in memory
only for that launch. Existing per-provider keyring items remain supported
as a fallback, but each distinct item may trigger its own OS prompt.

When sessions are started from the Arkai GUI (`arkai server`), each session
is a new agent process, so keychain-backed credentials would otherwise be
resolved — and could prompt — on every session. The GUI can resolve them
once per server run and pass them to session children in memory. Use the
"Unlock cloud credentials" and "Forget cached credentials" buttons in the
new-session dialog to control this, and see `server.cache_credentials` in
the [configuration reference](configuration.md) to disable caching entirely.
Providers that reference the same keychain item share a single read (and a
single unlock) — one item, one prompt per server run, regardless of how many
providers bind to it.
Project `.arkai.yaml` overrides that point at a different keychain item
trigger exactly one fresh read; overrides pointing at the same item are
served from the cache.

See the [cloud provider design](../design/cloud-providers.md) for
credential handling, sandbox network rules, and adapter behavior.
