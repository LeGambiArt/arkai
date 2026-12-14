/**
 * Gemini thought-signature passthrough for OpenAI-compatible gateways.
 *
 * Ported from the internal `ddebrito/pi-gemini-thought-signature` Pi extension by
 * André "decko" de Brito <decko@redhat.com> as an Arkai-managed extension so that
 * `arkai agent start --agent pi --cloud custom` can run Gemini models served
 * behind OpenAI-compatible gateways (for example Red Hat EnMaaS). Arkai stages
 * this file into the private agent directory it creates for custom cloud
 * launches and passes it to Pi with `--extension`.
 *
 * Problem: gateways that proxy Gemini behind the OpenAI Chat Completions API
 * return the Gemini thought signature as a non-standard field on the tool call:
 *
 *   tool_calls[0].extra_content.google.thought_signature
 *
 * Pi's `openai-completions` API only understands OpenRouter-style
 * `reasoning_details`, so the signature is dropped. On the next turn Gemini
 * rejects the replayed function call:
 *
 *   400 INVALID_ARGUMENT: Function call is missing a thought_signature in
 *   functionCall parts ... status INVALID_ARGUMENT
 *
 * Fix: use Pi's provider hooks instead of the transport.
 *   - `provider_stream_event` is awaited per parsed chunk, so a signature is
 *     captured before the tool runs and before the next request is built.
 *   - `before_provider_request` sees the structured payload, so replay needs no
 *     JSON re-serialization and never touches headers or bodies.
 *   - `message_end` persists captured rows with `appendEntry` in the session
 *     log, so resume, fork, tree navigation and compaction keep them, and no
 *     state is shared between processes or sessions.
 *
 * A signature is only replayed to the provider + model that produced it.
 */

const CUSTOM_TYPE = "gemini-thought-signature";
const MAX_ROWS = 4000;
const MAX_SESSIONS = 8;
const MAX_STREAMS = 4;

function isRow(value) {
    const row = value;
    return (
        !!row &&
        typeof row.signature === "string" &&
        row.signature.length > 0 &&
        typeof row.model === "string" &&
        row.model.length > 0 &&
        typeof row.provider === "string" &&
        row.provider.length > 0
    );
}

function isRecord(value) {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}

export default function (pi) {
    const sessions = new Map();

    function newState() {
        return {
            /** tool call id -> signature, for this session branch only. */
            signatures: new Map(),
            /** Correlation state per completion id, so concurrent streams cannot clobber each other. */
            streams: new Map(),
            /** Rows captured in the current response, persisted once the message ends. */
            pendingWrite: new Map(),
            loaded: false,
        };
    }

    function restore(state, ctx) {
        state.signatures = new Map();
        state.streams = new Map();
        state.pendingWrite = new Map();
        state.loaded = true;
        // getBranch() is the active branch only, so abandoned branches in the
        // session file cannot leak signatures into this conversation.
        for (const entry of ctx.sessionManager.getBranch()) {
            if (entry.type !== "custom" || entry.customType !== CUSTOM_TYPE) continue;
            const data = entry.data;
            if (!isRecord(data)) continue;
            const rows = data.rows ?? (data.id !== undefined ? [data] : undefined);
            if (!Array.isArray(rows)) continue;
            for (const item of rows) {
                if (!isRecord(item) || typeof item.id !== "string" || item.id.length === 0 || !isRow(item.row))
                    continue;
                state.signatures.set(item.id, item.row);
            }
        }
        trim(state);
    }

    function trim(state) {
        const excess = state.signatures.size - MAX_ROWS;
        if (excess <= 0) return;
        let removed = 0;
        for (const id of state.signatures.keys()) {
            if (removed++ >= excess) break;
            state.signatures.delete(id);
        }
    }

    function stateFor(ctx) {
        const id = ctx.sessionManager.getSessionId();
        let state = sessions.get(id);
        if (!state) {
            state = newState();
            sessions.set(id, state);
        } else {
            // Touch for LRU eviction.
            sessions.delete(id);
            sessions.set(id, state);
        }
        if (sessions.size > MAX_SESSIONS) {
            const oldest = sessions.keys().next().value;
            if (oldest !== undefined && oldest !== id) sessions.delete(oldest);
        }
        if (!state.loaded) restore(state, ctx);
        return state;
    }

    function record(state, id, signature, model, provider) {
        const existing = state.signatures.get(id);
        if (existing && existing.signature === signature && existing.model === model && existing.provider === provider)
            return;
        const row = { signature, model, provider };
        // Re-insert so eviction order reflects recent use.
        if (existing) state.signatures.delete(id);
        state.signatures.set(id, row);
        state.pendingWrite.set(id, row);
        trim(state);
    }

    function correlationFor(state, chunkId) {
        let correlation = state.streams.get(chunkId);
        if (correlation) {
            state.streams.delete(chunkId);
        } else {
            correlation = { idByIndex: new Map(), sigByIndex: new Map() };
        }
        state.streams.set(chunkId, correlation);
        if (state.streams.size > MAX_STREAMS) {
            const oldest = state.streams.keys().next().value;
            if (oldest !== undefined && oldest !== chunkId) state.streams.delete(oldest);
        }
        return correlation;
    }

    pi.on("session_start", (_event, ctx) => {
        const state = stateFor(ctx);
        restore(state, ctx);
    });
    pi.on("session_tree", (_event, ctx) => {
        const state = stateFor(ctx);
        restore(state, ctx);
    });
    pi.on("session_shutdown", (_event, ctx) => {
        sessions.delete(ctx.sessionManager.getSessionId());
    });

    pi.on("before_provider_request", (event, ctx) => {
        const state = stateFor(ctx);
        if (state.signatures.size === 0) return;
        const payload = event.payload;
        if (!isRecord(payload) || !Array.isArray(payload.messages)) return;
        const model = typeof payload.model === "string" ? payload.model : undefined;
        if (!model) return;
        // Provider is only trustworthy when a physical model is selected; a virtual
        // model keeps its own id here even when the request is routed elsewhere.
        const provider = ctx.model && ctx.model.id === model ? ctx.model.provider : undefined;

        let changed = false;
        for (const message of payload.messages) {
            if (!isRecord(message) || message.role !== "assistant" || !Array.isArray(message.tool_calls)) continue;
            for (const toolCall of message.tool_calls) {
                if (!isRecord(toolCall) || typeof toolCall.id !== "string") continue;
                const row = state.signatures.get(toolCall.id);
                // A signature is only valid for the thought process that produced it.
                if (!row || row.model !== model) continue;
                if (provider && row.provider !== provider) continue;
                const extra = isRecord(toolCall.extra_content) ? toolCall.extra_content : undefined;
                const google = isRecord(extra?.google) ? extra.google : undefined;
                const existing = google?.thought_signature;
                if (typeof existing === "string" && existing.length > 0) continue;
                // Touch for LRU eviction.
                state.signatures.delete(toolCall.id);
                state.signatures.set(toolCall.id, row);
                toolCall.extra_content = {
                    ...(extra ?? {}),
                    google: { ...(google ?? {}), thought_signature: row.signature },
                };
                changed = true;
            }
        }
        return changed ? payload : undefined;
    });

    pi.on("provider_stream_event", (event, ctx) => {
        if (event.api !== "openai-completions") return;
        const data = event.data;
        const choices = data?.choices;
        if (!Array.isArray(choices)) return;
        if (!event.model || !event.provider) return;
        const state = stateFor(ctx);
        // Correlate per completion id: a background cache-warm request can stream
        // concurrently with a real turn and must not share index state.
        const correlation = correlationFor(state, typeof data?.id === "string" ? data.id : "");

        for (const choice of [choices[0]]) {
            if (!isRecord(choice)) continue;
            const delta = isRecord(choice.delta) ? choice.delta : undefined;
            const message = isRecord(choice.message) ? choice.message : undefined;
            const toolCalls = delta?.tool_calls ?? message?.tool_calls;
            if (!Array.isArray(toolCalls)) continue;

            for (const toolCall of toolCalls) {
                if (!isRecord(toolCall)) continue;
                const index = typeof toolCall.index === "number" ? toolCall.index : undefined;
                const id = typeof toolCall.id === "string" && toolCall.id.length > 0 ? toolCall.id : undefined;

                // Flush a signature that arrived before its tool call id.
                if (id && index !== undefined) {
                    correlation.idByIndex.set(index, id);
                    const pending = correlation.sigByIndex.get(index);
                    if (pending) {
                        correlation.sigByIndex.delete(index);
                        record(state, id, pending, event.model, event.provider);
                    }
                }

                const extra = isRecord(toolCall.extra_content) ? toolCall.extra_content : undefined;
                const google = isRecord(extra?.google) ? extra.google : undefined;
                const signature = google?.thought_signature;
                if (typeof signature !== "string" || signature.length === 0) continue;

                const resolvedId = id ?? (index !== undefined ? correlation.idByIndex.get(index) : undefined);
                if (resolvedId) {
                    record(state, resolvedId, signature, event.model, event.provider);
                } else if (index !== undefined) {
                    correlation.sigByIndex.set(index, signature);
                }
            }
        }
    });

    pi.on("message_end", (event, ctx) => {
        const message = event.message;
        if (!message || message.role !== "assistant") return;
        const state = stateFor(ctx);
        state.streams = new Map();
        if (message.stopReason === "error" || message.stopReason === "aborted") {
            // Never persist rows from a turn that did not complete.
            state.pendingWrite.clear();
            return;
        }
        if (state.pendingWrite.size === 0) return;
        const rows = [...state.pendingWrite].map(([id, row]) => ({ id, row }));
        pi.appendEntry(CUSTOM_TYPE, { rows });
        state.pendingWrite.clear();
    });

    pi.registerCommand("thought-signature", {
        description: "Show Gemini thought-signature passthrough status",
        handler: async (_args, ctx) => {
            const state = stateFor(ctx);
            const models = new Map();
            for (const row of state.signatures.values()) {
                models.set(`${row.provider}/${row.model}`, (models.get(`${row.provider}/${row.model}`) ?? 0) + 1);
            }
            const summary =
                models.size === 0
                    ? "no signatures captured in this session"
                    : [...models].map(([model, count]) => `${model}: ${count}`).join(", ");
            ctx.ui.notify(`Gemini thought signatures (this session): ${state.signatures.size}\n${summary}`, "info");
        },
    });
}
