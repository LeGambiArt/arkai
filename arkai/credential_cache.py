"""Thread-safe in-memory cache of cloud-provider keychain credentials.

Holds resolved API keys for the lifetime of the host process (the GUI server).
Keys are cached per keychain item — (service, account), not per provider —
so providers that share one item share a single keychain read and a single
cached entry. Keys are never written to disk, never logged, and are dropped
by CredentialCache.clear(), by the server being restarted, or implicitly by
the server choosing not to read the cache when server.cache_credentials is false.
"""

import threading

from arkai import cloud_provider


class CredentialCache:
    def __init__(self):
        self._keys: dict[tuple[str, str], str] = {}  # (service, account) -> key
        self._lock = threading.Lock()

    @staticmethod
    def _ref(provider):
        api_key = provider.get("api_key") or {}
        if api_key.get("source") != "keychain":
            return None
        return (api_key["service"], api_key["account"])

    def _count(self):
        with self._lock:
            return len(self._keys)

    count = _count

    def status(self, custom_config, cache_enabled=True):
        """Non-secret status for a normalized custom config.

        Takes the output of cloud_provider.normalize_custom_cloud_config and returns
        {"cache_enabled": ..., "cached_count": <int of cached keychain items, global>,
         "providers": [
            {"provider_id", "source": "keychain"|"environment", "service"?, "account"?,
             "cached": bool}, ...]}
        Keys are never included."""
        providers = []
        with self._lock:
            cached_refs = set(self._keys)
            cached_count = len(self._keys)
        for provider in custom_config["providers"].values():
            api_key = provider.get("api_key") or {}
            source = api_key.get("source")
            if source == "keychain":
                entry = {
                    "provider_id": provider["provider_id"],
                    "source": "keychain",
                    "service": api_key["service"],
                    "account": api_key["account"],
                    "cached": (api_key["service"], api_key["account"]) in cached_refs,
                }
            elif source == "environment":
                entry = {
                    "provider_id": provider["provider_id"],
                    "source": "environment",
                    "cached": False,
                }
            else:
                continue
            providers.append(entry)
        return {
            "cache_enabled": bool(cache_enabled),
            "cached_count": cached_count,
            "providers": providers,
        }

    def ensure_bindings(self, custom_config):
        """Return {binding_name: key} for keychain providers, reading missing items
        from the keychain (may prompt once for all missing items). Items already in
        the cache are returned without any keychain access. Raises RuntimeError
        naming the provider on failure."""
        keychain_providers = [
            provider
            for provider in custom_config["providers"].values()
            if self._ref(provider) is not None
        ]
        with self._lock:
            missing_items = {self._ref(p) for p in keychain_providers} - set(self._keys)
        if missing_items:
            # Providers sharing an item share one read and one cached entry.
            # Dedupe references so the bulk read loads the bundle once.
            item_to_provider: dict[tuple[str, str], str] = {}
            for provider in keychain_providers:
                ref = self._ref(provider)
                if ref in missing_items:
                    item_to_provider.setdefault(ref, provider["provider_id"])
            resolved = cloud_provider.resolve_keychain_credentials(
                [
                    (provider_id, service, account)
                    for (service, account), provider_id in item_to_provider.items()
                ]
            )
            with self._lock:
                for (_, service, account), key in resolved.items():
                    self._keys[(service, account)] = key
        bindings = {}
        with self._lock:
            for provider in keychain_providers:
                variable = provider.get("api_key_environment_name")
                if not variable:
                    continue
                key = self._keys.get(self._ref(provider))
                if key:
                    bindings[variable] = key
        return bindings

    def cached_bindings(self, custom_config):
        """Same but never touches the keychain; items absent from cache are omitted."""
        bindings = {}
        with self._lock:
            for provider in custom_config["providers"].values():
                ref = self._ref(provider)
                if ref is None:
                    continue
                variable = provider.get("api_key_environment_name")
                if not variable:
                    continue
                key = self._keys.get(ref)
                if key:
                    bindings[variable] = key
        return bindings

    def clear(self):
        """Drop every cached key. Returns the number of items dropped."""
        with self._lock:
            count = len(self._keys)
            self._keys.clear()
            return count


def unlock_for_project(cfg, cache):
    raw = (cfg.get("agent") or {}).get("cloud", {}).get("custom")
    if not raw:
        return {"configured": False, "unlocked": [], "already_cached": [], "failed": []}
    custom = cloud_provider.normalize_custom_cloud_config(raw)  # raises on invalid
    keychain_providers = [
        provider
        for provider in custom["providers"].values()
        if CredentialCache._ref(provider) is not None
    ]
    with cache._lock:
        cached_refs = set(cache._keys)
    # Providers sharing an item share one read and one cached entry.
    item_to_providers: dict[tuple[str, str], list[dict]] = {}
    already_cached: list[str] = []
    for provider in keychain_providers:
        ref = CredentialCache._ref(provider)
        if ref in cached_refs:
            already_cached.append(provider["provider_id"])
        else:
            item_to_providers.setdefault(ref, []).append(provider)
    references = []
    probe_to_item: dict[str, tuple[str, str]] = {}
    for item, providers in item_to_providers.items():
        probe_id = providers[0]["provider_id"]
        probe_to_item[probe_id] = item
        references.append((probe_id, item[0], item[1]))
    resolved, item_failures = cloud_provider.resolve_keychain_credentials_partial(references)
    unlocked: list[str] = []
    failed: list[dict] = []
    # Map item -> failure message so every provider bound to a bad item fails.
    failure_by_item = {
        probe_to_item[failure["provider_id"]]: failure["message"] for failure in item_failures
    }
    for item, providers in item_to_providers.items():
        message = failure_by_item.get(item)
        if message is not None:
            failed.extend(
                {"provider_id": provider["provider_id"], "message": message}
                for provider in providers
            )
            continue
        probe_id = providers[0]["provider_id"]
        key = resolved[(probe_id, item[0], item[1])]
        with cache._lock:
            cache._keys[item] = key
        unlocked.extend(provider["provider_id"] for provider in providers)
    return {
        "configured": True,
        "unlocked": unlocked,
        "already_cached": already_cached,
        "failed": failed,
    }


def forget(cache):
    return {"cleared": cache.clear()}


def status_for_config(cfg, cache, cache_enabled):
    raw = (cfg.get("agent") or {}).get("cloud", {}).get("custom")
    if not raw:
        return {
            "cache_enabled": bool(cache_enabled),
            "cached_count": cache.count(),
            "providers": [],
        }
    try:
        custom = cloud_provider.normalize_custom_cloud_config(raw)
    except (ValueError, RuntimeError) as exc:
        return {
            "cache_enabled": bool(cache_enabled),
            "cached_count": cache.count(),
            "providers": [],
            "error": str(exc),
        }
    return cache.status(custom, cache_enabled=cache_enabled)
