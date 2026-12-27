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

    def count(self):
        with self._lock:
            return len(self._keys)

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

    def clear(self):
        """Drop every cached key. Returns the number of items dropped."""
        with self._lock:
            count = len(self._keys)
            self._keys.clear()
            return count


def forget(cache):
    return {"cleared": cache.clear()}
