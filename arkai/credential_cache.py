"""Thread-safe in-memory cache of cloud-provider keychain credentials.

Holds resolved API keys for the lifetime of the host process (the GUI server).
Keys are cached per keychain item — (service, account), not per provider —
so providers that share one item share a single keychain read and a single
cached entry. Keys are never written to disk, never logged, and are dropped
by CredentialCache.clear(), by the server being restarted, or implicitly by
the server choosing not to read the cache when server.cache_credentials is false.

resolve_with_deadline() wraps ensure_bindings() in a process-wide single-flight
with a wall-clock budget: workers that arrive while a keychain prompt is open
wait on the same read instead of prompting again, and a read that outlives the
budget is ignored rather than blocking the caller forever. A lingering keychain
dialog is never cancelled — only stopped being waited on.
"""

import threading
import time

from arkai import cloud_provider


class CredentialResolutionError(RuntimeError):
    """A keychain credential resolution failed or timed out (server-side)."""


class CredentialTimeoutError(CredentialResolutionError):
    """The keychain prompt was not answered within the allotted budget."""


class CredentialCache:
    def __init__(self):
        self._keys: dict[tuple[str, str], str] = {}  # (service, account) -> key
        self._lock = threading.Lock()
        self._flight_lock = threading.Lock()
        self._flight: _Flight | None = None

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

    @staticmethod
    def _fingerprint(custom_config) -> frozenset:
        return frozenset(
            (provider_id, ref[0], ref[1])
            for provider_id, provider in custom_config["providers"].items()
            if (ref := CredentialCache._ref(provider)) is not None
        )

    def resolve_with_deadline(self, custom_config, timeout: float):
        """Resolve keychain bindings, waiting at most ``timeout`` seconds.

        Concurrent callers with an identical keychain fingerprint (same provider
        ids and items) share a single in-flight resolution. A caller whose config
        differs waits for the shared read to settle, then resolves its own items —
        it never receives another config's keys. Raises CredentialResolutionError
        on failure and CredentialTimeoutError when the deadline lapses.
        """
        expiry = time.monotonic() + timeout
        for _ in range(4):
            fingerprint = self._fingerprint(custom_config)
            flight = self._flight_or_start(custom_config, fingerprint)
            remaining = expiry - time.monotonic()
            if remaining <= 0 or not flight.done.wait(remaining):
                raise CredentialTimeoutError(
                    f"timed out after {timeout:g}s waiting for the system keychain; "
                    "answer the keychain prompt and try again"
                )
            if flight.fingerprint == fingerprint:
                if flight.error is not None:
                    raise CredentialResolutionError(flight.error)
                return dict(flight.result or {})
            # A different config holds the flight. Wait for it to finish, then
            # resolve this config (its shared items are now cached).
        raise CredentialTimeoutError(
            f"timed out after {timeout:g}s waiting for the system keychain; "
            "answer the keychain prompt and try again"
        )

    def _flight_or_start(self, custom_config, fingerprint) -> "_Flight":
        with self._flight_lock:
            if self._flight is not None:
                return self._flight
            flight = _Flight(fingerprint)
            self._flight = flight
            thread = threading.Thread(
                target=self._resolve_flight,
                args=(flight, custom_config),
                daemon=True,
                name="arkai-credential-resolve",
            )
            try:
                thread.start()
            except Exception:
                self._flight = None
                flight.done.set()
                raise
            return flight

    def _resolve_flight(self, flight: "_Flight", custom_config):
        try:
            flight.result = self.ensure_bindings(custom_config)
        except Exception as exc:  # reason is surfaced verbatim to the requester(s)
            flight.error = str(exc)
        finally:
            with self._flight_lock:
                self._flight = None
            flight.done.set()

    def clear(self):
        """Drop every cached key. Returns the number of items dropped."""
        with self._lock:
            count = len(self._keys)
            self._keys.clear()
            return count


class _Flight:
    """One in-flight keychain resolution shared by callers with the same fingerprint."""

    def __init__(self, fingerprint):
        self.fingerprint = fingerprint
        self.done = threading.Event()
        self.result: dict | None = None
        self.error: str | None = None


def forget(cache):
    return {"cleared": cache.clear()}
