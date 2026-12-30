"""Unit tests for the server-side cloud credential cache (arkai/credential_cache.py)."""

import pytest

from arkai import cloud_provider, credential_cache


def _keychain_custom(service="arkai/cloud", account="gateway") -> dict:
    return cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "default_provider": "gw",
            "providers": {
                "gw": {
                    "default_model": "org/model",
                    "api_key": {"source": "keychain", "service": service, "account": account},
                }
            },
        }
    )


def _fake_resolve(mapping, counter=None):
    """Build a fake cloud_provider.resolve_keychain_credentials.

    `mapping`: (provider_id, service, account) -> key, or Exception instance to raise.
    """

    def fake(references):
        resolved = {}
        for ref in references:
            if counter is not None:
                counter.append(ref)
            value = mapping.get(ref)
            if isinstance(value, Exception):
                raise value
            resolved[ref] = value
        return resolved

    return fake


def _shared_item_custom(providers) -> dict:
    return cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "default_provider": next(iter(providers)),
            "providers": providers,
        }
    )


def _keychain_provider(model="org/model", service="arkai/cloud", account="gateway"):
    return {
        "default_model": model,
        "api_key": {"source": "keychain", "service": service, "account": account},
    }


def test_ref_ignores_environment_sources() -> None:
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "default_provider": "gw",
            "providers": {
                "gw": {
                    "default_model": "org/model",
                    "api_key": {"source": "environment", "name": "TEAM_KEY"},
                }
            },
        }
    )
    assert credential_cache.CredentialCache._ref(config["providers"]["gw"]) is None


def test_ref_builds_keychain_item_tuple() -> None:
    config = _keychain_custom(service="arkai/cloud", account="gateway")
    assert credential_cache.CredentialCache._ref(config["providers"]["gw"]) == (
        "arkai/cloud",
        "gateway",
    )


def test_ensure_bindings_reads_keychain_once_and_caches(monkeypatch) -> None:
    config = _keychain_custom()
    calls = []
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        _fake_resolve({("gw", "arkai/cloud", "gateway"): "secret-key"}, calls),
    )
    cache = credential_cache.CredentialCache()

    first = cache.ensure_bindings(config)
    second = cache.ensure_bindings(config)

    binding_name = config["providers"]["gw"]["api_key_environment_name"]
    assert first == {binding_name: "secret-key"}
    assert second == {binding_name: "secret-key"}
    assert calls == [("gw", "arkai/cloud", "gateway")]


def test_ensure_bindings_never_prompts_when_cached(monkeypatch) -> None:
    config = _keychain_custom()
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        _fake_resolve({("gw", "arkai/cloud", "gateway"): "secret-key"}),
    )
    cache = credential_cache.CredentialCache()
    cache.ensure_bindings(config)

    def fail_load():
        raise AssertionError("keychain must not be touched once cached")

    monkeypatch.setattr(cloud_provider, "_load_system_keyring", fail_load)
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        lambda refs: (_ for _ in ()).throw(AssertionError("resolve must not be called")),
    )
    assert cache.ensure_bindings(config) == cache.ensure_bindings(config)


def test_ensure_bindings_covers_source_environment_providers_without_keychain(
    monkeypatch,
) -> None:
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "default_provider": "gw",
            "providers": {
                "gw": {
                    "default_model": "org/model",
                    "api_key": {"source": "environment", "name": "TEAM_KEY"},
                }
            },
        }
    )
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        lambda refs: (_ for _ in ()).throw(AssertionError("no keychain read expected")),
    )
    cache = credential_cache.CredentialCache()
    assert cache.ensure_bindings(config) == {}


def test_ensure_bindings_separates_project_overrides(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        _fake_resolve(
            {
                ("gw", "arkai/cloud", "item-a"): "key-a",
                ("gw", "arkai/cloud", "item-b"): "key-b",
            },
            calls,
        ),
    )
    cache = credential_cache.CredentialCache()

    config_a = _keychain_custom(account="item-a")
    config_b = _keychain_custom(account="item-b")

    binding_a = config_a["providers"]["gw"]["api_key_environment_name"]
    binding_b = config_b["providers"]["gw"]["api_key_environment_name"]
    assert binding_a == binding_b  # same provider_id => same binding name

    assert cache.ensure_bindings(config_a) == {binding_a: "key-a"}
    assert cache.ensure_bindings(config_b) == {binding_b: "key-b"}
    assert cache.ensure_bindings(config_a) == {binding_a: "key-a"}
    assert calls == [("gw", "arkai/cloud", "item-a"), ("gw", "arkai/cloud", "item-b")]


def test_clear_returns_count_and_empties() -> None:
    cache = credential_cache.CredentialCache()
    cache._keys.update({("arkai/cloud", "gateway"): "secret-key"})

    assert cache.clear() == 1
    assert cache.clear() == 0
    assert cache.count() == 0


def test_ensure_bindings_shared_item_reads_once(monkeypatch) -> None:
    config = _shared_item_custom(
        {
            "a": _keychain_provider(account="shared"),
            "b": _keychain_provider(account="shared"),
        }
    )
    calls = []
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        _fake_resolve({("a", "arkai/cloud", "shared"): "shared-secret"}, calls),
    )
    cache = credential_cache.CredentialCache()

    bindings = cache.ensure_bindings(config)

    assert bindings == {
        config["providers"]["a"]["api_key_environment_name"]: "shared-secret",
        config["providers"]["b"]["api_key_environment_name"]: "shared-secret",
    }
    assert calls == [("a", "arkai/cloud", "shared")]


def test_forget_reports_cleared_count() -> None:
    cache = credential_cache.CredentialCache()
    cache._keys[("arkai/cloud", "gateway")] = "secret"
    assert credential_cache.forget(cache) == {"cleared": 1}
    assert cache.count() == 0


# ───────────────── resolve_with_deadline (single-flight, bounded) ─────────────────


def test_resolve_with_deadline_returns_bindings_without_prompt_when_cached(monkeypatch) -> None:
    config = _keychain_custom()
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        _fake_resolve({("gw", "arkai/cloud", "gateway"): "secret-key"}),
    )
    cache = credential_cache.CredentialCache()
    assert cache.resolve_with_deadline(config, 5) == cache.ensure_bindings(config)


def test_resolve_with_deadline_times_out_and_reports(monkeypatch) -> None:
    import threading
    import time

    config = _keychain_custom()
    blocker = threading.Event()

    def slow_resolve(references):
        blocker.wait(timeout=5)
        return dict.fromkeys(references, "secret-key")

    monkeypatch.setattr(cloud_provider, "resolve_keychain_credentials", slow_resolve)
    cache = credential_cache.CredentialCache()

    started = time.time()
    with pytest.raises(RuntimeError, match="timed out"):
        cache.resolve_with_deadline(config, 0.1)
    assert time.time() - started < 1.0
    blocker.set()


def test_resolve_with_deadline_concurrent_callers_share_one_read(monkeypatch) -> None:
    import threading

    config = _keychain_custom()
    read_started = threading.Event()
    release = threading.Event()
    calls = []

    def gated_resolve(references):
        calls.append(tuple(references))
        read_started.set()
        release.wait(timeout=5)
        return dict.fromkeys(references, "secret-key")

    monkeypatch.setattr(cloud_provider, "resolve_keychain_credentials", gated_resolve)
    cache = credential_cache.CredentialCache()

    results = []

    def worker():
        try:
            results.append(cache.resolve_with_deadline(config, 2))
        except RuntimeError as exc:  # pragma: no cover - failure path is asserted below
            results.append(exc)

    workers = [threading.Thread(target=worker) for _ in range(4)]
    for t in workers:
        t.start()
    assert read_started.wait(timeout=2)
    release.set()
    for t in workers:
        t.join(timeout=2)

    assert len(calls) == 1
    binding_name = config["providers"]["gw"]["api_key_environment_name"]
    assert results == [{binding_name: "secret-key"}] * 4


def test_resolve_with_deadline_surfaces_resolution_failure(monkeypatch) -> None:
    config = _keychain_custom()
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        _fake_resolve(
            {("gw", "arkai/cloud", "gateway"): RuntimeError("no keychain entry for 'gw'")}
        ),
    )
    cache = credential_cache.CredentialCache()
    with pytest.raises(RuntimeError, match="no keychain entry for 'gw'"):
        cache.resolve_with_deadline(config, 2)


def test_resolve_with_deadline_late_result_is_cached_for_next_caller(monkeypatch) -> None:
    import threading
    import time

    config = _keychain_custom()
    release = threading.Event()

    def slow_resolve(references):
        release.wait(timeout=5)
        return dict.fromkeys(references, "secret-key")

    monkeypatch.setattr(cloud_provider, "resolve_keychain_credentials", slow_resolve)
    cache = credential_cache.CredentialCache()

    with pytest.raises(RuntimeError, match="timed out"):
        cache.resolve_with_deadline(config, 0.1)
    release.set()
    deadline = time.time() + 2.0
    while time.time() < deadline and cache.count() == 0:
        time.sleep(0.01)
    assert cache.count() == 1
    assert cache.resolve_with_deadline(config, 1) != {}


def test_resolve_with_deadline_never_returns_another_configs_bindings(monkeypatch) -> None:
    """A flight started for config A must not hand its keys to config B."""
    import threading

    config_a = _keychain_custom(account="item-a")
    config_b = _keychain_custom(account="item-b")
    binding = config_a["providers"]["gw"]["api_key_environment_name"]

    read_started = threading.Event()
    release = threading.Event()
    calls = []

    def fake_resolve(references):
        calls.append(tuple(references))
        if any(ref[2] == "item-a" for ref in references):
            read_started.set()
            release.wait(timeout=5)
        return {ref: f"key-{ref[2]}" for ref in references}

    monkeypatch.setattr(cloud_provider, "resolve_keychain_credentials", fake_resolve)
    cache = credential_cache.CredentialCache()

    result_a = []
    result_b = []

    def worker_a():
        result_a.append(cache.resolve_with_deadline(config_a, 2))

    def worker_b():
        result_b.append(cache.resolve_with_deadline(config_b, 2))

    thread_a = threading.Thread(target=worker_a)
    thread_a.start()
    assert read_started.wait(timeout=2)
    thread_b = threading.Thread(target=worker_b)
    thread_b.start()
    release.set()
    thread_a.join(timeout=2)
    thread_b.join(timeout=2)

    assert result_a == [{binding: "key-item-a"}]
    assert result_b == [{binding: "key-item-b"}]
    assert calls[0] == (("gw", "arkai/cloud", "item-a"),)
    assert calls[1] == (("gw", "arkai/cloud", "item-b"),)
