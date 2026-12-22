"""Unit tests for the server-side cloud credential cache (arkai/credential_cache.py)."""

from arkai import cloud_provider, credential_cache


def _raw_config(api_key: dict | None = None, providers: dict | None = None) -> dict:
    custom = {
        "base_url": "https://gateway.example/v1",
        "default_provider": "gw",
        "providers": providers or {"gw": {"default_model": "org/model"}},
    }
    if api_key is not None:
        custom["api_key"] = api_key
    return {"agent": {"cloud": {"custom": custom}}}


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


def _fake_resolve_partial(mapping, counter=None):
    """Build a fake cloud_provider.resolve_keychain_credentials_partial.

    `mapping`: (provider_id, service, account) -> key, or Exception instance to fail.
    """

    def fake(references):
        resolved, failed = {}, []
        for ref in references:
            if counter is not None:
                counter.append(ref)
            value = mapping.get(ref)
            if isinstance(value, Exception):
                failed.append({"provider_id": ref[0], "message": str(value)})
            else:
                resolved[ref] = value
        return resolved, failed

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


def _shared_item_cfg(providers) -> dict:
    return {
        "agent": {
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": next(iter(providers)),
                    "providers": providers,
                }
            }
        }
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
        raise AssertionError("keychain must not be touched after unlock")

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


def test_status_never_contains_keys(monkeypatch) -> None:
    config = _keychain_custom()
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials",
        _fake_resolve({("gw", "arkai/cloud", "gateway"): "super-secret-value"}),
    )
    cache = credential_cache.CredentialCache()
    cache.ensure_bindings(config)

    status = cache.status(config)

    assert status["cache_enabled"] is True
    assert status["cached_count"] == 1
    assert len(status["providers"]) == 1
    provider = status["providers"][0]
    assert provider["provider_id"] == "gw"
    assert provider["source"] == "keychain"
    assert provider["cached"] is True
    assert "key" not in provider
    assert "super-secret-value" not in repr(status)


def test_unlock_for_project_partial_failure(monkeypatch) -> None:
    cfg = {
        "agent": {
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "good",
                    "providers": {
                        "good": {
                            "default_model": "org/model",
                            "api_key": {
                                "source": "keychain",
                                "service": "arkai/cloud",
                                "account": "good",
                            },
                        },
                        "bad": {
                            "default_model": "org/model",
                            "api_key": {
                                "source": "keychain",
                                "service": "arkai/cloud",
                                "account": "bad",
                            },
                        },
                    },
                }
            }
        }
    }
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials_partial",
        _fake_resolve_partial(
            {
                ("good", "arkai/cloud", "good"): "good-secret",
                ("bad", "arkai/cloud", "bad"): RuntimeError(
                    "No API key found in the system keychain for custom provider 'bad'"
                ),
            }
        ),
    )
    cache = credential_cache.CredentialCache()

    report = credential_cache.unlock_for_project(cfg, cache)

    assert report["configured"] is True
    assert report["unlocked"] == ["good"]
    assert report["already_cached"] == []
    assert [entry["provider_id"] for entry in report["failed"]] == ["bad"]
    assert "bad" in report["failed"][0]["message"]
    assert "good-secret" not in repr(report)

    second = credential_cache.unlock_for_project(cfg, cache)
    assert second["already_cached"] == ["good"]
    assert [entry["provider_id"] for entry in second["failed"]] == ["bad"]


def test_unlock_for_project_shared_item_resolves_once(monkeypatch) -> None:
    providers = {
        "a": _keychain_provider(account="shared"),
        "b": _keychain_provider(account="shared"),
        "c": _keychain_provider(account="shared"),
    }
    cfg = _shared_item_cfg(providers)
    calls = []
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials_partial",
        _fake_resolve_partial({("a", "arkai/cloud", "shared"): "shared-secret"}, calls),
    )
    cache = credential_cache.CredentialCache()

    report = credential_cache.unlock_for_project(cfg, cache)

    assert report["unlocked"] == ["a", "b", "c"]
    assert report["already_cached"] == []
    assert report["failed"] == []
    assert calls == [("a", "arkai/cloud", "shared")]

    second = credential_cache.unlock_for_project(cfg, cache)
    assert second["already_cached"] == ["a", "b", "c"]
    assert second["unlocked"] == []
    assert calls == [("a", "arkai/cloud", "shared")]


def test_unlock_for_project_shared_item_failure_fails_all_providers(monkeypatch) -> None:
    providers = {
        "a": _keychain_provider(account="shared"),
        "b": _keychain_provider(account="shared"),
    }
    cfg = _shared_item_cfg(providers)
    monkeypatch.setattr(
        cloud_provider,
        "resolve_keychain_credentials_partial",
        _fake_resolve_partial(
            {
                ("a", "arkai/cloud", "shared"): RuntimeError(
                    "No API key found in the system keychain for custom provider 'a'"
                )
            }
        ),
    )
    cache = credential_cache.CredentialCache()

    report = credential_cache.unlock_for_project(cfg, cache)

    assert report["unlocked"] == []
    assert report["already_cached"] == []
    assert [entry["provider_id"] for entry in report["failed"]] == ["a", "b"]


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


def test_unlock_for_project_without_cloud_custom() -> None:
    cache = credential_cache.CredentialCache()
    report = credential_cache.unlock_for_project({}, cache)
    assert report == {"configured": False, "unlocked": [], "already_cached": [], "failed": []}


def test_status_for_config_reports_invalid_cloud_config() -> None:
    cfg = {"agent": {"cloud": {"custom": {"providers": {}}}}}
    cache = credential_cache.CredentialCache()

    report = credential_cache.status_for_config(cfg, cache, True)

    assert report["cache_enabled"] is True
    assert report["providers"] == []
    assert "error" in report


def test_status_for_config_reports_environment_only_providers() -> None:
    cfg = _raw_config({"source": "environment", "name": "TEAM_KEY"})
    cache = credential_cache.CredentialCache()

    report = credential_cache.status_for_config(cfg, cache, True)

    assert report["cache_enabled"] is True
    assert report["cached_count"] == 0
    assert [p["provider_id"] for p in report["providers"]] == ["gw"]
    assert report["providers"][0]["source"] == "environment"


def test_cached_bindings_omits_missing_refs() -> None:
    config = _keychain_custom()
    cache = credential_cache.CredentialCache()
    assert cache.cached_bindings(config) == {}
    cache._keys[("arkai/cloud", "gateway")] = "cached-secret"
    binding = config["providers"]["gw"]["api_key_environment_name"]
    assert cache.cached_bindings(config) == {binding: "cached-secret"}


def test_forget_reports_cleared_count() -> None:
    cache = credential_cache.CredentialCache()
    cache._keys[("arkai/cloud", "gateway")] = "secret"
    assert credential_cache.forget(cache) == {"cleared": 1}
    assert cache.count() == 0
