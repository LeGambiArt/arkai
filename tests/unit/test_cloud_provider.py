"""Tests for custom cloud provider configuration and credential resolution."""

import json
import sys
from types import SimpleNamespace

import pytest

from arkai import cloud_provider


def _base_config(api_key: dict | None = None) -> dict:
    custom = {
        "base_url": "https://gateway.example/v1",
        "default_provider": "gateway",
        "providers": {"gateway": {"default_model": "org/model"}},
    }
    if api_key is not None:
        custom["api_key"] = api_key
    return custom


def test_openai_responses_protocol_is_supported() -> None:
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "protocol": "openai-responses",
            "default_provider": "gateway",
            "providers": {"gateway": {"default_model": "org/model"}},
        }
    )
    assert config["providers"]["gateway"]["protocol"] == "openai-responses"


def test_openai_provider_id_infers_responses_protocol() -> None:
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config()
        | {"providers": {"openai": {"default_model": "gpt-model"}}, "default_provider": "openai"}
    )
    assert config["providers"]["openai"]["protocol"] == "openai-responses"


def test_openai_provider_id_keeps_explicit_completions_protocol() -> None:
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config()
        | {
            "providers": {
                "openai": {"default_model": "gpt-model", "protocol": "openai-completions"}
            },
            "default_provider": "openai",
        }
    )
    assert config["providers"]["openai"]["protocol"] == "openai-completions"


def test_model_protocol_overrides_provider_protocol() -> None:
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config()
        | {
            "protocol": "openai-completions",
            "providers": {
                "gateway": {
                    "default_model": "org/model",
                    "models": [
                        {"id": "org/model", "protocol": "openai-responses"},
                        {"id": "org/other"},
                    ],
                }
            },
        }
    )
    models = config["providers"]["gateway"]["models"]
    assert models[0]["protocol"] == "openai-responses"
    assert "protocol" not in models[1]
    provider = config["providers"]["gateway"]
    assert cloud_provider.custom_cloud_model_protocol(provider, models[0]) == "openai-responses"
    assert cloud_provider.custom_cloud_model_protocol(provider, models[1]) == "openai-completions"


def test_model_protocol_defaults_to_openai_completions_without_root_protocol() -> None:
    config = cloud_provider.normalize_custom_cloud_config(_base_config())
    provider = config["providers"]["gateway"]
    assert provider["protocol"] == "openai-completions"
    assert cloud_provider.custom_cloud_model_protocol(provider, provider["models"][0]) == (
        "openai-completions"
    )


def test_rejects_unknown_model_protocol() -> None:
    with pytest.raises(ValueError, match=r"models\[0\].protocol"):
        cloud_provider.normalize_custom_cloud_config(
            _base_config()
            | {
                "providers": {
                    "gateway": {
                        "default_model": "org/model",
                        "models": [{"id": "org/model", "protocol": "unsupported"}],
                    }
                }
            }
        )


def test_normalizes_inherited_environment_and_provider_keychain_sources() -> None:
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "api_key": {"source": "environment", "name": "TEAM_MODEL_KEY"},
            "default_provider": "gateway",
            "providers": {
                "gateway": {},
                "private": {
                    "api_key": {
                        "source": "keychain",
                        "service": "arkai/cloud",
                        "account": "private",
                    }
                },
            },
        }
    )

    assert config["providers"]["gateway"]["api_key"] == {
        "source": "environment",
        "name": "TEAM_MODEL_KEY",
    }
    assert config["providers"]["gateway"]["api_key_environment_name"] == "TEAM_MODEL_KEY"
    assert config["providers"]["private"]["api_key"] == {
        "source": "keychain",
        "service": "arkai/cloud",
        "account": "private",
    }
    assert config["providers"]["private"]["api_key_environment_name"].startswith(
        "ARKAI_CUSTOM_API_KEY_PRIVATE_"
    )


def test_environment_source_resolves_to_runtime_environment(monkeypatch) -> None:
    monkeypatch.setenv("TEAM_MODEL_KEY", "environment-secret")
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config({"source": "environment", "name": "TEAM_MODEL_KEY"})
    )

    assert cloud_provider.custom_cloud_environment(config) == {
        "TEAM_MODEL_KEY": "environment-secret"
    }


def test_environment_source_requires_variable_value(monkeypatch) -> None:
    monkeypatch.delenv("TEAM_MODEL_KEY", raising=False)
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config({"source": "environment", "name": "TEAM_MODEL_KEY"})
    )

    with pytest.raises(RuntimeError, match="TEAM_MODEL_KEY is required"):
        cloud_provider.custom_cloud_environment(config)


@pytest.mark.parametrize(
    "backend_module",
    [
        "keyring.backends.macOS",
        "keyring.backends.Windows",
        "keyring.backends.SecretService",
        "keyring.backends.kwallet",
    ],
)
def test_keychain_source_resolves_through_native_keyring_backend(
    monkeypatch, backend_module: str
) -> None:
    backend_type = type("TestKeychain", (), {"__module__": backend_module})
    keyring = SimpleNamespace(
        get_keyring=lambda: backend_type(),
        get_password=lambda service, account: (
            "keychain-secret" if (service, account) == ("arkai/cloud", "gateway") else None
        ),
    )
    monkeypatch.setitem(sys.modules, "keyring", keyring)
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config({"source": "keychain", "service": "arkai/cloud", "account": "gateway"})
    )
    environment_name = config["providers"]["gateway"]["api_key_environment_name"]

    assert cloud_provider.custom_cloud_environment(config) == {environment_name: "keychain-secret"}


@pytest.mark.parametrize(
    "backend_module",
    ["keyring.backends.macOS", "keyring.backends.SecretService"],
)
def test_keychain_bundle_resolves_multiple_provider_keys_with_one_keyring_read(
    monkeypatch, backend_module: str
) -> None:
    """A single OS-keyring bundle supplies all configured custom-provider keys."""
    backend_type = type("TestKeychain", (), {"__module__": backend_module})
    bundle_reference = (
        cloud_provider._KEYCHAIN_BUNDLE_SERVICE,
        cloud_provider._KEYCHAIN_BUNDLE_ACCOUNT,
    )
    bundle = json.dumps(
        {
            "version": 1,
            "credentials": [
                {"service": "arkai/cloud", "account": "gateway", "key": "gateway-secret"},
                {"service": "arkai/cloud", "account": "private", "key": "private-secret"},
            ],
        }
    )
    calls = []

    def get_password(service, account):
        calls.append((service, account))
        return bundle if (service, account) == bundle_reference else None

    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_keyring=lambda: backend_type(), get_password=get_password),
    )
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "default_provider": "gateway",
            "providers": {
                "gateway": {
                    "api_key": {
                        "source": "keychain",
                        "service": "arkai/cloud",
                        "account": "gateway",
                    }
                },
                "private": {
                    "api_key": {
                        "source": "keychain",
                        "service": "arkai/cloud",
                        "account": "private",
                    }
                },
            },
        }
    )

    environment = cloud_provider.custom_cloud_environment(config)

    assert environment == {
        config["providers"]["gateway"]["api_key_environment_name"]: "gateway-secret",
        config["providers"]["private"]["api_key_environment_name"]: "private-secret",
    }
    assert calls == [bundle_reference]


def test_keychain_cache_reads_duplicate_legacy_entry_once(monkeypatch) -> None:
    backend_type = type("TestKeychain", (), {"__module__": "keyring.backends.macos"})
    bundle_reference = (
        cloud_provider._KEYCHAIN_BUNDLE_SERVICE,
        cloud_provider._KEYCHAIN_BUNDLE_ACCOUNT,
    )
    legacy_reference = ("arkai/cloud", "shared")
    calls = []

    def get_password(service, account):
        calls.append((service, account))
        if (service, account) == legacy_reference:
            return "shared-secret"
        return None

    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_keyring=lambda: backend_type(), get_password=get_password),
    )
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "api_key": {"source": "keychain", "service": "arkai/cloud", "account": "shared"},
            "default_provider": "gateway",
            "providers": {"gateway": {}, "private": {}},
        }
    )

    environment = cloud_provider.custom_cloud_environment(config)

    assert set(environment.values()) == {"shared-secret"}
    assert calls == [bundle_reference, legacy_reference]


def test_keychain_bundle_rejects_invalid_json_without_exposing_contents(monkeypatch) -> None:
    backend_type = type("TestKeychain", (), {"__module__": "keyring.backends.macos"})
    secret = "do-not-include-this-secret"
    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(
            get_keyring=lambda: backend_type(),
            get_password=lambda *_: secret,
        ),
    )
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config({"source": "keychain", "service": "arkai/cloud", "account": "gateway"})
    )

    with pytest.raises(RuntimeError, match="credential bundle is invalid") as error:
        cloud_provider.custom_cloud_environment(config)

    assert secret not in str(error.value)


def test_keychain_source_rejects_unsupported_backend(monkeypatch) -> None:
    backend_type = type("PlaintextKeyring", (), {"__module__": "keyrings.alt.file"})
    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_keyring=lambda: backend_type(), get_password=lambda *_: "secret"),
    )
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config({"source": "keychain", "service": "arkai/cloud", "account": "gateway"})
    )

    with pytest.raises(RuntimeError, match="Could not access the system keychain"):
        cloud_provider.custom_cloud_environment(config)


def test_keychain_source_reports_missing_optional_dependency(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "keyring", None)
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config({"source": "keychain", "service": "arkai/cloud", "account": "gateway"})
    )

    with pytest.raises(RuntimeError, match="optional keyring dependency"):
        cloud_provider.custom_cloud_environment(config)


def test_keychain_source_reports_missing_item_without_exposing_secret(monkeypatch) -> None:
    backend_type = type("TestKeychain", (), {"__module__": "keyring.backends.Windows"})
    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_keyring=lambda: backend_type(), get_password=lambda *_: None),
    )
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config({"source": "keychain", "service": "arkai/cloud", "account": "gateway"})
    )

    with pytest.raises(RuntimeError, match="No API key found in the system keychain"):
        cloud_provider.custom_cloud_environment(config)


@pytest.mark.parametrize(
    "api_key",
    [
        {"source": "environment", "name": "not-valid"},
        {"source": "environment", "name": "TOKEN", "extra": "value"},
        {"source": "keychain", "service": "arkai", "account": ""},
        {"source": "keychain", "service": "arkai", "account": "gateway", "name": "TOKEN"},
        {"source": "unsupported", "name": "TOKEN"},
    ],
)
def test_rejects_invalid_api_key_source(api_key: dict) -> None:
    with pytest.raises(ValueError, match="api_key"):
        cloud_provider.normalize_custom_cloud_config(_base_config(api_key))


def test_rejects_legacy_api_key_env_configuration() -> None:
    config = _base_config()
    config["api_key_env"] = "TEAM_MODEL_KEY"

    with pytest.raises(ValueError, match="api_key_env was replaced"):
        cloud_provider.normalize_custom_cloud_config(config)


def test_rejects_ipv6_zone_id_in_base_url() -> None:
    # A zone ID names a local interface, not a remote host; it must never
    # reach the sandbox egress allowlist.
    for base_url in ("https://[fe80::1%25eth0]/v1", "https://[fe80::1%eth0]/v1"):
        config = _base_config()
        config["base_url"] = base_url
        with pytest.raises(ValueError, match="zone ID"):
            cloud_provider.normalize_custom_cloud_config(config)


def test_accepts_plain_ipv6_base_url() -> None:
    config = _base_config()
    config["base_url"] = "https://[2001:db8::1]/v1"

    normalized = cloud_provider.normalize_custom_cloud_config(config)

    assert normalized["providers"]["gateway"]["host"] == "[2001:db8::1]:443"


def test_catalog_cache_is_written_owner_only(tmp_path, monkeypatch) -> None:
    cache_path = tmp_path / "anthropic-models.json"
    monkeypatch.setattr(cloud_provider, "_ANTHROPIC_CATALOG_CACHE", cache_path)

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"anthropic": {"models": {"claude-x": {"name": "Claude X"}}}}

    import requests

    monkeypatch.setattr(requests, "get", lambda url, timeout: FakeResponse())

    models = cloud_provider.anthropic_catalog_models()

    assert [m["id"] for m in models] == ["claude-x"]
    assert cache_path.stat().st_mode & 0o777 == 0o600
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["models"][0]["id"] == "claude-x"


def test_shared_source_can_be_inherited_by_multiple_providers() -> None:
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "api_key": {"source": "environment", "name": "TEAM_MODEL_KEY"},
            "providers": {"gateway": {}, "anthropic": {}},
            "default_provider": "gateway",
        }
    )

    assert config["providers"]["gateway"]["api_key_environment_name"] == "TEAM_MODEL_KEY"
    assert config["providers"]["anthropic"]["api_key_environment_name"] == "TEAM_MODEL_KEY"


def test_custom_cloud_models_default_context_window() -> None:
    """Models without an explicit context window get a cloud-sized default."""
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "default_provider": "gateway",
            "providers": {
                "gateway": {
                    "default_model": "org/model-one",
                    "models": [
                        {"id": "org/model-one", "context_window": 65536},
                        {"id": "org/model-two"},
                    ],
                }
            },
        }
    )

    models = cloud_provider.custom_cloud_models(config["providers"]["gateway"])

    assert [model["context_window"] for model in models] == [65536, 262144]
    assert (
        cloud_provider.custom_cloud_models(config["providers"]["gateway"], "org/model-three")[-1][
            "context_window"
        ]
        == 262144
    )


def test_model_metadata_accepts_size_unit_strings() -> None:
    """Context and output limits accept K/M size units and normalize to token counts."""
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "default_provider": "gateway",
            "providers": {
                "gateway": {
                    "models": [
                        {
                            "id": "org/model-one",
                            "context_window": "64k",
                            "max_output_tokens": "8K",
                        },
                        {
                            "id": "org/model-two",
                            "context_window": "1M",
                            "max_output_tokens": " 1m ",
                        },
                    ],
                }
            },
        }
    )

    models = config["providers"]["gateway"]["models"]

    assert [(model["context_window"], model["max_output_tokens"]) for model in models] == [
        (65536, 8192),
        (1048576, 1048576),
    ]


@pytest.mark.parametrize(
    "metadata",
    [
        {"context_window": "banana"},
        {"context_window": "1.5m"},
        {"context_window": True},
        {"context_window": -1},
        {"context_window": 0},
        {"max_output_tokens": "50x"},
        {"max_output_tokens": 3.5},
        {"max_output_tokens": False},
    ],
)
def test_rejects_invalid_model_size_metadata(metadata: dict) -> None:
    """Size-unit fields only accept positive integers or valid K/M strings."""
    with pytest.raises(ValueError, match="context_window|max_output_tokens"):
        cloud_provider.normalize_custom_cloud_config(
            {
                "base_url": "https://gateway.example/v1",
                "providers": {"gateway": {"models": [{"id": "org/model", **metadata}]}},
            }
        )


def test_discover_models_merges_listing_with_configured_metadata(monkeypatch) -> None:
    """Discovery appends unknown gateway models while configured metadata wins."""
    monkeypatch.setenv("TEAM_MODEL_KEY", "environment-secret")
    listing_calls: list[dict] = []

    def fake_listing(provider, api_key):
        listing_calls.append(provider)
        return [
            {"id": "org/model-id", "name": "org/model-id"},
            {"id": "org/new-model", "name": "org/new-model"},
            {"id": "org/other-model", "name": "org/other-model"},
        ]

    monkeypatch.setattr(cloud_provider, "discover_provider_models", fake_listing)
    custom = {
        "base_url": "https://gateway.example/v1",
        "default_provider": "gateway",
        "discover_models": True,
        "api_key": {"source": "environment", "name": "TEAM_MODEL_KEY"},
        "providers": {
            "gateway": {
                "default_model": "org/other-model",
                "models": [
                    {
                        "id": "org/model-id",
                        "context_window": 1000000,
                        "reasoning": True,
                    }
                ],
            },
            "offline": {"default_model": "org/offline-model", "discover_models": False},
        },
    }

    config = cloud_provider.prepare_custom_cloud_config({"agent": {"cloud": {"custom": custom}}})

    assert [p["provider_id"] for p in listing_calls] == ["gateway"]
    models = config["providers"]["gateway"]["models"]
    assert [model["id"] for model in models] == [
        "org/model-id",
        "org/other-model",
        "org/new-model",
    ]
    configured = models[0]
    assert configured["context_window"] == 1000000
    assert configured["reasoning"] is True
    # A discovered ID that matches a configured entry is never duplicated.
    assert [model["id"] for model in models].count("org/model-id") == 1
    assert models[2] == {"id": "org/new-model", "name": "org/new-model"}


def test_discover_models_failure_warns_and_keeps_configured_models(monkeypatch, capsys) -> None:
    """An unreachable listing warns and falls back to the configured models."""
    monkeypatch.setenv("TEAM_MODEL_KEY", "environment-secret")
    monkeypatch.setattr(cloud_provider, "discover_provider_models", lambda provider, api_key: None)
    custom = {
        "base_url": "https://gateway.example/v1",
        "default_provider": "gateway",
        "discover_models": True,
        "api_key": {"source": "environment", "name": "TEAM_MODEL_KEY"},
        "providers": {"gateway": {"models": [{"id": "org/model-id"}]}},
    }

    config = cloud_provider.prepare_custom_cloud_config({"agent": {"cloud": {"custom": custom}}})

    assert [model["id"] for model in config["providers"]["gateway"]["models"]] == ["org/model-id"]
    assert "could not fetch the model list" in capsys.readouterr().err


def test_discover_models_disabled_by_default(monkeypatch) -> None:
    """Without the key, normalization stays pure and no listing is fetched."""

    def fail_listing(provider, api_key):
        raise AssertionError("discovery must not run when discover_models is unset")

    monkeypatch.setattr(cloud_provider, "discover_provider_models", fail_listing)
    config = cloud_provider.prepare_custom_cloud_config(
        {"agent": {"cloud": {"custom": _base_config()}}}
    )
    assert config["providers"]["gateway"]["discover_models"] is False


def test_discover_models_provider_overrides_root() -> None:
    """A provider-level key overrides the root default in both directions."""
    overrides = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "discover_models": True,
            "default_provider": "gateway",
            "providers": {
                "gateway": {"discover_models": False, "default_model": "org/model"},
                "other": {"default_model": "org/other-model"},
            },
        }
    )
    assert overrides["providers"]["gateway"]["discover_models"] is False
    assert overrides["providers"]["other"]["discover_models"] is True

    opts_in = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "discover_models": False,
            "default_provider": "gateway",
            "providers": {"gateway": {"discover_models": True, "default_model": "org/model"}},
        }
    )
    assert opts_in["providers"]["gateway"]["discover_models"] is True


@pytest.mark.parametrize("value", ["yes", 1])
def test_rejects_non_boolean_discover_models(value) -> None:
    """Only booleans are accepted at the root and provider levels."""
    with pytest.raises(ValueError, match="discover_models must be a boolean"):
        cloud_provider.normalize_custom_cloud_config(_base_config() | {"discover_models": value})
    with pytest.raises(ValueError, match=r"providers\.gateway\.discover_models"):
        cloud_provider.normalize_custom_cloud_config(
            _base_config()
            | {"providers": {"gateway": {"default_model": "org/model", "discover_models": value}}}
        )


def test_discover_models_anthropic_merges_catalog(monkeypatch) -> None:
    """Anthropic gateways merge the Claude catalog on top of one fetch."""
    monkeypatch.setenv("TEAM_MODEL_KEY", "environment-secret")
    listing_calls: list[dict] = []

    def fake_listing(provider, api_key):
        listing_calls.append(provider)
        return [{"id": "gateway-claude", "name": "gateway-claude"}]

    monkeypatch.setattr(cloud_provider, "discover_provider_models", fake_listing)
    monkeypatch.setattr(
        cloud_provider,
        "anthropic_catalog_models",
        lambda: [{"id": "claude-sonnet", "name": "Claude Sonnet"}],
    )
    custom = {
        "base_url": "https://gateway.example/v1",
        "default_provider": "gateway",
        "protocol": "anthropic-messages",
        "discover_models": True,
        "api_key": {"source": "environment", "name": "TEAM_MODEL_KEY"},
        "providers": {"gateway": {"default_model": "gateway-claude"}},
    }

    config = cloud_provider.prepare_custom_cloud_config({"agent": {"cloud": {"custom": custom}}})

    # The pre-fetched listing is reused; the gateway is fetched exactly once.
    assert len(listing_calls) == 1
    assert [model["id"] for model in config["providers"]["gateway"]["models"]] == [
        "gateway-claude",
        "claude-sonnet",
    ]


def test_discovery_resolves_keychain_once_for_discovery_and_environment(monkeypatch) -> None:
    """Discovery and the launch environment share one keychain read."""
    backend_type = type("TestKeychain", (), {"__module__": "keyring.backends.macos"})
    bundle_reference = (
        cloud_provider._KEYCHAIN_BUNDLE_SERVICE,
        cloud_provider._KEYCHAIN_BUNDLE_ACCOUNT,
    )
    bundle = json.dumps(
        {
            "version": 1,
            "credentials": [
                {"service": "arkai/cloud", "account": "gateway", "key": "gateway-secret"}
            ],
        }
    )
    keychain_reads = []

    def get_password(service, account):
        keychain_reads.append((service, account))
        return bundle if (service, account) == bundle_reference else None

    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_keyring=lambda: backend_type(), get_password=get_password),
    )
    monkeypatch.setattr(
        cloud_provider,
        "discover_provider_models",
        lambda provider, api_key: [{"id": "org/new-model", "name": "org/new-model"}],
    )
    custom = {
        "base_url": "https://gateway.example/v1",
        "default_provider": "gateway",
        "discover_models": True,
        "providers": {
            "gateway": {
                "default_model": "org/model-id",
                "api_key": {
                    "source": "keychain",
                    "service": "arkai/cloud",
                    "account": "gateway",
                },
            }
        },
    }

    config = cloud_provider.prepare_custom_cloud_config({"agent": {"cloud": {"custom": custom}}})
    environment = cloud_provider.custom_cloud_environment(config)

    assert [model["id"] for model in config["providers"]["gateway"]["models"]] == [
        "org/model-id",
        "org/new-model",
    ]
    runtime_name = config["providers"]["gateway"]["api_key_environment_name"]
    assert environment == {runtime_name: "gateway-secret"}
    # One bundle read serves both the discovery request and the launch env.
    assert keychain_reads == [bundle_reference]


def test_environment_binding_short_circuits_keyring(monkeypatch) -> None:
    """A pre-injected ARKAI_CUSTOM_API_KEY_* binding wins over the keychain."""
    monkeypatch.setattr(
        cloud_provider,
        "_load_system_keyring",
        lambda: (_ for _ in ()).throw(AssertionError("keychain must not be loaded")),
    )
    config = cloud_provider.normalize_custom_cloud_config(
        _base_config({"source": "keychain", "service": "arkai/cloud", "account": "gateway"})
    )
    environment_name = config["providers"]["gateway"]["api_key_environment_name"]
    monkeypatch.setenv(environment_name, "injected-secret")

    environment = cloud_provider.custom_cloud_environment(config)

    assert environment == {environment_name: "injected-secret"}


def test_resolve_keychain_credentials_bundle_and_legacy(monkeypatch) -> None:
    backend_type = type("TestKeychain", (), {"__module__": "keyring.backends.macos"})
    bundle_reference = (
        cloud_provider._KEYCHAIN_BUNDLE_SERVICE,
        cloud_provider._KEYCHAIN_BUNDLE_ACCOUNT,
    )
    bundle = json.dumps(
        {
            "version": 1,
            "credentials": [
                {"service": "arkai/cloud", "account": "gateway", "key": "gateway-secret"},
            ],
        }
    )
    calls = []

    def get_password(service, account):
        calls.append((service, account))
        if (service, account) == bundle_reference:
            return bundle
        if (service, account) == ("arkai/cloud", "legacy"):
            return "legacy-secret"
        return None

    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_keyring=lambda: backend_type(), get_password=get_password),
    )

    resolved = cloud_provider.resolve_keychain_credentials(
        [("gw", "arkai/cloud", "gateway"), ("legacy-provider", "arkai/cloud", "legacy")]
    )

    assert resolved == {
        ("gw", "arkai/cloud", "gateway"): "gateway-secret",
        ("legacy-provider", "arkai/cloud", "legacy"): "legacy-secret",
    }
    # One bundle read; the gateway ref is served from the bundle, the
    # legacy ref falls back to a single direct item read.
    assert calls == [bundle_reference, ("arkai/cloud", "legacy")]


def test_resolve_keychain_credentials_empty_item_raises_naming_provider(monkeypatch) -> None:
    backend_type = type("TestKeychain", (), {"__module__": "keyring.backends.macos"})
    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(
            get_keyring=lambda: backend_type(),
            get_password=lambda *_: None,
        ),
    )

    with pytest.raises(RuntimeError, match="missing-provider"):
        cloud_provider.resolve_keychain_credentials(
            [("missing-provider", "arkai/cloud", "missing")]
        )


def test_custom_cloud_environment_skips_keyring_when_all_bindings_injected(monkeypatch) -> None:
    monkeypatch.setattr(
        cloud_provider,
        "_load_system_keyring",
        lambda: (_ for _ in ()).throw(AssertionError("keychain must not be loaded")),
    )
    config = cloud_provider.normalize_custom_cloud_config(
        {
            "base_url": "https://gateway.example/v1",
            "default_provider": "gateway",
            "providers": {
                "gateway": {
                    "default_model": "org/model",
                    "api_key": {
                        "source": "keychain",
                        "service": "arkai/cloud",
                        "account": "gateway",
                    },
                },
                "private": {
                    "default_model": "org/model",
                    "api_key": {
                        "source": "keychain",
                        "service": "arkai/cloud",
                        "account": "private",
                    },
                },
            },
        }
    )
    for provider in config["providers"].values():
        monkeypatch.setenv(
            provider["api_key_environment_name"], f"secret-{provider['provider_id']}"
        )

    environment = cloud_provider.custom_cloud_environment(config)

    for provider in config["providers"].values():
        assert (
            environment[provider["api_key_environment_name"]] == f"secret-{provider['provider_id']}"
        )
