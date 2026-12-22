"""Unit tests for the GUI global (user-scope) configuration editor backend."""

import os
from pathlib import Path

import pytest
import yaml

from arkai import utils
from arkai.config_web import (
    GlobalConfigError,
    build_schema,
    compute_hash,
    load_global_config,
    save_global_config,
)


def _config_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    return Path(str(home / ".config")) / "arkai"


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))


def _load_hash(config_home: Path) -> str:
    return load_global_config()["hash"]


class TestLoad:
    def test_missing_file_returns_empty(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        payload = load_global_config()
        assert payload["config"] == {}
        assert payload["custom_keys"] == []
        assert payload["hash"] == compute_hash({})
        assert payload["path"].endswith(os.path.join("arkai", "arkai.yaml"))

    def test_missing_file_hash_stable(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        assert compute_hash({}) == load_global_config()["hash"] == load_global_config()["hash"]

    def test_managed_and_unmanaged_partition(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(
            config_home / "arkai.yaml",
            {
                "agent": {"name": "omp", "mode": "cloud"},
                "inference": {"port": 8081, "splash": {"max_memory": "28G"}},
                "myplugin": {"answer": 42},
            },
        )
        payload = load_global_config()
        assert payload["config"] == {
            "agent": {"name": "omp", "mode": "cloud"},
            "inference": {"port": 8081},
        }
        custom = {entry["key"]: entry["yaml"] for entry in payload["custom_keys"]}
        assert set(custom) == {"inference.splash", "myplugin"}
        assert "max_memory" in custom["inference.splash"]
        assert "answer" in custom["myplugin"]

    def test_date_value_under_managed_key_rejected(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        config_home.mkdir(parents=True, exist_ok=True)
        (config_home / "arkai.yaml").write_text(
            "inference:\n  port: 8081\n  context_size: 2030-01-01\n"
        )
        with pytest.raises(GlobalConfigError) as exc_info:
            load_global_config()
        assert exc_info.value.errors[0]["key"] == "inference.context_size"

    def test_invalid_yaml_rejected(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        config_home.mkdir(parents=True, exist_ok=True)
        (config_home / "arkai.yaml").write_text("agent: [unclosed\n")
        with pytest.raises(GlobalConfigError):
            load_global_config()

    def test_collection_keys_not_in_custom(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(
            config_home / "arkai.yaml",
            {"inference": {"profiles": {"fast": {"model": "m"}}}},
        )
        payload = load_global_config()
        assert payload["config"]["inference"]["profiles"] == {"fast": {"model": "m"}}
        assert all(not e["key"].startswith("inference.profiles") for e in payload["custom_keys"])


class TestSaveFieldValidation:
    def test_valid_save_roundtrip(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        path = str(config_home / "arkai.yaml")
        out = save_global_config(
            {
                "hash": compute_hash({}),
                "config": {"inference": {"port": 9000}},
                "custom_keys": [],
            }
        )
        assert out["written"] is True
        assert utils.load_yaml(path)["inference"]["port"] == 9000
        assert out["hash"] == compute_hash(utils.load_yaml(path))

    def test_out_of_bounds_port_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config({"hash": compute_hash({}), "config": {"inference": {"port": 70000}}})
        assert exc_info.value.errors[0]["key"] == "inference.port"
        assert not (Path(os.environ["XDG_CONFIG_HOME"]) / "arkai" / "arkai.yaml").exists()

    def test_bool_as_int_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config({"hash": compute_hash({}), "config": {"inference": {"port": True}}})
        assert exc_info.value.errors[0]["key"] == "inference.port"

    def test_context_size_requires_token_pattern(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {"hash": compute_hash({}), "config": {"inference": {"context_size": "abc"}}}
            )

    def test_context_size_accepts_km_suffix(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config(
            {"hash": compute_hash({}), "config": {"inference": {"context_size": "64k"}}}
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved["inference"]["context_size"] == "64k"

    def test_negative_sampling_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {"hash": compute_hash({}), "config": {"inference": {"temperature": -1}}}
            )
        assert exc_info.value.errors[0]["key"] == "inference.temperature"

    def test_bool_as_float_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {"hash": compute_hash({}), "config": {"inference": {"temperature": True}}}
            )

    def test_empty_string_str_field_deletes_key(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(config_home / "arkai.yaml", {"agent": {"name": "omp", "path": "/usr/bin/agent"}})
        h = load_global_config()["hash"]
        save_global_config({"hash": h, "config": {"agent": {"name": "omp", "path": ""}}})
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert "path" not in saved["agent"]
        assert saved["agent"]["name"] == "omp"

    def test_null_field_deletes_key(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(config_home / "arkai.yaml", {"inference": {"port": 9000, "gpu_layers": -1}})
        h = load_global_config()["hash"]
        save_global_config({"hash": h, "config": {"inference": {"port": None}}})
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert "port" not in saved["inference"]


class TestMergedValidation:
    def test_chunk_overlap_ge_size_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {"rag": {"chunk_size": 512, "chunk_overlap": 512}},
                }
            )
        assert any("chunk_overlap" in e["message"] for e in exc_info.value.errors)

    def test_missing_model_does_not_block(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config({"hash": compute_hash({}), "config": {"inference": {"port": 8081}}})
        assert (config_home / "arkai.yaml").exists() or utils.load_yaml(
            str(config_home / "arkai.yaml")
        )


class TestCollections:
    def test_profile_without_model_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {"inference": {"profiles": {"fast": {}}}},
                }
            )
        assert exc_info.value.errors[0]["key"] == "inference.profiles.fast.model"

    def test_valid_profile_ok(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config(
            {
                "hash": compute_hash({}),
                "config": {
                    "inference": {
                        "profiles": {"fast": {"model": "m", "temperature": 0.3}},
                    }
                },
            }
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved["inference"]["profiles"]["fast"]["temperature"] == 0.3

    def test_profile_negative_sampling_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "inference": {"profiles": {"fast": {"model": "m", "temperature": -0.5}}}
                    },
                }
            )
        assert exc_info.value.errors[0]["key"] == "inference.profiles.fast.temperature"

    def test_profile_sampling_bool_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {"inference": {"profiles": {"fast": {"model": "m", "top_p": True}}}},
                }
            )

    def test_invalid_profile_name_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {"inference": {"profiles": {"not a name": {"model": "m"}}}},
                }
            )

    def test_sandbox_memory_zero_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {"sandbox": {"profiles": {"dev": {"memory_mb": 0}}}},
                }
            )
        assert exc_info.value.errors[0]["key"] == "sandbox.profiles.dev.memory_mb"

    def test_sandbox_timeout_zero_allowed(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config(
            {
                "hash": compute_hash({}),
                "config": {"sandbox": {"profiles": {"dev": {"timeout": 0}}}},
            }
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved["sandbox"]["profiles"]["dev"]["timeout"] == 0

    def test_sandbox_relative_volume_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "sandbox": {"profiles": {"dev": {"volume": ["relative/path"]}}},
                    },
                }
            )
        assert exc_info.value.errors[0]["key"] == "sandbox.profiles.dev.volume"

    def test_sandbox_conflicting_volume_flags_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "sandbox": {"profiles": {"dev": {"volume": ["/a", "/a:ro"]}}},
                    },
                }
            )

    def test_sandbox_environment_scalar_ok(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config(
            {
                "hash": compute_hash({}),
                "config": {
                    "sandbox": {"profiles": {"dev": {"environment": {"FOO": "bar"}}}},
                },
            }
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved["sandbox"]["profiles"]["dev"]["environment"] == {"FOO": "bar"}


class TestProviders:
    def test_bad_base_url_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "agent": {
                            "cloud": {
                                "custom": {
                                    "providers": {"prov": {"base_url": "http://example.com"}},
                                }
                            }
                        }
                    },
                }
            )
        assert exc_info.value.errors[0]["key"] == "agent.cloud.custom.providers.prov.base_url"

    def test_discover_models_non_bool_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "agent": {
                            "cloud": {
                                "custom": {
                                    "providers": {"prov": {"discover_models": "yes"}},
                                }
                            }
                        }
                    },
                }
            )

    def test_model_entry_without_id_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "agent": {
                            "cloud": {
                                "custom": {
                                    "providers": {"prov": {"models": [{"name": "x"}]}},
                                }
                            }
                        }
                    },
                }
            )
        assert exc_info.value.errors[0]["key"] == "agent.cloud.custom.providers.prov.models[0].id"

    def test_model_duplicate_id_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "agent": {
                            "cloud": {
                                "custom": {
                                    "providers": {
                                        "prov": {"models": [{"id": "m"}, {"id": "m"}]},
                                    }
                                }
                            }
                        }
                    },
                }
            )

    def test_model_km_context_window_accepted(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config(
            {
                "hash": compute_hash({}),
                "config": {
                    "agent": {
                        "cloud": {
                            "custom": {
                                "providers": {
                                    "prov": {
                                        "base_url": "https://api.example.com/v1",
                                        "models": [{"id": "m", "context_window": "64k"}],
                                    },
                                }
                            }
                        }
                    },
                },
            }
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert (
            saved["agent"]["cloud"]["custom"]["providers"]["prov"]["models"][0]["context_window"]
            == "64k"
        )

    def test_bad_provider_id_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "agent": {
                            "cloud": {
                                "custom": {
                                    "providers": {"a b": {"base_url": "https://api.example.com"}},
                                }
                            }
                        }
                    },
                }
            )


class TestConflict:
    def test_stale_hash_conflict(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        path = config_home / "arkai.yaml"
        _write(path, {"inference": {"port": 8081}})
        h = load_global_config()["hash"]
        _write(path, {"inference": {"port": 9000}})  # modify behind the dialog's back
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config({"hash": h, "config": {"inference": {"port": 8000}}})
        assert exc_info.value.conflict is True
        assert utils.load_yaml(str(path))["inference"]["port"] == 9000  # unchanged

    def test_comment_only_change_does_not_conflict(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        path = config_home / "arkai.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("inference:\n  port: 8081\n")
        h = load_global_config()["hash"]
        path.write_text("# a comment\ninference:\n  port: 8081  # trailing comment\n")
        assert compute_hash(utils.load_yaml(str(path))) == h
        save_global_config({"hash": h, "config": {"inference": {"port": 8081}}})


class TestCustomKeys:
    def test_custom_key_roundtrip_preserves_types(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(
            config_home / "arkai.yaml",
            {
                "inference": {"splash": {"max_memory": "28G"}},
                "myplugin": {"answer": 42, "flag": True},
            },
        )
        h = load_global_config()["hash"]
        payload = load_global_config()
        save_global_config(
            {"hash": h, "config": payload["config"], "custom_keys": payload["custom_keys"]}
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved["inference"]["splash"]["max_memory"] == "28G"
        assert saved["myplugin"] == {"answer": 42, "flag": True}

    def test_custom_key_colliding_with_managed_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {},
                    "custom_keys": [{"key": "inference.port", "yaml": "9000"}],
                }
            )
        assert exc_info.value.errors[0]["key"] == "inference.port"

    def test_custom_key_inside_collection_prefix_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {},
                    "custom_keys": [{"key": "inference.profiles.x", "yaml": "1"}],
                }
            )

    def test_invalid_yaml_custom_key_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {},
                    "custom_keys": [{"key": "myplugin", "yaml": "a: [unclosed"}],
                }
            )
        assert exc_info.value.errors[0]["key"] == "myplugin"

    def test_empty_yaml_custom_key_dropped(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(config_home / "arkai.yaml", {"myplugin": {"a": 1}})
        h = load_global_config()["hash"]
        save_global_config(
            {"hash": h, "config": {}, "custom_keys": [{"key": "myplugin", "yaml": "  "}]}
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert "myplugin" not in saved


class TestApiKey:
    def test_environment_without_name_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "agent": {"cloud": {"custom": {"api_key": {"source": "environment"}}}},
                    },
                }
            )
        assert exc_info.value.errors[0]["key"] == "agent.cloud.custom.api_key"

    def test_environment_bad_name_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "agent": {
                            "cloud": {
                                "custom": {"api_key": {"source": "environment", "name": "1X"}},
                            }
                        },
                    },
                }
            )

    def test_keychain_ok(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config(
            {
                "hash": compute_hash({}),
                "config": {
                    "agent": {
                        "cloud": {
                            "custom": {
                                "api_key": {"source": "keychain", "service": "s", "account": "a"},
                                "providers": {"prov": {"base_url": "https://api.example.com/v1"}},
                            }
                        },
                    },
                },
            }
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved["agent"]["cloud"]["custom"]["api_key"] == {
            "source": "keychain",
            "service": "s",
            "account": "a",
        }

    def test_unknown_source_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError):
            save_global_config(
                {
                    "hash": compute_hash({}),
                    "config": {
                        "agent": {
                            "cloud": {"custom": {"api_key": {"source": "wat"}}},
                        },
                    },
                }
            )


class TestSchema:
    def test_schema_includes_server_group(self):
        group = next(g for g in build_schema()["groups"] if g["name"] == "Server")
        assert [f["key"] for f in group["fields"]] == [
            "server.enabled",
            "server.port",
            "server.token",
            "server.open_browser",
            "server.cache_credentials",
        ]
        assert [f["widget"] for f in group["fields"]] == [
            "tribool",
            "int",
            "text",
            "tribool",
            "tribool",
        ]
        assert [f["default"] for f in group["fields"]] == [True, 8765, None, True, True]


class TestServerFields:
    def test_server_token_valid_saved(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config(
            {"hash": compute_hash({}), "config": {"server": {"token": "ok-TOKEN_123.~x"}}}
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved["server"]["token"] == "ok-TOKEN_123.~x"

    def test_server_token_unsafe_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config(
                {"hash": compute_hash({}), "config": {"server": {"token": "bad token"}}}
            )
        assert any(e["key"] == "server.token" for e in exc_info.value.errors)

    def test_server_token_non_string_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config({"hash": compute_hash({}), "config": {"server": {"token": 123}}})
        assert any(e["key"] == "server.token" for e in exc_info.value.errors)

    def test_server_port_out_of_range_rejected(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        with pytest.raises(GlobalConfigError) as exc_info:
            save_global_config({"hash": compute_hash({}), "config": {"server": {"port": 70000}}})
        assert any("65535" in e["message"] for e in exc_info.value.errors)


class TestPassthrough:
    def test_unknown_key_inside_managed_partition_passes_through(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        save_global_config(
            {
                "hash": compute_hash({}),
                "config": {"inference": {"myplugin": 1}},
            }
        )
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved["inference"]["myplugin"] == 1

    def test_save_empty_config_replaces_file(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(config_home / "arkai.yaml", {"inference": {"port": 9000}})
        h = load_global_config()["hash"]
        save_global_config({"hash": h, "config": {}, "custom_keys": []})
        saved = utils.load_yaml(str(config_home / "arkai.yaml"))
        assert saved == {}
