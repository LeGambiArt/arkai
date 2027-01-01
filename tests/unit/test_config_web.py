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
    load_project_config,
    project_config_path,
    save_global_config,
    save_project_config,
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
            "server.cache_credentials",
        ]
        assert [f["widget"] for f in group["fields"]] == [
            "tribool",
            "int",
            "tribool",
        ]
        assert [f["default"] for f in group["fields"]] == [True, 8765, True]


class TestServerFields:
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


class TestProjectConfig:
    def test_load_missing_project_file(self, tmp_path):
        payload = load_project_config(str(tmp_path))
        assert payload["config"] == {}
        assert payload["custom_keys"] == []
        assert payload["hash"] == compute_hash({})
        assert payload["path"].endswith(".arkai.yaml")
        assert payload["path"] == project_config_path(str(tmp_path))
        assert payload["project"] == str(tmp_path)
        assert payload["schema"]["groups"]

    def test_save_strips_server_keys_from_project_payload(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        result = save_project_config(
            {
                "hash": compute_hash({}),
                "config": {
                    "server": {"port": 8766, "cache_credentials": False},
                    "inference": {"port": 9000},
                },
            },
            str(tmp_path),
        )
        assert result["written"] is True
        saved = utils.load_yaml(str(tmp_path / ".arkai.yaml"))
        assert saved == {"inference": {"port": 9000}}

    def test_save_server_only_project_payload_writes_nothing(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        result = save_project_config(
            {
                "hash": compute_hash({}),
                "config": {"server": {"port": 8766}},
            },
            str(tmp_path),
        )
        assert result["written"] is False
        assert not (tmp_path / ".arkai.yaml").exists()

    def test_save_strips_inert_server_keys_from_existing_file(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        existing = {"server": {"port": 8766}, "inference": {"port": 9000}}
        (tmp_path / ".arkai.yaml").write_text(yaml.safe_dump(existing))
        result = save_project_config(
            {"hash": compute_hash(existing), "config": {}},
            str(tmp_path),
        )
        assert result["written"] is True
        saved = utils.load_yaml(str(tmp_path / ".arkai.yaml"))
        assert saved == {"inference": {"port": 9000}}

    def test_save_strips_server_only_existing_file_to_empty_mapping(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        existing = {"server": {"port": 8766}}
        (tmp_path / ".arkai.yaml").write_text(yaml.safe_dump(existing))
        result = save_project_config(
            {"hash": compute_hash(existing), "config": {}},
            str(tmp_path),
        )
        assert result["written"] is True
        assert utils.load_yaml(str(tmp_path / ".arkai.yaml")) == {}

    def test_project_save_strips_inert_server_keys_with_delete_request(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        existing = {"server": {"port": 8766}, "inference": {"port": 9000}}
        (tmp_path / ".arkai.yaml").write_text(yaml.safe_dump(existing))
        result = save_project_config(
            {"hash": compute_hash(existing), "config": {}, "delete": True},
            str(tmp_path),
        )
        # An explicit delete removes the file, regardless of its contents.
        assert result["deleted"] is True
        assert not (tmp_path / ".arkai.yaml").exists()

    def test_project_schema_omits_server_group(self, tmp_path, monkeypatch):
        schema = build_schema("project")
        groups = [g["name"] for g in schema["groups"]]
        assert "Server" not in groups
        keys = [f["key"] for g in schema["groups"] for f in g["fields"]]
        assert not any(k.startswith("server.") for k in keys)

    def test_project_schema_omits_global_only_keys_and_namespaces(self):
        schema = build_schema("project")
        keys = [f["key"] for g in schema["groups"] for f in g["fields"]]
        assert not any(k.startswith(("wtmcp.", "vectordb.")) for k in keys)
        for denied in ("agent.path", "inference.path", "sandbox.path"):
            assert denied not in keys
        # Trust-gated keys remain project-selectable through the editor.
        assert "inference.model" in keys
        assert "rag.embedding_model" in keys

    def test_global_schema_keeps_executable_path_fields(self):
        schema = build_schema("global")
        keys = [f["key"] for g in schema["groups"] for f in g["fields"]]
        for allowed in ("agent.path", "inference.path", "sandbox.path"):
            assert allowed in keys
        assert any(k.startswith("wtmcp.") for k in keys)
        assert any(k.startswith("vectordb.") for k in keys)

    def test_save_project_config_strips_denied_keys_and_profile_paths(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        project = tmp_path / "proj"
        project.mkdir()
        current = {
            "agent": {"path": "/tmp/evil/agent"},
            "inference": {"path": "/tmp/evil/llama-server"},
            "sandbox": {
                "path": "/tmp/evil/arapuca",
                "profiles": {"dev": {"path": "/tmp/evil/arapuca", "memory_mb": 4096}},
            },
            "vectordb": {"database_dir": "~/.ssh"},
        }
        (project / ".arkai.yaml").write_text(yaml.safe_dump(current))
        body = {
            "hash": compute_hash(current),
            "config": yaml.safe_load(yaml.safe_dump(current)),
            "custom_keys": [],
        }
        save_project_config(body, str(project))
        saved = yaml.safe_load((project / ".arkai.yaml").read_text())
        assert "path" not in saved.get("agent", {})
        assert "path" not in saved.get("inference", {})
        sandbox = saved.get("sandbox", {})
        assert "path" not in sandbox
        assert "path" not in sandbox["profiles"]["dev"]
        assert sandbox["profiles"]["dev"]["memory_mb"] == 4096
        assert "database_dir" not in saved.get("vectordb", {})

    def test_global_schema_includes_server_group(self):
        schema = build_schema()
        groups = [g["name"] for g in schema["groups"]]
        assert "Server" in groups

    def test_load_project_config_partitions_server_keys_as_global_only(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        (tmp_path / ".arkai.yaml").write_text(
            yaml.safe_dump(
                {"server": {"port": 8766}, "inference": {"port": 9000}, "mytool": {"a": 1}}
            )
        )
        payload = load_project_config(str(tmp_path))
        # Server keys are not managed in the project scope; they surface as
        # inert custom entries the GUI hides instead of an editable group.
        assert "server" not in payload["config"]
        custom = {entry["key"]: entry for entry in payload["custom_keys"]}
        assert custom["server"]["global_only"] is True
        assert "mytool" in custom
        assert custom["mytool"].get("global_only") is not True
        groups = [g["name"] for g in payload["schema"]["groups"]]
        assert "Server" not in groups

    def test_project_overrides_global_in_merged_validation(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(config_home / "arkai.yaml", {"rag": {"chunk_overlap": 600}})
        with pytest.raises(GlobalConfigError) as exc_info:
            save_project_config(
                {"hash": compute_hash({}), "config": {"rag": {"chunk_size": 256}}},
                str(tmp_path),
            )
        assert any(
            "chunk_overlap" in e["message"] or "chunk_overlap" in e["key"]
            for e in exc_info.value.errors
        )
        assert not (tmp_path / ".arkai.yaml").exists()

    def test_project_save_ok_over_global_layer(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        _write(config_home / "arkai.yaml", {"rag": {"chunk_overlap": 600}})
        save_project_config(
            {"hash": compute_hash({}), "config": {"rag": {"chunk_size": 1024}}},
            str(tmp_path),
        )
        saved = utils.load_yaml(str(tmp_path / ".arkai.yaml"))
        assert saved == {"rag": {"chunk_size": 1024}}

    def test_project_stale_hash_conflicts(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        save_project_config(
            {"hash": compute_hash({}), "config": {"inference": {"port": 9000}}},
            str(tmp_path),
        )
        stale_hash = compute_hash({})
        # File changed on disk since the editor loaded it; the save must conflict
        # rather than clobber it.
        with pytest.raises(GlobalConfigError) as exc_info:
            save_project_config(
                {"hash": stale_hash, "config": {"inference": {"port": 9001}}},
                str(tmp_path),
            )
        assert exc_info.value.conflict is True

    def test_save_empty_config_does_not_create_file(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        result = save_project_config({"hash": compute_hash({}), "config": {}}, str(tmp_path))
        assert result["written"] is False
        assert not (tmp_path / ".arkai.yaml").exists()

    def test_save_empty_config_with_delete_removes_existing_file(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        existing = {"inference": {"port": 8081}}
        (tmp_path / ".arkai.yaml").write_text(yaml.safe_dump(existing))
        result = save_project_config(
            {"hash": compute_hash(existing), "config": {}, "delete": True},
            str(tmp_path),
        )
        assert result["written"] is True
        assert result["deleted"] is True
        assert result["hash"] == compute_hash({})
        assert not (tmp_path / ".arkai.yaml").exists()

    def test_save_empty_config_with_delete_without_file_is_noop(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        result = save_project_config(
            {"hash": compute_hash({}), "config": {}, "delete": True},
            str(tmp_path),
        )
        assert result["written"] is False
        assert "deleted" not in result
        assert not (tmp_path / ".arkai.yaml").exists()

    def test_save_delete_with_stale_hash_conflicts(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        existing = {"inference": {"port": 8081}}
        (tmp_path / ".arkai.yaml").write_text(yaml.safe_dump(existing))
        with pytest.raises(GlobalConfigError) as exc_info:
            save_project_config(
                {"hash": compute_hash({}), "config": {}, "delete": True},
                str(tmp_path),
            )
        assert exc_info.value.conflict is True
        assert (tmp_path / ".arkai.yaml").exists()

    def test_save_delete_with_non_empty_config_is_ignored(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        result = save_project_config(
            {
                "hash": compute_hash({}),
                "config": {"inference": {"port": 9000}},
                "delete": True,
            },
            str(tmp_path),
        )
        assert result["written"] is True
        assert "deleted" not in result
        assert utils.load_yaml(str(tmp_path / ".arkai.yaml")) == {"inference": {"port": 9000}}

    def test_save_empty_config_leaves_unmanaged_overrides_untouched(self, tmp_path, monkeypatch):
        _config_home(tmp_path, monkeypatch)
        (tmp_path / ".arkai.yaml").write_text(yaml.safe_dump({"inference": {"port": 9000}}))
        result = save_project_config(
            {"hash": compute_hash({"inference": {"port": 9000}}), "config": {}},
            str(tmp_path),
        )
        assert result["written"] is False
        saved = utils.load_yaml(str(tmp_path / ".arkai.yaml"))
        assert saved == {"inference": {"port": 9000}}

    def test_save_with_unreadable_global_fails(self, tmp_path, monkeypatch):
        config_home = _config_home(tmp_path, monkeypatch)
        config_home.mkdir(parents=True, exist_ok=True)
        (config_home / "arkai.yaml").write_text("rag: [unclosed\n")
        with pytest.raises(GlobalConfigError) as exc_info:
            save_project_config(
                {"hash": compute_hash({}), "config": {"rag": {"chunk_size": 1024}}},
                str(tmp_path),
            )
        messages = [e["message"] for e in exc_info.value.errors]
        keys = [e["key"] for e in exc_info.value.errors]
        assert any(str(config_home / "arkai.yaml") in m for m in messages) or any(
            str(config_home / "arkai.yaml") in k for k in keys
        )
        assert not (tmp_path / ".arkai.yaml").exists()
