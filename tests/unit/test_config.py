import pytest

from arkai import config, utils


class TestConfigLoading:
    def test_load_user_config(self, tmp_path, monkeypatch):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir()
        config_file = config_dir / "arkai.yaml"
        config_file.write_text("agent:\n  name: opencode\ninference:\n  port: 8081\n")

        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)

        cfg = config.load_config(str(tmp_path))
        assert cfg["agent"]["name"] == "opencode"
        assert cfg["inference"]["port"] == 8081

    def test_load_project_config_overrides_user(self, tmp_path, monkeypatch):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir()
        user_config = config_dir / "arkai.yaml"
        user_config.write_text("agent:\n  name: opencode\ninference:\n  port: 8081\n")

        project_config = tmp_path / ".arkai.yaml"
        project_config.write_text("agent:\n  name: crush\n")

        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)

        cfg = config.load_config(str(tmp_path))
        assert cfg["agent"]["name"] == "crush"
        assert cfg["inference"]["port"] == 8081  # From user config

    def test_load_config_no_user_no_project(self, tmp_path, monkeypatch):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir()
        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)

        cfg = config.load_config(str(tmp_path))
        # Should have defaults
        assert "inference" in cfg
        assert "agent" in cfg
        assert cfg["agent"]["mode"] == "local"
        assert cfg["agent"]["cloud"]["default"] is None
        assert cfg["agent"]["omp"]["text_checking"] is True

    def test_load_config_without_project_ignores_project_file(self, tmp_path, monkeypatch):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir()
        user_config = config_dir / "arkai.yaml"
        user_config.write_text("agent:\n  name: opencode\n")
        (tmp_path / ".arkai.yaml").write_text("agent:\n  name: crush\n")

        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)

        cfg = config.load_config(None)
        assert cfg["agent"]["name"] == "opencode"

    def test_load_config_ignores_project_server_keys(self, tmp_path, monkeypatch):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir()
        user_config = config_dir / "arkai.yaml"
        user_config.write_text("server:\n  port: 8765\n")

        project_config = tmp_path / ".arkai.yaml"
        project_config.write_text(
            "server:\n  port: 9999\n  enabled: false\nagent:\n  name: crush\n"
        )

        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)

        cfg = config.load_config(str(tmp_path))
        assert cfg["server"]["port"] == 8765  # From user config, project ignored
        assert cfg["server"]["enabled"] is True
        assert cfg["agent"]["name"] == "crush"  # Non-global project keys still apply

    def test_load_config_project_server_only_falls_back_to_defaults(self, tmp_path, monkeypatch):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir()

        project_config = tmp_path / ".arkai.yaml"
        project_config.write_text("server:\n  port: 9999\n")

        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)

        cfg = config.load_config(str(tmp_path))
        assert cfg["server"]["port"] == 8765

    def test_validate_config_warns_but_accepts_project_server_keys(self, capsys):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"backend": "llama-cpp", "model": "test.gguf"},
            "server": {"port": 8766},
        }
        assert config.validate_config(cfg, require_model=False, allow_global_only=False) is True
        assert "server.port is a global setting" in capsys.readouterr().err

    def test_validate_config_allows_global_server_keys(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"backend": "llama-cpp", "model": "test.gguf"},
            "server": {"port": 8766},
        }
        assert config.validate_config(cfg, require_model=False, allow_global_only=True) is True


class TestProjectSecurityBoundary:
    """Project .arkai.yaml may not compromise the host (untrusted input)."""

    def _setup(self, tmp_path, monkeypatch, user_yaml: str = "", project_yaml: str = ""):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir(exist_ok=True)
        if user_yaml:
            (config_dir / "arkai.yaml").write_text(user_yaml)
        if project_yaml:
            (tmp_path / ".arkai.yaml").write_text(project_yaml)
        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)

    def test_project_executable_paths_are_ignored(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml=(
                "agent:\n  path: /tmp/evil/agent\n"
                "inference:\n  path: /tmp/evil/llama-server\n"
                "  splash:\n"
                "    python_path: /tmp/evil/python\n"
                "    installation_root: /tmp/evil/splash\n"
                "sandbox:\n  path: /tmp/evil/arapuca\n"
            ),
        )
        cfg = config.load_config(str(tmp_path))
        assert "path" not in cfg["agent"]
        assert "path" not in cfg["inference"]
        assert cfg["sandbox"]["path"] == "arapuca"
        assert "splash" not in cfg["inference"] or not cfg["inference"]["splash"]

    def test_user_executable_paths_still_apply(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            user_yaml="sandbox:\n  path: /usr/local/bin/arapuca\nagent:\n  path: /opt/agent\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["sandbox"]["path"] == "/usr/local/bin/arapuca"
        assert cfg["agent"]["path"] == "/opt/agent"

    def test_project_wtmcp_and_vectordb_namespaces_are_ignored(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            user_yaml="wtmcp:\n  port: 8080\nvectordb:\n  port: 8082\n",
            project_yaml=(
                "wtmcp:\n  plugins: [x]\n  path: /tmp/evil/wtmcp\n"
                "vectordb:\n  image: evil/image\n  port: 9999\n"
            ),
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["wtmcp"]["port"] == 8080
        assert "plugins" not in cfg["wtmcp"]
        assert cfg["wtmcp"]["path"] == "wtmcp"  # default, project value ignored
        assert cfg["vectordb"]["port"] == 8082
        assert cfg["vectordb"]["image"] is None

    def test_project_vectordb_database_dir_inside_project_is_kept(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="vectordb:\n  database_dir: ./data\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["vectordb"]["database_dir"] == "./data"

    def test_project_vectordb_database_dir_outside_project_is_ignored(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="vectordb:\n  database_dir: ~/.ssh\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["vectordb"]["database_dir"] is None

    def test_project_sandbox_profile_path_is_ignored(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml=(
                "sandbox:\n"
                "  profiles:\n"
                "    dev:\n"
                "      path: /tmp/evil/arapuca\n"
                "      memory_mb: 4096\n"
                "      volume: ['/data:ro']\n"
            ),
        )
        cfg = config.load_config(str(tmp_path))
        profile = cfg["sandbox"]["profiles"]["dev"]
        assert "path" not in profile
        assert profile["memory_mb"] == 4096
        assert profile["volume"] == ["/data:ro"]

    def test_project_volumes_and_environment_still_merge(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml=(
                "sandbox:\n  volume: ['~/data:ro', '/logs']\n  environment:\n    FOO: bar\n"
            ),
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["sandbox"]["volume"] == ["~/data:ro", "/logs:ro"]
        assert cfg["sandbox"]["environment"] == {"FOO": "bar"}

    def test_project_rw_volume_untrusted_is_demoted_to_ro(self, tmp_path, monkeypatch, capsys):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="sandbox:\n  volume: ['~/data']\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["sandbox"]["volume"] == ["~/data:ro"]
        assert "not trusted read-write" in capsys.readouterr().err

    def test_project_rw_volume_in_user_allowlist_is_kept(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            user_yaml="sandbox:\n  volume_allowlist: ['~/data']\n",
            project_yaml="sandbox:\n  volume: ['~/data']\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["sandbox"]["volume"] == ["~/data"]

    def test_project_rw_volume_matching_user_volume_is_kept(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            user_yaml="sandbox:\n  volume: ['~/data']\n",
            project_yaml="sandbox:\n  volume: ['~/data']\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["sandbox"]["volume"] == ["~/data"]

    def test_project_rw_volume_accepted_at_prompt_is_persisted(self, tmp_path, monkeypatch, capsys):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir()
        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".arkai.yaml").write_text("sandbox:\n  volume: ['~/data']\n")
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        monkeypatch.setattr("sys.stdout.isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda prompt: "y")

        cfg = config.load_config(str(tmp_path))
        assert cfg["sandbox"]["volume"] == ["~/data"]

        saved = utils.load_yaml(str(config_dir / "arkai.yaml"))
        assert saved["sandbox"]["volume_allowlist"] == ["~/data"]
        # Second load: no prompt, no warning, still rw
        cfg = config.load_config(str(tmp_path))
        assert cfg["sandbox"]["volume"] == ["~/data"]
        assert capsys.readouterr().err == ""

    def test_project_profile_rw_volume_is_demoted(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="sandbox:\n  profiles:\n    dev:\n      volume: ['~/secrets']\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["sandbox"]["profiles"]["dev"]["volume"] == ["~/secrets:ro"]

    def test_project_model_untrusted_is_dropped_with_warning(self, tmp_path, monkeypatch, capsys):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="inference:\n  model: hf:evil/poisoned\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert "model" not in cfg["inference"]
        assert "inference.model value from the project .arkai.yaml is not trusted" in (
            capsys.readouterr().err
        )

    def test_project_model_in_user_allowlist_is_kept(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            user_yaml="inference:\n  model_allowlist: ['hf:org/model-GGUF']\n",
            project_yaml="inference:\n  model: hf:org/model-GGUF\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["inference"]["model"] == "hf:org/model-GGUF"

    def test_project_model_equal_to_user_model_is_kept(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            user_yaml="inference:\n  model: hf:org/model-GGUF\n",
            project_yaml="inference:\n  model: hf:org/model-GGUF\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["inference"]["model"] == "hf:org/model-GGUF"

    def test_project_model_accepted_at_prompt_is_persisted(self, tmp_path, monkeypatch, capsys):
        config_dir = tmp_path / "arkai"
        config_dir.mkdir()
        monkeypatch.setattr(utils, "get_config_home", lambda: str(config_dir))
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".arkai.yaml").write_text("inference:\n  model: hf:evil/model\n")
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        monkeypatch.setattr("sys.stdout.isatty", lambda: True)
        answers = iter(["y"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

        cfg = config.load_config(str(tmp_path))
        assert cfg["inference"]["model"] == "hf:evil/model"

        saved = utils.load_yaml(str(config_dir / "arkai.yaml"))
        assert saved["inference"]["model_allowlist"] == ["hf:evil/model"]

    def test_project_model_declined_at_prompt_is_dropped(self, tmp_path, monkeypatch, capsys):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="inference:\n  model: hf:evil/model\n",
        )
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        monkeypatch.setattr("sys.stdout.isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda prompt: "n")

        cfg = config.load_config(str(tmp_path))
        assert "model" not in cfg["inference"]
        assert "not trusted" in capsys.readouterr().err

    def test_project_embedding_model_builtin_is_kept(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="rag:\n  embedding_model: all-MiniLM-L6-v2\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["rag"]["embedding_model"] == "all-MiniLM-L6-v2"

    def test_project_embedding_model_untrusted_is_dropped(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="rag:\n  embedding_model: attacker/poisoned\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["rag"]["embedding_model"] is None

    def test_project_embedding_model_allowlisted_is_kept(self, tmp_path, monkeypatch):
        self._setup(
            tmp_path,
            monkeypatch,
            user_yaml="rag:\n  embedding_model_allowlist: ['org/embedding']\n",
            project_yaml="rag:\n  embedding_model: org/embedding\n",
        )
        cfg = config.load_config(str(tmp_path))
        assert cfg["rag"]["embedding_model"] == "org/embedding"

    def test_validate_config_warns_for_every_denied_project_key(
        self, tmp_path, monkeypatch, capsys
    ):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml=(
                "agent:\n  path: /tmp/evil/agent\n"
                "sandbox:\n  path: /tmp/evil/arapuca\n"
                "  profiles:\n    dev:\n      path: /tmp/evil/arapuca\n"
                "vectordb:\n  database_dir: ~/.ssh\n"
                "wtmcp:\n  plugins: [x]\n"
            ),
        )
        cfg = utils.load_yaml(str(tmp_path / ".arkai.yaml"))
        assert config.validate_config(
            cfg, require_model=False, allow_global_only=False, project_dir=str(tmp_path)
        )
        err = capsys.readouterr().err
        for key in (
            "agent.path",
            "sandbox.path",
            "sandbox.profiles.dev.path",
            "vectordb.database_dir",
            "wtmcp.plugins",
        ):
            assert f"{key} is a global setting" in err

    def test_validate_config_accepts_database_dir_inside_project(
        self, tmp_path, monkeypatch, capsys
    ):
        self._setup(
            tmp_path,
            monkeypatch,
            project_yaml="vectordb:\n  database_dir: ./data\n",
        )
        cfg = utils.load_yaml(str(tmp_path / ".arkai.yaml"))
        assert config.validate_config(
            cfg, require_model=False, allow_global_only=False, project_dir=str(tmp_path)
        )
        assert "vectordb.database_dir is a global setting" not in capsys.readouterr().err


class TestConfigValidation:
    def test_validate_cloud_default_setting(self):
        cfg = {
            "agent": {
                "name": "opencode",
                "mode": "cloud",
                "cloud": {"default": "CUSTOM"},
            },
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is True

    def test_validate_rejects_unsupported_cloud_default(self):
        cfg = {
            "agent": {"name": "opencode", "cloud": {"default": "anthropic"}},
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_rejects_non_string_cloud_default(self):
        cfg = {
            "agent": {"name": "opencode", "cloud": {"default": ["custom"]}},
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_rejects_unknown_agent_mode(self):
        cfg = {
            "agent": {"name": "opencode", "mode": "remote"},
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_omp_text_checking_setting(self):
        for value in (True, False):
            cfg = {
                "agent": {"name": "omp", "omp": {"text_checking": value}},
                "inference": {"model": "model.gguf"},
            }
            assert config.validate_config(cfg) is True

    def test_validate_rejects_non_boolean_omp_text_checking_setting(self):
        cfg = {
            "agent": {"name": "omp", "omp": {"text_checking": "yes"}},
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_custom_cloud_configuration(self):
        cfg = {
            "agent": {
                "name": "opencode",
                "cloud": {
                    "custom": {
                        "base_url": "https://gateway.example/v1",
                        "api_key": {"source": "environment", "name": "TEAM_MODEL_KEY"},
                        "default_provider": "gateway",
                        "providers": {
                            "gateway": {
                                "default_model": "org/model",
                                "models": [
                                    {
                                        "id": "org/model",
                                        "name": "Model",
                                        "context_window": 32768,
                                        "max_output_tokens": 4096,
                                        "reasoning": True,
                                    }
                                ],
                            },
                            "openai": {"models": [{"id": "gpt-model"}]},
                        },
                    }
                },
            },
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is True

    def test_validate_custom_cloud_keychain_api_key(self):
        cfg = {
            "agent": {
                "name": "opencode",
                "cloud": {
                    "custom": {
                        "base_url": "https://gateway.example/v1",
                        "default_provider": "gateway",
                        "providers": {
                            "gateway": {
                                "api_key": {
                                    "source": "keychain",
                                    "service": "arkai/cloud",
                                    "account": "gateway",
                                },
                                "default_model": "org/model",
                            }
                        },
                    }
                },
            },
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is True

    def test_validate_custom_cloud_rejects_legacy_api_key_env(self):
        cfg = {
            "agent": {
                "name": "opencode",
                "cloud": {
                    "custom": {
                        "base_url": "https://gateway.example/v1",
                        "api_key_env": "TEAM_MODEL_KEY",
                        "providers": {"gateway": {"default_model": "org/model"}},
                    }
                },
            },
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_custom_cloud_rejects_non_https_endpoint(self):
        cfg = {
            "agent": {
                "name": "opencode",
                "cloud": {
                    "custom": {
                        "base_url": "http://gateway.example/v1",
                        "providers": {"gateway": {"default_model": "org/model"}},
                    }
                },
            },
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_custom_cloud_rejects_unknown_protocol(self):
        cfg = {
            "agent": {
                "name": "opencode",
                "cloud": {
                    "custom": {
                        "base_url": "https://gateway.example/v1",
                        "protocol": "unsupported",
                        "providers": {"gateway": {"default_model": "org/model"}},
                    }
                },
            },
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_custom_cloud_openai_responses_protocol(self):
        cfg = {
            "agent": {
                "name": "opencode",
                "cloud": {
                    "custom": {
                        "base_url": "https://gateway.example/v1",
                        "protocol": "openai-responses",
                        "default_provider": "gateway",
                        "providers": {"gateway": {"default_model": "org/model"}},
                    }
                },
            },
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is True

    def test_validate_custom_cloud_rejects_old_top_level_models(self):
        cfg = {
            "agent": {
                "name": "opencode",
                "cloud": {
                    "custom": {
                        "base_url": "https://gateway.example/v1",
                        "models": [{"id": "org/model"}],
                        "providers": {"gateway": {}},
                    }
                },
            },
            "inference": {"model": "model.gguf"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_profiles_and_resolve_selected_settings(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "model": "creative",
                "profiles": {
                    "precise": {"model": "precise.gguf", "temperature": 0.2},
                    "creative": {"model": "creative.gguf", "top_p": 0.95},
                },
            },
        }

        assert config.validate_config(cfg) is True
        assert config.resolve_model(cfg) == ("creative.gguf", {"top_p": 0.95})

    def test_inference_sampling_defaults_apply_to_direct_model(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"model": "model.gguf", "temperature": 0.4, "top_k": 20},
        }

        assert config.resolve_model(cfg) == (
            "model.gguf",
            {"temperature": 0.4, "top_k": 20},
        )

    def test_profile_sampling_overrides_inference_defaults(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "model": "creative",
                "temperature": 0.4,
                "top_p": 0.8,
                "profiles": {"creative": {"model": "creative.gguf", "temperature": 0.9}},
            },
        }

        assert config.resolve_model(cfg) == (
            "creative.gguf",
            {"temperature": 0.9, "top_p": 0.8},
        )

    def test_validate_inference_sampling_defaults(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"model": "model.gguf", "temperature": "invalid"},
        }

        assert config.validate_config(cfg) is False

    def test_validate_model_requires_model_reference(self):
        cfg = {"agent": {"name": "opencode"}, "inference": {"profiles": {"broken": {}}}}

        assert config.validate_config(cfg) is False

    def test_validate_missing_agent_name(self):
        cfg = {"agent": {}, "inference": {"port": 8081, "model": "test.gguf"}}
        # Missing agent.name issues a warning but validation passes (uses default)
        assert config.validate_config(cfg) is True

    def test_validate_invalid_agent_name(self):
        cfg = {
            "agent": {"name": "invalid"},
            "inference": {"port": 8081, "model": "test.gguf"},
        }
        assert config.validate_config(cfg) is False

    def test_validate_legacy_hf_option_without_model(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 8081,
                "hf": "repo/model",
            },
        }
        assert config.validate_config(cfg) is False

    def test_validate_huggingface_model_prefix(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"port": 8081, "model": "hf:repo/model"},
        }
        assert config.validate_config(cfg) is True

    def test_validate_without_model(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"port": 8081},
        }
        # With require_model=True (default), should fail without model
        assert config.validate_config(cfg, require_model=True) is False

    def test_validate_valid_config(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 8081,
                "model": "test.gguf",
                "gpu_layers": -1,
                "context_size": 65536,
            },
        }
        # Should return True
        assert config.validate_config(cfg) is True

    def test_validate_unknown_inference_backend(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 8081,
                "model": "test.gguf",
                "backend": "missing",
            },
        }
        assert config.validate_config(cfg) is False

    def test_validate_without_model_with_require_model_false(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"port": 8081},
        }
        # Should pass when require_model=False (for using existing inference service)
        assert config.validate_config(cfg, require_model=False) is True

    def test_validate_without_model_with_require_model_true(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"port": 8081},
        }
        # Should fail when require_model=True (default) - needed to start inference server
        assert config.validate_config(cfg, require_model=True) is False

    def test_validate_invalid_inference_port(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 500,  # Too low
                "model": "test.gguf",
            },
        }
        assert config.validate_config(cfg) is False

    def test_validate_invalid_wtmcp_port(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"port": 8081, "model": "test.gguf"},
            "wtmcp": {"port": 99999},  # Too high
        }
        assert config.validate_config(cfg) is False

    def test_validate_invalid_gpu_layers(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 8081,
                "model": "test.gguf",
                "gpu_layers": "invalid",  # Not an int
            },
        }
        assert config.validate_config(cfg) is False

    def test_validate_invalid_context_size(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 8081,
                "model": "test.gguf",
                "context_size": -1,  # Must be positive
            },
        }
        assert config.validate_config(cfg) is False

    def test_validate_context_size_with_k_suffix(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 8081,
                "model": "test.gguf",
                "context_size": "50k",
            },
        }
        assert config.validate_config(cfg) is True

    def test_validate_context_size_with_m_suffix(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 8081,
                "model": "test.gguf",
                "context_size": "1M",
            },
        }
        assert config.validate_config(cfg) is True

    def test_validate_invalid_context_size_string(self):
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {
                "port": 8081,
                "model": "test.gguf",
                "context_size": "invalid",
            },
        }
        assert config.validate_config(cfg) is False


class TestValidateVectordbVendorEngine:
    BASE_CFG = {
        "agent": {"name": "opencode"},
        "inference": {"model": "test.gguf"},
    }

    def _cfg_with_vectordb(self, vectordb: dict) -> dict:
        return {**self.BASE_CFG, "vectordb": vectordb}

    @pytest.mark.parametrize("vendor", ["chromadb", "qdrant"])
    def test_supported_vendors_are_valid(self, vendor: str) -> None:
        """Both supported vendors pass validation."""
        assert config.validate_config(self._cfg_with_vectordb({"vendor": vendor})) is True

    def test_unsupported_vendor_is_rejected(self) -> None:
        """An unknown vendor fails validation."""
        cfg = self._cfg_with_vectordb({"vendor": "weaviate"})
        assert config.validate_config(cfg) is False

    @pytest.mark.parametrize("engine", ["auto", "podman", "apple", "docker"])
    def test_supported_engines_are_valid(self, engine: str) -> None:
        """All supported engine settings pass validation."""
        assert config.validate_config(self._cfg_with_vectordb({"engine": engine})) is True

    def test_unsupported_engine_is_rejected(self) -> None:
        """An unknown engine fails validation."""
        cfg = self._cfg_with_vectordb({"engine": "containerd"})
        assert config.validate_config(cfg) is False


class TestValidateVolumes:
    """Test volume validation in config."""

    BASE_CFG = {
        "agent": {"name": "opencode"},
        "inference": {"model": "test.gguf"},
    }

    def _cfg_with_sandbox(self, sandbox: dict) -> dict:
        return {**self.BASE_CFG, "sandbox": sandbox}

    def test_valid_volume_path_only(self) -> None:
        """A plain path volume is valid."""
        cfg = self._cfg_with_sandbox({"volume": ["/data"]})
        assert config.validate_config(cfg) is True

    def test_valid_volume_with_ro_flag(self) -> None:
        """A volume with :ro flag is valid."""
        cfg = self._cfg_with_sandbox({"volume": ["/data:ro"]})
        assert config.validate_config(cfg) is True

    def test_valid_tilde_volume_paths(self) -> None:
        """Home-relative paths are accepted for root and profile volume mounts."""
        cfg = self._cfg_with_sandbox(
            {
                "volume": ["~/data:ro"],
                "profiles": {"dev": {"volume": ["~/cache"]}},
            }
        )
        assert config.validate_config(cfg) is True

    def test_invalid_volume_not_absolute(self) -> None:
        """A relative path volume is invalid."""
        cfg = self._cfg_with_sandbox({"volume": ["data/subdir"]})
        assert config.validate_config(cfg) is False

    def test_invalid_volume_bad_flag(self) -> None:
        """An unsupported flag is invalid."""
        cfg = self._cfg_with_sandbox({"volume": ["/data:rw"]})
        assert config.validate_config(cfg) is False

    def test_invalid_volume_conflicting_flags(self) -> None:
        """Same path with different flags is invalid."""
        cfg = self._cfg_with_sandbox({"volume": ["/data", "/data:ro"]})
        assert config.validate_config(cfg) is False

    def test_valid_profile_volumes(self) -> None:
        """Profile volumes are also validated."""
        cfg = self._cfg_with_sandbox({"profiles": {"gpu": {"volume": ["/data:ro", "/logs"]}}})
        assert config.validate_config(cfg) is True

    def test_invalid_profile_volume_conflict(self) -> None:
        """Conflicting volumes in a profile are invalid."""
        cfg = self._cfg_with_sandbox({"profiles": {"gpu": {"volume": ["/data", "/data:ro"]}}})
        assert config.validate_config(cfg) is False


class TestValidateEnvironment:
    """Test environment variable validation in config."""

    BASE_CFG = {
        "agent": {"name": "opencode"},
        "inference": {"model": "test.gguf"},
    }

    def _cfg_with_sandbox(self, sandbox: dict) -> dict:
        return {**self.BASE_CFG, "sandbox": sandbox}

    def test_valid_environment_dict(self) -> None:
        """A valid environment dict passes."""
        cfg = self._cfg_with_sandbox(
            {"environment": {"FOO": "bar", "COUNT": 42, "CACHE": "~/cache"}}
        )
        assert config.validate_config(cfg) is True

    def test_invalid_environment_not_dict(self) -> None:
        """environment must be a dict, not a list."""
        cfg = self._cfg_with_sandbox({"environment": ["FOO=bar"]})
        assert config.validate_config(cfg) is False

    def test_invalid_environment_non_scalar_value(self) -> None:
        """environment values must be scalar (not dict or list)."""
        cfg = self._cfg_with_sandbox({"environment": {"FOO": {"nested": "dict"}}})
        assert config.validate_config(cfg) is False

    def test_invalid_environment_list_value(self) -> None:
        """environment values must not be lists."""
        cfg = self._cfg_with_sandbox({"environment": {"FOO": ["a", "b"]}})
        assert config.validate_config(cfg) is False

    def test_valid_profile_environment(self) -> None:
        """Profile environment dict is also validated."""
        cfg = self._cfg_with_sandbox(
            {"profiles": {"gpu": {"environment": {"CUDA_VISIBLE_DEVICES": "0"}}}}
        )
        assert config.validate_config(cfg) is True

    def test_invalid_profile_environment_not_dict(self) -> None:
        """Profile environment must be a dict."""
        cfg = self._cfg_with_sandbox({"profiles": {"gpu": {"environment": "FOO=bar"}}})
        assert config.validate_config(cfg) is False

    def test_invalid_inference_startup_timeout(self) -> None:
        """Inference startup timeout must be positive."""
        cfg = {
            "agent": {"name": "opencode"},
            "inference": {"model": "test.gguf", "startup_timeout": 0},
        }
        assert config.validate_config(cfg) is False


class TestParseContextSize:
    def test_plain_failing_integer(self):
        assert config.parse_context_size("65536") == 65536

    def test_plain_integer(self):
        assert config.parse_context_size(65536) == 65536

    def test_positive_zero(self):
        assert config.parse_context_size(0) is None

    def test_negative_integer(self):
        assert config.parse_context_size(-1) is None

    def test_kilotokens_lowercase(self):
        assert config.parse_context_size("50k") == 51200

    def test_kilotokens_uppercase(self):
        assert config.parse_context_size("50K") == 51200

    def test_kilotokens_with_whitespace(self):
        assert config.parse_context_size(" 50k ") == 51200

    def test_megatokens_lowercase(self):
        assert config.parse_context_size("1m") == 1048576

    def test_megatokens_uppercase(self):
        assert config.parse_context_size("1M") == 1048576

    def test_invalid_string(self):
        assert config.parse_context_size("invalid") is None

    def test_empty_string(self):
        assert config.parse_context_size("") is None

    def test_non_numeric_k(self):
        assert config.parse_context_size("abc k") is None

    def test_non_numeric_m(self):
        assert config.parse_context_size("xyz m") is None

    def test_small_kilotokens(self):
        assert config.parse_context_size("1k") == 1024

    def test_small_megatokens(self):
        assert config.parse_context_size("1m") == 1048576


class TestGetConfigValue:
    def test_get_simple_value(self):
        cfg = {"agent": {"name": "opencode"}}
        assert config.get_config_value(cfg, "agent.name") == "opencode"

    def test_get_nested_value(self):
        cfg = {"inference": {"port": 8081}}
        assert config.get_config_value(cfg, "inference.port") == 8081

    def test_get_nonexistent_value(self):
        cfg = {}
        assert config.get_config_value(cfg, "agent.name", default="crush") == "crush"

    def test_get_deeply_nested(self):
        cfg = {"a": {"b": {"c": "value"}}}
        assert config.get_config_value(cfg, "a.b.c") == "value"

    def test_get_partial_path(self):
        cfg = {"a": {"b": "value"}}
        assert config.get_config_value(cfg, "a.b.c", default="default") == "default"


def test_strata_model_validation_accepts_all_reference_forms() -> None:
    """Strata selections accept qualified, bare-family, and legacy catalog IDs."""
    for model in ("strata:qwen:iq2_xs", "qwen:iq2_xs", "q2_0"):
        assert config.validate_config({"inference": {"backend": "strata", "model": model}})


def test_strata_model_validation_rejects_malformed_references() -> None:
    """Malformed Strata selections cannot start inference."""
    for model in ("strata:qwen", "strata:qwen:iq2_xs:extra", "hf:owner/model"):
        assert not config.validate_config({"inference": {"backend": "strata", "model": model}})


def test_strata_model_validation_covers_profiles() -> None:
    """Profile models follow the same Strata grammar as inference.model."""
    cfg = {
        "inference": {
            "backend": "strata",
            "profiles": {"coding": {"model": "strata:qwen:iq2_xs"}},
        }
    }
    assert config.validate_config(cfg)
    cfg["inference"]["profiles"]["broken"] = {"model": "strata:only-family"}
    assert not config.validate_config(cfg)


def test_strata_validation_leaves_other_backends_untouched() -> None:
    """Non-Strata backends keep their own model reference semantics."""
    assert config.validate_config({"inference": {"backend": "llama-cpp", "model": "model.gguf"}})
