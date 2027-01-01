"""Step definitions for agent execution."""

import json
import os
import pty
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from behave import given, then, when

from arkai import agent, agent_omp, agent_opencode, agent_session, inference, tools, utils, wtmcp

_PI_NODE_AVAILABLE = shutil.which("node") is not None
_POSIX_PTY_AVAILABLE = os.name == "posix"


@when("I cancel the pi agent installation")  # ty: ignore[call-non-callable]
def step_cancel_pi_installation(context):
    """Decline the Pi installation warning."""
    with (
        patch("builtins.input", return_value="n"),
        patch.object(tools, "_is_tool_installed", return_value=False),
        patch.object(tools, "_arapuca_available", return_value=True),
        patch.object(agent.utils, "run_command") as run_command,
    ):
        agent.cmd_agent_install("pi")
    context.pi_install_run = run_command.called


@then("the pi agent installation was not run")  # ty: ignore[call-non-callable]
def step_pi_installation_not_run(context):
    """Assert that no Pi installation subprocess was started."""
    assert not context.pi_install_run


@given("a .arkai.yaml file with no model configured")  # ty: ignore[call-non-callable]
def step_config_no_model(context):
    """Create a config file that omits inference.model."""
    config_data = {
        "agent": {"name": "opencode"},
        "inference": {},
    }
    utils.save_yaml(".arkai.yaml", config_data)


@given("a valid .arkai.yaml file with mcp disabled")  # ty: ignore[call-non-callable]
def step_valid_config_mcp_disabled(context):
    """Create a valid config file with agent.mcp set to false."""
    config_data = {
        "agent": {"name": "opencode", "mcp": False},
        "inference": {"model": "test.gguf"},
    }
    utils.save_yaml(".arkai.yaml", config_data)


@given("a valid .arkai.yaml file with wtmcp disabled")  # ty: ignore[call-non-callable]
def step_valid_config_wtmcp_disabled(context):
    """Create a valid config file with wtmcp.enabled set to false."""
    config_data = {
        "agent": {"name": "opencode"},
        "inference": {"model": "test.gguf"},
        "wtmcp": {"enabled": False},
    }
    utils.save_yaml(".arkai.yaml", config_data)


def _run_agent_in_tty(
    context,
    no_mcp: bool = False,
    no_sandbox: bool = False,
    model: str | None = None,
    agent_name: str | None = None,
    no_start_inference: bool = False,
    strata_empty_model_list: bool = False,
    cloud_services: list | None = None,
    local_inference: bool = False,
    force_sandbox: bool = False,
) -> None:
    """Run agent with a mocked TTY and capture output."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = StringIO()
    stderr_capture = StringIO()

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    context.exit_code = 0

    mock_proc = MagicMock()
    mock_proc.pid = 9999
    mock_proc.wait.return_value = 0

    config_dir = "/tmp/mock-opencode-sessions"
    config_path = f"{config_dir}/opencode-config.json"
    session_record = {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "name": None,
        "agent": "opencode",
        "working_directory": os.getcwd(),
        "native_session_id": None,
        "launch_options": {},
        "status": "starting",
    }

    popen_cmd: list = []

    if strata_empty_model_list:
        model_response = MagicMock()
        model_response.json.return_value = {"object": "list", "data": []}
        state_path = inference.get_inference_state_path()
        strata_state = {"backend": "strata", "model": "q2_0", "port": 9090}

        def load_strata_state(path):
            if str(path) == state_path:
                return strata_state
            raise FileNotFoundError(path)

        model_lookup_patch = patch.object(inference.requests, "get", return_value=model_response)
        state_load_patch = patch.object(utils, "load_yaml", side_effect=load_strata_state)
    else:
        model_lookup_patch = patch.object(
            inference, "get_inference_model", return_value="test.gguf"
        )
        state_load_patch = nullcontext()

    def capture_popen(cmd, **kwargs):
        popen_cmd.extend(cmd)
        return mock_proc

    with (
        patch.object(sys.stdin, "isatty", return_value=True),
        patch.object(inference, "is_inference_running", return_value=True),
        model_lookup_patch,
        state_load_patch,
        patch.object(wtmcp, "is_wtmcp_running", return_value=False),
        patch.object(wtmcp, "cmd_wtmcp_start") as mock_wtmcp_start,
        patch.object(utils, "resolve_binary", return_value="/usr/bin/fake-agent"),
        patch("subprocess.Popen", side_effect=capture_popen),
        patch.object(agent_opencode.os.path, "expanduser", return_value=config_dir),
        patch.object(
            agent_opencode.tempfile, "mkstemp", return_value=(999, config_path)
        ) as mkstemp,
        patch.object(agent_opencode.os, "close") as close,
        patch.object(agent_opencode.Path, "write_text") as write_text,
        patch.object(agent_opencode.Path, "chmod"),
        patch.object(agent_session, "find_latest_session", return_value=None),
        patch.object(agent_session, "create_session", return_value=session_record),
        patch.object(agent_session, "save_session"),
        patch.object(agent_session, "get_session_dir", return_value=Path(config_dir)),
    ):
        try:
            agent.cmd_agent(
                no_mcp=no_mcp,
                no_sandbox=no_sandbox,
                model=model,
                agent_name=agent_name,
                no_start_inference=no_start_inference,
                cloud_services=cloud_services,
                local_inference=local_inference,
                force_sandbox=force_sandbox,
            )
        except SystemExit as e:
            context.exit_code = e.code if e.code else 1
        except Exception as e:
            context.exit_code = 1
            stderr_capture.write(str(e))
        finally:
            context.wtmcp_start_called = mock_wtmcp_start.called
            # sandbox was used if the command starts with the arapuca prefix ("fake-agent run ...")
            context.sandbox_used = len(popen_cmd) >= 2 and popen_cmd[1] == "run"
            context.agent_launch_command = list(popen_cmd)
            # A launch that fails before OpenCode's config is written leaves
            # no config to inspect; only capture it when one was produced.
            context.agent_config_text = (
                write_text.call_args.args[0] if write_text.call_count else None
            )
            context.agent_launch_options = session_record["launch_options"]

            if context.exit_code == 0:
                mkstemp.assert_called_once_with(
                    prefix="opencode-", suffix=".json", dir=agent_opencode.Path(config_dir)
                )
                close.assert_called_once_with(999)
                write_text.assert_called_once()

    sys.stdout = old_stdout
    sys.stderr = old_stderr
    context.stdout = stdout_capture.getvalue()
    context.stderr = stderr_capture.getvalue()


def _run_crush_agent_in_tty(
    context,
    no_mcp: bool = False,
    no_sandbox: bool = False,
    cloud_services: list | None = None,
) -> None:
    """Run the Crush agent with a mocked TTY and capture its generated config."""
    from arkai import agent_crush

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = StringIO()
    stderr_capture = StringIO()

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    context.exit_code = 0

    mock_proc = MagicMock()
    mock_proc.pid = 9999
    mock_proc.wait.return_value = 0

    session_record = {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "name": None,
        "agent": "crush",
        "working_directory": os.getcwd(),
        "native_session_id": None,
        "launch_options": {},
        "status": "starting",
    }

    config_dir = Path(tempfile.mkdtemp(prefix="crush-behave-"))

    def capture_write_text(self, data, *args, **kwargs):
        if self.name == "crush.json":
            context.crush_config_text = data
        return None

    with (
        patch.object(sys.stdin, "isatty", return_value=True),
        patch.object(inference, "is_inference_running", return_value=True),
        patch.object(wtmcp, "is_wtmcp_running", return_value=False),
        patch.object(utils, "resolve_binary", return_value="/usr/bin/fake-agent"),
        patch("subprocess.Popen", return_value=mock_proc),
        patch.object(agent_crush, "_native_session_ids", return_value=[]),
        patch.object(agent_crush, "_get_config_dir", return_value=config_dir),
        patch.object(agent_crush.Path, "write_text", autospec=True) as write_text,
        patch.dict(os.environ, {"TEAM_MODEL_KEY": "behave-secret"}),
        patch.object(agent_session, "find_latest_session", return_value=None),
        patch.object(agent_session, "create_session", return_value=session_record),
        patch.object(agent_session, "save_session"),
        patch.object(agent_session, "get_session_dir", return_value=config_dir),
        patch.object(
            Path,
            "mkdir",
            lambda self, *args, **kwargs: os.makedirs(self, exist_ok=True),
        ),
        patch.object(Path, "chmod", lambda self, *args, **kwargs: None),
    ):
        write_text.side_effect = capture_write_text
        try:
            agent.cmd_agent(
                no_mcp=no_mcp,
                no_sandbox=no_sandbox,
                agent_name="crush",
                cloud_services=cloud_services,
            )
        except SystemExit as e:
            context.exit_code = e.code if e.code else 1
        except Exception as e:
            context.exit_code = 1
            stderr_capture.write(str(e))
        finally:
            shutil.rmtree(config_dir, ignore_errors=True)

    sys.stdout = old_stdout
    sys.stderr = old_stderr
    context.stdout = stdout_capture.getvalue()
    context.stderr = stderr_capture.getvalue()


@given("a valid .arkai.yaml file with sandbox disabled")  # ty: ignore[call-non-callable]
def step_valid_config_sandbox_disabled(context):
    """Create a valid config file with sandbox.disable set to true."""
    config_data = {
        "agent": {"name": "opencode"},
        "inference": {"model": "test.gguf"},
        "sandbox": {"disable": True},
    }
    utils.save_yaml(".arkai.yaml", config_data)


@given("a valid .arkai.yaml file with sandbox enabled set to false")  # ty: ignore[call-non-callable]
def step_valid_config_sandbox_enabled_false(context):
    """Create a valid config file with sandbox.enabled set to false."""
    config_data = {
        "agent": {"name": "opencode"},
        "inference": {"model": "test.gguf"},
        "sandbox": {"enabled": False},
    }
    utils.save_yaml(".arkai.yaml", config_data)


@when('I run "arkai agent start" with "-m test-model.gguf" in a TTY')  # ty: ignore[call-non-callable]
def step_run_agent_with_model_flag(context):
    """Run arkai agent start with -m model override in a TTY."""
    _run_agent_in_tty(context, model="test-model.gguf")


@given("a custom cloud provider with a model that has no context window")  # ty: ignore[call-non-callable]
def step_custom_cloud_provider_without_context_window(context):
    """Configure a custom cloud provider whose model omits context_window."""
    config_data = {
        "agent": {
            "name": "opencode",
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "gateway",
                    "providers": {
                        "gateway": {
                            "default_model": "org/model-id",
                            "models": [{"id": "org/model-id", "name": "Example model"}],
                        }
                    },
                }
            },
        },
        "inference": {"model": "test.gguf"},
    }
    utils.save_yaml(".arkai.yaml", config_data)


@given("a custom cloud provider with a model using size-unit metadata")  # ty: ignore[call-non-callable]
def step_custom_cloud_provider_with_size_unit_model(context):
    """Configure a custom cloud provider whose model limits use K/M size units."""
    config_data = {
        "agent": {
            "name": "opencode",
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "gateway",
                    "providers": {
                        "gateway": {
                            "default_model": "org/model-id",
                            "models": [
                                {
                                    "id": "org/model-id",
                                    "name": "Example model",
                                    "context_window": "64k",
                                    "max_output_tokens": "8K",
                                }
                            ],
                        }
                    },
                }
            },
        },
        "inference": {"model": "test.gguf"},
    }
    utils.save_yaml(".arkai.yaml", config_data)


@given("a custom cloud provider using the openai-responses protocol")  # ty: ignore[call-non-callable]
def step_custom_cloud_provider_using_openai_responses(context):
    """Configure a custom cloud provider that serves the OpenAI Responses API."""
    config_data = {
        "agent": {
            "name": "opencode",
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "gateway",
                    "protocol": "openai-responses",
                    "providers": {
                        "gateway": {
                            "default_model": "org/model-id",
                            "models": [{"id": "org/model-id", "name": "Example model"}],
                        }
                    },
                }
            },
        },
        "inference": {"model": "test.gguf"},
    }
    utils.save_yaml(".arkai.yaml", config_data)


@then("the agent configuration maps the provider to the Responses client")  # ty: ignore[call-non-callable]
def step_agent_config_maps_provider_to_responses_client(context):
    """OpenCode registers the provider with its Responses package."""
    import json

    assert context.exit_code == 0, context.stderr
    config = json.loads(context.agent_config_text)
    provider = config["providers"]["gateway"]
    assert provider["package"] == "@opencode/ai/providers/openai-compatible-responses"
    assert provider["settings"]["baseURL"] == "https://gateway.example/v1"


@given("a custom cloud provider whose model overrides the provider protocol")  # ty: ignore[call-non-callable]
def step_custom_cloud_provider_with_model_protocol_override(context):
    """Configure a custom cloud provider whose first model uses another protocol."""
    config_data = {
        "agent": {
            "name": "opencode",
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "gateway",
                    "protocol": "openai-completions",
                    "providers": {
                        "gateway": {
                            "default_model": "org/model-id",
                            "models": [
                                {
                                    "id": "org/model-id",
                                    "name": "Example model",
                                    "protocol": "openai-responses",
                                }
                            ],
                        }
                    },
                }
            },
        },
        "inference": {"model": "test.gguf"},
    }
    utils.save_yaml(".arkai.yaml", config_data)


@when('I run "arkai agent start" with "--agent pi --cloud custom" in a TTY')  # ty: ignore[call-non-callable]
def step_run_pi_agent_with_custom_cloud(context):
    """Run the Pi agent against the configured custom cloud provider."""
    from arkai import agent_pi

    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = StringIO()
    stderr_capture = StringIO()

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    context.exit_code = 0

    mock_proc = MagicMock()
    mock_proc.pid = 9999
    mock_proc.wait.return_value = 0

    session_record = {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "name": None,
        "agent": "pi",
        "working_directory": os.getcwd(),
        "native_session_id": None,
        "launch_options": {},
        "status": "starting",
    }

    global_agent_dir = Path(tempfile.mkdtemp(prefix="pi-behave-global-"))
    install_dir = Path(tempfile.mkdtemp(prefix="pi-behave-install-"))
    captured_model_text: list[str] = []
    captured_extension_text: list[str] = []
    captured_command: list[list[str]] = []

    def capture_launch(spec, capture_stdout=False):
        # Pi writes models.json with mkstemp before the spec is returned;
        # read it from the private agent dir before that directory is used.
        # Scenario-level mocks patch builtins.open and os.listdir, so read
        # the file bytes directly with os.open.
        captured_command.append(list(spec.command))
        for path in spec.cleanup_paths:
            extension_path = Path(path) / ".arkai" / "gemini-thought-signature.js"
            try:
                descriptor = os.open(extension_path, os.O_RDONLY)
                try:
                    captured_extension_text.append(os.read(descriptor, 4 << 20).decode("utf-8"))
                finally:
                    os.close(descriptor)
            except OSError:
                pass
            models_path = Path(path) / "models.json"
            try:
                descriptor = os.open(models_path, os.O_RDONLY)
                try:
                    captured_model_text.append(os.read(descriptor, 4 << 20).decode("utf-8"))
                finally:
                    os.close(descriptor)
            except OSError:
                pass
        return None

    # The scenario-level filesystem mocks no-op os.mkdir (capturing the
    # originals would only capture the mocks), which breaks tempfile.mkdtemp
    # inside Pi's private-directory staging; stop those patches for this
    # launch and restore them afterwards.
    filesystem_patches = [
        context.mkdir_patch,
        context.makedirs_patch,
        context.path_mkdir_patch,
    ]
    for filesystem_patch in filesystem_patches:
        filesystem_patch.stop()
    try:
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(inference, "is_inference_running", return_value=True),
            patch.object(wtmcp, "is_wtmcp_running", return_value=False),
            patch.object(utils, "resolve_binary", return_value="/usr/bin/fake-agent"),
            patch("subprocess.Popen", return_value=mock_proc),
            patch.object(agent_pi, "get_global_agent_dir", return_value=global_agent_dir),
            patch.object(agent_pi, "get_install_dir", return_value=install_dir),
            patch.object(agent_pi, "run_launch_spec", side_effect=capture_launch),
            patch.dict(os.environ, {"TEAM_MODEL_KEY": "behave-secret"}),
            patch.object(agent_session, "find_latest_session", return_value=None),
            patch.object(agent_session, "create_session", return_value=session_record),
            patch.object(agent_session, "save_session"),
            patch.object(agent_session, "get_session_dir", return_value=global_agent_dir),
        ):
            agent.cmd_agent(
                no_mcp=True,
                no_sandbox=True,
                agent_name="pi",
                cloud_services=["custom"],
            )
    except SystemExit as e:
        context.exit_code = e.code if e.code else 1
    except Exception as e:
        context.exit_code = 1
        stderr_capture.write(str(e))
    finally:
        for filesystem_patch in filesystem_patches:
            filesystem_patch.start()
        shutil.rmtree(global_agent_dir, ignore_errors=True)
        shutil.rmtree(install_dir, ignore_errors=True)

    sys.stdout = old_stdout
    sys.stderr = old_stderr
    context.stdout = stdout_capture.getvalue()
    context.stderr = stderr_capture.getvalue()
    context.pi_models_text = captured_model_text[0] if captured_model_text else None
    context.pi_extension_text = captured_extension_text[0] if captured_extension_text else None
    context.pi_command = captured_command[0] if captured_command else None


@then("the agent registers the Gemini thought-signature extension")  # ty: ignore[call-non-callable]
def step_agent_registers_gemini_thought_signature_extension(context):
    """Pi custom cloud launches pass Arkai's managed Gemini extension to Pi."""
    assert context.exit_code == 0, context.stderr
    assert context.pi_command is not None, "Pi launch command was not captured"
    assert context.pi_extension_text is not None, "Gemini extension was not staged"
    command = context.pi_command
    extension_index = command.index("--extension")
    assert command[extension_index + 1].endswith("/.arkai/gemini-thought-signature.js")
    assert "gemini-thought-signature" in context.pi_extension_text
    assert "provider_stream_event" in context.pi_extension_text


@then("the agent configuration maps the model to its own protocol")  # ty: ignore[call-non-callable]
def step_agent_config_maps_model_to_own_protocol(context):
    """Pi registers the model with the Responses API despite the provider default."""
    assert context.exit_code == 0, context.stderr
    assert context.pi_models_text is not None, "Pi model catalog was not written"
    models = json.loads(context.pi_models_text)
    provider = models["providers"]["gateway"]
    assert provider["api"] == "openai-completions"
    assert provider["models"][0]["api"] == "openai-responses"


@when('I run "arkai agent start" with "--cloud custom" in a TTY')  # ty: ignore[call-non-callable]
def step_run_agent_with_custom_cloud(context):
    """Run arkai agent start against the configured custom cloud provider."""
    _run_agent_in_tty(context, no_sandbox=True, cloud_services=["custom"])


@given("the Crush agent with a custom cloud provider")  # ty: ignore[call-non-callable]
def step_crush_agent_with_custom_cloud_provider(context):
    """Configure the Crush agent against a custom cloud provider."""
    context.config_data = {
        "agent": {
            "name": "crush",
            "mcp": False,
            "cloud": {
                "custom": {
                    "default_provider": "gateway",
                    "base_url": "https://gateway.example/v1",
                    "api_key": {"source": "environment", "name": "TEAM_MODEL_KEY"},
                    "providers": {
                        "gateway": {
                            "default_model": "org/model-id",
                            "models": [{"id": "org/model-id", "name": "Example model"}],
                        }
                    },
                }
            },
        },
        "inference": {},
        "sandbox": {"disable": True},
    }


@when('I run "arkai agent start" with "--agent crush --cloud custom" in a TTY')  # ty: ignore[call-non-callable]
def step_run_crush_agent_with_custom_cloud(context):
    """Run arkai agent start with the Crush agent against the custom provider."""
    _run_crush_agent_in_tty(context, cloud_services=["custom"])


@then("the Crush configuration registers the custom provider")  # ty: ignore[call-non-callable]
def step_crush_configuration_registers_custom_provider(context):
    """Crush's generated config maps the custom provider into native format."""
    assert context.exit_code == 0, context.stderr
    config = json.loads(context.crush_config_text)
    provider = config["providers"]["gateway"]
    assert provider["type"] == "openai-compat"
    assert provider["base_url"] == "https://gateway.example/v1"
    assert provider["api_key"] == "$TEAM_MODEL_KEY"
    assert provider["discover_models"] is False
    assert provider["models"][0]["id"] == "org/model-id"
    assert config["models"]["large"] == {"model": "org/model-id", "provider": "gateway"}
    assert config["models"]["small"] == {"model": "org/model-id", "provider": "gateway"}


@given("a custom cloud provider configured as the default")  # ty: ignore[call-non-callable]
def step_custom_cloud_provider_as_default(context):
    """Configure a custom cloud service as the agent's default launch provider."""
    context.config_data = {
        "agent": {
            "name": "opencode",
            "mcp": False,
            "mode": "cloud",
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "gateway",
                    "providers": {"gateway": {"default_model": "org/model-id"}},
                },
            },
        },
        "inference": {},
        "sandbox": {"disable": True},
    }


@given("multiple cloud configurations without a default")  # ty: ignore[call-non-callable]
def step_multiple_cloud_configurations_without_default(context):
    """Configure more than one cloud service without choosing a default."""
    context.config_data = {
        "agent": {
            "name": "opencode",
            "mode": "cloud",
            "cloud": {
                "openai": {},
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "providers": {"gateway": {"default_model": "org/model-id"}},
                },
            },
        },
        "inference": {},
        "sandbox": {"disable": True},
    }


@when('I run "arkai agent prompt" with a configured cloud')  # ty: ignore[call-non-callable]
def step_run_agent_prompt_with_configured_cloud(context):
    """Run the public prompt command and capture its selected cloud service."""

    def capture_dispatch(agent_context, prompt=None, capture_stdout=False):
        context.prompt_cloud_services = agent_context.cloud_services
        return "configured cloud answer"

    with (
        patch.object(agent.utils, "resolve_binary", return_value="/usr/bin/fake-agent"),
        patch.object(agent, "_dispatch_agent", side_effect=capture_dispatch),
    ):
        context.run_command(["arkai", "agent", "prompt", "hello"])


@when('I run "arkai agent prompt" without a cloud default')  # ty: ignore[call-non-callable]
def step_run_agent_prompt_without_cloud_default(context):
    """Run the prompt command against ambiguous cloud configuration."""
    context.run_command(["arkai", "agent", "prompt", "hello"])


@then("the configured cloud provider is used")  # ty: ignore[call-non-callable]
def step_configured_cloud_provider_used(context):
    """Assert agent start records the configured default cloud service."""
    assert context.agent_launch_options["cloud_services"] == ["custom"]


@then("the configured cloud provider is used for the prompt")  # ty: ignore[call-non-callable]
def step_configured_cloud_provider_used_for_prompt(context):
    """Assert agent prompt selected the configured default cloud service."""
    assert context.exit_code == 0, context.stderr
    assert context.prompt_cloud_services == ["custom"]


@when('I run "arkai agent start" with "--local" in a TTY')  # ty: ignore[call-non-callable]
def step_run_agent_with_local_flag(context):
    """Run arkai agent start with --local overriding cloud mode."""
    _run_agent_in_tty(context, no_sandbox=True, local_inference=True)


@when('I run "arkai agent prompt" with "--local"')  # ty: ignore[call-non-callable]
def step_run_agent_prompt_with_local_flag(context):
    """Run the public prompt command with --local and capture its services."""

    def capture_dispatch(agent_context, prompt=None, capture_stdout=False):
        context.prompt_cloud_services = agent_context.cloud_services
        return "local answer"

    with (
        patch.object(agent.utils, "resolve_binary", return_value="/usr/bin/fake-agent"),
        patch.object(agent, "_dispatch_agent", side_effect=capture_dispatch),
        patch.object(inference, "is_inference_running", return_value=True),
        patch.object(inference, "get_inference_model", return_value="test.gguf"),
    ):
        context.run_command(["arkai", "agent", "prompt", "--local", "hello"])


@then("the agent uses local inference")  # ty: ignore[call-non-callable]
def step_agent_uses_local_inference(context):
    """Assert agent start launched without any cloud service."""
    assert context.agent_launch_options["cloud_services"] == []


@then("the agent prompt uses local inference")  # ty: ignore[call-non-callable]
def step_agent_prompt_uses_local_inference(context):
    """Assert agent prompt selected no cloud service."""
    assert context.exit_code == 0, context.stderr
    assert context.prompt_cloud_services == []


@then("the agent model catalog uses the default cloud context window")  # ty: ignore[call-non-callable]
def step_agent_catalog_uses_default_cloud_window(context):
    """OpenCode's model limit defaults to Arkai's cloud context window."""
    import json

    from arkai.cloud_provider import DEFAULT_CUSTOM_CLOUD_CONTEXT_WINDOW

    assert context.exit_code == 0, context.stderr
    config = json.loads(context.agent_config_text)
    model = config["providers"]["gateway"]["models"]["org/model-id"]
    assert model["limit"]["context"] == DEFAULT_CUSTOM_CLOUD_CONTEXT_WINDOW


@then("the agent model catalog expands size units to token counts")  # ty: ignore[call-non-callable]
def step_agent_catalog_expands_size_units(context):
    """OpenCode's model limits reflect K/M sizes expanded to token counts."""
    import json

    assert context.exit_code == 0, context.stderr
    config = json.loads(context.agent_config_text)
    model = config["providers"]["gateway"]["models"]["org/model-id"]
    assert model["limit"]["context"] == 65536
    assert model["limit"]["output"] == 8192


@given("a custom cloud provider with model discovery enabled")  # ty: ignore[call-non-callable]
def step_custom_cloud_provider_with_model_discovery(context):
    """Configure a custom cloud provider that fetches its gateway model list."""
    from arkai import cloud_provider

    config_data = {
        "agent": {
            "name": "opencode",
            "cloud": {
                "custom": {
                    "base_url": "https://gateway.example/v1",
                    "default_provider": "gateway",
                    "discover_models": True,
                    "providers": {
                        "gateway": {
                            "default_model": "org/model-id",
                            "models": [{"id": "org/model-id", "name": "Example model"}],
                        }
                    },
                }
            },
        },
        "inference": {"model": "test.gguf"},
    }
    utils.save_yaml(".arkai.yaml", config_data)
    discovery_patch = patch.object(
        cloud_provider,
        "discover_provider_models",
        return_value=[{"id": "org/discovered-model", "name": "org/discovered-model"}],
    )
    discovery_patch.start()
    context.add_cleanup(discovery_patch.stop)


@when("the gateway model listing cannot be fetched")  # ty: ignore[call-non-callable]
def step_gateway_model_listing_cannot_be_fetched(context):
    """Make the discovery endpoint unreachable for the next launch."""
    from arkai import cloud_provider

    failure_patch = patch.object(cloud_provider, "discover_provider_models", return_value=None)
    failure_patch.start()
    context.add_cleanup(failure_patch.stop)


@then("the agent configuration registers the discovered models")  # ty: ignore[call-non-callable]
def step_agent_config_registers_discovered_models(context):
    """OpenCode's config lists the gateway-discovered model beside the default."""
    assert context.exit_code == 0, context.stderr
    config = json.loads(context.agent_config_text)
    models = config["providers"]["gateway"]["models"]
    assert set(models) == {"org/model-id", "org/discovered-model"}
    for model in models.values():
        assert model["limit"]["context"] == 262144


@then("the agent configuration registers the default model only")  # ty: ignore[call-non-callable]
def step_agent_config_registers_default_model_only(context):
    """A failed fetch falls back to the configured default model alone."""
    assert context.exit_code == 0, context.stderr
    config = json.loads(context.agent_config_text)
    assert set(config["providers"]["gateway"]["models"]) == {"org/model-id"}


@then("the launch warns that the model list could not be fetched")  # ty: ignore[call-non-callable]
def step_launch_warns_model_list_unfetchable(context):
    """The launch reports the unreachable listing on stderr."""
    assert "could not fetch the model list" in context.stderr, context.stderr


@when(  # ty: ignore[call-non-callable]
    'I run "arkai agent start -m ibm-granite/granite-4.1-8b-GGUF'
    ' -a opencode --no-sandbox --no-mcp" in a TTY'
)
def step_run_agent_granite_no_sandbox_no_mcp(context):
    """Run arkai agent start with HF model, agent, no-sandbox, and no-mcp flags in a TTY."""
    _run_agent_in_tty(
        context,
        model="ibm-granite/granite-4.1-8b-GGUF",
        agent_name="opencode",
        no_sandbox=True,
        no_mcp=True,
    )


@when('I run "arkai agent start" with "--no-mcp" in a TTY')  # ty: ignore[call-non-callable]
def step_run_agent_no_mcp_flag(context):
    """Run arkai agent start with --no-mcp in a TTY."""
    _run_agent_in_tty(context, no_mcp=True)


@when('I run "arkai agent start" with "--no-sandbox" in a TTY')  # ty: ignore[call-non-callable]
def step_run_agent_no_sandbox_flag(context):
    """Run arkai agent start with --no-sandbox in a TTY."""
    _run_agent_in_tty(context, no_sandbox=True)


@when('I run "arkai agent start" with "--force-sandbox" in a TTY')  # ty: ignore[call-non-callable]
def step_run_agent_force_sandbox_flag(context):
    """Run arkai agent start with --force-sandbox in a TTY."""
    _run_agent_in_tty(context, force_sandbox=True)


@when('I run "arkai agent start" in a TTY')  # ty: ignore[call-non-callable]
def step_run_agent_tty(context):
    """Run arkai agent start in a TTY."""
    _run_agent_in_tty(context)


@when('I run "arkai agent start" against Strata with an empty model list in a TTY')  # ty: ignore[call-non-callable]
def step_run_agent_with_strata_empty_models(context):
    """Run an agent against Strata's valid but empty ``/v1/models`` response."""
    _run_agent_in_tty(
        context,
        no_mcp=True,
        no_sandbox=True,
        agent_name="opencode",
        no_start_inference=True,
        strata_empty_model_list=True,
    )


@when('I run "arkai agent prompt" with a sandboxed prompt')  # ty: ignore[call-non-callable]
def step_run_agent_prompt_sandboxed(context):
    """Run the public prompt command with only native execution faked."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = StringIO()
    stderr_capture = StringIO()

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    context.exit_code = 0

    mock_proc = MagicMock()
    mock_proc.pid = 9999
    mock_proc.wait.return_value = 0
    mock_proc.communicate.return_value = (b"answer", b"")

    popen_cmd: list = []

    config_dir = "/tmp/mock-opencode-sessions"
    config_path = f"{config_dir}/opencode-config.json"
    session_record = {
        "id": "550e8400-e29b-41d4-a716-446655440001",
        "name": None,
        "agent": "opencode",
        "working_directory": os.getcwd(),
        "native_session_id": None,
        "launch_options": {},
        "status": "starting",
    }

    def capture_popen(cmd, **kwargs):
        popen_cmd.extend(cmd)
        return mock_proc

    with (
        patch.object(sys.stdin, "isatty", return_value=False),
        patch.object(inference, "is_inference_running", return_value=True),
        patch.object(inference, "get_inference_model", return_value="test.gguf"),
        patch.object(wtmcp, "is_wtmcp_running", return_value=False),
        patch.object(wtmcp, "cmd_wtmcp_start") as mock_wtmcp_start,
        patch.object(utils, "resolve_binary", return_value="/usr/bin/fake-agent"),
        patch("subprocess.Popen", side_effect=capture_popen),
        patch.object(agent_opencode.os.path, "expanduser", lambda _: config_dir),
        patch.object(
            agent_opencode.tempfile, "mkstemp", return_value=(999, config_path)
        ) as mkstemp,
        patch.object(agent_opencode.os, "close"),
        patch.object(agent_opencode.Path, "write_text"),
        patch.object(agent_opencode.Path, "chmod"),
        patch.object(agent_session, "create_session", return_value=session_record),
        patch.object(agent_session, "save_session"),
        patch.object(agent_session, "get_session_dir", return_value=Path(config_dir)),
    ):
        try:
            agent.cmd_agent_prompt(prompt_args=["hello"], agent_name="opencode")
        except SystemExit as e:
            context.exit_code = e.code if e.code else 1
        except Exception as e:
            context.exit_code = 1
            stderr_capture.write(str(e))
        finally:
            context.wtmcp_start_called = mock_wtmcp_start.called
            context.sandbox_used = len(popen_cmd) >= 2 and popen_cmd[1] == "run"
            context.agent_launch_command = list(popen_cmd)
            mkstemp.assert_called_once_with(
                prefix="opencode-", suffix=".json", dir=agent_opencode.Path(config_dir)
            )

    sys.stdout = old_stdout
    sys.stderr = old_stderr
    context.stdout = stdout_capture.getvalue()
    context.stderr = stderr_capture.getvalue()


@then('the agent config uses Strata model "{model}"')  # ty: ignore[call-non-callable]
def step_agent_config_uses_strata_model(context, model):
    """The empty model listing falls back to the model selected for Strata."""
    assert model in context.agent_config_text


@then("wtmcp was not started")  # ty: ignore[call-non-callable]
def step_wtmcp_not_started(context):
    """Assert that wtmcp.cmd_wtmcp_start was not called."""
    assert not context.wtmcp_start_called, (
        "wtmcp.cmd_wtmcp_start was called but should not have been"
    )


@then("the agent was not sandboxed")  # ty: ignore[call-non-callable]
def step_agent_not_sandboxed(context):
    """Assert that the agent was launched without arapuca."""
    assert not context.sandbox_used, "Agent was launched in sandbox but should not have been"


@then("the agent was sandboxed")  # ty: ignore[call-non-callable]
def step_agent_sandboxed(context):
    """Assert that the agent was launched under arapuca."""
    assert context.sandbox_used, "Agent was launched without arapuca but should have been"


@then("the sandbox command does not combine arapuca network flags")  # ty: ignore[call-non-callable]
def step_sandbox_command_avoids_arapuca_network_conflicts(context):
    command = context.agent_launch_command
    assert "--deny-network" not in command
    assert "--allow-host" in command or "--allow-network-listeners" in command


@given("the working directory contains an env subdirectory")  # ty: ignore[call-non-callable]
def step_working_directory_contains_env_dir(context):
    """Enter a temporary directory whose env/ entry could shadow env(1)."""
    # The scenario-level filesystem mocks no-op os.mkdir (capturing the
    # originals would only capture the mocks), so stop them to create a
    # real directory and restore them afterwards.
    filesystem_patches = [context.mkdir_patch, context.makedirs_patch, context.path_mkdir_patch]
    for filesystem_patch in filesystem_patches:
        filesystem_patch.stop()
    original_dir = os.getcwd()
    shadow_dir = tempfile.mkdtemp(prefix="arkai-env-shadow-")
    Path(shadow_dir, "env").mkdir()
    os.chdir(shadow_dir)
    context.add_cleanup(os.chdir, original_dir)
    context.add_cleanup(shutil.rmtree, shadow_dir, True)
    for filesystem_patch in filesystem_patches:
        filesystem_patch.start()


@then("the sandbox command uses an absolute env path")  # ty: ignore[call-non-callable]
def step_sandbox_command_uses_absolute_env_path(context):
    """The sandbox target must be an absolute env(1) path, not a cwd-relative name."""
    command = context.agent_launch_command
    target = command[command.index("--") + 1]
    assert os.path.isabs(target), f"Sandbox target {target!r} is not an absolute env(1) path"


@given('a saved Arkai agent session named "{name}"')  # ty: ignore[call-non-callable]
def step_saved_arkai_session(context, name):
    """Provide a saved session record without touching the user's session store."""
    context.saved_agent_session = {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "name": name,
        "agent": "opencode",
        "working_directory": os.getcwd(),
        "created_at": "2026-10-22T00:00:00+00:00",
        "updated_at": "2026-10-22T00:00:00+00:00",
        "status": "paused",
        "agents_used": ["opencode"],
        "native_session_id": None,
        "launch_options": {
            "no_mcp": True,
            "no_sandbox": True,
            "cloud_services": [],
            "environment_keys": [],
        },
    }


@when("I list Arkai agent sessions")  # ty: ignore[call-non-callable]
def step_list_arkai_sessions(context):
    """Run the public list option through argparse without starting services."""
    infrastructure_calls = []
    with (
        patch.object(
            agent_session,
            "list_sessions",
            return_value=[context.saved_agent_session],
        ),
        patch.object(
            agent,
            "_agent_context",
            side_effect=lambda **_: infrastructure_calls.append(1),
        ),
    ):
        context.run_command(["arkai", "agent", "start", "--list-session"])
    context.infrastructure_calls = infrastructure_calls


@then("listing does not start agent infrastructure")  # ty: ignore[call-non-callable]
def step_listing_does_not_start_infrastructure(context):
    """The list flag must exit before agent or inference initialization."""
    assert not context.infrastructure_calls


@when('I resume the Arkai session "{name}" in a TTY')  # ty: ignore[call-non-callable]
def step_resume_arkai_session(context, name):
    """Run a named resume through the CLI while faking only native execution."""

    @contextmanager
    def fake_agent_context(**kwargs):
        yield agent.AgentContext(
            agent_name=kwargs["agent_name"],
            workdir=kwargs["sandbox_cwd"],
        )

    with (
        patch.object(sys.stdin, "isatty", return_value=True),
        patch.object(agent_session, "find_session", return_value=context.saved_agent_session),
        patch.object(agent_session, "save_session"),
        patch.object(agent, "_agent_context", side_effect=fake_agent_context),
        patch.object(agent, "_dispatch_agent") as dispatch,
    ):
        context.run_command(["arkai", "agent", "start", "--session", name])
    context.resumed_session_call = dispatch.call_args


@then("the named Arkai session was resumed")  # ty: ignore[call-non-callable]
def step_named_arkai_session_resumed(context):
    """The CLI resolves the name and dispatches the existing session as a resume."""
    assert context.resumed_session_call is not None
    assert context.resumed_session_call.kwargs["resume_session"] is True
    assert (
        context.resumed_session_call.kwargs["session"]["name"]
        == context.saved_agent_session["name"]
    )


@when('I run "arkai agent start" in a TTY after a saved session for the directory')  # ty: ignore[call-non-callable]
def step_run_agent_tty_after_saved_directory_session(context):
    """Run a plain agent start that should auto-resume the directory session."""
    _run_auto_resume_start(context, flags=[])


@when('I run "arkai agent start" with "{flags}" in a TTY after a saved session for the directory')  # ty: ignore[call-non-callable]
def step_run_agent_with_flags_tty_after_saved_directory_session(context, flags):
    """Run agent start with flags that should auto-resume the directory session."""
    _run_auto_resume_start(context, flags=shlex.split(flags))


def _run_auto_resume_start(context, flags: list) -> None:
    """Run agent start against a patched latest-directory session."""

    @contextmanager
    def fake_agent_context(**kwargs):
        yield agent.AgentContext(
            agent_name=kwargs["agent_name"],
            workdir=kwargs["sandbox_cwd"],
        )

    context.auto_resume_context_agent = None

    def track_dispatch(agent_context, **kwargs):
        context.auto_resume_context_agent = agent_context.agent_name
        return None

    with (
        patch.object(sys.stdin, "isatty", return_value=True),
        patch.object(
            agent_session, "find_latest_session", return_value=context.saved_agent_session
        ),
        patch.object(agent_session, "save_session"),
        patch.object(agent, "_agent_context", side_effect=fake_agent_context),
        patch.object(agent, "_dispatch_agent", side_effect=track_dispatch) as dispatch,
    ):
        context.run_command(["arkai", "agent", "start", *flags])
    context.auto_resume_dispatch_call = dispatch.call_args


@when('I run "arkai agent start" in a TTY with no saved directory session')  # ty: ignore[call-non-callable]
def step_run_agent_tty_without_saved_directory_session(context):
    """Run agent start with no directory session to recover."""

    @contextmanager
    def fake_agent_context(**kwargs):
        yield agent.AgentContext(
            agent_name=kwargs["agent_name"],
            workdir=kwargs["sandbox_cwd"],
        )

    fresh_record = {
        "id": "550e8400-e29b-41d4-a716-446655440002",
        "name": None,
        "agent": "opencode",
        "working_directory": os.getcwd(),
        "native_session_id": None,
        "agents_used": [],
        "launch_options": {},
        "status": "starting",
    }

    with (
        patch.object(sys.stdin, "isatty", return_value=True),
        patch.object(agent_session, "find_latest_session", return_value=None),
        patch.object(agent_session, "create_session", return_value=fresh_record),
        patch.object(agent_session, "save_session"),
        patch.object(agent, "_agent_context", side_effect=fake_agent_context),
        patch.object(agent, "_dispatch_agent") as dispatch,
    ):
        context.run_command(["arkai", "agent", "start"])
    context.auto_resume_dispatch_call = dispatch.call_args
    context.auto_resume_created_record = fresh_record


@when('I resume Arkai session "{name}" using agent "{agent_name}" in a TTY')  # ty: ignore[call-non-callable]
def step_resume_arkai_session_with_agent(context, name, agent_name):
    """Run a named resume with an explicit agent through the CLI."""

    @contextmanager
    def fake_agent_context(**kwargs):
        yield agent.AgentContext(
            agent_name=kwargs["agent_name"],
            workdir=kwargs["sandbox_cwd"],
        )

    context.auto_resume_context_agent = None

    def track_dispatch(agent_context, **kwargs):
        context.auto_resume_context_agent = agent_context.agent_name
        return None

    with (
        patch.object(sys.stdin, "isatty", return_value=True),
        patch.object(agent_session, "find_session", return_value=context.saved_agent_session),
        patch.object(agent_session, "save_session"),
        patch.object(agent, "_agent_context", side_effect=fake_agent_context),
        patch.object(agent, "_dispatch_agent", side_effect=track_dispatch) as dispatch,
    ):
        context.run_command(["arkai", "agent", "start", "--session", name, "--agent", agent_name])
    context.auto_resume_dispatch_call = dispatch.call_args


@then("the last directory session was resumed")  # ty: ignore[call-non-callable]
def step_last_directory_session_resumed(context):
    """A plain start dispatches a resume of the directory's saved session."""
    assert context.exit_code == 0, context.stderr
    assert context.auto_resume_dispatch_call is not None
    assert context.auto_resume_dispatch_call.kwargs["resume_session"] is True
    assert (
        context.auto_resume_dispatch_call.kwargs["session"]["id"]
        == context.saved_agent_session["id"]
    )


@then("the shared session is reused with the requested agent")  # ty: ignore[call-non-callable]
def step_shared_session_reused_with_requested_agent(context):
    """The shared record is reused and launched with the requested agent."""
    assert context.exit_code == 0, context.stderr
    assert context.auto_resume_dispatch_call is not None
    assert (
        context.auto_resume_dispatch_call.kwargs["session"]["id"]
        == context.saved_agent_session["id"]
    )
    assert context.auto_resume_dispatch_call.kwargs["resume_session"] is False
    assert context.auto_resume_context_agent == "pi"


@then("a new Arkai session was created and started")  # ty: ignore[call-non-callable]
def step_new_arkai_session_created_and_started(context):
    """With no directory session a fresh record is created before dispatch."""
    assert context.exit_code == 0, context.stderr
    assert context.auto_resume_dispatch_call is not None
    assert context.auto_resume_dispatch_call.kwargs["resume_session"] is False
    assert (
        context.auto_resume_dispatch_call.kwargs["session"]["id"]
        == context.auto_resume_created_record["id"]
    )


@when('I run "arkai agent start" with "{flags}" in a TTY resetting the directory session')  # ty: ignore[call-non-callable]
def step_run_agent_tty_resetting_directory_session(context, flags):
    """Run agent start with -S against a real isolated session store."""

    @contextmanager
    def fake_agent_context(**kwargs):
        yield agent.AgentContext(
            agent_name=kwargs["agent_name"],
            workdir=kwargs["sandbox_cwd"],
        )

    filesystem_patches = [
        context.exists_patch,
        context.open_patch,
        context.makedirs_patch,
        context.mkdir_patch,
        context.path_mkdir_patch,
        context.glob_patch,
        context.listdir_patch,
        context.remove_patch,
        context.isdir_patch,
        context.path_resolve_patch,
    ]
    for filesystem_patch in filesystem_patches:
        filesystem_patch.stop()
    try:
        sessions_dir = Path(tempfile.mkdtemp(prefix="arkai-behave-reset-"))
        saved = dict(context.saved_agent_session)
        context.reset_saved_id = saved["id"]
        saved["working_directory"] = os.getcwd()
        with patch.object(agent_session, "get_sessions_dir", lambda: sessions_dir):
            agent_session.save_session(saved)
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(agent_session, "get_sessions_dir", lambda: sessions_dir),
            patch.object(agent, "_select_agent_name", return_value="opencode"),
            patch.object(agent, "_agent_context", side_effect=fake_agent_context),
            patch.object(agent, "_dispatch_agent") as dispatch,
        ):
            context.run_command(["arkai", "agent", "start", *shlex.split(flags)])
    finally:
        for filesystem_patch in filesystem_patches:
            filesystem_patch.start()
        if "sessions_dir" in locals():
            context.reset_deleted = not (sessions_dir / saved["id"]).exists()
            shutil.rmtree(sessions_dir, ignore_errors=True)
    context.auto_resume_dispatch_call = dispatch.call_args


@then("the directory session was reset and replaced by a new one")  # ty: ignore[call-non-callable]
def step_directory_session_was_reset(context):
    """-S deletes the directory's session and starts a new record."""
    assert context.exit_code == 0, context.stderr
    assert context.auto_resume_dispatch_call is not None, "agent start did not dispatch"
    dispatched = context.auto_resume_dispatch_call.kwargs
    assert dispatched["resume_session"] is False, "reset dispatch resumed an existing record"
    assert dispatched["session"]["id"] != context.reset_saved_id, "reset reused the deleted record"
    assert context.reset_deleted, "the directory session record was not deleted"


@given("a saved Arkai OMP session whose cached native session was removed")  # ty: ignore[call-non-callable]
def step_saved_omp_session_with_removed_cache(context):
    """Record a stale OMP native session ID to seed an isolated session store."""
    context.omp_missing_cache_session_id = "01a24d03-1293-7642-bdff-ba037abe2591"


@when(
    'I run "arkai agent start --agent omp --no-sandbox" in a TTY '
    "against the isolated OMP session store"
)  # ty: ignore[call-non-callable]
def step_run_omp_with_removed_cache(context):
    """Run arkai agent start for OMP against a real isolated store with empty omp-sessions."""

    @contextmanager
    def fake_agent_context(**kwargs):
        yield agent.AgentContext(
            cfg={"agent": {"name": "omp"}, "inference": {"model": "test-model", "port": 8081}},
            agent_name="omp",
            agent_path="/usr/local/bin/omp",
            use_sandbox=False,
            workdir=kwargs["sandbox_cwd"],
        )

    filesystem_patches = [
        context.exists_patch,
        context.open_patch,
        context.makedirs_patch,
        context.mkdir_patch,
        context.path_mkdir_patch,
        context.glob_patch,
        context.listdir_patch,
        context.remove_patch,
        context.isdir_patch,
        context.path_resolve_patch,
    ]
    for filesystem_patch in filesystem_patches:
        filesystem_patch.stop()

    root = Path(tempfile.mkdtemp(prefix="arkai-behave-omp-cache-"))
    sessions_dir = root / "agent-sessions"
    omp_agent_dir = root / "omp-agent"
    captured_commands: list[list[str]] = []

    def fake_run_launch_spec(spec, capture_stdout=False):
        captured_commands.append(list(spec.command))
        session_dir = Path(spec.command[spec.command.index("--session-dir") + 1])
        (session_dir / "2026-12-09T14-00-00Z_recovered-omp-id.jsonl").write_text(
            '{"type":"session","id":"recovered-omp-id"}\n',
            encoding="utf-8",
        )
        return None

    try:
        with patch.object(agent_session, "get_sessions_dir", lambda: sessions_dir):
            saved = agent_session.create_session("omp", None, os.getcwd(), {"no_sandbox": True})
            saved["agents_used"] = ["omp"]
            saved["native_session_id"] = context.omp_missing_cache_session_id
            agent_session.save_session(saved)
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(agent_session, "get_sessions_dir", lambda: sessions_dir),
            patch.object(agent_omp, "get_agent_dir", lambda: omp_agent_dir),
            patch.object(agent_omp, "run_launch_spec", side_effect=fake_run_launch_spec),
            patch.object(agent, "_agent_context", side_effect=fake_agent_context),
        ):
            context.run_command(["arkai", "agent", "start", "--agent", "omp", "--no-sandbox"])
        with patch.object(agent_session, "get_sessions_dir", lambda: sessions_dir):
            context.omp_missing_cache_reloaded = agent_session.load_session(saved["id"])
    finally:
        for filesystem_patch in filesystem_patches:
            filesystem_patch.start()
        shutil.rmtree(root, ignore_errors=True)
    context.omp_missing_cache_command = captured_commands[0] if captured_commands else []


@then("OMP started without a resume flag and recorded the new native session ID")  # ty: ignore[call-non-callable]
def step_omp_started_without_resume_and_recorded_new_id(context):
    """Verify OMP bypassed the missing cached session and saved the newly created ID."""
    assert context.exit_code == 0, context.stderr
    assert context.omp_missing_cache_command, "OMP launch spec was not executed"
    assert "--resume" not in context.omp_missing_cache_command, (
        f"Unexpected --resume in command: {context.omp_missing_cache_command}"
    )
    assert context.omp_missing_cache_session_id in context.stderr, (
        f"Expected warning for missing session in stderr: {context.stderr}"
    )
    assert context.omp_missing_cache_reloaded is not None
    assert context.omp_missing_cache_reloaded["native_session_id"] == "recovered-omp-id"


@when(
    'I run "arkai agent start --agent opencode --no-mcp --no-sandbox" in a TTY '
    "without an Arkai-managed OpenCode install"
)  # ty: ignore[call-non-callable]
def step_run_opencode_without_managed_install(context):
    """Run arkai agent start for OpenCode when only a system binary is on PATH."""
    filesystem_patches = [
        context.exists_patch,
        context.open_patch,
        context.makedirs_patch,
        context.mkdir_patch,
        context.path_mkdir_patch,
        context.glob_patch,
        context.listdir_patch,
        context.remove_patch,
        context.isdir_patch,
        context.path_resolve_patch,
    ]
    for filesystem_patch in filesystem_patches:
        filesystem_patch.stop()

    root = Path(tempfile.mkdtemp(prefix="arkai-behave-opencode-fallback-"))
    managed_core_dir = root / "managed" / ".opencode" / "bin"
    sessions_dir = root / "agent-sessions"
    config_dir = root / "sessions"
    system_bin_dir = root / "system-bin"
    system_bin_dir.mkdir(parents=True)
    system_opencode = system_bin_dir / "opencode"
    system_opencode.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    system_opencode.chmod(0o755)
    context.system_opencode_path = str(system_opencode)
    captured_commands: list[list[str]] = []

    def fake_run_launch_spec(spec, capture_stdout=False):
        captured_commands.append(list(spec.command))
        return None

    cfg = {
        "agent": {"name": "opencode", "mcp": False},
        "inference": {"model": "test-model", "port": 8081},
        "sandbox": {"enabled": False},
    }
    try:
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(agent.config, "load_config", return_value=cfg),
            patch.object(agent.config, "validate_config", return_value=True),
            patch.object(agent.inference, "is_inference_running", return_value=True),
            patch.object(agent.inference, "get_inference_model", return_value="test-model"),
            patch.object(agent_session, "get_sessions_dir", lambda: sessions_dir),
            patch.object(agent_opencode, "get_core_dir", lambda: managed_core_dir),
            patch.object(agent_opencode, "_get_config_dir", lambda: config_dir),
            patch.object(agent_opencode, "run_launch_spec", side_effect=fake_run_launch_spec),
            patch.object(
                agent_opencode.utils.shutil,
                "which",
                side_effect=lambda name: str(system_opencode) if name == "opencode" else None,
            ),
        ):
            config_dir.mkdir(parents=True, exist_ok=True)
            context.run_command(
                ["arkai", "agent", "start", "--agent", "opencode", "--no-mcp", "--no-sandbox"]
            )
    finally:
        for filesystem_patch in filesystem_patches:
            filesystem_patch.start()
        shutil.rmtree(root, ignore_errors=True)
    context.opencode_fallback_command = captured_commands[0] if captured_commands else []


@then("the system OpenCode executable was launched")  # ty: ignore[call-non-callable]
def step_system_opencode_executable_launched(context):
    """Verify OpenCode resolved to the system binary on PATH."""
    assert context.exit_code == 0, context.stderr
    assert context.opencode_fallback_command, "OpenCode launch spec was not executed"
    assert context.opencode_fallback_command[0] == context.system_opencode_path, (
        f"Expected {context.system_opencode_path}, got {context.opencode_fallback_command}"
    )


@given("a saved Arkai OpenCode session with an empty OpenCode database")  # ty: ignore[call-non-callable]
def step_saved_opencode_session_with_empty_db(context):
    """Mark that the isolated OpenCode store should seed a zero-session opencode.db."""
    context.opencode_empty_db_scenario = True


@when(
    'I run "arkai agent start --agent opencode --no-mcp --no-sandbox" in a TTY '
    "against the isolated OpenCode session store"
)  # ty: ignore[call-non-callable]
def step_run_opencode_against_empty_db(context):
    """Run arkai agent start for OpenCode when opencode.db exists with zero sessions."""

    @contextmanager
    def fake_agent_context(**kwargs):
        yield agent.AgentContext(
            cfg={"agent": {"name": "opencode"}, "inference": {"model": "test-model", "port": 8081}},
            agent_name="opencode",
            agent_path="/usr/local/bin/opencode",
            use_sandbox=False,
            workdir=kwargs["sandbox_cwd"],
        )

    filesystem_patches = [
        context.exists_patch,
        context.open_patch,
        context.makedirs_patch,
        context.mkdir_patch,
        context.path_mkdir_patch,
        context.glob_patch,
        context.listdir_patch,
        context.remove_patch,
        context.isdir_patch,
        context.path_resolve_patch,
    ]
    for filesystem_patch in filesystem_patches:
        filesystem_patch.stop()

    root = Path(tempfile.mkdtemp(prefix="arkai-behave-opencode-empty-db-"))
    sessions_dir = root / "agent-sessions"
    config_dir = root / "sessions"
    captured_commands: list[list[str]] = []

    def fake_run_launch_spec(spec, capture_stdout=False):
        captured_commands.append(list(spec.command))
        return None

    try:
        with patch.object(agent_session, "get_sessions_dir", lambda: sessions_dir):
            saved = agent_session.create_session(
                "opencode", None, os.getcwd(), {"no_mcp": True, "no_sandbox": True}
            )
            saved["agents_used"] = ["opencode"]
            agent_session.save_session(saved)
            db_path = (
                agent_session.get_session_dir(saved["id"]) / "native" / "opencode" / "opencode.db"
            )
            db_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "CREATE TABLE session_v2 "
                    "(id TEXT PRIMARY KEY, parent_id TEXT, time_archived INTEGER)"
                )
        config_dir.mkdir(parents=True, exist_ok=True)
        with (
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(agent_session, "get_sessions_dir", lambda: sessions_dir),
            patch.object(agent_opencode, "_get_config_dir", lambda: config_dir),
            patch.object(agent_opencode, "run_launch_spec", side_effect=fake_run_launch_spec),
            patch.object(agent, "_agent_context", side_effect=fake_agent_context),
        ):
            context.run_command(
                ["arkai", "agent", "start", "--agent", "opencode", "--no-mcp", "--no-sandbox"]
            )
    finally:
        for filesystem_patch in filesystem_patches:
            filesystem_patch.start()
        shutil.rmtree(root, ignore_errors=True)
    context.opencode_empty_db_command = captured_commands[0] if captured_commands else []


@then("OpenCode started without a continue flag")  # ty: ignore[call-non-callable]
def step_opencode_started_without_continue_flag(context):
    """Verify --continue was withheld when opencode.db held zero sessions."""
    assert context.exit_code == 0, context.stderr
    assert context.opencode_empty_db_command, "OpenCode launch spec was not executed"
    assert "--continue" not in context.opencode_empty_db_command, (
        f"Unexpected --continue in command: {context.opencode_empty_db_command}"
    )


@when('I run "arkai agent start" with stdin piped')  # ty: ignore[call-non-callable]
def step_run_agent_piped(context):
    """Run arkai agent start with stdin piped (non-interactive)."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = StringIO()
    stderr_capture = StringIO()

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    context.exit_code = 0

    try:
        # Mock service checks and Popen to prevent actual service/agent launches
        mock_proc = MagicMock()
        mock_proc.pid = 12345
        with (
            patch.object(sys.stdin, "isatty", return_value=False),
            patch.object(inference, "is_inference_running", return_value=True),
            patch.object(wtmcp, "is_wtmcp_running", return_value=True),
            patch("subprocess.Popen", return_value=mock_proc),
        ):
            agent.cmd_agent()
    except SystemExit as e:
        context.exit_code = e.code if e.code else 1
    except Exception as e:
        context.exit_code = 1
        stderr_capture.write(str(e))
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        context.stdout = stdout_capture.getvalue()
        context.stderr = stderr_capture.getvalue()


@given("a fake Pi agent and local inference server for prompt testing")  # ty: ignore[call-non-callable]
def step_prepare_pi_prompt_test(context):
    """Prepare isolated files and a local inference endpoint for the prompt subprocess."""
    if not _PI_NODE_AVAILABLE or not _POSIX_PTY_AVAILABLE:
        context.scenario.skip("Pi prompt behavior requires Node.js and a POSIX pseudo-terminal")

    # This scenario uses real temporary files and child processes rather than the
    # in-process filesystem/service mocks installed by features/environment.py.
    for patch_name in (
        "exists_patch",
        "open_patch",
        "makedirs_patch",
        "mkdir_patch",
        "path_mkdir_patch",
    ):
        fixture_patch = getattr(context, patch_name, None)
        if fixture_patch:
            fixture_patch.stop()
            setattr(context, patch_name, None)

    temporary_directory = tempfile.TemporaryDirectory(prefix="arkai-pi-prompt-")
    context.pi_prompt_tempdir = temporary_directory
    root = Path(temporary_directory.name)
    home = root / "home"
    workdir = root / "work"
    home.mkdir()
    workdir.mkdir()

    agent_path = root / "fake-pi.js"
    agent_path.write_text(
        "#!/usr/bin/env node\n"
        "const args = process.argv.slice(2);\n"
        "console.error('MCP: Project servers blocked: wtmcp (blocked: "
        "project server approval required)');\n"
        "const answer = 'The speed of light in a vacuum is exactly **299,792,458 "
        "meters per second** (approximately $3 \\u00d7 10^8 m/s).';\n"
        "if (process.stdin.isTTY || !args.includes('--system-prompt')) "
        "process.stdout.write('<|thought');\n"
        "else { process.stdout.write(answer.slice(0, -1)); "
        "setTimeout(() => process.stdout.write(answer.slice(-1)), 20); }\n",
        encoding="utf-8",
    )
    agent_path.chmod(0o755)

    # The prompt subprocess stubs arkai.inference.get_inference_model instead of
    # talking to a real local server, so no socket bind is required here.

    pid_dir = home / ".local" / "state" / "arkai"
    pid_dir.mkdir(parents=True)
    (pid_dir / "inference.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")

    # `agent.path` is global-only and `inference.model` is trust-gated, so the
    # fake Pi executable and the test model must live in the user config for
    # the isolated HOME of this subprocess.
    user_config_dir = home / ".config" / "arkai"
    user_config_dir.mkdir(parents=True)
    (user_config_dir / "arkai.yaml").write_text(
        json.dumps(
            {
                "agent": {"name": "pi", "path": str(agent_path), "mcp": True},
                "inference": {"model_allowlist": ["test.gguf"]},
            }
        ),
        encoding="utf-8",
    )
    (workdir / ".arkai.yaml").write_text(
        json.dumps({"agent": {"name": "pi"}, "inference": {"model": "test.gguf"}}),
        encoding="utf-8",
    )

    environment = os.environ.copy()
    environment["HOME"] = str(home)
    environment["XDG_CONFIG_HOME"] = str(home / ".config")
    repository_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (repository_root, environment.get("PYTHONPATH")) if value
    )

    context.pi_prompt_agent = agent_path
    context.pi_prompt_environment = environment
    context.pi_prompt_workdir = workdir
    context.pi_prompt_answer = (
        "The speed of light in a vacuum is exactly **299,792,458 meters per second** "
        "(approximately $3 × 10^8 m/s)."
    )


@when("I run a Pi prompt from a TTY with MCP disabled")  # ty: ignore[call-non-callable]
def step_run_pi_prompt_from_tty(context):
    """Run the real Arkai prompt CLI around a fake Pi process in a pseudo-terminal."""
    master_fd, slave_fd = pty.openpty()
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import arkai.inference; arkai.inference.get_inference_model ="
                " lambda port=None: 'test-model'; from arkai.cli import main; main()",
                "agent",
                "prompt",
                "-a",
                "pi",
                "-I",
                "-M",
                "--no-sandbox",
                "What is the speed of light?",
            ],
            cwd=context.pi_prompt_workdir,
            env=context.pi_prompt_environment,
            stdin=slave_fd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
            check=False,
        )
        context.pi_prompt_exit_code = result.returncode
        context.pi_prompt_output = result.stdout
    finally:
        os.close(master_fd)
        os.close(slave_fd)
        context.pi_prompt_tempdir.cleanup()


@then("the Pi prompt exits successfully")  # ty: ignore[call-non-callable]
def step_pi_prompt_exits_successfully(context):
    """Assert the Pi prompt subprocess completed without an error."""
    assert context.pi_prompt_exit_code == 0, context.pi_prompt_output


@then("the prompt output contains the complete final answer")  # ty: ignore[call-non-callable]
def step_prompt_output_contains_complete_answer(context):
    """Assert Arkai captured and printed Pi's full response, not a partial thought token."""
    assert context.pi_prompt_answer in context.pi_prompt_output
    assert "<|thought" not in context.pi_prompt_output


@then("the blocked project MCP warning is not displayed")  # ty: ignore[call-non-callable]
def step_project_mcp_warning_is_not_displayed(context):
    """Assert the no-MCP prompt suppresses Pi's expected project-server warning."""
    assert "MCP: Project servers blocked:" not in context.pi_prompt_output
