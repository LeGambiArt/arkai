"""Step definitions for wtmcp server lifecycle features."""

import contextlib
import os
import sys
from io import StringIO
from unittest.mock import patch

from behave import given, then, when

from arkai import utils, wtmcp


def _patch_wtmcp_start(context, port):
    """Mock wtmcp server as running."""
    context.wtmcp_running_patch = patch.object(wtmcp, "is_wtmcp_running", return_value=True)
    context.wtmcp_running_patch.start()

    # Add the PID file with proper path
    if port is not None:
        pid_path = wtmcp.get_wtmcp_pid_path(port)
        context.existing_files.add(pid_path)
    context.wtmcp_running = True


def _patch_wtmcp_stop(context, port):
    """Mock wtmcp server as not running."""
    context.wtmcp_running_patch = patch.object(wtmcp, "is_wtmcp_running", return_value=False)
    context.wtmcp_running_patch.start()

    # Remove the PID file with proper path
    if port is not None:
        pid_path = wtmcp.get_wtmcp_pid_path(port)
        context.existing_files.discard(pid_path)
    context.wtmcp_running = False


@given('a valid .arkai.yaml file with wtmcp plugins "{plugins}"')  # ty: ignore[call-non-callable]
def step_valid_config_with_wtmcp_plugins(context, plugins):
    """Create a config file whose wtmcp namespace carries a plugins list.

    The wtmcp namespace is global-only and plugin injection is removed, so
    these entries must be ignored entirely at load and never reach a
    generated wtmcp config.
    """
    context.config_file = ".arkai.yaml"
    plugin_list = [p.strip() for p in plugins.split(",")]
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"model": "test.gguf"},
        "wtmcp": {"plugins": plugin_list},
    }
    context.existing_files.add(context.config_file)


@given("a valid .arkai.yaml file with invalid wtmcp path")  # ty: ignore[call-non-callable]
def step_valid_config_with_invalid_wtmcp(context):
    """Create config with invalid wtmcp path."""
    context.config_file = ".arkai.yaml"
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"model": "test.gguf"},
        "wtmcp": {"path": "/nonexistent/wtmcp"},
    }
    context.existing_files.add(context.config_file)


@when('I run "arkai wtmcp {cmd}"')  # ty: ignore[call-non-callable]
def step_run_arkai_wtmcp(context, cmd):
    """Run arkai wtmcp command and capture output."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = StringIO()
    stderr_capture = StringIO()

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    context.exit_code = 0

    try:
        from unittest.mock import MagicMock

        parts = cmd.split()

        patches = [
            patch("subprocess.run"),
            patch("subprocess.Popen"),
            patch.object(utils, "resolve_binary", return_value="/usr/bin/wtmcp"),
            patch.object(utils, "is_port_in_use", return_value=False),
            patch("arkai.wtmcp.time.sleep"),
        ]
        with contextlib.ExitStack() as stack:
            mock_run, mock_popen, *_ = [stack.enter_context(p) for p in patches]

            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = ""
            mock_result.stderr = ""
            mock_run.return_value = mock_result

            mock_proc = MagicMock()
            mock_proc.pid = 9998
            mock_popen.return_value = mock_proc

            if parts[0] == "start":
                path = None
                port = None
                wtmcp_config = None

                i = 1
                while i < len(parts):
                    if parts[i] == "--path" and i + 1 < len(parts):
                        path = parts[i + 1]
                        i += 2
                    elif parts[i] == "--port" and i + 1 < len(parts):
                        port = int(parts[i + 1])
                        i += 2
                    elif parts[i] == "--wtmcp-config" and i + 1 < len(parts):
                        wtmcp_config = parts[i + 1]
                        i += 2
                    else:
                        i += 1

                # Override is_wtmcp_running for the duration of cmd_wtmcp_start:
                # first call (pre-check) returns False, subsequent calls (post-start
                # health check) return True, mimicking a process that just started.
                call_count = [0]

                def mock_is_running_for_start(p=None):
                    call_count[0] += 1
                    return call_count[0] > 1

                stack.enter_context(
                    patch.object(wtmcp, "is_wtmcp_running", side_effect=mock_is_running_for_start)
                )

                # start server
                wtmcp.cmd_wtmcp_start(path, port, wtmcp_config)

                # update context state after command runs
                context.wtmcp_should_be_running = True
                if port is not None:
                    context.wtmcp_port = port
                pid_path = wtmcp.get_wtmcp_pid_path(context.wtmcp_port)
                context.existing_files.add(pid_path)
            elif parts[0] == "stop":
                port = None
                if len(parts) > 1 and parts[1] == "--port" and len(parts) > 2:
                    port = int(parts[2])
                # stop server
                wtmcp.cmd_wtmcp_stop(port)

                # update context state after command runs
                context.wtmcp_should_be_running = False
                pid_path = wtmcp.get_wtmcp_pid_path(context.wtmcp_port)
                context.existing_files.discard(pid_path)
            elif parts[0] == "status":
                port = None
                if len(parts) > 1 and parts[1] == "--port" and len(parts) > 2:
                    port = int(parts[2])
                wtmcp.cmd_wtmcp_status(port)
            else:
                context.exit_code = 1
                stderr_capture.write(f"Unknown command: {parts[0]}")
    except SystemExit as e:
        context.exit_code = e.code if e.code else 1
    except Exception as e:
        import traceback

        traceback.print_exc()
        context.exit_code = 1
        stderr_capture.write(str(e))
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        context.stdout = stdout_capture.getvalue()
        context.stderr = stderr_capture.getvalue()


@then('no generated wtmcp config contains "{text}"')  # ty: ignore[call-non-callable]
def step_no_generated_config_contains(context, text):
    """No wtmcp config file generated by this run contains the given text."""
    pid_dir = utils.get_pid_dir()
    for filename in os.listdir(pid_dir):
        if filename.endswith(".config.yaml"):
            with open(os.path.join(pid_dir, filename)) as f:
                assert text not in f.read(), f"{text} leaked into {filename}"


@given("the wtmcp server is not running")  # ty: ignore[call-non-callable]
def step_wtmcp_server_not_running(context):
    """Ensure wtmcp server is mocked as not running."""
    context.wtmcp_should_be_running = False

    # Remove any PID files from existing files
    pid_path = wtmcp.get_wtmcp_pid_path(context.wtmcp_port)
    context.existing_files.discard(pid_path)


@given("the wtmcp server is running")  # ty: ignore[call-non-callable]
def step_wtmcp_server_running(context):
    """Mock wtmcp server as running."""
    context.wtmcp_should_be_running = True

    # Add full PID file path to existing files
    pid_path = wtmcp.get_wtmcp_pid_path(context.wtmcp_port)
    context.existing_files.add(pid_path)


@then("the wtmcp server is running")  # ty: ignore[call-non-callable]
def step_check_wtmcp_running(context):
    """Check that wtmcp server is running."""
    from arkai import wtmcp as wtmcp_module

    # Check for any running instances (tests may use different ports)
    assert wtmcp_module.is_wtmcp_running(None), "wtmcp server is not running"


@then("the wtmcp server is not running")  # ty: ignore[call-non-callable]
def step_check_wtmcp_not_running(context):
    """Check that wtmcp server is not running."""
    from arkai import wtmcp as wtmcp_module

    # Check that no instances are running
    assert not wtmcp_module.is_wtmcp_running(None), "wtmcp server is still running"
