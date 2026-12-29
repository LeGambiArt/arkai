"""Step definitions for the arkai GUI server lifecycle features."""

import contextlib
import sys
from io import StringIO
from unittest.mock import MagicMock, patch

from behave import given, then, when

from arkai import server as server_module
from arkai import utils


def _pid_path(context):
    return server_module.server_pid_path(context.server_port)


def _state_path(context):
    return server_module.server_state_path(context.server_port)


@given("a valid .arkai.yaml file with server enabled false")  # ty: ignore[call-non-callable]
def step_config_server_disabled(context):
    """Create a config with the GUI server disabled."""
    context.config_file = ".arkai.yaml"
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"backend": "llama-cpp", "model": "test.gguf"},
        "server": {"enabled": False},
    }


@given("a valid .arkai.yaml file with server port {port:d}")  # ty: ignore[call-non-callable]
def step_config_server_port(context, port):
    """Create a config with an out-of-range GUI server port."""
    context.config_file = ".arkai.yaml"
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"backend": "llama-cpp", "model": "test.gguf"},
        "server": {"port": port},
    }


@given('a valid .arkai.yaml file with server token "{token}"')  # ty: ignore[call-non-callable]
def step_config_server_token(context, token):
    """Create a config with a pinned GUI server token string."""
    context.config_file = ".arkai.yaml"
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"backend": "llama-cpp", "model": "test.gguf"},
        "server": {"token": token},
    }


@given("a valid .arkai.yaml file with server token {token:d}")  # ty: ignore[call-non-callable]
def step_config_server_token_int(context, token):
    """Create a config with a non-string GUI server token."""
    context.config_file = ".arkai.yaml"
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"backend": "llama-cpp", "model": "test.gguf"},
        "server": {"token": token},
    }


@then('the output URL line ends with "{url}"')  # ty: ignore[call-non-callable]
def step_output_url_line_ends_with(context, url):
    """Assert the status line prints the URL last, with nothing after it."""
    lines = [line for line in context.stdout.splitlines() if "URL " in line]
    assert lines, f"no line with a URL in stdout:\n{context.stdout}"
    for line in lines:
        assert line.rstrip().endswith(url), f"URL not at end of line: {line!r}"


@given("the server is running")  # ty: ignore[call-non-callable]
def step_server_running(context):
    """Mock the GUI server as running, with a state file."""
    context.server_should_be_running = True
    context.server_state = {
        "port": context.server_port,
        "pid": context.server_pid,
        "token": context.server_token,
        "url": f"http://127.0.0.1:{context.server_port}/?token={context.server_token}",
        "startup_dir": "/Home/User/project",
        "started_at": 1700000000.0,
        "open_browser": False,
    }
    context.existing_files.add(_pid_path(context))
    context.existing_files.add(_state_path(context))


@given("the server is not running")  # ty: ignore[call-non-callable]
def step_server_not_running(context):
    """Mock the GUI server as not running."""
    context.server_should_be_running = False
    context.server_state = None
    context.existing_files.discard(_pid_path(context))
    context.existing_files.discard(_state_path(context))


@then("the server pid and state files are removed")  # ty: ignore[call-non-callable]
def step_server_files_removed(context):
    """Check that the pid and state files were cleaned up."""
    assert _pid_path(context) not in context.existing_files
    assert _state_path(context) not in context.existing_files


@when('I run "arkai server {cmd}"')  # ty: ignore[call-non-callable]
def step_run_arkai_server(context, cmd):
    """Run arkai server command and capture output."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = StringIO()
    stderr_capture = StringIO()

    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    context.exit_code = 0

    try:
        parts = cmd.split()

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("arkai.server.time.sleep"))
            stack.enter_context(patch("arkai.server.os.chmod", return_value=None))
            stack.enter_context(patch("arkai.server.webbrowser.open"))
            stack.enter_context(
                patch.object(
                    utils,
                    "is_process_running",
                    side_effect=lambda pid: context.server_should_be_running,
                )
            )
            stack.enter_context(patch.object(utils, "wait_for_process_stop", return_value=True))
            stack.enter_context(patch("os.killpg"))
            mock_popen = stack.enter_context(patch("subprocess.Popen"))

            mock_proc = MagicMock()
            mock_proc.pid = context.server_pid
            mock_proc.poll.return_value = None
            mock_popen.return_value = mock_proc

            if parts[0] == "start":
                port = None
                token = None
                no_browser = False

                i = 1
                while i < len(parts):
                    if parts[i] == "--port" and i + 1 < len(parts):
                        port = int(parts[i + 1])
                        i += 2
                    elif parts[i] == "--token" and i + 1 < len(parts):
                        token = parts[i + 1]
                        i += 2
                    elif parts[i] == "--no-browser":
                        no_browser = True
                        i += 1
                    else:
                        i += 1

                # First call (already-running pre-check) returns False;
                # subsequent calls (post-start health check) return True.
                call_count = [0]

                def mock_is_running_for_start(p=None):
                    call_count[0] += 1
                    return call_count[0] > 1

                stack.enter_context(
                    patch.object(
                        server_module,
                        "is_server_running",
                        side_effect=mock_is_running_for_start,
                    )
                )

                server_module.cmd_server_start(port, token, no_browser)

                context.server_should_be_running = True
                actual_port = port
                if actual_port is None:
                    actual_port = (context.config_data or {}).get("server", {}).get("port", 8765)
                context.server_port = actual_port
                context.existing_files.add(_pid_path(context))
                context.existing_files.add(_state_path(context))
            elif parts[0] == "stop":
                port = None
                if "--port" in parts:
                    port = int(parts[parts.index("--port") + 1])
                server_module.cmd_server_stop(port)
                context.server_should_be_running = False
            elif parts[0] == "status":
                port = None
                if "--port" in parts:
                    port = int(parts[parts.index("--port") + 1])
                server_module.cmd_server_status(port)
            else:
                context.exit_code = 1
                stderr_capture.write(f"Unknown command: {parts[0]}")
    except SystemExit as e:
        context.exit_code = e.code if isinstance(e.code, int) else 1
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


@given("the GUI server is running with cached cloud credentials")  # ty: ignore[call-non-callable]
def step_cached_cloud_credentials(context):
    """Mock a running GUI server with a populated credential cache."""
    context.cached_credentials = True
    context.forget_calls = []

    def fake_clear():
        context.forget_calls.append("clear")
        context.cached_credentials = False
        return 2

    context.cache_clear_patch = patch.object(
        server_module._CREDENTIAL_CACHE, "clear", side_effect=fake_clear
    )
    context.cache_clear_patch.start()


@when("I POST /api/credentials/forget")  # ty: ignore[call-non-callable]
def step_credentials_forget(context):
    """Invoke the forget endpoint handler directly (no HTTP transport)."""
    from arkai import credential_cache

    context.forget_response = credential_cache.forget(server_module._CREDENTIAL_CACHE)


@then("the cache is cleared")  # ty: ignore[call-non-callable]
def step_cache_cleared(context):
    assert context.forget_response == {"cleared": 2}
    assert context.forget_calls == ["clear"]
    assert context.cached_credentials is False
    context.cache_clear_patch.stop()


@given("starting a session with an unreadable keychain credential")  # ty: ignore[call-non-callable]
def step_unreadable_keychain_credential(context):
    """Mock a session start whose keychain resolution fails before fork."""
    context.fork_called = False

    def fake_forkpty():
        context.fork_called = True
        raise AssertionError("forkpty must not be called when credential resolution fails")

    context.validate_patch = patch.object(
        server_module, "_validate_project", return_value="/Home/User/project"
    )
    context.validate_patch.start()
    context.fork_patch = patch("os.forkpty", side_effect=fake_forkpty)
    context.fork_patch.start()
    context.bindings_patch = patch.object(
        server_module,
        "_session_credential_bindings",
        side_effect=RuntimeError("no keychain entry for provider 'gw'"),
    )
    context.bindings_patch.start()


@when("I attempt to start a session")  # ty: ignore[call-non-callable]
def step_attempt_start_session(context):
    try:
        server_module.MANAGER.create_session(
            project="/Home/User/project", agent="opencode", name=""
        )
        context.create_error = None
    except RuntimeError as exc:
        context.create_error = str(exc)
    finally:
        context.fork_patch.stop()
        context.bindings_patch.stop()
        context.validate_patch.stop()
    context.stderr = context.create_error or ""
    context.stdout = ""


@then("forkpty is not called")  # ty: ignore[call-non-callable]
def step_forkpty_not_called(context):
    assert context.fork_called is False


@given("a session start capturing the launched agent command")  # ty: ignore[call-non-callable]
def step_capture_session_command(context):
    """Capture the argv the GUI server would exec for a new agent session."""
    context.launched_command = None
    context.create_error = None

    def fake_exec(argv0, cmd, env):
        # Child branch of forkpty: record argv and prevent the real exec.
        context.launched_command = list(cmd)

    def fake_forkpty():
        # pid 0 => the child branch runs inline; execvpe is faked so nothing is exec'd.
        return (0, 99)

    context.validate_patch = patch.object(
        server_module, "_validate_project", return_value="/Home/User/project"
    )
    context.validate_patch.start()
    context.bindings_patch = patch.object(
        server_module, "_session_credential_bindings", return_value={}
    )
    context.bindings_patch.start()
    context.fork_patch = patch("os.forkpty", side_effect=fake_forkpty)
    context.fork_patch.start()
    context.winsize_patch = patch.object(server_module, "set_winsize", lambda fd, cols, rows: None)
    context.winsize_patch.start()
    context.which_patch = patch.object(server_module.shutil, "which", lambda name: None)
    context.which_patch.start()
    context.thread_patch = patch.object(
        server_module.threading,
        "Thread",
        lambda *a, **k: type("T", (), {"start": lambda self: None})(),
    )
    context.thread_patch.start()
    context.chdir_patch = patch("os.chdir", lambda path: None)
    context.chdir_patch.start()
    context.exec_patch = patch("os.execvpe", side_effect=fake_exec)
    context.exec_patch.start()


@when("I attempt to start a session with volumes")  # ty: ignore[call-non-callable]
def step_attempt_start_session_volumes(context):
    _attempt_start(
        context,
        name="",
        reset_session=False,
        volumes=["/data:ro", "~/logs"],
    )


@when('I attempt to start a session with volume "{volume}"')  # ty: ignore[call-non-callable]
def step_attempt_start_session_bad_volume(context, volume):
    _attempt_start(context, name="", reset_session=False, volumes=[volume])


@when("I attempt to start a session with reset_session")  # ty: ignore[call-non-callable]
def step_attempt_start_session_reset(context):
    _attempt_start(context, name="", reset_session=True)


@when('I attempt to start a session with reset_session and name "{name}"')  # ty: ignore[call-non-callable]
def step_attempt_start_session_reset_name(context, name):
    _attempt_start(context, name=name, reset_session=True)


def _attempt_start(context, name, reset_session, volumes=None):
    created = None
    try:
        created = server_module.MANAGER.create_session(
            project="/Home/User/project",
            agent="opencode",
            name=name,
            reset_session=reset_session,
            volumes=volumes,
        )
        context.create_error = None
    except Exception as exc:
        context.create_error = str(exc)
    finally:
        if created is not None:
            server_module.MANAGER.sessions.pop(created.id, None)
        context.exec_patch.stop()
        context.chdir_patch.stop()
        context.thread_patch.stop()
        context.which_patch.stop()
        context.winsize_patch.stop()
        context.fork_patch.stop()
        context.bindings_patch.stop()
        context.validate_patch.stop()
    context.stderr = context.create_error or ""
    context.stdout = ""


@then('the launched agent command contains "{flag}"')  # ty: ignore[call-non-callable]
def step_launched_command_contains(context, flag):
    assert context.create_error is None, context.create_error
    assert context.launched_command is not None, "the agent was not launched"
    assert flag in context.launched_command


@then('the launched agent command mounts volumes "{first}" and "{second}"')  # ty: ignore[call-non-callable]
def step_launched_command_volumes(context, first, second):
    assert context.create_error is None, context.create_error
    command = context.launched_command
    assert command is not None, "the agent was not launched"
    positions = [index for index, token in enumerate(command) if token == "--volume"]
    assert [command[index + 1] for index in positions] == [first, second]


@then('the session start is rejected with "{message}"')  # ty: ignore[call-non-callable]
def step_session_start_rejected(context, message):
    assert context.create_error == message


@then("the launched agent command is not set")  # ty: ignore[call-non-callable]
def step_launched_command_not_set(context):
    assert context.launched_command is None


@when("I request the effective session configuration without a project")  # ty: ignore[call-non-callable]
def step_session_config_no_project(context):
    """Mirror /api/config without a project parameter.

    The new-session dialog calls this before a project path is entered to
    populate the agent dropdown; the server reports the user configuration
    plus defaults (project_dir is ignored, not the server's cwd).
    """
    with patch.object(
        server_module.arkai_config,
        "load_config",
        side_effect=lambda project_dir=".": (
            context.config_data if context.config_data is not None else {}
        ),
    ) as mocked:
        context.session_config = server_module.config_summary(None)
        context.session_config_project_dir = mocked.call_args.kwargs["project_dir"]


@then("the effective session configuration reports the user configuration")  # ty: ignore[call-non-callable]
def step_session_config_reports_user_config(context):
    assert context.session_config_project_dir is None
    assert context.session_config["project"] is None
    assert context.session_config["default_agent"] == "opencode"
    assert "opencode" in context.session_config["valid_agents"]
