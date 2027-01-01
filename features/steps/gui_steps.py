"""Step definitions for the `arkai gui` workspace command group."""

import argparse
import sys
from io import StringIO
from unittest.mock import patch

from behave import given, then, when

import arkai.gui as gui_module


def _patch_is_running(context, value):
    context.server_should_be_running = value


@given('a workspace registry with "{name}" registered')  # ty: ignore[call-non-callable]
def step_registry_with_workspace(context, name):
    context.workspace_registry = {name: "tok-research"}


@given("the session POST fails with a read timeout")  # ty: ignore[call-non-callable]
def step_session_post_times_out(context):
    context.session_post_error = "timed out waiting for the system keychain"


@given("the GUI server is running")  # ty: ignore[call-non-callable]
def step_gui_server_running(context):
    context.server_should_be_running = True
    context.session_post_error = None
    context.server_state = {
        "port": context.server_port,
        "pid": context.server_pid,
        "url": f"http://127.0.0.1:{context.server_port}/",
        "startup_dir": "/Home/User/project",
        "started_at": 1700000000.0,
    }
    context.existing_files.add(f"server-{context.server_port}.pid")
    context.existing_files.add(f"server-{context.server_port}.state")
    context.existing_files.add(f"server-{context.server_port}.token")
    context.gui_token = "bdd-token-123"
    context.http_calls = []
    context.browser_opened = []

    def fake_request(method, url, headers=None, json=None, timeout=None):
        context.http_calls.append({"method": method, "url": url, "json": json, "headers": headers})

        class Response:
            content = b"{}"

            def __init__(self):
                self.status_code = 200
                body = None
                if url.endswith("/api/workspaces"):
                    if method == "GET":
                        body = {"workspaces": _listing()}
                    elif isinstance(json, dict) and json.get("name"):
                        if json["name"] == "Workspace":
                            body = {
                                "workspace": {
                                    "token": context.default_workspace_token,
                                    "name": "Workspace",
                                }
                            }
                        else:
                            token = context.workspace_registry.setdefault(json["name"], "tok-new")
                            body = {"workspace": {"token": token, "name": json["name"]}}
                    elif isinstance(json, dict) and json.get("token"):
                        if json["token"] == context.default_workspace_token:
                            body = {"workspace": {"token": json["token"], "name": "Workspace"}}
                        elif json["token"] in context.workspace_registry.values():
                            name = next(
                                k
                                for k, v in context.workspace_registry.items()
                                if v == json["token"]
                            )
                            body = {"workspace": {"token": json["token"], "name": name}}
                        else:
                            self.status_code = 404
                            body = {"error": "unknown workspace"}
                    else:
                        body = {
                            "workspace": {
                                "token": context.default_workspace_token,
                                "name": "Workspace",
                            }
                        }
                elif url.endswith("/api/sessions") and method == "POST":
                    if getattr(context, "session_post_error", None):
                        raise gui_module.requests.ReadTimeout(context.session_post_error)
                    payload_workspace = (json or {}).get("workspace")
                    known = {context.default_workspace_token, *context.workspace_registry.values()}
                    if payload_workspace in known:
                        body = {"id": "session-1", "workspace": payload_workspace}
                    else:
                        self.status_code = 400
                        body = {"error": f"unknown workspace {payload_workspace!r}"}
                else:
                    body = {}
                self.body = body

            def json(self_inner):
                return self_inner.body

        return Response()

    def _listing():
        entries = [
            {
                "token": context.default_workspace_token,
                "name": "Workspace",
                "sessions": context.workspace_session_counts.get(
                    context.default_workspace_token, 0
                ),
            }
        ]
        for name, token in sorted(context.workspace_registry.items()):
            entries.append(
                {
                    "token": token,
                    "name": name,
                    "sessions": context.workspace_session_counts.get(token, 0),
                }
            )
        return entries

    context.gui_http_patch = patch.object(gui_module.requests, "request", side_effect=fake_request)
    context.gui_http_patch.start()


@then("a browser is not opened")  # ty: ignore[call-non-callable]
def step_browser_not_opened(context):
    assert context.browser_opened == []


@then('the workspace "{name}" is registered')  # ty: ignore[call-non-callable]
def step_workspace_registered(context, name):
    assert name == "Workspace" or name in context.workspace_registry


@given('the workspace "{name}" has {count:d} running sessions')  # ty: ignore[call-non-callable]
def step_workspace_session_count(context, name, count):
    if name == "Workspace":
        context.workspace_session_counts[context.default_workspace_token] = count
    else:
        token = context.workspace_registry.setdefault(name, "tok-" + name.lower())
        context.workspace_session_counts[token] = count


@then('a session was created in workspace "{name}"')  # ty: ignore[call-non-callable]
def step_session_created_in_workspace(context, name):
    session_calls = [c for c in context.http_calls if c["url"].endswith("/api/sessions")]
    assert session_calls, f"no session creation call in {context.http_calls}"
    expected = (
        context.default_workspace_token if name == "Workspace" else context.workspace_registry[name]
    )
    assert session_calls[0]["json"]["workspace"] == expected


@then("the session was requested without sandbox")  # ty: ignore[call-non-callable]
def step_session_requested_without_sandbox(context):
    session_calls = [c for c in context.http_calls if c["url"].endswith("/api/sessions")]
    assert session_calls, f"no session creation call in {context.http_calls}"
    assert session_calls[0]["json"].get("sandbox") is False


@then("every request carried the server auth token")  # ty: ignore[call-non-callable]
def step_requests_carried_auth_token(context):
    assert context.http_calls, "no HTTP calls were made"
    for call in context.http_calls:
        headers = call.get("headers") or {}
        assert headers.get("X-Arkai-Token") == context.gui_token, (
            f"request to {call['url']} lacked the auth token header"
        )


@then("the printed URL contains a token fragment")  # ty: ignore[call-non-callable]
def step_printed_url_has_token_fragment(context):
    out = getattr(context, "stdout", "")
    assert "#token=" in out, f"no token fragment in output: {out!r}"


@then("the printed URL does not contain the token in the query")  # ty: ignore[call-non-callable]
def step_printed_url_query_is_clean(context):
    out = getattr(context, "stdout", "")
    assert "?token=" not in out and "&token=" not in out, f"token leaked into query: {out!r}"


@then("the session was requested with sandbox")  # ty: ignore[call-non-callable]
def step_session_requested_with_sandbox(context):
    session_calls = [c for c in context.http_calls if c["url"].endswith("/api/sessions")]
    assert session_calls, f"no session creation call in {context.http_calls}"
    assert session_calls[0]["json"].get("sandbox") is True


@when('I run "arkai gui {cmd}"')  # ty: ignore[call-non-callable]
def step_run_arkai_gui(context, cmd):
    """Run an `arkai gui` subcommand with mocked server/HTTP boundaries."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    stdout_capture = StringIO()
    stderr_capture = StringIO()
    sys.stdout = stdout_capture
    sys.stderr = stderr_capture
    context.exit_code = 0

    try:
        parts = cmd.split()
        if parts[0] == "list":
            gui_module.cmd_gui_list()
        elif parts[0] == "workspace":
            port = None
            no_browser = False
            name = None
            i = 1
            while i < len(parts):
                if parts[i] == "--port" and i + 1 < len(parts):
                    port = int(parts[i + 1])
                    i += 2
                elif parts[i] == "--no-browser":
                    no_browser = True
                    i += 1
                else:
                    name = parts[i]
                    i += 1
            gui_module.cmd_gui_workspace(name, no_browser=no_browser, port=port)
        elif parts[0] == "session":
            namespace = argparse.Namespace(
                directory="/Home/User/project",
                workspace="Workspace",
                agent=None,
                model=None,
                name=None,
                reset_session=False,
                volumes=None,
                theme=None,
                cloud=None,
                local=False,
                no_browser=False,
                port=None,
                no_sandbox=False,
                force_sandbox=False,
            )
            i = 1
            while i < len(parts):
                arg = parts[i]
                if arg == "--no-browser":
                    namespace.no_browser = True
                    i += 1
                elif arg == "--workspace" and i + 1 < len(parts):
                    namespace.workspace = parts[i + 1]
                    i += 2
                elif arg == "--port" and i + 1 < len(parts):
                    namespace.port = int(parts[i + 1])
                    i += 2
                elif arg == "--no-sandbox":
                    namespace.no_sandbox = True
                    i += 1
                elif arg == "--force-sandbox":
                    namespace.force_sandbox = True
                    i += 1
                else:
                    namespace.directory = arg
                    i += 1
            gui_module.cmd_gui_session(namespace)
        else:
            context.exit_code = 1
            stderr_capture.write(f"Unknown gui command: {parts[0]}")
    except SystemExit as e:
        context.exit_code = e.code if isinstance(e.code, int) else 1
    except Exception as e:
        context.exit_code = 1
        stderr_capture.write(str(e))
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        context.stdout = stdout_capture.getvalue()
        context.stderr = stderr_capture.getvalue()
