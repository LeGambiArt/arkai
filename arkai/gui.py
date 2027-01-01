"""Arkai GUI workspaces: open the browser GUI in named workspaces.

Workspaces are persistent, token-identified views over the local GUI server
(``?workspace=<token>``). The opaque id — not the name — is the workspace's
identity, so renaming a workspace never orphans its sessions or open tabs.
`arkai gui list` queries the local registry or a running GUI server started
with `arkai server start`; `arkai gui workspace` and `arkai gui session` talk
to the running server.
"""

import argparse
import os
import sys
import urllib.parse
import webbrowser
from pathlib import Path
from typing import NoReturn

import requests

from arkai import config as arkai_config
from arkai import server, workspaces


def _die(message: str) -> NoReturn:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


def _gui_server_instance(port: int | None) -> int:
    """Select the port of the running GUI server to use."""
    if port is not None:
        port = server._validate_port(port, "--port")
        if not server.is_server_running(port):
            _die(f"GUI server is not running on port {port}")
        return port

    running = server._get_running_instances()
    if not running:
        _die("GUI server is not running; start it with 'arkai server start'")
    if len(running) > 1:
        ports = ", ".join(str(p) for p in running)
        _die(f"multiple GUI servers are running on ports {ports}. Specify --port to select one")
    return running[0]


_DEFAULT_GUI_PORT = 8765


def _default_gui_port() -> int:
    """Return the port a `arkai server start` without --port would bind."""
    default = arkai_config.DEFAULTS.get("server", {}).get("port", _DEFAULT_GUI_PORT)
    if not isinstance(default, int) or isinstance(default, bool):
        default = _DEFAULT_GUI_PORT
    try:
        cfg = arkai_config.load_config(project_dir=None)
    except Exception:
        return default
    try:
        port = arkai_config.get_config_value(cfg, "server.port", default)
    except Exception:
        return default
    if isinstance(port, bool) or not isinstance(port, int) or not 1024 <= port <= 65535:
        return default
    return port


# Default timeout for GUI requests. Session/prompt creation may legitimately
# block on an interactive system keychain prompt, so those share a generous
# read budget matching the server's own credential resolution cap.
DEFAULT_TIMEOUT = 5
CREDENTIAL_TIMEOUT = (5, 120)  # (connect, read) seconds


def _gui_auth_header(port: int) -> dict[str, str]:
    """Return the auth header when this user can read the server's token."""
    token = server._read_server_token(port)
    return {"X-Arkai-Token": token} if token else {}


def _gui_request(port: int, method: str, path: str, payload=None, timeout=DEFAULT_TIMEOUT):
    """Perform a JSON request against the local GUI server."""
    try:
        response = requests.request(
            method,
            f"http://127.0.0.1:{port}{path}",
            json=payload,
            headers=_gui_auth_header(port),
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"failed to reach Arkai GUI server on port {port}: {exc}") from None
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(
            f"invalid response from Arkai GUI server (HTTP {response.status_code})"
        ) from None
    if response.status_code >= 400:
        error = data.get("error") if isinstance(data, dict) else None
        if (
            response.status_code == 404
            and error == "not found"
            and path.startswith("/api/workspaces")
        ):
            raise RuntimeError(
                f"the Arkai GUI server on port {port} does not implement "
                "workspace registration; restart it with the current arkai "
                "('arkai server stop' then 'arkai server start')"
            )
        raise RuntimeError(error or f"HTTP {response.status_code}")
    return data


def _print_and_open(url: str, no_browser: bool) -> None:
    print(f"Arkai GUI: {url}")
    if not no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            # The printed URL is the recovery path; do not fail here.
            pass


def _workspace_url(port: int, workspace: str, with_token: bool = False) -> str:
    base = server._server_url(port)
    url = f"{base}?workspace={urllib.parse.quote(workspace, safe='')}"
    if with_token:
        token = server._read_server_token(port)
        if token:
            # The fragment never leaves the browser: it authorizes the tab
            # and is scrubbed from the address bar on load.
            url += f"#token={urllib.parse.quote(token, safe='')}"
    return url


def _format_session_count(count: int) -> str:
    return f"{count} session" if count == 1 else f"{count} sessions"


_BRIGHT_CYAN = "\033[96m"
_RESET = "\033[0m"


def _terminal_hyperlink(url: str) -> str:
    """Make `url` clickable (OSC 8) and bright cyan on terminals."""
    if not sys.stdout.isatty():
        return url
    return f"\033]8;;{url}\a{_BRIGHT_CYAN}{url}{_RESET}\033]8;;\a"


def _format_workspace_line(entry: dict, port: int | None = None) -> str:
    line = f"{entry['name']} ({_format_session_count(entry.get('sessions', 0))})"
    token = entry.get("token")
    if port is not None and isinstance(token, str) and token:
        line = f"{line} {_terminal_hyperlink(_workspace_url(port, token))}"
    return line


def _list_workspaces_with_counts(port: int | None):
    """Return (entries, url_port): workspace entries with running-session counts.

    With a server running, returns the server's view (name, token, running
    session count) and the server's port. Without one, returns the local
    registry view with counts of 0 and the port `arkai server start` would
    bind — but only when the registry can be read, otherwise prints an error
    and exits 1.
    """
    # No server running: list the local registry with counts of 0. (Explicit
    # --port and multiple-running-server cases go through `_gui_server_instance`,
    # which treats them as errors.)
    if port is None and not server._get_running_instances():
        try:
            entries = workspaces.list_workspaces()
        except RuntimeError as exc:
            _die(str(exc))
        return [dict(entry, sessions=0) for entry in entries], _default_gui_port()
    selected = _gui_server_instance(port)

    data = _gui_request(selected, "GET", "/api/workspaces")
    if not isinstance(data, dict) or not isinstance(data.get("workspaces"), list):
        raise RuntimeError("invalid response from Arkai GUI server: missing 'workspaces'")
    return data["workspaces"], selected


def cmd_gui_list(port: int | None = None) -> None:
    """List known workspaces with their running session counts and workspace URLs."""
    try:
        entries, url_port = _list_workspaces_with_counts(port)
    except RuntimeError as exc:
        _die(str(exc))
    for entry in entries:
        print(_format_workspace_line(entry, url_port))


def cmd_gui_workspace(
    name: object,
    no_browser: bool = False,
    port: int | None = None,
) -> None:
    """Open (creating if needed) a workspace in the browser."""
    try:
        normalized = workspaces.normalize_workspace(name)
    except ValueError as exc:
        _die(str(exc))

    port = _gui_server_instance(port)
    try:
        result = _gui_request(port, "POST", "/api/workspaces", {"name": normalized})
    except RuntimeError as exc:
        _die(str(exc))
    entry = result.get("workspace") if isinstance(result, dict) else None
    if not isinstance(entry, dict) or not isinstance(entry.get("token"), str):
        _die("invalid response from Arkai GUI server: missing workspace")
    _print_and_open(_workspace_url(port, entry["token"], with_token=True), no_browser)


def _resolve_directory(directory: str) -> Path:
    resolved = Path(os.path.expanduser(directory)).resolve()
    if not os.path.isdir(resolved):
        _die(f"directory is not a directory: {resolved}")
    return resolved


def _effective_agent(directory: Path) -> str:
    try:
        cfg = arkai_config.load_config(project_dir=str(directory))
    except Exception as exc:
        _die(f"failed to load config: {exc}")
    return arkai_config.get_config_value(cfg, "agent.name", arkai_config.DEFAULTS["agent"]["name"])


def _resolve_workspace_token(workspace_name: str, port: int) -> str:
    entries, _ = _list_workspaces_with_counts(port)
    entry = next((e for e in entries if e["name"] == workspace_name), None)
    if entry is not None:
        return entry["token"]
    if workspace_name == workspaces.DEFAULT_WORKSPACE:
        try:
            result = _gui_request(port, "POST", "/api/workspaces", {})
        except RuntimeError as exc:
            _die(str(exc))
        entry = result.get("workspace") if isinstance(result, dict) else None
        if not isinstance(entry, dict) or not isinstance(entry.get("token"), str):
            _die("invalid response from Arkai GUI server: missing workspace")
        return entry["token"]
    lines = [f"workspace not found: {workspace_name}", "available workspaces:"]
    if entries:
        lines.extend(f"  {_format_workspace_line(e, port)}" for e in entries)
    else:
        lines.append("  (none)")
    _die("\n".join(lines))


def cmd_gui_session(args: argparse.Namespace) -> None:
    """Create a session in an existing workspace and open it in the browser."""
    directory = _resolve_directory(args.directory)

    try:
        workspace_name = workspaces.normalize_workspace(args.workspace)
    except ValueError as exc:
        _die(str(exc))

    port = _gui_server_instance(args.port)

    # The workspace must already exist; a typo must not silently create one.
    try:
        workspace = _resolve_workspace_token(workspace_name, port)
    except RuntimeError as exc:
        _die(str(exc))

    agent = args.agent
    if agent is None:
        agent = _effective_agent(directory)
    if agent not in arkai_config.VALID_AGENTS:
        valid = ", ".join(sorted(arkai_config.VALID_AGENTS))
        _die(f"agent must be one of {valid}, got {agent!r}")

    model = args.model
    if model is not None:
        model = model.strip()
        if not model:
            _die("--model must be a nonempty string")

    if args.reset_session and args.name:
        _die("reset_session cannot be combined with a session name")

    payload = {
        "project": str(directory),
        "agent": agent,
        "name": args.name or "",
        "workspace": workspace,
    }
    if model:
        payload["model"] = model
    if args.reset_session:
        payload["reset_session"] = True
    if args.no_sandbox:
        payload["sandbox"] = False
    elif args.force_sandbox:
        payload["sandbox"] = True
    if args.volumes:
        payload["volumes"] = args.volumes
    if args.theme:
        payload["theme"] = args.theme
    if args.local:
        payload["target"] = "local"
    elif args.cloud:
        payload["target"] = "cloud"
        payload["cloud_service"] = args.cloud

    url = _workspace_url(port, workspace, with_token=True)
    try:
        _gui_request(port, "POST", "/api/sessions", payload, timeout=CREDENTIAL_TIMEOUT)
    except RuntimeError as exc:
        # The session may still have been created (e.g. the keychain prompt
        # sat unanswered); hand the user the GUI link either way.
        print(f"Arkai GUI: {url}")
        _die(str(exc))
    _print_and_open(url, args.no_browser)


def exec_cmd(args: argparse.Namespace) -> None:
    """Select 'gui' subcommand to execute."""
    match args.gui_cmd:
        case "list":
            cmd_gui_list(port=args.port)
        case "workspace":
            cmd_gui_workspace(args.name, no_browser=args.no_browser, port=args.port)
        case "session":
            cmd_gui_session(args)


def ingest_cli_options(subparsers: argparse._SubParsersAction) -> None:
    """Create command subparser.

    Args:
        subparsers: The argparse subparsers collection to add the command to
    """
    gui_parser = subparsers.add_parser("gui", help="Open the Arkai GUI in a workspace")
    gui_subparsers = gui_parser.add_subparsers(dest="gui_cmd", required=True)

    list_parser = gui_subparsers.add_parser(
        "list", help="List known workspaces and their running session counts"
    )
    list_parser.add_argument("--port", type=int, help="Port of the GUI server to use")

    workspace_parser = gui_subparsers.add_parser(
        "workspace", help="Open (creating if needed) a workspace in the browser"
    )
    workspace_parser.add_argument(
        "name",
        nargs="?",
        default=workspaces.DEFAULT_WORKSPACE,
        metavar="NAME",
        help="Workspace to open (default: Workspace)",
    )
    workspace_parser.add_argument(
        "--no-browser", action="store_true", help="Print the URL instead of opening a browser"
    )
    workspace_parser.add_argument("--port", type=int, help="Port of the GUI server to use")

    session_parser = gui_subparsers.add_parser(
        "session", help="Create a session in a workspace and open it in the browser"
    )
    session_parser.add_argument(
        "directory",
        nargs="?",
        default=os.getcwd(),
        metavar="DIRECTORY",
        help="Project directory (default: current directory)",
    )
    session_parser.add_argument(
        "--workspace",
        default=workspaces.DEFAULT_WORKSPACE,
        metavar="NAME",
        help="Workspace to create the session in (default: Workspace); must already exist",
    )
    session_parser.add_argument(
        "--agent",
        default=None,
        metavar="NAME",
        help=f"Agent to launch (one of {', '.join(sorted(arkai_config.VALID_AGENTS))}); "
        "defaults to the configured agent.name",
    )
    session_parser.add_argument(
        "--model", default=None, metavar="NAME", help="Model to use (default: configured model)"
    )
    session_parser.add_argument(
        "--name", default=None, metavar="NAME", help="Arkai session name (resume if it exists)"
    )
    session_parser.add_argument(
        "--reset-session",
        action="store_true",
        help="Delete the directory's current session and start a new one",
    )
    sandbox_mode = session_parser.add_mutually_exclusive_group()
    sandbox_mode.add_argument(
        "--no-sandbox", action="store_true", help="Do not run the session's agent in the sandbox"
    )
    sandbox_mode.add_argument(
        "--force-sandbox",
        action="store_true",
        help="Require the sandbox even if the configuration disables it",
    )
    session_parser.add_argument(
        "--volume",
        action="append",
        dest="volumes",
        metavar="PATH[:ro]",
        help="Mount a volume in the sandbox (format: /path or ~/path, optionally :ro). "
        "Can be repeated",
    )
    session_parser.add_argument(
        "--theme", choices=("dark", "light"), default=None, help="Terminal color theme"
    )
    inference_target = session_parser.add_mutually_exclusive_group()
    inference_target.add_argument(
        "--cloud",
        choices=arkai_config.CLOUD_SERVICES,
        metavar="SERVICE",
        default=None,
        help="Use a cloud AI provider instead of local inference",
    )
    inference_target.add_argument(
        "--local", action="store_true", help="Force local inference, overriding agent.mode"
    )
    session_parser.add_argument(
        "--no-browser", action="store_true", help="Print the URL instead of opening a browser"
    )
    session_parser.add_argument("--port", type=int, help="Port of the GUI server to use")
