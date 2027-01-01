#!/usr/bin/env python3
"""Arkai GUI: local browser session server.

Spawns `arkai agent start` under a PTY and streams bytes to/from a browser.
Binds to 127.0.0.1 only; there is no authentication beyond the loopback
interface. Requests whose `Host` header is not a loopback address, or whose
`Origin`/`Referer` is present and not loopback, receive 403 — this is a
drive-by protection for browsers, not an access control for local clients.

Run directly as `python -m arkai.server` (this is how `arkai server start`
launches it) or manage it with `arkai server start|stop|status`. Browser
opening is handled by `arkai gui` (`arkai gui workspace` / `arkai gui session`).
"""

import argparse
import codecs
import collections
import ctypes
import fcntl
import ipaddress
import json
import math
import os
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from arkai import cloud_provider, config_web, credential_cache, prompt_runs, utils, workspaces
from arkai import config as arkai_config

STATIC_DIR = Path(__file__).resolve().parent / "static"

_CREDENTIAL_CACHE = credential_cache.CredentialCache()

BUFFER_MAX_CHUNKS = 2000
KEEPALIVE_SECONDS = 15
CLOSE_TIMEOUT_SECONDS = 3
# Hard cap for one keychain read shared by concurrent session/prompt starts.
CREDENTIAL_RESOLVE_TIMEOUT_SECONDS = 120


def resolve_workspace_token(value: object) -> str:
    """Return the token of the workspace selected by ``value``.

    ``None`` selects (creating if needed) the default workspace; any other
    value must be the token of a registered workspace. Raises ``ValueError``
    listing the available workspaces when the token is unknown.
    """
    if value is None:
        return workspaces.ensure_workspace(None)["token"]
    if not isinstance(value, str):
        raise ValueError(f"workspace must be a string, got {type(value).__name__}")
    try:
        token = workspaces.normalize_workspace_token(value)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    try:
        entry = workspaces.find_workspace_by_token(token)
    except RuntimeError:
        raise
    if entry is None:
        available = workspaces.list_workspaces()
        listing = ", ".join(item["name"] for item in available) or "(none)"
        raise ValueError(f"unknown workspace {value!r}; available workspaces: {listing}")
    return entry["token"]


def _workspace_view(token: str) -> dict:
    """Return ``{token, name}`` for a workspace token, or an orphan fallback."""
    try:
        entry = workspaces.find_workspace_by_token(token)
    except RuntimeError:
        entry = None
    if entry is None:
        return {"token": token, "name": "Unknown"}
    return {"token": entry["token"], "name": entry["name"]}


class Session:
    def __init__(
        self,
        project,
        agent,
        name,
        pid,
        fd,
        workspace: str,
        kind: str = "agent",
        parent_id: str | None = None,
        sandboxed: bool = False,
    ):
        self.id = uuid.uuid4().hex
        self.kind = kind
        self.parent_id = parent_id
        self.sandboxed = bool(sandboxed)
        self.project = project
        self.agent = agent
        self.name = name
        self.workspace = workspaces.normalize_workspace_token(workspace)
        self.pid = pid
        self.fd = fd
        self.status = "running"
        self.created_at = time.time()
        self.exit_code = None
        self.buffer = collections.deque(maxlen=BUFFER_MAX_CHUNKS)
        self.subscribers = []
        self.lock = threading.Lock()
        self._finalized = False
        self._fd_closed = False
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def append_output(self, text):
        with self.lock:
            self.buffer.append(text)
            subscribers = list(self.subscribers)
        for q in subscribers:
            try:
                # Bounded: drop output for lagging clients rather than OOM.
                q.put_nowait(("output", json.dumps({"data": text})))
            except Exception:
                pass

    def to_dict(self):
        view = _workspace_view(self.workspace)
        return {
            "id": self.id,
            "kind": self.kind,
            "parent_id": self.parent_id,
            "project": self.project,
            "agent": self.agent,
            "name": self.name,
            "workspace": view["token"],
            "workspace_name": view["name"],
            "pid": self.pid,
            "status": self.status,
            "created_at": self.created_at,
            "exit_code": self.exit_code,
            "sandboxed": self.sandboxed,
        }


def _agent_start_command(
    agent,
    name="",
    reset_session: bool = False,
    volumes: list | None = None,
    model: str | None = None,
    target: str = "default",
    cloud_service: str | None = None,
    sandbox: bool | None = None,
):
    arkai_bin = shutil.which("arkai")
    if arkai_bin:
        cmd = [arkai_bin, "agent", "start", "--agent", agent]
    else:
        cmd = [sys.executable, "-m", "arkai", "agent", "start", "--agent", agent]
    if target == "local":
        cmd.append("--local")
    elif target == "cloud":
        cmd += ["--cloud", cloud_service]
    if model:
        cmd += ["--model", model]
    if name:
        cmd += ["--session", name]
    elif reset_session:
        cmd.append("-S")
    if sandbox is True:
        cmd.append("--force-sandbox")
    elif sandbox is False:
        cmd.append("--no-sandbox")
    for volume in volumes or []:
        cmd += ["--volume", volume]
    return cmd


SESSION_TARGETS = ("default", "local", "cloud")


def _sandbox_enabled_for(cfg):
    """Effective sandbox state for a session in this config.

    Mirrors `arkai agent start`: the sandbox runs unless `sandbox.enabled`
    is false or the deprecated inverse `sandbox.disable` is true. GUI
    sessions pass no --no-sandbox flag, so no further overrides apply.
    """
    enabled = arkai_config.get_config_value(cfg, "sandbox.enabled", True)
    disabled = arkai_config.get_config_value(cfg, "sandbox.disable", False)
    return bool(enabled) and not bool(disabled)


def _validate_model(model):
    if model is not None and not isinstance(model, str):
        raise ValueError(f"model must be a string, got {type(model).__name__}")
    if isinstance(model, str):
        model = model.strip() or None
    return model


def _validate_target(target):
    if target is None:
        return "default"
    if not isinstance(target, str):
        raise ValueError(f"target must be a string, got {type(target).__name__}")
    target = target.strip() or "default"
    if target not in SESSION_TARGETS:
        raise ValueError(f"target must be one of {', '.join(SESSION_TARGETS)}")
    return target


def _validate_cloud_service(cloud_service, target):
    if target != "cloud":
        return None
    if cloud_service is None:
        raise ValueError("cloud_service is required when target is 'cloud'")
    if not isinstance(cloud_service, str):
        raise ValueError(f"cloud_service must be a string, got {type(cloud_service).__name__}")
    cloud_service = cloud_service.strip()
    if not cloud_service:
        raise ValueError("cloud_service is required when target is 'cloud'")
    if cloud_service not in arkai_config.CLOUD_SERVICES:
        raise ValueError(f"cloud_service must be one of {', '.join(arkai_config.CLOUD_SERVICES)}")
    return cloud_service


def _validate_project(project):
    if not project:
        raise ValueError("project is required")
    resolved = Path(os.path.expanduser(project)).resolve()
    if not resolved.is_dir():
        raise ValueError(f"project is not a directory: {resolved}")
    return str(resolved)


def config_summary(project):
    """Effective config summary for the new-session dialog (pure, no secrets).

    Without a project, report the user configuration plus defaults (used to
    populate the agent dropdown before a project path is entered).
    """
    resolved = _validate_project(project) if project else None
    cfg = arkai_config.load_config(project_dir=resolved)
    return {
        "project": resolved,
        "default_agent": arkai_config.get_config_value(
            cfg, "agent.name", arkai_config.DEFAULTS["agent"]["name"]
        ),
        "valid_agents": sorted(arkai_config.VALID_AGENTS),
        "agent_mode": arkai_config.get_config_value(cfg, "agent.mode", "local"),
        "sandbox_enabled": _sandbox_enabled_for(cfg),
        "wtmcp_enabled": arkai_config.get_config_value(
            cfg, "wtmcp.enabled", arkai_config.DEFAULTS["wtmcp"]["enabled"]
        ),
    }


def prompt_config_summary(project=None):
    """Effective config summary for the new-prompt dialog (pure, no secrets)."""
    resolved = _validate_project(project) if project else None
    cfg = arkai_config.load_config(project_dir=resolved)
    return {
        "project": resolved if project else None,
        "valid_agents": sorted(arkai_config.VALID_AGENTS),
        "default_agent": arkai_config.get_config_value(
            cfg, "agent.name", arkai_config.DEFAULTS["agent"]["name"]
        ),
        "agent_mode": arkai_config.get_config_value(cfg, "agent.mode", "local"),
        "cloud_services": list(arkai_config.CLOUD_SERVICES),
        "cloud_default": arkai_config.get_config_value(cfg, "agent.cloud.default"),
    }


def _session_credential_bindings(project_dir):
    """Resolve cloud-provider keychain bindings for a new session/prompt.

    A keychain read can open an interactive prompt, so it runs behind a
    process-wide single-flight with a hard wall-clock budget: concurrent
    starts share one dialog, and no request waits longer than
    CREDENTIAL_RESOLVE_TIMEOUT_SECONDS for an answer.
    """
    cfg = arkai_config.load_config(project_dir=project_dir)
    if not arkai_config.get_config_value(cfg, "server.cache_credentials", True):
        return {}
    raw = arkai_config.get_config_value(cfg, "agent.cloud.custom")
    if not raw:
        return {}
    try:
        custom = cloud_provider.normalize_custom_cloud_config(raw)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from None
    return _CREDENTIAL_CACHE.resolve_with_deadline(custom, CREDENTIAL_RESOLVE_TIMEOUT_SECONDS)


def _session_child_env(
    base_env: Mapping[str, str],
    credential_env: dict | None,
    theme: str | None = None,
) -> dict:
    env = dict(base_env)
    env.update(credential_env or {})
    env["TERM"] = "xterm-256color"
    env["ARKAI_GUI"] = "1"
    if theme:
        env["ARKAI_THEME"] = theme
        # COLORFGBG format is "fg;bg" ANSI indices: "15;0" white-on-black (dark),
        # "0;15" black-on-white (light). Consumed by agent background detectors.
        env["COLORFGBG"] = "15;0" if theme == "dark" else "0;15"
    return env


class SessionManager:
    def __init__(self):
        self.sessions = {}
        self.lock = threading.Lock()

    def list_sessions(self):
        with self.lock:
            return [s.to_dict() for s in self.sessions.values()]

    def running_counts(self) -> dict:
        """Return a map of workspace token -> number of running sessions."""
        counts: dict[str, int] = {}
        with self.lock:
            for session in self.sessions.values():
                if session.status != "running" or session.kind != "agent":
                    continue
                counts[session.workspace] = counts.get(session.workspace, 0) + 1
        return counts

    def get(self, session_id):
        with self.lock:
            return self.sessions.get(session_id)

    def create_session(
        self,
        project,
        agent,
        name="",
        cols: int | None = None,
        rows: int | None = None,
        reset_session: bool = False,
        volumes: list | None = None,
        theme: str | None = None,
        model: str | None = None,
        target: str = "default",
        cloud_service: str | None = None,
        workspace: str | None = None,
        sandbox: bool | None = None,
    ):
        resolved = _validate_project(project)
        if agent not in arkai_config.VALID_AGENTS:
            raise ValueError(
                f"agent must be one of {sorted(arkai_config.VALID_AGENTS)}, got {agent!r}"
            )
        if reset_session and name:
            raise ValueError("reset_session cannot be combined with a session name")
        volumes = utils.clean_volumes(volumes)
        if theme is not None and theme not in ("light", "dark"):
            raise ValueError("theme must be 'light' or 'dark'")
        model = _validate_model(model)
        target = _validate_target(target)
        cloud_service = _validate_cloud_service(cloud_service, target)
        workspace_token = resolve_workspace_token(workspace)
        if cols is None and rows is None:
            winsize = (120, 30)
        else:
            if cols is None or rows is None:
                raise ValueError("cols and rows must be provided together")
            cols, rows = int(cols), int(rows)
            if not (2 <= cols <= 500 and 2 <= rows <= 200):
                raise ValueError("cols must be 2..500 and rows 2..200")
            winsize = (cols, rows)

        cmd = _agent_start_command(
            agent,
            name,
            reset_session,
            volumes,
            model=model,
            target=target,
            cloud_service=cloud_service,
            sandbox=sandbox,
        )

        cfg = arkai_config.load_config(project_dir=resolved)
        credential_env = _session_credential_bindings(resolved)
        env = _session_child_env(os.environ, credential_env, theme)
        sandboxed = _sandbox_enabled_for(cfg) if sandbox is None else bool(sandbox)
        return self._spawn(
            resolved,
            cmd,
            env,
            winsize,
            workspace_token,
            kind="agent",
            agent=agent,
            name=name or "",
            sandboxed=sandboxed,
        )

    def _spawn(
        self,
        project,
        cmd,
        env,
        winsize,
        workspace_token,
        *,
        kind,
        agent,
        name,
        parent_id=None,
        sandboxed=False,
    ):
        """Fork `cmd` under a PTY and register it as a session of `kind`."""
        pid, fd = os.forkpty()
        if pid == 0:
            try:
                os.chdir(project)
                # Set the winsize in the child before exec: an agent reads it
                # at startup, before any parent-side resize can arrive.
                parent_cols, parent_rows = winsize
                set_winsize(0, parent_cols, parent_rows)
                os.execvpe(cmd[0], cmd, env)
            except BaseException:
                os._exit(127)

        session = Session(
            project,
            agent,
            name,
            pid,
            fd,
            workspace=workspace_token,
            kind=kind,
            parent_id=parent_id,
            sandboxed=sandboxed,
        )
        set_winsize(fd, winsize[0], winsize[1])
        with self.lock:
            self.sessions[session.id] = session
        threading.Thread(
            target=self._read_loop,
            args=(session,),
            daemon=True,
            name=f"arkai-gui-read-{session.id[:8]}",
        ).start()
        return session

    def create_terminal(self, parent_id, cols=None, rows=None):
        """Open a login shell in the project directory of agent session `parent_id`.

        The terminal is tracked as a session of kind "terminal" linked to the
        parent; it is closed together with it and is not counted as a session.
        """
        parent = self.get(parent_id)
        if parent is None or parent.kind != "agent":
            raise ValueError("terminals can only be opened from an agent session")
        if parent.status != "running":
            raise ValueError(f"session {parent_id} is not running")
        if cols is None and rows is None:
            winsize = (120, 30)
        else:
            if cols is None or rows is None:
                raise ValueError("cols and rows must be provided together")
            cols, rows = int(cols), int(rows)
            if not (2 <= cols <= 500 and 2 <= rows <= 200):
                raise ValueError("cols must be 2..500 and rows 2..200")
            winsize = (cols, rows)

        shell = os.environ.get("SHELL") or "/bin/sh"
        cmd = [shell, "-l"]
        env = _session_child_env(os.environ, None, None)
        shell_name = os.path.basename(shell) or shell
        if shell_name == "zsh":
            # zsh aliases the ZLE "main" keymap to viins when $EDITOR or $VISUAL
            # contains the substring "vi" (Src/Zle/zle_keymap.c), which binds
            # ^A/^E to self-insert. The GUI terminal inherits the launching
            # shell's $EDITOR, so force emacs: line-editing shortcuts must not
            # depend on how the server was started.
            cmd += ["-o", "emacs"]
        return self._spawn(
            parent.project,
            cmd,
            env,
            winsize,
            parent.workspace,
            kind="terminal",
            agent=shell_name,
            name="",
            parent_id=parent.id,
        )

    def _read_loop(self, session):
        fd = session.fd
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                break
            text = session._decoder.decode(chunk)
            if text:
                session.append_output(text)
        tail = session._decoder.decode(b"", final=True)
        if tail:
            session.append_output(tail)
        exit_code = self._reap(session, fallback=session.exit_code)
        self._finish(session, exit_code)

    def _reap(self, session, fallback=None):
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                pid, status = os.waitpid(session.pid, os.WNOHANG)
            except ChildProcessError:
                return fallback
            if pid == session.pid:
                if os.WIFEXITED(status):
                    return os.WEXITSTATUS(status)
                if os.WIFSIGNALED(status):
                    return -os.WTERMSIG(status)
                return 0
            time.sleep(0.05)
        return fallback

    def _finish(self, session, exit_code):
        """Single finalizer: sets final state, notifies subscribers, closes fd.

        Both the read loop and close() may reach here; only the first wins.
        """
        with session.lock:
            if session._finalized:
                return
            session._finalized = True
            if session.status == "running":
                session.status = "exited"
            if exit_code is not None:
                session.exit_code = exit_code
            subscribers = list(session.subscribers)
            session.subscribers.clear()
        for q in subscribers:
            try:
                q.put_nowait(("exit", json.dumps({"code": session.exit_code})))
            except Exception:
                pass
            try:
                q.put_nowait(None)
            except Exception:
                pass
        # Terminals attached to this session go down with it: an exited agent
        # leaves no tiles behind, and a running shell without a UI is a leak.
        if session.kind == "agent":
            with self.lock:
                children = [
                    s.id
                    for s in self.sessions.values()
                    if s.parent_id == session.id and s.status == "running"
                ]
            for child_id in children:
                try:
                    self.close(child_id)
                except Exception:
                    pass
        try:
            os.close(session.fd)
        except OSError:
            pass
        with session.lock:
            session._fd_closed = True

    def write_input(self, session_id, data):
        session = self.get(session_id)
        if session is None:
            return None, 404
        with session.lock:
            if session.status != "running" or session._fd_closed:
                return None, 410
            try:
                view = memoryview(data)
                while view:
                    written = os.write(session.fd, view)
                    view = view[written:]
            except OSError:
                return None, 410
        return None, 204

    def resize(self, session_id, cols, rows):
        session = self.get(session_id)
        if session is None:
            return 404
        with session.lock:
            if session.status != "running" or session._fd_closed:
                return 410
            set_winsize(session.fd, cols, rows)
        return 204

    def close(self, session_id):
        session = self.get(session_id)
        if session is None:
            return 404
        with session.lock:
            if session.status != "running":
                return 204
            session.status = "closed"

        # Interactive shells ignore SIGTERM (POSIX: interactive bash/zsh do not
        # terminate on it), so a terminal pane would always burn the full
        # CLOSE_TIMEOUT_SECONDS before SIGKILL. SIGHUP is the terminal-hangup
        # signal login shells honor, which lets them exit immediately.
        first_signal = signal.SIGHUP if session.kind == "terminal" else signal.SIGTERM

        def sig(sig_num):
            try:
                os.killpg(session.pid, sig_num)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    os.kill(session.pid, sig_num)
                except OSError:
                    pass

        def wait_finalized(timeout):
            deadline = time.time() + timeout
            while time.time() < deadline:
                with session.lock:
                    if session._finalized:
                        return True
                time.sleep(0.05)
            return False

        sig(first_signal)
        if not wait_finalized(CLOSE_TIMEOUT_SECONDS):
            sig(signal.SIGKILL)
            if not wait_finalized(2.0):
                # Reader may be blocked on os.read while the child is already
                # a zombie; reap it here so we can report a real exit code.
                try:
                    pid, status = os.waitpid(session.pid, os.WNOHANG)
                except ChildProcessError:
                    pid = 0
                if pid == session.pid:
                    with session.lock:
                        if os.WIFEXITED(status):
                            session.exit_code = os.WEXITSTATUS(status)
                        elif os.WIFSIGNALED(status):
                            session.exit_code = -os.WTERMSIG(status)
        # Backstop: if the PTY never hit EOF (e.g. an unreapable grandchild
        # holds the slave), release subscribers anyway. Idempotent.
        self._finish(session, session.exit_code)
        return 204

    def close_all(self):
        """Terminate every session's process group, wait, then finalize."""
        with self.lock:
            session_ids = list(self.sessions)
        for session_id in session_ids:
            try:
                self.close(session_id)
            except Exception:
                pass

    def subscribe(self, session, queue):
        with session.lock:
            buffered = list(session.buffer)
            if session.status != "running":
                queue.put(("exit", json.dumps({"code": session.exit_code})))
                queue.put(None)
                return buffered
            session.subscribers.append(queue)
            return buffered

    def unsubscribe(self, session, queue):
        with session.lock:
            try:
                session.subscribers.remove(queue)
            except ValueError:
                pass


def set_winsize(fd, cols, rows):
    try:
        winsize = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(fd, termios.TIOCSWINSZ, winsize)
    except OSError:
        pass


MANAGER = SessionManager()

_LOOPBACK_HOSTNAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})


def _is_loopback_hostname(hostname: object) -> bool:
    if not isinstance(hostname, str):
        return False
    host = hostname.strip("[]").lower().rstrip(".")
    if host in _LOOPBACK_HOSTNAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def urlsplit_hostname(value: str) -> object:
    """Return the hostname of a Host header value or absolute URL, else None."""
    value = value.strip()
    if not value:
        return None
    try:
        if "://" in value:
            return urllib.parse.urlsplit(value).hostname
        parts = value.rsplit(":", 1)
        host = parts[0] if len(parts) == 2 and parts[1].isdigit() else value
        if not host:
            return None
        if host.startswith("[") and host.endswith("]"):
            return host
        if ":" in host and host.count(":") > 1:  # bare IPv6 literal
            return host
        return host.lower()
    except ValueError:
        return None


CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
}

# Content-Security-Policy sent on every GUI response. All scripts and styles
# are served from this origin (arkai/static/vendor); xterm.js injects <style>
# elements and the page uses style= attributes, so inline styles are allowed
# (styles cannot execute script). img-src allows the inline SVG data: URI used
# by style.css. frame-ancestors/X-Frame-Options keep the unauthenticated GUI
# from being embedded by any other page.
CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "frame-ancestors 'none'"
)


class Handler(BaseHTTPRequestHandler):
    server_version = "ArkaiGui/0.1"

    def log_message(self, format, *args):
        sys.stderr.write(f"{self.address_string()} - {format % args}\n")

    def end_headers(self):
        # Security headers ride on every response (HTML, JSON, static files,
        # SSE streams) without touching each send_header call site.
        self.send_header("Content-Security-Policy", CSP_POLICY)
        self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    # ---------- loopback guard ----------

    def _allowed(self) -> bool:
        """True when the request is safe to serve.

        There is no user authentication: the loopback interface is the
        boundary. The Host header must be loopback (blocks DNS-rebinding
        attacks against the 127.0.0.1 listener), and an Origin/Referer, when
        present, must also be loopback (blocks cross-site drive-by requests
        from websites). Local clients that send neither pass.
        """
        host = self.headers.get("Host")
        if host and not _is_loopback_hostname(urlsplit_hostname(host)):
            return False
        for header in ("Origin", "Referer"):
            value = self.headers.get(header)
            if not value:
                continue
            hostname = urlsplit_hostname(value)
            if hostname is None or not _is_loopback_hostname(hostname):
                return False
        return True

    def _forbidden(self):
        body = b"forbidden: loopback access only"
        self.send_response(403)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        """True when the request presents this server instance's token.

        Mutating endpoints require the per-port token stored owner-only in
        Arkai's state directory: the OS file boundary, which already protects
        every other Arkai secret, decides which local processes may act with
        the user's privileges. Read-only endpoints skip this check.
        """
        address = self.server.server_address
        port = address[1] if isinstance(address, tuple) else 8765
        expected = _read_server_token(port)
        if expected is None:
            return False
        header = self.headers.get("X-Arkai-Token") or ""
        match = header.removeprefix("Bearer ").strip()
        return secrets.compare_digest(match, expected)

    def _unauthorized(self):
        return self._json(
            401, {"error": "unauthorized: run 'arkai gui workspace' to open an authorized tab"}
        )

    def _json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _not_found(self):
        self._json(404, {"error": "not found"})

    def _redirect_default_workspace(self):
        try:
            entry = workspaces.ensure_workspace(None)
        except (RuntimeError, ValueError) as exc:
            return self._json(500, {"error": f"could not open the default workspace: {exc}"})
        location = "/?workspace=" + urllib.parse.quote(entry["token"], safe="")
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()
        return None

    def _path_only(self):
        return urllib.parse.urlsplit(self.path).path

    def _read_body(self, limit=16 * 1024 * 1024):
        length = self.headers.get("Content-Length")
        try:
            length = int(length) if length is not None else 0
        except ValueError:
            length = 0
        if length < 0 or length > limit:
            return None
        return self.rfile.read(length) if length else b""

    # ---------- routing ----------

    def do_GET(self):
        if not self._allowed():
            return self._forbidden()
        path = self._path_only()
        if path == "/":
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            if query.get("workspace", [None])[0] is not None:
                return self._static("index.html")
            return self._redirect_default_workspace()
        if path == "/api/health":
            with MANAGER.lock:
                count = sum(1 for s in MANAGER.sessions.values() if s.kind == "agent")
            return self._json(200, {"ok": True, "sessions": count})
        if path == "/api/config":
            return self._handle_config()
        if path == "/api/global-config":
            return self._handle_global_config_get()
        if path == "/api/project-config":
            return self._handle_project_config_get()
        if path == "/api/sessions":
            return self._json(200, {"sessions": MANAGER.list_sessions()})
        if path == "/api/workspaces":
            return self._handle_workspaces_list()
        if path == "/api/prompt-config":
            return self._handle_prompt_config()
        if path == "/api/prompts":
            return self._json(200, {"runs": prompt_runs.PROMPT_MANAGER.list()})
        parts = path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "events":
            return self._handle_events(parts[2])
        if len(parts) == 3 and parts[:2] == ["api", "prompts"]:
            return self._handle_prompt_detail(parts[2])
        if len(parts) == 4 and parts[:2] == ["api", "prompts"] and parts[3] == "events":
            return self._handle_prompt_events(parts[2])
        if path.startswith("/static/"):
            return self._static(path[len("/static/") :])
        return self._not_found()

    def do_POST(self):
        if not self._allowed():
            return self._forbidden()
        if not self._authorized():
            return self._unauthorized()
        path = self._path_only()
        parts = path.strip("/").split("/")
        if path == "/api/workspaces":
            return self._handle_workspace_open()
        if path == "/api/sessions":
            return self._handle_create()
        if path == "/api/prompts":
            return self._handle_prompt_create()
        if path == "/api/pick-directory":
            return self._handle_pick_directory()
        if path == "/api/pick-file":
            return self._handle_pick_file()
        if path == "/api/mouse/warp":
            return self._handle_mouse_warp()
        if path == "/api/credentials/forget":
            return self._handle_credentials_forget()
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "sessions":
            session_id, action = parts[2], parts[3]
            if action == "input":
                return self._handle_input(session_id)
            if action == "resize":
                return self._handle_resize(session_id)
            if action == "close":
                code = MANAGER.close(session_id)
                if code == 404:
                    return self._json(404, {"error": "unknown session"})
                return self._empty(204)
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "prompts" and parts[3] == "close":
            code = prompt_runs.PROMPT_MANAGER.close(parts[2])
            if code == 404:
                return self._json(404, {"error": "unknown prompt run"})
            return self._empty(204)
        return self._not_found()

    def do_PUT(self):
        if not self._allowed():
            return self._forbidden()
        if not self._authorized():
            return self._unauthorized()
        path = self._path_only()
        if path == "/api/global-config":
            return self._handle_global_config_put()
        if path == "/api/project-config":
            return self._handle_project_config_put()
        if path == "/api/workspaces":
            return self._handle_workspace_update()
        return self._not_found()

    # ---------- handlers ----------

    def _handle_config(self):
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        project = qs.get("project", [None])[0]
        try:
            summary = config_summary(project)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:
            return self._json(400, {"error": f"failed to load config: {exc}"})
        return self._json(200, summary)

    def _handle_global_config_get(self):
        try:
            payload = config_web.load_global_config()
        except config_web.GlobalConfigError as exc:
            return self._json(422, {"error": exc.errors[0]["message"], "errors": exc.errors})
        except Exception as exc:
            return self._json(500, {"error": f"failed to load global config: {exc}"})
        return self._json(200, payload)

    def _handle_project_config_get(self):
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        project = qs.get("project", [None])[0]
        try:
            resolved = _validate_project(project)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        try:
            payload = config_web.load_project_config(resolved)
        except config_web.GlobalConfigError as exc:
            return self._json(422, {"error": exc.errors[0]["message"], "errors": exc.errors})
        except Exception as exc:
            return self._json(500, {"error": f"failed to load project config: {exc}"})
        return self._json(200, payload)

    def _handle_project_config_put(self):
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        project = qs.get("project", [None])[0]
        try:
            resolved = _validate_project(project)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        body = self._read_body()
        if body is None:
            return self._json(413, {"error": "body too large"})
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON body"})
        try:
            result = config_web.save_project_config(
                payload if isinstance(payload, dict) else {}, resolved
            )
        except config_web.GlobalConfigError as exc:
            code = 409 if exc.conflict else 422
            error = {"error": exc.errors[0]["message"], "errors": exc.errors}
            if exc.conflict:
                error["hash"] = exc.current_hash
            return self._json(code, error)
        except Exception as exc:
            return self._json(500, {"error": f"failed to save project config: {exc}"})
        return self._json(200, result)

    def _handle_global_config_put(self):
        body = self._read_body()
        if body is None:
            return self._json(413, {"error": "body too large"})
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON body"})
        try:
            result = config_web.save_global_config(payload if isinstance(payload, dict) else {})
        except config_web.GlobalConfigError as exc:
            code = 409 if exc.conflict else 422
            error = {"error": exc.errors[0]["message"], "errors": exc.errors}
            if exc.conflict:
                error["hash"] = exc.current_hash
            return self._json(code, error)
        except Exception as exc:
            return self._json(500, {"error": f"failed to save global config: {exc}"})
        return self._json(200, result)

    def _handle_pick_directory(self):
        return self._handle_pick(pick_directory)

    def _handle_pick_file(self):
        return self._handle_pick(pick_file)

    def _handle_pick(self, picker):
        try:
            path = picker()
        except DirectoryPickerUnavailable as exc:
            return self._json(503, {"error": str(exc)})
        except RuntimeError as exc:
            return self._json(500, {"error": str(exc)})
        if path is None:
            return self._json(200, {"cancelled": True})
        return self._json(200, {"path": path})

    def _handle_mouse_warp(self):
        body = self._read_body()
        if body is None:
            return self._json(413, {"error": "body too large"})
        try:
            payload = json.loads(body or b"{}")
            dx, dy, scale = payload["dx"], payload["dy"], payload.get("scale", 1.0)
            warp_mouse_pointer(dx, dy, scale)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return self._json(400, {"error": str(exc)})
        except RuntimeError as exc:
            return self._json(503, {"error": str(exc)})
        return self._empty(204)

    def _workspace_list_payload(self):
        counts = MANAGER.running_counts()
        result = []
        for entry in workspaces.list_workspaces():
            item = dict(entry)
            item["sessions"] = counts.get(entry["token"], 0)
            result.append(item)
        return result

    def _handle_workspaces_list(self):
        try:
            return self._json(200, {"workspaces": self._workspace_list_payload()})
        except RuntimeError as exc:
            return self._json(500, {"error": str(exc)})

    def _handle_workspace_open(self):
        body = self._read_body()
        if body is None:
            return self._json(413, {"error": "body too large"})
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON body"})
        if not isinstance(payload, dict):
            return self._json(400, {"error": "expected JSON object"})
        name = payload.get("name")
        token = payload.get("token")
        create = payload.get("create", False)
        if not isinstance(create, bool):
            return self._json(400, {"error": "create must be a boolean"})
        try:
            if name is not None:
                if not isinstance(name, str):
                    return self._json(400, {"error": "workspace must be a string"})
                entry = workspaces.ensure_workspace(name)
                return self._json(200, {"workspace": entry})
            if token is not None:
                if not isinstance(token, str):
                    return self._json(400, {"error": "workspace token must be a string"})
                entry = workspaces.open_workspace(token)
                return self._json(200, {"workspace": entry})
            if create:
                return self._json(400, {"error": "name must be provided when create is set"})
            entry = workspaces.ensure_workspace(None)
            return self._json(200, {"workspace": entry})
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except workspaces.WorkspaceNotFound:
            return self._json(404, {"error": "unknown workspace"})
        except RuntimeError as exc:
            return self._json(500, {"error": str(exc)})

    def _handle_workspace_update(self):
        body = self._read_body()
        if body is None:
            return self._json(413, {"error": "body too large"})
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON body"})
        if not isinstance(payload, dict):
            return self._json(400, {"error": "expected JSON object"})
        token = payload.get("token")
        name = payload.get("name")
        if not isinstance(token, str):
            return self._json(400, {"error": "workspace token must be a string"})
        if not isinstance(name, str):
            return self._json(400, {"error": "workspace must be a string"})
        try:
            entry = workspaces.rename_workspace(token, name)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except workspaces.WorkspaceNotFound:
            return self._json(404, {"error": "unknown workspace"})
        except workspaces.WorkspaceConflict as exc:
            return self._json(409, {"error": str(exc)})
        except RuntimeError as exc:
            return self._json(500, {"error": str(exc)})
        return self._json(200, {"workspace": entry})

    def _handle_create(self):
        body = self._read_body()
        if body is None:
            return self._json(413, {"error": "body too large"})
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON body"})
        if not isinstance(payload, dict):
            return self._json(400, {"error": "expected JSON object"})
        cols, rows = payload.get("cols"), payload.get("rows")
        try:
            if cols is not None:
                cols = int(cols)
            if rows is not None:
                rows = int(rows)
        except (TypeError, ValueError):
            return self._json(400, {"error": "cols and rows must be integers"})

        if payload.get("kind") == "terminal":
            if "agent" in payload or "project" in payload or "name" in payload:
                return self._json(
                    400, {"error": "terminal sessions take no project, agent, or name"}
                )
            parent_id = payload.get("parent")
            if not isinstance(parent_id, str) or not parent_id:
                return self._json(400, {"error": "parent must be a session id"})
            try:
                session = MANAGER.create_terminal(parent_id, cols=cols, rows=rows)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            except Exception as exc:
                return self._json(500, {"error": f"failed to start terminal: {exc}"})
            return self._json(201, session.to_dict())

        project = payload.get("project", "")
        agent = payload.get("agent", "")
        name = payload.get("name", "") or ""
        if not isinstance(name, str):
            return self._json(400, {"error": "name must be a string"})
        reset_session = payload.get("reset_session", False)
        if not isinstance(reset_session, bool):
            return self._json(400, {"error": "reset_session must be a boolean"})
        workspace = payload.get("workspace", None)
        if workspace is not None and not isinstance(workspace, str):
            return self._json(400, {"error": "workspace must be a string"})
        model = payload.get("model", None)
        try:
            model = _validate_model(model)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        target = payload.get("target", "default")
        try:
            target = _validate_target(target)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        cloud_service = payload.get("cloud_service", None)
        try:
            cloud_service = _validate_cloud_service(cloud_service, target)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        theme = payload.get("theme")
        if theme is not None and (not isinstance(theme, str) or theme not in ("light", "dark")):
            return self._json(400, {"error": "theme must be 'light' or 'dark'"})
        volumes = payload.get("volumes")
        if volumes is not None and not isinstance(volumes, list):
            return self._json(400, {"error": "volumes must be a list of strings"})
        sandbox = payload.get("sandbox")
        if sandbox is not None and not isinstance(sandbox, bool):
            return self._json(400, {"error": "sandbox must be a boolean"})
        try:
            session = MANAGER.create_session(
                project,
                agent,
                name,
                cols=cols,
                rows=rows,
                reset_session=reset_session,
                volumes=volumes,
                theme=theme,
                model=model,
                target=target,
                cloud_service=cloud_service,
                workspace=workspace,
                sandbox=sandbox,
            )
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:
            return self._json(500, {"error": f"failed to start session: {exc}"})
        return self._json(201, session.to_dict())

    def _handle_prompt_config(self):
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        project = (qs.get("project") or [None])[0] or None
        try:
            summary = prompt_config_summary(project)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:
            return self._json(400, {"error": f"failed to load config: {exc}"})
        return self._json(200, summary)

    def _handle_prompt_detail(self, run_id):
        run = prompt_runs.PROMPT_MANAGER.get(run_id)
        if run is None:
            return self._json(404, {"error": "unknown prompt run"})
        return self._json(200, run.detail_dict())

    def _handle_prompt_create(self):
        body = self._read_body()
        if body is None:
            return self._json(413, {"error": "body too large"})
        try:
            payload = json.loads(body or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "invalid JSON body"})
        if not isinstance(payload, dict):
            return self._json(400, {"error": "expected JSON object"})
        name = payload.get("name", "")
        agent = payload.get("agent", "")
        target = payload.get("target", "default")
        cloud_service = payload.get("cloud_service")
        model = payload.get("model")
        cwd = payload.get("cwd")
        volumes = payload.get("volumes")
        prompt_text = payload.get("prompt", "")
        if cwd is not None and not isinstance(cwd, str):
            return self._json(400, {"error": "cwd must be a string"})
        cwd = (cwd or "").strip() or None
        if not isinstance(name, str):
            return self._json(400, {"error": "name must be a string"})
        if not isinstance(agent, str):
            return self._json(400, {"error": "agent must be a string"})
        if not isinstance(target, str):
            return self._json(400, {"error": "target must be a string"})
        if cloud_service is not None and not isinstance(cloud_service, str):
            return self._json(400, {"error": "cloud_service must be a string"})
        if model is not None and not isinstance(model, str):
            return self._json(400, {"error": "model must be a string"})
        if volumes is not None and not isinstance(volumes, list):
            return self._json(400, {"error": "volumes must be a list of strings"})
        if not isinstance(prompt_text, str):
            return self._json(400, {"error": "prompt must be a string"})
        try:
            if cwd is not None:
                cwd = _validate_project(cwd)
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        # Inject cached keychain credentials for the effective working directory
        # (explicit CWD, or the server's cwd), honoring server.cache_credentials.
        effective_cwd = cwd or "/tmp"
        try:
            credential_env = _session_credential_bindings(effective_cwd)
        except credential_cache.CredentialResolutionError as exc:
            # Server-side keychain failure/timeout, not a client mistake.
            return self._json(500, {"error": str(exc)})
        except RuntimeError as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:
            return self._json(400, {"error": f"failed to load config: {exc}"})
        try:
            run = prompt_runs.PROMPT_MANAGER.create(
                name,
                agent,
                target,
                cloud_service,
                model,
                prompt_text,
                cwd=cwd,
                credential_env=credential_env,
                volumes=volumes,
            )
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except RuntimeError as exc:
            return self._json(500, {"error": str(exc)})
        return self._json(201, run.to_dict())

    def _handle_credentials_forget(self):
        return self._json(200, credential_cache.forget(_CREDENTIAL_CACHE))

    def _handle_input(self, session_id):
        body = self._read_body()
        if body is None:
            return self._json(413, {"error": "body too large"})
        _, code = MANAGER.write_input(session_id, body)
        if code == 404:
            return self._json(404, {"error": "unknown session"})
        if code == 410:
            return self._json(410, {"error": "session exited"})
        return self._empty(204)

    def _handle_resize(self, session_id):
        body = self._read_body()
        try:
            payload = json.loads(body or b"{}")
            cols, rows = int(payload["cols"]), int(payload["rows"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return self._json(400, {"error": "expected JSON {cols, rows}"})
        if not (2 <= cols <= 500 and 2 <= rows <= 200):
            return self._json(400, {"error": "cols must be 2..500, rows 2..200"})
        code = MANAGER.resize(session_id, cols, rows)
        if code == 404:
            return self._json(404, {"error": "unknown session"})
        if code == 410:
            return self._json(410, {"error": "session exited"})
        return self._empty(204)

    def _handle_events(self, session_id):
        import queue as queue_mod

        session = MANAGER.get(session_id)
        if session is None:
            return self._json(404, {"error": "unknown session"})

        q = queue_mod.Queue(maxsize=256)
        buffered = MANAGER.subscribe(session, q)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def send(event, data):
            self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode())
            self.wfile.flush()

        try:
            for chunk in buffered:
                send("output", json.dumps({"data": chunk}))
            last_keepalive = time.time()
            while True:
                try:
                    item = q.get(timeout=1.0)
                except queue_mod.Empty:
                    item = "__keepalive__"
                if item is None:
                    break
                if item == "__keepalive__":
                    if time.time() - last_keepalive >= KEEPALIVE_SECONDS:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        last_keepalive = time.time()
                    continue
                event, data = item
                send(event, data)
                if event == "exit":
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            MANAGER.unsubscribe(session, q)

    def _handle_prompt_events(self, run_id):
        import queue as queue_mod

        run = prompt_runs.PROMPT_MANAGER.get(run_id)
        if run is None:
            return self._json(404, {"error": "unknown prompt run"})

        q = queue_mod.Queue(maxsize=256)
        buffered = prompt_runs.PROMPT_MANAGER.subscribe(run, q)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def send(event, data):
            self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode())
            self.wfile.flush()

        try:
            for chunk in buffered:
                send("output", json.dumps({"data": chunk}))
            last_keepalive = time.time()
            while True:
                try:
                    item = q.get(timeout=1.0)
                except queue_mod.Empty:
                    item = "__keepalive__"
                if item is None:
                    break
                if item == "__keepalive__":
                    if time.time() - last_keepalive >= KEEPALIVE_SECONDS:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        last_keepalive = time.time()
                    continue
                event, data = item
                send(event, data)
                if event == "exit":
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            prompt_runs.PROMPT_MANAGER.unsubscribe(run, q)

    def _static(self, rel):
        import posixpath

        rel = rel.lstrip("/")
        normalized = posixpath.normpath(rel)
        if normalized.startswith("..") or os.path.isabs(normalized):
            return self._not_found()
        target = (STATIC_DIR / normalized).resolve()
        try:
            target.relative_to(STATIC_DIR.resolve())
        except ValueError:
            return self._not_found()
        if not target.is_file():
            return self._not_found()
        body = target.read_bytes()
        ctype = CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _empty(self, code):
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()


def server_pid_path(port: int) -> str:
    """Return path to the server PID file for the given port."""
    return os.path.join(utils.get_pid_dir(), f"server-{port}.pid")


def server_state_path(port: int) -> str:
    """Return path to the server state file for the given port."""
    return os.path.join(utils.get_pid_dir(), f"server-{port}.state")


def server_log_path(port: int) -> str:
    """Return path to the server log file for the given port."""
    return os.path.join(utils.get_pid_dir(), f"server-{port}.log")


def server_token_path(port: int) -> str:
    """Return path to the per-port auth token file for the GUI server."""
    return os.path.join(utils.get_pid_dir(), f"server-{port}.token")


def _write_server_token(port: int) -> str:
    """Write a fresh owner-only token file; the file's permissions are the trust boundary."""
    token = secrets.token_urlsafe(32)
    path = server_token_path(port)
    with open(path, "w", encoding="utf-8") as token_file:
        token_file.write(token)
    os.chmod(path, 0o600)
    return token


def _read_server_token(port: int) -> str | None:
    """Return the token a client must present for mutating requests, if readable."""
    try:
        with open(server_token_path(port), encoding="utf-8") as token_file:
            token = token_file.read().strip()
    except OSError:
        return None
    return token or None


def _write_server_files(port: int, pid: int) -> None:
    """Write the server pid, state, and token files (state and token are owner-only)."""
    pid_path = server_pid_path(port)
    state_path = server_state_path(port)
    utils.write_pid(pid_path, pid)
    utils.save_yaml(
        state_path,
        {
            "port": port,
            "pid": pid,
            "url": _server_url(port),
            "startup_dir": os.getcwd(),
            "started_at": time.time(),
        },
    )
    os.chmod(state_path, 0o600)
    _write_server_token(port)


def is_server_running(port: int) -> bool:
    """Return whether the GUI server on `port` has a live PID."""
    pid = utils.read_pid(server_pid_path(port))
    if pid is None:
        return False
    return utils.is_process_running(pid)


def _get_running_instances() -> list[int]:
    """Return sorted ports of running server instances."""
    pid_dir = utils.get_pid_dir()
    running_ports: list[int] = []
    if not os.path.isdir(pid_dir):
        return running_ports
    for filename in os.listdir(pid_dir):
        if not (filename.startswith("server-") and filename.endswith(".pid")):
            continue
        try:
            port = int(filename[len("server-") : -len(".pid")])
        except ValueError:
            continue
        if is_server_running(port):
            running_ports.append(port)
    return sorted(running_ports)


def _validate_port(port, source: str) -> int:
    """Validate a port from CLI or config; exit with a message on failure."""
    if isinstance(port, bool) or not isinstance(port, int):
        utils.error(f"server.port must be an integer 1024-65535, got {port!r} (from {source})")
        sys.exit(1)
    if not 1024 <= port <= 65535:
        utils.error(f"server.port must be 1024-65535, got {port} (from {source})")
        sys.exit(1)
    return port


def _server_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/"


def _reset_stale_workspaces() -> None:
    """Discard persisted workspaces when the server starts.

    Sessions are held in memory and are lost when the GUI server stops, so
    persisted workspaces must not carry over from one session run to the
    next either. Every start discards the registry; the next access
    re-creates only the default workspace.
    """
    try:
        workspaces.reset_workspaces()
    except OSError as exc:
        utils.error(f"failed to reset workspaces: {exc}")
        sys.exit(1)


def cmd_server_start(port: int | None = None) -> None:
    """Start the Arkai GUI server in the background."""
    cfg = arkai_config.load_config()
    if not arkai_config.get_config_value(cfg, "server.enabled", True):
        utils.error("server.enabled is false; set server.enabled: true to start the Arkai GUI")
        sys.exit(1)

    if port is None:
        port = arkai_config.get_config_value(cfg, "server.port", 8765)
        port = _validate_port(port, "server.port in config")
    else:
        port = _validate_port(port, "--port")

    if is_server_running(port):
        pid = utils.read_pid(server_pid_path(port))
        print(f"server already running on port {port} (PID {pid})")
        return

    _reset_stale_workspaces()

    log_path = server_log_path(port)
    os.makedirs(utils.get_pid_dir(), exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "arkai.server",
        "--port",
        str(port),
    ]
    try:
        log_file = open(log_path, "a")
    except OSError as e:
        utils.error(f"failed to open log file {log_path}: {e}")
        sys.exit(1)
    try:
        os.chmod(log_path, 0o600)
    except OSError as e:
        log_file.close()
        utils.error(f"failed to protect log file {log_path}: {e}")
        sys.exit(1)
    try:
        proc = subprocess.Popen(
            cmd,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd(),
        )
    except OSError as e:
        utils.error(f"failed to start server: {' '.join(cmd)}: {e}")
        sys.exit(1)
    finally:
        log_file.close()

    pid_path = server_pid_path(port)
    state_path = server_state_path(port)
    try:
        _write_server_files(port, proc.pid)
    except Exception as e:
        try:
            proc.kill()
        except Exception:
            pass
        for path in (pid_path, state_path, server_token_path(port)):
            if os.path.exists(path):
                os.remove(path)
        utils.error(f"failed to write server state for port {port}: {e}")
        sys.exit(1)

    time.sleep(0.5)
    if proc.poll() is not None or not is_server_running(port):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except Exception:
                pass
        utils.wait_for_process_stop(proc.pid, timeout_secs=2.0)
        for path in (pid_path, state_path, server_token_path(port)):
            if os.path.exists(path):
                os.remove(path)
        utils.error(f"server failed to start; see {log_path}")
        sys.exit(1)

    print(f"Arkai GUI: {_server_url(port)}")


def cmd_server_stop(port: int | None = None) -> None:
    """Stop the GUI server on a specific port or the only running instance."""
    if port is None:
        running = _get_running_instances()
        if not running:
            print("server not running")
            return
        if len(running) > 1:
            utils.error(
                f"multiple instances running on ports: {', '.join(map(str, running))}. "
                "Specify --port to select which one to stop"
            )
            sys.exit(1)
        port = running[0]

    pid_path = server_pid_path(port)
    state_path = server_state_path(port)
    token_path = server_token_path(port)
    pid = utils.read_pid(pid_path)

    if pid is None or not utils.is_process_running(pid):
        for path in (pid_path, state_path, token_path):
            if os.path.exists(path):
                os.remove(path)
        print(f"server not running on port {port}")
        return

    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    if not utils.wait_for_process_stop(pid, timeout_secs=5.0):
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if not utils.wait_for_process_stop(pid, timeout_secs=5.0):
            utils.error(
                f"server (PID {pid}) did not stop after SIGKILL; PID and state files preserved"
            )
            sys.exit(1)

    for path in (pid_path, state_path, token_path):
        if os.path.exists(path):
            os.remove(path)
    print("arkai server stopped")


class DirectoryPickerUnavailable(RuntimeError):
    """Raised when the native directory picker is unavailable."""


_PICKER_TIMEOUT_SECONDS = 120


def _run_picker_command(cmd: list[str]) -> tuple[int, str, str]:
    """Run a native picker command and return (returncode, stdout, stderr)."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_PICKER_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("directory dialog timed out") from exc
    except OSError as exc:
        raise DirectoryPickerUnavailable(f"failed to run {cmd[0]}: {exc}") from exc
    return proc.returncode, proc.stdout, proc.stderr


def _picker_command(kind: str = "directory") -> list[str]:
    """Return the native picker command for this platform.

    kind is "directory" (pick a folder) or "file" (pick a single file).
    """
    if kind == "directory":
        prompt = "Select project directory"
    elif kind == "file":
        prompt = "Select a file to mount"
    else:
        raise ValueError(f"unknown picker kind: {kind!r}")

    if sys.platform == "darwin":
        chooser = "choose folder" if kind == "directory" else "choose file"
        return [
            "osascript",
            "-e",
            f'POSIX path of ({chooser} with prompt "{prompt}")',
        ]
    if sys.platform == "win32":
        if kind == "directory":
            body = (
                "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                f"$d.Description = '{prompt}'; "
                "if ($d.ShowDialog() -eq 'OK') { Write-Output $d.SelectedPath } else { exit 3 }"
            )
        else:
            body = (
                "$d = New-Object System.Windows.Forms.OpenFileDialog; "
                f"$d.Title = '{prompt}'; "
                "if ($d.ShowDialog() -eq 'OK') { Write-Output $d.FileName } else { exit 3 }"
            )
        script = f"Add-Type -AssemblyName System.Windows.Forms; {body}"
        for candidate in ("pwsh", "powershell"):
            executable = shutil.which(candidate)
            if executable:
                return [executable, "-NoProfile", "-NonInteractive", "-Command", script]
        raise DirectoryPickerUnavailable("neither pwsh nor powershell is available")

    zenity = shutil.which("zenity")
    if zenity:
        cmd = [zenity, "--file-selection", f"--title={prompt}"]
        if kind == "directory":
            cmd.insert(1, "--directory")
        return cmd
    kdialog = shutil.which("kdialog")
    if kdialog:
        if kind == "directory":
            return [kdialog, "--getexistingdirectory", "", prompt]
        return [kdialog, "--getopenfilename", "", prompt]
    raise DirectoryPickerUnavailable("no native picker available (need zenity or kdialog)")


def _pick_path(kind: str) -> str | None:
    """Open a native picker dialog and return the selected path.

    kind is "directory" or "file". Returns None when the user cancels.
    Raises DirectoryPickerUnavailable when no picker is available, and
    RuntimeError when the picker fails.
    """
    cmd = _picker_command(kind)
    returncode, stdout, stderr = _run_picker_command(cmd)
    if returncode != 0:
        error = stderr.strip().lower()
        # Empty stderr or an explicit cancel message means the user dismissed it.
        if (returncode in (1, 3) and not error) or "cancel" in error or "canceled" in error:
            return None
        noun = "directory" if kind == "directory" else "file"
        raise RuntimeError(stderr.strip() or f"{noun} picker exited with status {returncode}")

    path = stdout.strip()
    if not path:
        return None
    path = os.path.normpath(path)
    if kind == "directory":
        if not os.path.isdir(path):
            raise RuntimeError(f"selected path is not a directory: {path}")
    elif not os.path.isfile(path):
        raise RuntimeError(f"selected path is not a file: {path}")
    return path


def pick_directory() -> str | None:
    """Open a native directory dialog and return the selected path.

    Returns None when the user cancels. Raises DirectoryPickerUnavailable when
    no picker is available, and RuntimeError when the picker fails.
    """
    return _pick_path("directory")


def pick_file() -> str | None:
    """Open a native file dialog and return the selected path.

    Returns None when the user cancels. Raises DirectoryPickerUnavailable when
    no picker is available, and RuntimeError when the picker fails.
    """
    return _pick_path("file")


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


_CORE_GRAPHICS = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_CORE_FOUNDATION = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"


def _darwin_cg():
    cg = ctypes.CDLL(_CORE_GRAPHICS)
    cg.CGWarpMouseCursorPosition.restype = ctypes.c_int32
    cg.CGWarpMouseCursorPosition.argtypes = [_CGPoint]
    cg.CGAssociateMouseAndMouseCursorPosition.restype = ctypes.c_int32
    cg.CGAssociateMouseAndMouseCursorPosition.argtypes = [ctypes.c_int32]
    cg.CGEventCreate.restype = ctypes.c_void_p
    cg.CGEventCreate.argtypes = [ctypes.c_void_p]
    cg.CGEventGetLocation.restype = _CGPoint
    cg.CGEventGetLocation.argtypes = [ctypes.c_void_p]
    return cg


def _darwin_cf():
    cf = ctypes.CDLL(_CORE_FOUNDATION)
    cf.CFRelease.restype = None
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    return cf


def _linux_x11():
    x11 = ctypes.CDLL("libX11.so.6")
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XDefaultScreen.restype = ctypes.c_int
    x11.XDefaultScreen.argtypes = [ctypes.c_void_p]
    x11.XRootWindow.restype = ctypes.c_ulong
    x11.XRootWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XWarpPointer.restype = ctypes.c_int
    x11.XWarpPointer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_int,
    ]
    x11.XQueryPointer.restype = ctypes.c_int
    x11.XQueryPointer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint),
    ]
    x11.XFlush.restype = ctypes.c_int
    x11.XFlush.argtypes = [ctypes.c_void_p]
    x11.XCloseDisplay.restype = ctypes.c_int
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    return x11


def _pointer_position() -> tuple[float, float]:
    """Return the current OS pointer position in global screen coordinates. Raises RuntimeError."""
    try:
        if sys.platform == "darwin":
            cg = _darwin_cg()
            cf = _darwin_cf()
            ev = cg.CGEventCreate(None)
            if not ev:
                raise RuntimeError("CGEventCreate failed")
            try:
                loc = cg.CGEventGetLocation(ev)
                return (loc.x, loc.y)
            finally:
                cf.CFRelease(ev)
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            user32.GetCursorPos.restype = ctypes.c_int
            user32.GetCursorPos.argtypes = [ctypes.POINTER(_POINT)]
            pt = _POINT()
            if user32.GetCursorPos(ctypes.byref(pt)) == 0:
                raise RuntimeError("GetCursorPos failed")
            return (float(pt.x), float(pt.y))
        if sys.platform.startswith("linux"):
            x11 = _linux_x11()
            dpy = x11.XOpenDisplay(None)
            if not dpy:
                raise RuntimeError("no X11 display")
            try:
                root = x11.XRootWindow(dpy, x11.XDefaultScreen(dpy))
                root_ret = ctypes.c_ulong(0)
                child_ret = ctypes.c_ulong(0)
                root_x, root_y = ctypes.c_int(0), ctypes.c_int(0)
                win_x, win_y = ctypes.c_int(0), ctypes.c_int(0)
                mask = ctypes.c_uint(0)
                ok = x11.XQueryPointer(
                    dpy,
                    root,
                    ctypes.byref(root_ret),
                    ctypes.byref(child_ret),
                    ctypes.byref(root_x),
                    ctypes.byref(root_y),
                    ctypes.byref(win_x),
                    ctypes.byref(win_y),
                    ctypes.byref(mask),
                )
                if not ok:
                    raise RuntimeError("XQueryPointer failed (not on an X11 root window)")
                return (float(root_x.value), float(root_y.value))
            finally:
                x11.XCloseDisplay(dpy)
        raise RuntimeError(f"unsupported platform: {sys.platform}")
    except OSError as exc:
        raise RuntimeError(str(exc)) from exc


def _warp_pointer(x: float, y: float) -> None:
    """Move the OS pointer to absolute screen coordinates (x, y). Raises RuntimeError."""
    try:
        if sys.platform == "darwin":
            cg = _darwin_cg()
            if cg.CGWarpMouseCursorPosition(_CGPoint(x, y)) != 0:
                raise RuntimeError("CGWarpMouseCursorPosition failed")
            if cg.CGAssociateMouseAndMouseCursorPosition(ctypes.c_int32(1)) != 0:
                raise RuntimeError("CGAssociateMouseAndMouseCursorPosition failed")
            return
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            if user32.SetCursorPos(int(x), int(y)) == 0:
                raise RuntimeError("SetCursorPos failed")
            return
        if sys.platform.startswith("linux"):
            x11 = _linux_x11()
            dpy = x11.XOpenDisplay(None)
            if not dpy:
                raise RuntimeError("no X11 display")
            try:
                screen = x11.XDefaultScreen(dpy)
                root = x11.XRootWindow(dpy, screen)
                x11.XWarpPointer(dpy, 0, root, 0, 0, 0, 0, int(x), int(y))
                x11.XFlush(dpy)
            finally:
                x11.XCloseDisplay(dpy)
            return
        raise RuntimeError(f"unsupported platform: {sys.platform}")
    except OSError as exc:
        raise RuntimeError(str(exc)) from exc


_MAX_DELTA = 20000.0


def _finite_number(label: str, value: object) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number, not a boolean")
    if not isinstance(value, (int, float, str)):
        raise ValueError(f"{label} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be a number: {exc}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def warp_mouse_pointer(dx: object, dy: object, scale: object = 1.0) -> None:
    """Warp the pointer by a delta in CSS pixels, relative to its current position.

    `dx`/`dy` are plain CSS-pixel offsets, so they apply identically on every
    platform (win32 multiplies by `scale`, as its API wants device pixels).
    Translation is platform- and browser-convention-free. Raises ValueError for
    bad input, RuntimeError if the current position cannot be read or the warp fails.
    """
    fdx = _finite_number("dx", dx)
    fdy = _finite_number("dy", dy)
    fscale = _finite_number("scale", scale)
    if abs(fdx) > _MAX_DELTA or abs(fdy) > _MAX_DELTA:
        raise ValueError("dx and dy must be within ±20000")
    if not 0.25 <= fscale <= 8.0:
        raise ValueError("scale must be between 0.25 and 8.0")
    cur_x, cur_y = _pointer_position()
    if sys.platform == "win32":
        target = (round(cur_x + fdx * fscale), round(cur_y + fdy * fscale))
    else:
        target = (cur_x + fdx, cur_y + fdy)
    _warp_pointer(target[0], target[1])


def format_running(port: int) -> str:
    """Format a one-line status for a running server on `port`."""
    pid = utils.read_pid(server_pid_path(port))
    return f"✓ Server: running (port {port}, PID {pid}), URL {_server_url(port)}"


def cmd_server_status(port: int | None = None) -> None:
    """Show status of the GUI server on a specific port or all instances."""
    if port is not None:
        if is_server_running(port):
            print(format_running(port))
        else:
            print(f"✗ Server: stopped (port {port})")
        return

    running = _get_running_instances()
    if not running:
        print("✗ Server: stopped")
        return
    for p in running:
        print(format_running(p))


def exec_cmd(args: argparse.Namespace) -> None:
    """Select 'server' subcommand to execute."""
    match args.server_cmd:
        case "start":
            cmd_server_start(args.port)
        case "stop":
            cmd_server_stop(args.port)
        case "status":
            cmd_server_status(args.port)


def ingest_cli_options(subparsers: argparse._SubParsersAction) -> None:
    """Create command subparser.

    Args:
        subparsers: The argparse subparsers collection to add the command to
    """
    server_parser = subparsers.add_parser(
        "server", help="Manage the Arkai GUI browser session server"
    )
    server_subparsers = server_parser.add_subparsers(dest="server_cmd", required=True)

    start_parser = server_subparsers.add_parser(
        "start", help="Start the Arkai GUI server in the background"
    )
    start_parser.add_argument(
        "--port", type=int, help="Port to bind (default: server.port in config or 8765)"
    )

    stop_parser = server_subparsers.add_parser("stop", help="Stop the Arkai GUI server")
    stop_parser.add_argument(
        "--port", type=int, help="Port of instance to stop (or the only running instance)"
    )

    status_parser = server_subparsers.add_parser("status", help="Show Arkai GUI server status")
    status_parser.add_argument(
        "--port", type=int, help="Port to show status for (or all running instances)"
    )


def _serve(port: int) -> int:
    """Run the HTTP server until SIGTERM/SIGINT, then tear down sessions."""
    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    # Direct `python -m arkai.server` runs reach here without going through
    # `arkai server start`; resetting on boot covers every entry point.
    _reset_stale_workspaces()
    # Fresh token on every boot: a restart invalidates anything a previous
    # run may have leaked, and the CLI/browser read the file again anyway.
    _write_server_token(port)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    serve_thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.25},
        daemon=True,
        name="arkai-gui-http",
    )
    serve_thread.start()
    try:
        stop_event.wait()
    finally:
        try:
            MANAGER.close_all()
            prompt_runs.PROMPT_MANAGER.close_all()
        finally:
            server.shutdown()
            server.server_close()
            serve_thread.join(timeout=2.0)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Arkai GUI server (local only)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    print(f"Arkai GUI: {_server_url(args.port)}", flush=True)
    sys.exit(_serve(args.port))


if __name__ == "__main__":
    main()
