#!/usr/bin/env python3
"""Background `arkai agent prompt` runs for the GUI.

Spawns `arkai agent prompt` as a plain subprocess (no PTY) and streams its
combined stdout+stderr to subscribers. Runs live in memory only: toolbar
buttons disappear on server restart (same as session tiles).
"""

import codecs
import collections
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field

from arkai import config as arkai_config
from arkai import utils

PROMPT_TARGETS = ("default", "local", "cloud")
ALLOWED_CLOUD_SERVICES = arkai_config.CLOUD_SERVICES

MAX_BUFFER_BYTES = 1024 * 1024  # 1 MiB per buffer (output / stdout / stderr)
MAX_PROMPT_BYTES = 128 * 1024  # 128 KiB prompt limit
MAX_NAME_CHARS = 80
BUFFER_MAX_CHUNKS = 2000
CLOSE_TIMEOUT_SECONDS = 3

_TRUNCATION_MARKER = "\n[output truncated]\n"


class _CappedBuffer:
    """Append-only text buffer with a byte cap; appends a marker once when full."""

    def __init__(self, limit=MAX_BUFFER_BYTES):
        self.limit = limit
        self.text = ""
        self.size = 0
        self.truncated = False

    def append(self, chunk):
        if self.size >= self.limit:
            return ""
        remaining = self.limit - self.size
        piece = chunk[:remaining]
        self.text += piece
        self.size += len(piece)
        if self.size >= self.limit and not self.truncated:
            self.text += _TRUNCATION_MARKER
            self.truncated = True
        return piece


def build_prompt_command(agent, target, cloud_service, model, prompt, volumes=None):
    arkai_bin = shutil.which("arkai")
    if arkai_bin:
        cmd = [arkai_bin, "agent", "prompt", "--agent", agent]
    else:
        cmd = [sys.executable, "-m", "arkai", "agent", "prompt", "--agent", agent]
    if target == "local":
        cmd.append("--local")
    elif target == "cloud":
        cmd += ["--cloud", cloud_service]
    if model:
        cmd += ["--model", model]
    for volume in volumes or []:
        cmd += ["--volume", volume]
    cmd.append(prompt)
    return cmd


@dataclass
class PromptRun:
    id: str
    name: str
    agent: str
    target: str
    cloud_service: str | None
    model: str | None
    prompt: str
    cwd: str | None = None
    volumes: list | None = None
    status: str = "running"  # running | done | error | closed
    created_at: float = field(default_factory=time.time)
    exit_code: int | None = None
    process: object | None = None
    subscribers: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    buffer: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=BUFFER_MAX_CHUNKS)
    )
    _finalized: bool = False
    _output: _CappedBuffer = field(default_factory=_CappedBuffer)
    _stdout: _CappedBuffer = field(default_factory=_CappedBuffer)
    _stderr: _CappedBuffer = field(default_factory=_CappedBuffer)

    @property
    def output(self):
        return self._output.text

    @property
    def stdout(self):
        return self._stdout.text

    @property
    def stderr(self):
        return self._stderr.text

    def append_output(self, text, stream):
        with self.lock:
            piece = self._output.append(text)
            if stream == "stdout":
                self._stdout.append(text)
            else:
                self._stderr.append(text)
            if piece:
                self.buffer.append(piece)
            subscribers = list(self.subscribers)
        if piece:
            payload = json.dumps({"data": piece})
            for q in subscribers:
                try:
                    # Bounded: drop output for lagging clients rather than OOM.
                    q.put_nowait(("output", payload))
                except Exception:
                    pass

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "agent": self.agent,
            "target": self.target,
            "cloud_service": self.cloud_service,
            "model": self.model,
            "status": self.status,
            "created_at": self.created_at,
            "exit_code": self.exit_code,
            "cwd": self.cwd,
            "volumes": self.volumes,
        }

    def detail_dict(self):
        d = self.to_dict()
        d["output"] = self.output
        d["answer"] = self.stdout.rstrip("\n") if self.status != "running" else ""
        if self.status == "error":
            d["error"] = self.stderr.strip() or (
                f"arkai agent prompt exited with status {self.exit_code}"
            )
        else:
            d["error"] = ""
        return d


class PromptRunManager:
    def __init__(self):
        self.runs = {}
        self.lock = threading.Lock()

    def get(self, run_id):
        with self.lock:
            return self.runs.get(run_id)

    def list(self):
        with self.lock:
            return [r.to_dict() for r in self.runs.values()]

    def create(
        self,
        name,
        agent,
        target,
        cloud_service,
        model,
        prompt,
        cwd=None,
        credential_env=None,
        volumes=None,
    ):
        if cwd is not None:
            cwd = os.fspath(cwd)
            if not os.path.isdir(cwd):
                raise ValueError(f"cwd is not a directory: {cwd}")
        volumes = utils.clean_volumes(volumes)
        if credential_env is not None:
            credential_env = dict(credential_env)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt is required")
        if len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
            raise ValueError("prompt is too large (max 128 KiB)")
        if agent not in arkai_config.VALID_AGENTS:
            raise ValueError(
                f"agent must be one of {sorted(arkai_config.VALID_AGENTS)}, got {agent!r}"
            )
        if target not in PROMPT_TARGETS:
            raise ValueError(f"target must be one of {', '.join(PROMPT_TARGETS)}")
        if target == "cloud":
            if cloud_service not in ALLOWED_CLOUD_SERVICES:
                raise ValueError(
                    f"cloud_service must be one of {', '.join(ALLOWED_CLOUD_SERVICES)}"
                )
        else:
            cloud_service = None
        name = (name or "").strip()
        if len(name) > MAX_NAME_CHARS:
            raise ValueError(f"name must be at most {MAX_NAME_CHARS} characters")
        model = (model or "").strip() or None

        cmd = build_prompt_command(agent, target, cloud_service, model, prompt, volumes)
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd or "/tmp",
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "ARKAI_GUI": "1", **(credential_env or {})},
                start_new_session=True,
            )
        except OSError as exc:
            raise RuntimeError(f"failed to start arkai agent prompt: {exc}") from None

        run = PromptRun(
            id=uuid.uuid4().hex,
            name=name,
            agent=agent,
            target=target,
            cloud_service=cloud_service,
            model=model,
            cwd=cwd,
            volumes=volumes,
            prompt=prompt,
            process=proc,
        )
        with self.lock:
            self.runs[run.id] = run
        threading.Thread(
            target=self._read_loop,
            args=(run, proc),
            daemon=True,
            name=f"arkai-prompt-{run.id[:8]}",
        ).start()
        return run

    def _pipe_reader(self, run, stream, pipe):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while True:
                chunk = pipe.read(65536)
                if not chunk:
                    break
                text = decoder.decode(chunk)
                if text:
                    run.append_output(text, stream)
            tail = decoder.decode(b"", final=True)
            if tail:
                run.append_output(tail, stream)
        except (OSError, ValueError):
            pass

    def _read_loop(self, run, proc):
        threads = []
        for stream, pipe in (("stdout", proc.stdout), ("stderr", proc.stderr)):
            if pipe is None:
                continue
            t = threading.Thread(
                target=self._pipe_reader,
                args=(run, stream, pipe),
                daemon=True,
                name=f"arkai-prompt-{run.id[:8]}-{stream}",
            )
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        try:
            code = proc.wait()
        except Exception:
            code = proc.returncode if proc.returncode is not None else -1
        self._finalize(run, code)

    def _finalize(self, run, exit_code):
        """Single finalizer: sets final state, notifies subscribers.

        Both the reader loop and close() may reach here; only the first wins.
        """
        with run.lock:
            if run._finalized:
                return
            run._finalized = True
            if run.status == "running":
                run.status = "done" if exit_code == 0 else "error"
            run.exit_code = exit_code
            subscribers = list(run.subscribers)
            run.subscribers.clear()
        for q in subscribers:
            try:
                q.put_nowait(("exit", json.dumps({"code": exit_code})))
            except Exception:
                pass
            try:
                q.put_nowait(None)
            except Exception:
                pass

    def subscribe(self, run, queue):
        with run.lock:
            buffered = list(run.buffer)
            if run.status != "running":
                queue.put(("exit", json.dumps({"code": run.exit_code})))
                queue.put(None)
                return buffered
            run.subscribers.append(queue)
            return buffered

    def unsubscribe(self, run, queue):
        with run.lock:
            try:
                run.subscribers.remove(queue)
            except ValueError:
                pass

    def close(self, run_id):
        with self.lock:
            run = self.runs.get(run_id)
        if run is None:
            return 404
        if run.status == "running":
            with run.lock:
                if run.status == "running":
                    run.status = "closed"
            proc = run.process
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError, AttributeError):
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=CLOSE_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError, AttributeError):
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
                except Exception:
                    pass
            code = proc.returncode if proc is not None else None
            self._finalize(run, code if code is not None else -signal.SIGTERM)
        with self.lock:
            self.runs.pop(run_id, None)
        return 204

    def close_all(self):
        """Terminate every run's process group, then finalize."""
        with self.lock:
            run_ids = list(self.runs)
        for run_id in run_ids:
            try:
                self.close(run_id)
            except Exception:
                pass


PROMPT_MANAGER = PromptRunManager()
