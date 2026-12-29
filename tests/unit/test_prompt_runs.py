"""Unit tests for the background prompt runner (arkai/prompt_runs.py)."""

import io
import json
import signal
import threading
import time

import pytest

import arkai.prompt_runs as prompt_runs


class FakePipe:
    """io.BytesIO-backed pipe; read() yields scripted bytes then EOF."""

    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def read(self, n=-1):
        if n is None or n < 0:
            return self._buf.read()
        return self._buf.read(n)


class FakePopen:
    """Scripted subprocess stand-in.

    Class attribute `script` is a dict with keys stdout/stderr (bytes) and
    exit_code (int), plus optional `block_until_killed` (bool).
    """

    script: dict = {"stdout": b"", "stderr": b"", "exit_code": 0, "block_until_killed": False}
    instances = []

    def __init__(self, cmd, **kwargs):
        script = type(self).script
        self.cmd = list(cmd)
        self.kwargs = kwargs
        self.pid = 4321 + len(type(self).instances)
        self.stdout = FakePipe(script.get("stdout", b""))
        self.stderr = FakePipe(script.get("stderr", b""))
        self._exit_code = script.get("exit_code", 0)
        self._block = script.get("block_until_killed", False)
        self._returncode = None
        self.killed = threading.Event()
        type(self).instances.append(self)

    def wait(self, timeout=None):
        if self._block and not self.killed.is_set():
            # Simulate a run that never finishes until terminated.
            if timeout is not None:
                self.killed.wait(timeout)
                if not self.killed.is_set():
                    import subprocess as _sp

                    raise _sp.TimeoutExpired(self.cmd, timeout)
            else:
                self.killed.wait()
            self._returncode = -signal.SIGTERM
            return self._returncode
        self._returncode = self._exit_code
        return self._returncode

    @property
    def returncode(self):
        return self._returncode

    # close() uses these when killpg fails; harmless no-ops for the fake.
    def terminate(self):
        self.killed.set()

    def kill(self):
        self.killed.set()


@pytest.fixture
def fake_popen(monkeypatch):
    FakePopen.instances = []
    FakePopen.script = {"stdout": b"", "stderr": b"", "exit_code": 0, "block_until_killed": False}
    monkeypatch.setattr(prompt_runs.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(prompt_runs.shutil, "which", lambda name: "/usr/local/bin/arkai")
    return FakePopen


def make_manager():
    return prompt_runs.PromptRunManager()


def wait_for_status(run, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with run.lock:
            status = run.status
        if status != "running":
            return status
        time.sleep(0.01)
    raise AssertionError("run did not finish in time")


# ─────────────────────────── build_prompt_command ───────────────────────────


def test_build_prompt_command_default():
    cmd = prompt_runs.build_prompt_command("opencode", "default", None, None, "hello world")
    assert cmd[-1] == "hello world"  # prompt is one argv element
    assert cmd[cmd.index("agent") + 1] == "prompt"
    assert cmd[cmd.index("--agent") + 1] == "opencode"
    assert "--local" not in cmd
    assert "--cloud" not in cmd
    assert "--model" not in cmd


def test_build_prompt_command_default_prompt_is_single_argv_element():
    payload = '"; rm -rf ~"'
    cmd = prompt_runs.build_prompt_command("opencode", "default", None, None, payload)
    assert cmd.count(payload) == 1
    assert payload not in cmd[:-1]


def test_build_prompt_command_local_and_cloud_and_model():
    local = prompt_runs.build_prompt_command("claude", "local", None, None, "hi")
    assert "--local" in local
    assert "--cloud" not in local

    cloud = prompt_runs.build_prompt_command("codex", "cloud", "vertex", None, "hi")
    assert cloud[cloud.index("--cloud") + 1] == "vertex"
    assert "--local" not in cloud

    modeled = prompt_runs.build_prompt_command("opencode", "default", None, "my-model", "hi")
    assert modeled[modeled.index("--model") + 1] == "my-model"

    both = prompt_runs.build_prompt_command("opencode", "cloud", "openai", "gpt-x", "hi")
    assert both[both.index("--cloud") + 1] == "openai"
    assert both[both.index("--model") + 1] == "gpt-x"


def test_build_prompt_command_volumes_are_repeated_flags():
    cmd = prompt_runs.build_prompt_command(
        "opencode", "default", None, None, "hi", ["/data:ro", "~/logs"]
    )
    positions = [index for index, token in enumerate(cmd) if token == "--volume"]
    assert [cmd[index + 1] for index in positions] == ["/data:ro", "~/logs"]


def test_build_prompt_command_omits_volumes_when_empty():
    cmd = prompt_runs.build_prompt_command("opencode", "default", None, None, "hi", [])
    assert "--volume" not in cmd


def test_build_prompt_command_fallback_to_python_m_arkai(monkeypatch):
    monkeypatch.setattr(prompt_runs.shutil, "which", lambda name: None)
    import sys as _sys

    cmd = prompt_runs.build_prompt_command("opencode", "default", None, None, "hi")
    assert cmd[:3] == [_sys.executable, "-m", "arkai"]


# ─────────────────────────── validation ───────────────────────────


def test_create_rejects_empty_prompt(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="prompt is required"):
        mgr.create("", "opencode", "default", None, None, "   ")
    with pytest.raises(ValueError, match="prompt is required"):
        mgr.create("", "opencode", "default", None, None, "")


def test_create_rejects_oversized_prompt(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="too large"):
        mgr.create("", "opencode", "default", None, None, "x" * (128 * 1024 + 1))


def test_create_rejects_unknown_agent(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="agent must be one of"):
        mgr.create("", "not-an-agent", "default", None, None, "hi")


def test_create_rejects_bad_target(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="target must be one of"):
        mgr.create("", "opencode", "mars", None, None, "hi")


def test_create_rejects_cloud_without_service_or_bad_service(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="cloud_service must be one of"):
        mgr.create("", "opencode", "cloud", None, None, "hi")
    with pytest.raises(ValueError, match="cloud_service must be one of"):
        mgr.create("", "opencode", "cloud", "aws", None, "hi")


def test_create_ignores_cloud_service_for_non_cloud_target(fake_popen):
    mgr = make_manager()
    run = mgr.create("", "opencode", "local", "vertex", None, "hi")
    assert run.cloud_service is None
    wait_for_status(run)


def test_create_rejects_long_name_and_trims(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="name must be at most 80 characters"):
        mgr.create("x" * 81, "opencode", "default", None, None, "hi")
    run = mgr.create("   padded   ", "opencode", "default", None, None, "hi")
    assert run.name == "padded"
    wait_for_status(run)


def test_create_trims_model_and_blank_model_becomes_none(fake_popen):
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, "   ", "hi")
    assert run.model is None
    wait_for_status(run)


def test_create_rejects_invalid_volume(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="absolute"):
        mgr.create("", "opencode", "default", None, None, "hi", volumes=["relative/path"])


def test_create_rejects_non_list_volumes(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="list of strings"):
        mgr.create("", "opencode", "default", None, None, "hi", volumes="/data:ro")


def test_create_spawns_command_mounts_volumes(fake_popen):
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "hi", volumes=["/data:ro", "~/logs"])
    wait_for_status(run)
    cmd = fake_popen.instances[-1].cmd
    positions = [index for index, token in enumerate(cmd) if token == "--volume"]
    assert [cmd[index + 1] for index in positions] == ["/data:ro", "~/logs"]
    assert run.volumes == ["/data:ro", "~/logs"]


# ─────────────────────────── run lifecycle ───────────────────────────


def test_successful_run_collects_answer(fake_popen):
    FakePopen.script = {
        "stdout": b"answer\n",
        "stderr": b"noise\n",
        "exit_code": 0,
        "block_until_killed": False,
    }
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "prompt-text-xyz")
    assert wait_for_status(run) == "done"
    detail = run.detail_dict()
    assert detail["status"] == "done"
    assert detail["exit_code"] == 0
    assert detail["answer"] == "answer"
    assert "noise" not in detail["answer"]
    assert "answer" in detail["output"]
    assert "noise" in detail["output"]
    assert detail["error"] == ""


def test_failing_run_reports_stderr_as_error(fake_popen):
    FakePopen.script = {
        "stdout": b"",
        "stderr": b"fatal: boom\n",
        "exit_code": 1,
        "block_until_killed": False,
    }
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "prompt-text-xyz")
    assert wait_for_status(run) == "error"
    detail = run.detail_dict()
    assert detail["exit_code"] == 1
    assert detail["error"] == "fatal: boom"


def test_failing_run_without_stderr_reports_exit_status(fake_popen):
    FakePopen.script = {"stdout": b"", "stderr": b"", "exit_code": 2, "block_until_killed": False}
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "hi")
    assert wait_for_status(run) == "error"
    assert run.detail_dict()["error"] == "arkai agent prompt exited with status 2"


def test_close_finished_run_removes_it(fake_popen):
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "hi")
    wait_for_status(run)
    assert mgr.close(run.id) == 204
    assert mgr.get(run.id) is None


def test_close_running_run_terminates_and_removes(monkeypatch, fake_popen):
    FakePopen.script = {
        "stdout": b"",
        "stderr": b"",
        "exit_code": 0,
        "block_until_killed": True,
    }
    signals = []

    def fake_killpg(pid, sig):
        signals.append((pid, sig))
        for proc in FakePopen.instances:
            if proc.pid == pid:
                proc.killed.set()

    monkeypatch.setattr(prompt_runs.os, "killpg", fake_killpg)
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "hi")
    deadline = time.time() + 2.0
    while time.time() < deadline and not FakePopen.instances:
        time.sleep(0.01)
    assert mgr.close(run.id) == 204
    assert mgr.get(run.id) is None
    assert signals and all(sig == signal.SIGTERM for _, sig in signals)
    assert signal.SIGKILL not in [s for _, s in signals]


def test_subscribe_replays_buffer_and_exit(fake_popen):
    import queue as queue_mod

    FakePopen.script = {
        "stdout": b"buffered-answer\n",
        "stderr": b"",
        "exit_code": 0,
        "block_until_killed": False,
    }
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "hi")
    wait_for_status(run)

    q = queue_mod.Queue()
    replayed = mgr.subscribe(run, q)
    assert any("buffered-answer" in chunk for chunk in replayed)
    first = q.get_nowait()
    assert first[0] == "exit"
    assert json.loads(first[1]) == {"code": 0}
    assert q.get_nowait() is None
    with pytest.raises(queue_mod.Empty):
        q.get_nowait()


def test_to_dict_never_leaks_prompt(fake_popen):
    mgr = make_manager()
    secret = "prompt-text-xyz-should-not-leak"
    run = mgr.create("", "opencode", "default", None, None, secret)
    wait_for_status(run)
    for payload in (run.to_dict(), run.detail_dict()):
        assert secret not in json.dumps(payload)


def test_unknown_run_get_and_close(fake_popen):
    mgr = make_manager()
    assert mgr.get("nonexistent-id") is None
    assert mgr.close("nonexistent-id") == 404


def test_detail_dict_while_running_hides_answer_and_error(fake_popen):
    FakePopen.script = {
        "stdout": b"",
        "stderr": b"",
        "exit_code": 0,
        "block_until_killed": True,
    }
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "hi")
    deadline = time.time() + 2.0
    while time.time() < deadline and not FakePopen.instances:
        time.sleep(0.01)
    detail = run.detail_dict()
    assert detail["status"] == "running"
    assert detail["answer"] == ""
    assert detail["error"] == ""
    # cleanup: terminate the blocked fake so the reader thread can finish
    for proc in FakePopen.instances:
        proc.killed.set()
    mgr.close(run.id)


# ─────────────────────────── cwd / credential env ───────────────────────────


def test_create_uses_cwd_for_subprocess(tmp_path, fake_popen):
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "hi", cwd=str(tmp_path))
    wait_for_status(run)
    assert FakePopen.instances[0].kwargs["cwd"] == str(tmp_path)
    assert run.cwd == str(tmp_path)
    assert run.to_dict()["cwd"] == str(tmp_path)


def test_create_defaults_to_tmp_cwd(fake_popen):
    mgr = make_manager()
    run = mgr.create("", "opencode", "default", None, None, "hi")
    wait_for_status(run)
    assert FakePopen.instances[0].kwargs["cwd"] == "/tmp"
    assert run.cwd is None
    assert run.to_dict()["cwd"] is None


def test_create_rejects_missing_cwd(fake_popen):
    mgr = make_manager()
    with pytest.raises(ValueError, match="cwd is not a directory"):
        mgr.create("", "opencode", "default", None, None, "hi", cwd="/definitely/not/here-arkai")


def test_create_injects_credential_env(fake_popen, monkeypatch):
    monkeypatch.delenv("ARKAI_TEST_INJECTED_KEY", raising=False)
    mgr = make_manager()
    run = mgr.create(
        "",
        "opencode",
        "cloud",
        "custom",
        None,
        "hi",
        credential_env={"ARKAI_TEST_INJECTED_KEY": "secret-value"},
    )
    wait_for_status(run)
    env = FakePopen.instances[0].kwargs["env"]
    assert env["ARKAI_TEST_INJECTED_KEY"] == "secret-value"
    assert env["ARKAI_GUI"] == "1"
