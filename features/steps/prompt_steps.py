"""Steps for the GUI "New prompt" background runs."""

import io
import json
import signal
import time
from unittest.mock import patch

from behave import given, then, when

import arkai.prompt_runs as prompt_runs


class FakePipe:
    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def read(self, n=-1):
        if n is None or n < 0:
            return self._buf.read()
        return self._buf.read(n)


def _script_from_context(context):
    return getattr(
        context,
        "prompt_script",
        {"stdout": b"", "stderr": b"", "exit_code": 0, "block_until_killed": False},
    )


def _make_fake_popen(context):
    script = _script_from_context(context)
    context.spawned_commands = []
    context.killpg_signals = []

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            self.cmd = list(cmd)
            context.spawned_cwds = getattr(context, "spawned_cwds", []) + [kwargs.get("cwd")]
            context.spawned_envs = getattr(context, "spawned_envs", []) + [kwargs.get("env") or {}]
            self.pid = 5000 + len(context.spawned_commands)
            self.stdout = FakePipe(script.get("stdout", b""))
            self.stderr = FakePipe(script.get("stderr", b""))
            self._exit_code = script.get("exit_code", 0)
            self._block = script.get("block_until_killed", False)
            self._returncode = None
            self.killed = __import__("threading").Event()
            context.spawned_commands.append(self.cmd)

        def wait(self, timeout=None):
            if self._block and not self.killed.is_set():
                import subprocess as _sp

                if timeout is not None:
                    self.killed.wait(timeout)
                    if not self.killed.is_set():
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

        def terminate(self):
            self.killed.set()

        def kill(self):
            self.killed.set()

    return FakePopen


def _make_fake_killpg(context):
    def fake_killpg(pid, sig):
        context.killpg_signals.append((pid, sig))

        class _P:
            pass

        # Mark every instance killed so blocked wait() returns.
        for proc in getattr(context, "_prompt_procs", []):
            if proc.pid == pid:
                proc.killed.set()

    return fake_killpg


def _wait_for_run(context, timeout=5.0):
    run = context.prompt_run
    deadline = time.time() + timeout
    while time.time() < deadline:
        with run.lock:
            status = run.status
        if status != "running":
            return status
        time.sleep(0.01)
    raise AssertionError("prompt run did not finish in time")


def _create(
    context,
    prompt,
    agent="opencode",
    name="",
    target="default",
    cloud_service=None,
    model=None,
    cwd=None,
    credential_env=None,
    volumes=None,
):
    FakePopen = _make_fake_popen(context)
    # Track live processes for the killpg fake.
    original_init = FakePopen.__init__

    def tracking_init(self, cmd, **kwargs):
        original_init(self, cmd, **kwargs)
        context._prompt_procs = getattr(context, "_prompt_procs", []) + [self]

    FakePopen.__init__ = tracking_init

    manager = prompt_runs.PromptRunManager()
    context.prompt_manager = manager
    with (
        patch.object(prompt_runs.subprocess, "Popen", FakePopen),
        patch.object(prompt_runs.shutil, "which", lambda name: "/usr/local/bin/arkai"),
        patch.object(prompt_runs.os, "killpg", _make_fake_killpg(context)),
    ):
        context.prompt_creation_error = None
        try:
            context.prompt_run = manager.create(
                name,
                agent,
                target,
                cloud_service,
                model,
                prompt,
                cwd=cwd,
                credential_env=credential_env,
                volumes=volumes,
            )
        except ValueError as exc:
            context.prompt_creation_error = str(exc)
            context.prompt_run = None


def _unescape(text):
    return text.replace("\\n", "\n")


_GIVEN_SCRIPT = (
    'the prompt subprocess script is stdout "{stdout}" and stderr "{stderr}"'
    " with exit code {code:d}"
)


@given(_GIVEN_SCRIPT)  # ty: ignore[call-non-callable]
def step_script(context, stdout, stderr, code):
    context.prompt_script = {
        "stdout": _unescape(stdout).encode(),
        "stderr": _unescape(stderr).encode(),
        "exit_code": code,
        "block_until_killed": False,
    }


@given(  # ty: ignore[call-non-callable]
    'the prompt subprocess script only writes stderr "{stderr}" with exit code {code:d}'
)
def step_script_stderr_only(context, stderr, code):
    context.prompt_script = {
        "stdout": b"",
        "stderr": _unescape(stderr).encode(),
        "exit_code": code,
        "block_until_killed": False,
    }


@given(  # ty: ignore[call-non-callable]
    'the prompt subprocess script only writes stdout "{stdout}" with exit code {code:d}'
)
def step_script_stdout_only(context, stdout, code):
    context.prompt_script = {
        "stdout": _unescape(stdout).encode(),
        "stderr": b"",
        "exit_code": code,
        "block_until_killed": False,
    }


@given("the prompt subprocess script blocks until killed with exit code 0")  # ty: ignore[call-non-callable]
def step_script_blocking(context):
    context.prompt_script = {
        "stdout": b"",
        "stderr": b"",
        "exit_code": 0,
        "block_until_killed": True,
    }


@when('I create a prompt run for prompt "{prompt}"')  # ty: ignore[call-non-callable]
def step_create_default(context, prompt):
    _create(context, prompt)


@when("I create a prompt run with an empty prompt")  # ty: ignore[call-non-callable]
def step_create_empty_prompt(context):
    _create(context, "")


@when("I create a prompt run with an empty name")  # ty: ignore[call-non-callable]
def step_create_empty_name(context):
    _create(context, "say hi", name="")


@when('I create a prompt run with prompt "{prompt}" and agent "{agent}"')  # ty: ignore[call-non-callable]
def step_create_agent(context, prompt, agent):
    _create(context, prompt, agent=agent)


@when('I create a prompt run with prompt "{prompt}" and target "{target}"')  # ty: ignore[call-non-callable]
def step_create_target(context, prompt, target):
    _create(context, prompt, target=target)


@when(  # ty: ignore[call-non-callable]
    'I create a prompt run with prompt "{prompt}" and cloud service "{service}"'
)
def step_create_cloud(context, prompt, service):
    _create(context, prompt, target="cloud", cloud_service=service)


@when('I create a prompt run with prompt "{prompt}" and model "{model}"')  # ty: ignore[call-non-callable]
def step_create_model(context, prompt, model):
    _create(context, prompt, model=model)


@when('I create a prompt run with prompt "{prompt}" and name "{name}"')  # ty: ignore[call-non-callable]
def step_create_name(context, prompt, name):
    _create(context, prompt, name=name)


@when('I create a prompt run with prompt "{prompt}" and name of 81 characters')  # ty: ignore[call-non-callable]
def step_create_long_name(context, prompt):
    _create(context, prompt, name="x" * 81)


@when('I create a prompt run with prompt "{prompt}" in directory "{cwd}"')  # ty: ignore[call-non-callable]
def step_create_cwd(context, prompt, cwd):
    import os

    target = cwd if os.path.isabs(cwd) else f"/tmp/arkai-behave-{cwd}"
    # Behave mocks os.path.isdir with a fallback to the real check; register
    # the directory so the mock recognizes it.
    context.existing_files.add(target)
    context.existing_files.add(target + "/")
    _create(context, prompt, cwd=target)
    context.prompt_cwd = target


@when('I create a prompt run with an invalid cwd "{cwd}"')  # ty: ignore[call-non-callable]
def step_create_invalid_cwd(context, cwd):
    _create(context, "say hi", cwd=cwd)


@when('I create a prompt run with prompt "{prompt}" and volumes "{first}" and "{second}"')  # ty: ignore[call-non-callable]
def step_create_volumes(context, prompt, first, second):
    _create(context, prompt, volumes=[first, second])


@when('I create a prompt run with prompt "{prompt}" and volume "{volume}"')  # ty: ignore[call-non-callable]
def step_create_volume(context, prompt, volume):
    _create(context, prompt, volumes=[volume])


@when('I create a prompt run with prompt "{prompt}" and credential env {key}={value}')  # ty: ignore[call-non-callable]
def step_create_credential_env(context, prompt, key, value):
    _create(context, prompt, credential_env={key: value})


@when("the prompt run finishes")  # ty: ignore[call-non-callable]
def step_wait_for_finish(context):
    _wait_for_run(context)


def _close(context):
    run_id = context.prompt_run.id
    with patch.object(prompt_runs.os, "killpg", _make_fake_killpg(context)):
        context.dismiss_code = context.prompt_manager.close(run_id)


@when("I dismiss the prompt run")  # ty: ignore[call-non-callable]
def step_dismiss(context):
    _close(context)


@when("I close the prompt run")  # ty: ignore[call-non-callable]
def step_close(context):
    _close(context)


@then('the prompt run creation fails with "{message}"')  # ty: ignore[call-non-callable]
def step_creation_fails(context, message):
    assert context.prompt_creation_error is not None, "expected creation to fail"
    assert message in context.prompt_creation_error, (
        f"expected {message!r} in {context.prompt_creation_error!r}"
    )


@then('the prompt run finishes with status "{status}" and exit code {code:d}')  # ty: ignore[call-non-callable]
def step_finishes_with(context, status, code):
    assert context.prompt_creation_error is None, context.prompt_creation_error
    assert _wait_for_run(context) == status
    assert context.prompt_run.exit_code == code


@then('the recorded answer is "{answer}"')  # ty: ignore[call-non-callable]
def step_recorded_answer(context, answer):
    assert context.prompt_run.detail_dict()["answer"] == answer


@then('the combined output contains "{text}"')  # ty: ignore[call-non-callable]
def step_combined_output(context, text):
    assert text in context.prompt_run.output


@then('the recorded error is "{error}"')  # ty: ignore[call-non-callable]
def step_recorded_error(context, error):
    assert context.prompt_run.detail_dict()["error"] == error


@then('the spawned command contains "{flag}"')  # ty: ignore[call-non-callable]
def step_command_contains(context, flag):
    assert context.spawned_commands, "no command was spawned"
    cmd = context.spawned_commands[-1]
    assert flag in cmd, f"{flag!r} not in spawned command: {cmd}"


@then('the spawned command passes "{flag}" as "{value}"')  # ty: ignore[call-non-callable]
def step_command_flag_value(context, flag, value):
    cmd = context.spawned_commands[-1]
    assert cmd[cmd.index(flag) + 1] == value


@then('the spawned command mounts volumes "{first}" and "{second}"')  # ty: ignore[call-non-callable]
def step_command_volumes(context, first, second):
    assert context.prompt_creation_error is None, context.prompt_creation_error
    cmd = context.spawned_commands[-1]
    positions = [index for index, token in enumerate(cmd) if token == "--volume"]
    assert [cmd[index + 1] for index in positions] == [first, second]


@then("the prompt is passed as a single argument")  # ty: ignore[call-non-callable]
def step_prompt_single_arg(context):
    cmd = context.spawned_commands[-1]
    assert cmd[-1] == "say hi"


@then("the prompt run is no longer registered")  # ty: ignore[call-non-callable]
def step_not_registered(context):
    assert context.prompt_manager.get(context.prompt_run.id) is None


@then("the process group was terminated with SIGTERM")  # ty: ignore[call-non-callable]
def step_sigterm(context):
    assert context.killpg_signals, "killpg was not called"
    assert any(sig == signal.SIGTERM for _, sig in context.killpg_signals)


@then('the prompt run name is "{name}"')  # ty: ignore[call-non-callable]
def step_run_name(context, name):
    assert context.prompt_run is not None
    assert context.prompt_run.name == name


@then("the prompt run name is empty")  # ty: ignore[call-non-callable]
def step_run_name_empty(context):
    assert context.prompt_run is not None
    assert context.prompt_run.name == ""


@then('the prompt run dictionary does not contain "{text}"')  # ty: ignore[call-non-callable]
def step_dict_omits(context, text):
    run = context.prompt_run
    assert text not in json.dumps(run.to_dict())
    assert text not in json.dumps(run.detail_dict())


@then('the spawned command runs in directory "{cwd}"')  # ty: ignore[call-non-callable]
def step_cwd(context, cwd):
    assert context.spawned_commands, "no command was spawned"
    assert context.spawned_cwds[-1] == context.prompt_cwd


@then("the spawned process environment contains {key}={value}")  # ty: ignore[call-non-callable]
def step_env(context, key, value):
    assert context.spawned_envs[-1].get(key) == value
