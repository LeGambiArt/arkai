"""Strata model-store workflow steps without a real Strata installation."""

from contextlib import redirect_stdout
from io import StringIO
from typing import Any
from unittest.mock import patch

from behave import given, then, when

from arkai import model, utils

PROVISIONED_PLAN = '{"ok": true, "plan": {"download": {"gb": 0, "engine_usable": true}}}'
NEEDS_DOWNLOAD_PLAN = '{"ok": true, "plan": {"download": {"gb": 22, "engine_usable": true}}}'
INSTALLED_MODELS = (
    '{"models": [{"family": "qwen", "model": "iq2_xs", "installed": true, "path": "/strata/qwen"}]}'
)


def _install_store_patches(context: Any, plan_response: str) -> None:
    """Provide synthetic Strata CLI responses and record the commands run."""
    context.strata_commands = []

    def run_command(command: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        context.strata_commands.append(command)
        if "--plan" in command:
            return 0, plan_response, ""
        if "--stop" in command:
            return 0, "", ""
        if command[1:2] == ["launch"]:
            return 0, '{"ok": true, "profile": "launch-qwen-iq2-xs"}', ""
        return 0, INSTALLED_MODELS, ""

    replacements = (
        patch.object(utils, "run_command", side_effect=run_command),
        patch("arkai.inference._strata_cli_path", return_value="/usr/bin/strata"),
        patch("arkai.inference_strata.utils.resolve_binary", return_value="/usr/bin/strata"),
    )
    for replacement in replacements:
        replacement.start()
        context.add_cleanup(replacement.stop)


@given("the Strata model store is available")  # ty: ignore[call-non-callable]
def strata_store_available(context: Any) -> None:
    """Synthetic Strata responses whose plan needs no downloads."""
    _install_store_patches(context, PROVISIONED_PLAN)


@given("the Strata model store needs downloads")  # ty: ignore[call-non-callable]
def strata_store_needs_downloads(context: Any) -> None:
    """Synthetic Strata responses whose plan requires provisioning."""
    _install_store_patches(context, NEEDS_DOWNLOAD_PLAN)


@when('I download the Strata selection "{selection}"')  # ty: ignore[call-non-callable]
def strata_download(context: Any, selection: str) -> None:
    """Download through the Strata store, provisioning without an extra gate."""
    try:
        model.cmd_model_download(selection, backend="strata")
        context.exit_code = 0
    except RuntimeError as error:
        context.exit_code = 1
        context.stderr = str(error)


@when('I resolve the Strata selection "{selection}"')  # ty: ignore[call-non-callable]
def strata_resolve(context: Any, selection: str) -> None:
    """Resolve a Strata selection through the CLI-backed store."""
    try:
        output = StringIO()
        with redirect_stdout(output):
            model.cmd_model_resolve(selection, backend="strata")
        context.stdout = output.getvalue()
        context.exit_code = 0
    except RuntimeError as error:
        context.exit_code = 1
        context.stderr = str(error)


@when('I remove the Strata selection "{selection}"')  # ty: ignore[call-non-callable]
def strata_remove(context: Any, selection: str) -> None:
    """Removal is delegated to the store, which refuses Strata-owned files."""
    try:
        model.cmd_model_remove(selection, backend="strata")
        context.exit_code = 0
    except RuntimeError as error:
        context.exit_code = 1
        context.stderr = str(error)


@then('the Strata plan was requested for family "{family}" and size "{size}"')  # ty: ignore[call-non-callable]
def strata_plan_requested(context: Any, family: str, size: str) -> None:
    """The side-effect-free plan targets the requested family selection."""
    plan_commands = [command for command in context.strata_commands if "--plan" in command]
    assert plan_commands, "No Strata plan command ran"
    command = plan_commands[0]
    assert command[command.index("--family") + 1] == family
    assert command[command.index("--model") + 1] == size


@when("I list the Strata model inventory")  # ty: ignore[call-non-callable]
def strata_list(context: Any) -> None:
    """List the combined inventory with only the Strata store patched."""
    from unittest.mock import patch as mock_patch

    from arkai import model_splash, providers

    output = StringIO()
    with (
        mock_patch.object(model_splash.SplashModelStore, "list_models", return_value=[]),
        mock_patch.object(providers, "list_provider_models", return_value=[]),
        mock_patch("builtins.open", side_effect=AssertionError("no local model files")),
        redirect_stdout(output),
    ):
        model.cmd_model_list()
    context.stdout = output.getvalue()
    context.exit_code = 0


@then("the Strata provisioning launch ran with consent")  # ty: ignore[call-non-callable]
def strata_provisioning_launch_ran(context: Any) -> None:
    """The ungated download still provisions through Strata's consent flag."""
    launches = [
        command
        for command in context.strata_commands
        if "--plan" not in command and command[1:2] == ["launch"]
    ]
    assert launches, "No Strata provisioning launch ran"
    assert "--yes" in launches[0]
    stops = [command for command in context.strata_commands if "--stop" in command]
    assert stops, "The transient provisioning profile was not stopped"
