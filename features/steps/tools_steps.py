"""Behavior steps for Arkai's third-party tool manager."""

import contextlib
import shlex
from pathlib import Path
from unittest.mock import patch

from behave import given, then, when

from arkai import agent_omp, agent_opencode, agent_pi, tools


@given("no Arkai-managed tools are installed")  # ty: ignore[call-non-callable]
def step_no_managed_tools(context):
    context.tools_is_installed = False


@given("Arkai-managed Strata is installed")  # ty: ignore[call-non-callable]
def step_managed_strata_installed(context):
    context.tools_is_installed = True


@given("Arkai-managed Pi is installed")  # ty: ignore[call-non-callable]
def step_managed_pi_installed(context):
    context.tools_is_installed = True


@given("Arkai-managed OMP is installed")  # ty: ignore[call-non-callable]
def step_managed_omp_installed(context):
    context.tools_is_installed = True


@given("Arkai-managed Splash is installed")  # ty: ignore[call-non-callable]
def step_managed_splash_installed(context):
    context.tools_is_installed = True


@given("arapuca is not available")  # ty: ignore[call-non-callable]
def step_arapuca_unavailable(context):
    context.tools_arapuca_available = False


@when('I run the tools command "{arguments}"')  # ty: ignore[call-non-callable]
def step_run_tools_command(context, arguments):
    _run_tools_command(context, arguments)


@when('I run the tools command with confirmation "{answer}" for "{arguments}"')  # ty: ignore[call-non-callable]
def step_run_tools_command_with_confirmation(context, answer, arguments):
    _run_tools_command(context, arguments, answer)


def _fake_splash_iterdir(path):
    """List tracked fake files that exist under one directory."""
    directory = str(path)
    return [Path(entry) for entry in path._fake_children if str(entry).startswith(directory)]


def _fake_splash_rename(context, source, target):
    """Record a rename as bookkeeping instead of touching the filesystem."""
    context.existing_files.add(str(target))
    context.existing_files.discard(str(source))


def _fake_splash_path_exists(context, path) -> bool:
    """Report tracked fake files without touching the sandboxed filesystem."""
    return str(path) in context.existing_files


def _run_tools_command(context, arguments: str, answer: str = "yes") -> None:
    """Run the public CLI while replacing network and sandbox side effects."""
    if not hasattr(context, "tools_is_installed"):
        context.tools_is_installed = False
    context.tools_brew_available = getattr(context, "tools_brew_available", True)
    context.tools_arapuca_available = getattr(context, "tools_arapuca_available", True)
    context.tools_sandbox_calls = []
    context.tools_external_calls = []
    context.tools_installer_downloads = []
    context.tools_action = shlex.split(arguments)[0]
    root = tools.get_strata_root()

    def build_sandbox(
        root_path,
        command_names,
        *,
        allow_network,
        read_only_root=False,
        child_environment=None,
    ):
        context.tools_sandbox_calls.append(
            {
                "root": root_path,
                "command_names": command_names,
                "allow_network": allow_network,
                "read_only_root": read_only_root,
            }
        )
        prefix = [] if not context.tools_arapuca_available else ["/usr/bin/arapuca", "run", "--"]
        return (
            prefix,
            {name: f"/sandbox/bin/{name}" for name in {*command_names, "shasum", "sha256sum"}},
            {"PATH": "/sandbox/bin", **(child_environment or {})},
        )

    def run_sandboxed(prefix, command, **kwargs):
        context.tools_external_calls.append((prefix, command, kwargs))
        if context.tools_action in {"install", "update"}:
            context.tools_is_installed = True
        elif context.tools_action == "remove":
            context.tools_is_installed = False
        text = " ".join(str(part) for part in command)
        if "tar" in text and "-xzf" in text:
            # The real extraction creates the release tree; record it as tracked
            # files instead of touching the sandboxed fake filesystem.
            splash_root = tools.get_splash_root()
            extracted = splash_root / "tmp" / "splash-1.7.7-arm64-macos26"
            for name in ("install/models.py", "python/bin/python3", "release.json"):
                context.existing_files.add(str(extracted / name))
        elif "-a 256" in text:
            context.tools_splash_verified = True
            return 0, "a" * 64 + "\n", ""
        return 0, "", ""

    def download_installer(installer: Path) -> None:
        context.tools_installer_downloads.append(installer)

    def download_splash_file(name: str, destination: Path) -> None:
        context.tools_installer_downloads.append(destination)
        context.existing_files.add(str(destination))

    patches = [
        patch.object(
            tools,
            "_is_managed_strata_installed",
            side_effect=lambda: context.tools_is_installed,
        ),
        patch.object(tools, "_ensure_install_root", return_value=root),
        patch.object(tools, "_ensure_managed_root", return_value=root),
        patch.object(tools, "_tool_root", return_value=root),
        patch.object(tools, "get_splash_root", return_value=root),
        patch.object(
            tools, "_is_tool_installed", side_effect=lambda _name: context.tools_is_installed
        ),
        patch.object(
            tools,
            "_arapuca_available",
            side_effect=lambda *_args: context.tools_arapuca_available,
        ),
        patch.object(tools, "_build_sandbox_prefix", side_effect=build_sandbox),
        patch.object(tools, "_download_installer", side_effect=download_installer),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
        patch.object(tools, "_strata_version", return_value="Strata 0.2.3"),
        patch.object(tools, "_pi_version", return_value="1.2.3"),
        patch.object(tools, "_omp_version", return_value="omp 2.0"),
        patch.object(tools, "_splash_latest_release", return_value="1.7.7"),
        patch.object(tools, "_download_splash_file", side_effect=download_splash_file),
        patch.object(tools, "_splash_checksum", return_value="a" * 64),
        patch.object(tools, "_splash_release", return_value="1.7.7"),
        patch.object(tools, "_opencode_version", return_value="opencode 1.0.0"),
        patch.object(tools, "_splash_version", return_value="1.7.7"),
        patch.object(
            tools.shutil,
            "which",
            side_effect=lambda name: (
                None
                if name == "brew" and not context.tools_brew_available
                else f"/sandbox/bin/{name}"
            ),
        ),
        patch.object(tools.platform, "machine", return_value="arm64"),
        patch.object(tools.platform, "system", return_value="Darwin"),
        patch.object(agent_opencode, "get_install_dir", return_value=root),
        patch.object(agent_pi, "get_install_dir", return_value=root),
        patch.object(agent_omp, "get_install_dir", return_value=root),
        patch.object(agent_pi, "_resolve_node_path", return_value="/sandbox/bin/node"),
        patch.object(
            agent_pi,
            "_check_for_package_updates",
            return_value=[
                {"source": f"npm:{package}", "displayName": package}
                for package in agent_pi.PI_PACKAGES
            ],
        ),
        patch("builtins.input", return_value=answer),
        patch.object(Path, "rmdir", return_value=None),
        patch.object(
            Path,
            "rename",
            new=lambda self, target: _fake_splash_rename(context, self, target),
        ),
        patch.object(tools.shutil, "rmtree", return_value=None),
        patch.object(Path, "unlink", return_value=None),
        patch.object(Path, "iterdir", new=lambda self: _fake_splash_iterdir(self)),
        patch.object(
            Path,
            "write_text",
            new=lambda self, _data, **_kwargs: context.existing_files.add(str(self)),
        ),
        patch.object(
            Path,
            "touch",
            new=lambda self, **_kwargs: context.existing_files.add(str(self)),
        ),
        patch.object(Path, "chmod", return_value=None),
        patch.object(
            Path,
            "exists",
            new=lambda self: _fake_splash_path_exists(context, self),
        ),
        patch.object(Path, "is_file", new=lambda self: _fake_splash_path_exists(context, self)),
    ]
    with contextlib.ExitStack() as stack:
        for item in patches:
            stack.enter_context(item)
        context.run_command(["arkai", "tools", *shlex.split(arguments)])


@then("no external tool was executed")  # ty: ignore[call-non-callable]
def step_no_tools_executed(context):
    assert not context.tools_external_calls


@then("the installer script bootstrap was requested")  # ty: ignore[call-non-callable]
def step_installer_download_requested(context):
    assert context.tools_installer_downloads == [tools.get_strata_root() / "tmp" / "install.sh"]


@then("all external tool commands ran inside Arapuca")  # ty: ignore[call-non-callable]
def step_tools_ran_inside_arapuca(context):
    assert context.tools_external_calls
    for prefix, _command, kwargs in context.tools_external_calls:
        assert prefix[:2] == ["/usr/bin/arapuca", "run"]
        assert prefix[-1] == "--"
        assert kwargs["env_binary"].endswith("/env")
        assert "HOME" not in kwargs["environment"]
        assert "TMPDIR" not in kwargs["environment"]


@then("the sandbox allowed network access")  # ty: ignore[call-non-callable]
def step_sandbox_network_access(context):
    assert context.tools_sandbox_calls
    assert context.tools_sandbox_calls[0]["allow_network"] is True


@then("the tools command warns that it will run with no sandbox")  # ty: ignore[call-non-callable]
def step_tools_command_warns_no_sandbox(context):
    assert "🚨 arapuca is not available" in context.stderr
    assert "with no sandbox" in context.stderr


@then("Pi's supported extensions were updated")  # ty: ignore[call-non-callable]
def step_pi_extensions_updated(context):
    commands = [command for _prefix, command, _kwargs in context.tools_external_calls]
    updated = {
        command[3]
        for command in commands
        if len(command) >= 4 and command[1:3] == ["update", "--extension"]
    }
    assert updated == {f"npm:{package}" for package in tools._get_tool_module("pi").PI_PACKAGES}


@then("tool removal ran inside Arapuca without network access")  # ty: ignore[call-non-callable]
def step_tool_removal_sandboxed(context):
    assert context.tools_sandbox_calls[0]["allow_network"] is False
    prefix, command, _kwargs = context.tools_external_calls[0]
    assert prefix[0] == "/usr/bin/arapuca"
    assert prefix[-1] == "--"
    assert command[0].endswith("/rm")


@given("Homebrew is available")  # ty: ignore[call-non-callable]
def step_homebrew_available(context):
    context.tools_brew_available = True


@given("Homebrew is not available")  # ty: ignore[call-non-callable]
def step_homebrew_unavailable(context):
    context.tools_brew_available = False


@then("the tools command suggests the Homebrew alternative")  # ty: ignore[call-non-callable]
def step_tools_suggests_homebrew(context):
    assert "brew install opencode" in context.stdout


@then("the OpenCode installer ran inside Arapuca with the managed home")  # ty: ignore[call-non-callable]
def step_opencode_installer_ran_with_managed_home(context):
    root = tools.get_strata_root()
    assert context.tools_external_calls
    for prefix, _command, kwargs in context.tools_external_calls:
        assert prefix[:2] == ["/usr/bin/arapuca", "run"]
        assert prefix[-1] == "--"
        assert kwargs["environment"]["HOME"] == str(root)


@then("the Splash release archive was verified against its published checksum")  # ty: ignore[call-non-callable]
def step_splash_archive_verified(context):
    assert getattr(context, "tools_splash_verified", False)
    checksum_commands = [
        command
        for _prefix, command, _kwargs in context.tools_external_calls
        if "-a 256" in " ".join(str(part) for part in command)
    ]
    assert checksum_commands, "Splash checksum verification command did not run"
