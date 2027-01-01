"""Tests for third-party tool management."""

import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from arkai import tools


def _create_strata_install(root: Path, version: str = "0.2.3") -> Path:
    """Create the directory and symlinks used by Strata's official installer."""
    binary = root / "data" / "terminal" / version / "bin" / "strata"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\nexit 0\n")
    binary.chmod(0o755)
    current = root / "data" / "terminal" / "current"
    current.symlink_to(root / "data" / "terminal" / version)
    stable = root / "bin" / "strata"
    stable.parent.mkdir(parents=True, exist_ok=True)
    stable.symlink_to(current / "bin" / "strata")
    return stable


def _create_pi_install(root: Path, version: str = "1.2.3") -> Path:
    package_dir = root / "core" / "lib" / "node_modules" / "@earendil-works" / "pi-coding-agent"
    entrypoint = package_dir / "dist" / "bundle" / "cli.js"
    entrypoint.parent.mkdir(parents=True, exist_ok=True)
    entrypoint.write_text("#!/usr/bin/env node\n")
    entrypoint.chmod(0o755)
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "package.json").write_text(
        json.dumps({"name": "@earendil-works/pi-coding-agent", "version": version})
    )
    binary = root / "core" / "bin" / "pi"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.symlink_to(entrypoint)
    (root / "agent").mkdir(parents=True, exist_ok=True)
    return binary


def _create_omp_install(root: Path, version: str = "omp test-version") -> Path:
    binary = root / "bin" / "omp"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    (root / "agent").mkdir(parents=True, exist_ok=True)
    return binary


def _create_opencode_install(root: Path, version: str = "opencode 1.0.0") -> Path:
    binary = root / ".opencode" / "bin" / "opencode"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    (root / "tmp").mkdir(parents=True, exist_ok=True)
    return binary


def _fake_sandbox_builder(calls: list[dict]):
    def build(
        root,
        command_names,
        *,
        allow_network,
        read_only_root=False,
        child_environment=None,
    ):
        calls.append(
            {
                "root": root,
                "command_names": command_names,
                "allow_network": allow_network,
                "read_only_root": read_only_root,
            }
        )
        # Mirror the optional host utilities the production builder resolves.
        names = {*command_names, "shasum", "sha256sum", "sh", "tar", "cut", "env"}
        return (
            ["/usr/bin/arapuca", "run", "--"],
            {name: f"/usr/bin/{name}" for name in names},
            {"PATH": "/usr/bin", **(child_environment or {})},
        )

    return build


def _environment_args(root: Path) -> list[str]:
    return [
        f"{name}={value}" for name, value in tools._sandbox_environment(root, "/usr/bin").items()
    ]


def test_tools_parser_registers_lifecycle_commands() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    tools.ingest_cli_options(subparsers)

    assert parser.parse_args(["tools", "list"]).tools_cmd == "list"
    assert parser.parse_args(["tools", "install", "strata"]).tool_name == "strata"
    assert parser.parse_args(["tools", "update", "strata"]).tools_cmd == "update"
    assert parser.parse_args(["tools", "remove", "strata"]).tools_cmd == "remove"


def test_tools_install_without_name_lists_supported_tools(capsys) -> None:
    tools.cmd_tools_install()

    assert "strata" in capsys.readouterr().out


def test_managed_strata_binary_is_available_to_inference(tmp_path: Path, monkeypatch) -> None:
    """Only a verified Arkai-owned Strata installation is auto-discovered."""
    root = tmp_path / "strata"
    binary = _create_strata_install(root)
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)

    assert tools.get_managed_strata_binary() == binary


def test_managed_strata_binary_is_none_when_not_installed(tmp_path: Path, monkeypatch) -> None:
    """A missing managed install leaves normal PATH discovery available."""
    monkeypatch.setattr(tools, "get_strata_root", lambda: tmp_path / "strata")

    assert tools.get_managed_strata_binary() is None


def test_pi_version_comes_from_arkai_managed_package_metadata(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "pi"
    _create_pi_install(root, "1.2.3")
    from arkai import agent_pi

    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: root)

    assert tools._is_tool_installed("pi")
    assert tools._tool_version("pi") == "1.2.3"


def test_omp_version_is_executed_inside_arapuca(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "omp"
    binary = _create_omp_install(root)
    from arkai import agent_omp

    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: root)
    sandbox_calls: list[dict] = []

    with (
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools.utils, "run_command", return_value=(0, "omp 2.0\n", "")) as run,
    ):
        assert tools._tool_version("omp") == "omp 2.0"

    command = run.call_args.args[0]
    assert command[:2] == ["/usr/bin/arapuca", "run"]
    assert command[command.index("--") + 1 :] == [
        "/usr/bin/env",
        "PATH=/usr/bin",
        str(binary),
        "--version",
    ]
    assert sandbox_calls[0]["allow_network"] is False


def test_sandbox_path_contains_only_command_directories(tmp_path: Path, monkeypatch) -> None:
    command_dir = tmp_path / "bin"
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")

    volumes, path = tools._sandbox_paths({"curl": str(command_dir / "curl")})

    assert f"{command_dir}:ro" in volumes
    assert path == str(command_dir)


def test_sandbox_mounts_complete_npm_runtime_but_keeps_its_bin_on_path(
    tmp_path: Path, monkeypatch
) -> None:
    npm_root = tmp_path / "nvm" / "lib" / "node_modules" / "npm"
    npm_bin = npm_root / "bin"
    npm_bin.mkdir(parents=True)
    (npm_root / "package.json").write_text(json.dumps({"name": "npm"}))
    npm = npm_bin / "npm-cli.js"
    npm.touch()
    node_bin = tmp_path / "nvm" / "bin"
    node_bin.mkdir()
    (tmp_path / "nvm" / "lib").mkdir(exist_ok=True)
    node = node_bin / "node"
    node.touch()
    env_bin = Path("/usr/bin/env")
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")

    volumes, path = tools._sandbox_paths({"npm": str(npm), "node": str(node), "env": str(env_bin)})

    assert f"{tmp_path / 'nvm'}:ro" in volumes
    assert f"{npm_bin}:ro" not in volumes
    assert f"{node_bin}:ro" not in volumes
    assert str(npm_bin) in path
    assert str(node_bin) in path


def test_sandbox_environment_leaves_managed_variables_to_arapuca(tmp_path: Path) -> None:
    environment = tools._sandbox_environment(tmp_path, "/usr/bin")

    assert "HOME" not in environment
    assert "TMPDIR" not in environment
    assert environment["PATH"] == "/usr/bin"
    assert environment["STRATA_DATA_DIR"] == str(tmp_path / "data")


def test_download_installer_uses_requests_and_checks_https(tmp_path: Path) -> None:
    installer = tmp_path / "install.sh"
    script = b"#!/bin/sh\nprintf 'installer test\\n'\n"

    class FakeResponse:
        url = tools.STRATA_INSTALLER_URL

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def raise_for_status(self) -> None:
            pass

        def iter_content(self, chunk_size: int):
            assert chunk_size == 8192
            yield script

    with patch.object(tools.requests, "get", return_value=FakeResponse()) as get:
        tools._download_installer(installer)

    get.assert_called_once_with(tools.STRATA_INSTALLER_URL, stream=True, timeout=30)
    assert installer.read_bytes() == script
    assert installer.stat().st_mode & 0o777 == 0o600


def test_sandbox_prefix_does_not_inherit_profile_mounts_or_secrets() -> None:
    from arkai import agent

    cfg = {
        "inference": {"port": 8123},
        "sandbox": {
            "path": "arapuca",
            "active_profile": "agent",
            "profiles": {
                "agent": {
                    "path": "/custom/arapuca",
                    "memory_mb": 4096,
                    "cpus": 4,
                    "pids": 512,
                    "timeout": 90,
                    "volume": ["/private/credentials"],
                    "environment": {"TOKEN": "secret"},
                }
            },
            "volume": ["/home/user"],
            "environment": {"API_KEY": "secret"},
        },
    }

    with (
        patch.object(tools.config, "load_config", return_value=cfg),
        patch.object(tools, "_host_tool_paths", return_value={"rm": "/usr/bin/rm"}),
        patch.object(tools, "_sandbox_paths", return_value=([], "/usr/bin")),
        patch.object(tools, "_arapuca_available", return_value=True),
        patch.object(agent, "_build_sandbox_cmd", return_value=["/arapuca", "run", "--"]) as build,
    ):
        tools._build_sandbox_prefix(Path("/install"), ("rm",), allow_network=False)

    sandbox_config = build.call_args.args[0]["sandbox"]
    assert sandbox_config["path"] == "/custom/arapuca"
    assert sandbox_config["memory_mb"] == 4096
    assert sandbox_config["volume"] == []
    assert sandbox_config["environment"] == {}
    assert sandbox_config["active_profile"] is None
    assert build.call_args.kwargs["cli_environment"] == {}


def test_sandboxed_command_handles_uncaptured_error_output() -> None:
    with patch.object(tools.utils, "run_command", return_value=(1, None, None)):
        with pytest.raises(RuntimeError, match="exit code 1"):
            tools._run_sandboxed(["/arapuca", "run", "--"], ["/bin/false"])


def test_tools_list_reports_managed_strata_version(tmp_path: Path, monkeypatch, capsys) -> None:
    root = tmp_path / "strata"
    _create_strata_install(root)
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)
    sandbox_calls: list[dict] = []

    with (
        patch.object(tools, "_is_tool_installed", side_effect=lambda name: name == "strata"),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools.utils, "run_command", return_value=(0, "Strata 0.2.3\n", "")) as run,
    ):
        tools.cmd_tools_list()

    assert "strata: Strata 0.2.3" in capsys.readouterr().out
    assert sandbox_calls[0]["read_only_root"] is True
    command = run.call_args.args[0]
    assert command[:2] == ["/usr/bin/arapuca", "run"]
    assert command[command.index("--") + 1 :] == [
        "/usr/bin/env",
        *_environment_args(root),
        str(root / "bin" / "strata"),
        "--version",
    ]


def test_tools_list_reports_empty_managed_installations(capsys) -> None:
    with patch.object(tools, "_is_tool_installed", return_value=False):
        tools.cmd_tools_list()

    assert "No Arkai-managed tools installed" in capsys.readouterr().out


def test_tools_list_shows_versions_for_each_managed_tool(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from arkai import agent_omp, agent_opencode, agent_pi

    strata_root = tmp_path / "strata"
    _create_strata_install(strata_root)
    pi_root = tmp_path / "pi"
    _create_pi_install(pi_root, "1.2.3")
    omp_root = tmp_path / "omp"
    _create_omp_install(omp_root)
    opencode_root = tmp_path / "opencode"
    _create_opencode_install(opencode_root)
    monkeypatch.setattr(tools, "get_strata_root", lambda: strata_root)
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: pi_root)
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: omp_root)
    monkeypatch.setattr(agent_opencode, "get_install_dir", lambda: opencode_root)

    with (
        patch.object(tools, "_strata_version", return_value="Strata 0.2.3"),
        patch.object(tools, "_omp_version", return_value="OMP 2.0"),
        patch.object(tools, "_opencode_version", return_value="opencode 1.0.0"),
    ):
        tools.cmd_tools_list()

    output = capsys.readouterr().out
    assert "strata: Strata 0.2.3" in output
    assert "pi: 1.2.3" in output
    assert "omp: OMP 2.0" in output
    assert "opencode: opencode 1.0.0" in output


def test_strata_install_downloads_and_runs_official_installer_in_sandbox(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    root = tmp_path / "strata"
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")
    sandbox_calls: list[dict] = []
    commands: list[list[str]] = []

    def run_command(command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append(command)
        external_command = command[command.index("--") + 1 :]
        assignments = _environment_args(root)
        assert external_command[: 1 + len(assignments)] == ["/usr/bin/env", *assignments]
        child_command = external_command[1 + len(assignments) :]
        if child_command[0] == "/usr/bin/sh":
            _create_strata_install(root)
        elif child_command[0] == str(root / "bin" / "strata"):
            return 0, "Strata 0.2.3\n", ""
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(
            tools,
            "_download_installer",
            side_effect=lambda path: path.write_text("#!/bin/sh\n# official installer\n"),
        ) as download,
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools.utils, "run_command", side_effect=run_command),
    ):
        tools.cmd_tools_install("strata")

    assert len(commands) == 2
    download.assert_called_once_with(root / "tmp" / "install.sh")
    assert all(command[:2] == ["/usr/bin/arapuca", "run"] for command in commands)
    assert all("--" in command for command in commands)
    assert commands[0][commands[0].index("--") + 1 :] == [
        "/usr/bin/env",
        *_environment_args(root),
        "/usr/bin/sh",
        str(root / "tmp" / "install.sh"),
    ]
    assert sandbox_calls[0]["allow_network"] is True
    assert sandbox_calls[-1]["read_only_root"] is True
    output = capsys.readouterr().out
    assert "Strata install complete (Strata 0.2.3)" in output
    assert str(root / "bin" / "strata") in output


def test_strata_install_decline_does_not_create_files_or_run_commands(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    root = tmp_path / "strata"
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)

    with (
        patch("builtins.input", return_value="no"),
        patch.object(tools.utils, "run_command") as run,
    ):
        tools.cmd_tools_install("strata")

    assert not root.exists()
    run.assert_not_called()
    assert "cancelled" in capsys.readouterr().out.lower()


def test_strata_update_reuses_sandboxed_official_installer(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "strata"
    _create_strata_install(root, "0.2.2")
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    sandbox_calls: list[dict] = []

    def run_command(command: list[str], **kwargs) -> tuple[int, str, str]:
        external = command[command.index("--") + 1 :]
        assignments = _environment_args(root)
        assert external[: 1 + len(assignments)] == ["/usr/bin/env", *assignments]
        child_command = external[1 + len(assignments) :]
        if child_command[0] == "/usr/bin/sh":
            (root / "data" / "terminal" / "current").unlink()
            (root / "bin" / "strata").unlink()
            _create_strata_install(root, "0.2.3")
        elif child_command[0] == str(root / "bin" / "strata"):
            return 0, "Strata 0.2.3\n", ""
        return 0, "", ""

    with (
        patch("builtins.input", return_value="y"),
        patch.object(
            tools,
            "_download_installer",
            side_effect=lambda path: path.write_text("#!/bin/sh\n# official installer\n"),
        ),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools.utils, "run_command", side_effect=run_command),
    ):
        tools.cmd_tools_update("strata")

    assert [call["allow_network"] for call in sandbox_calls] == [True, False]
    assert tools._is_managed_strata_installed()


def test_pi_install_and_update_commands_run_inside_network_sandbox(
    tmp_path: Path, monkeypatch
) -> None:
    from arkai import agent_pi

    root = tmp_path / "pi"
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        tools.shutil,
        "which",
        lambda name: {"npm": "/node/bin/npm", "node": "/node/bin/node"}.get(name, f"/bin/{name}"),
    )
    sandbox_calls: list[dict] = []
    commands: list[tuple[list[str], list[str], dict]] = []

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append((prefix, command, kwargs))
        if command[0] == "/usr/bin/npm":
            _create_pi_install(root)
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
    ):
        tools.cmd_tools_install("pi")

    assert len(commands) == 4
    assert commands[0][1] == [
        "/usr/bin/npm",
        "install",
        "--prefix",
        str(root / "core"),
        "-g",
        "--ignore-scripts",
        agent_pi.PI_CORE_PACKAGE,
    ]
    assert [command[1][1:] for command in commands[1:]] == [
        ["install", "npm:pi-mcp-adapter"],
        ["install", "npm:pi-web-access"],
        ["install", "npm:pi-subagents"],
    ]
    assert all(call["allow_network"] is True for call in sandbox_calls)
    assert all(prefix[:2] == ["/usr/bin/arapuca", "run"] for prefix, _, _ in commands)
    assert all("PI_CODING_AGENT_DIR" in kwargs["environment"] for _, _, kwargs in commands)
    assert tools._is_tool_installed("pi")


def test_pi_update_uses_pi_package_manager_for_outdated_extensions(
    tmp_path: Path, monkeypatch
) -> None:
    from arkai import agent_pi

    root = tmp_path / "pi"
    _create_pi_install(root)
    monkeypatch.setattr(agent_pi, "get_install_dir", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        tools.shutil,
        "which",
        lambda name: {"npm": "/node/bin/npm", "node": "/node/bin/node"}.get(name, f"/bin/{name}"),
    )
    sandbox_calls: list[dict] = []
    commands: list[tuple[list[str], list[str], dict]] = []
    updates = [
        {"source": "npm:pi-mcp-adapter", "displayName": "pi-mcp-adapter"},
        {"source": "npm:pi-subagents", "displayName": "pi-subagents"},
        {"source": "npm:unmanaged-package", "displayName": "unmanaged-package"},
    ]

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append((prefix, command, kwargs))
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(agent_pi, "_check_for_package_updates", return_value=updates),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
    ):
        tools.cmd_tools_update("pi")

    assert commands[0][1][0] == "/usr/bin/npm"
    assert [command[1] for command in commands[1:]] == [
        [str(root / "core" / "bin" / "pi"), "update", "--extension", "npm:pi-mcp-adapter"],
        [str(root / "core" / "bin" / "pi"), "update", "--extension", "npm:pi-subagents"],
    ]
    assert all(call["allow_network"] is True for call in sandbox_calls)
    assert all(prefix[:2] == ["/usr/bin/arapuca", "run"] for prefix, _, _ in commands)


def test_omp_install_downloads_and_runs_official_script_in_sandbox(
    tmp_path: Path, monkeypatch
) -> None:
    from arkai import agent_omp

    root = tmp_path / "omp"
    monkeypatch.setattr(agent_omp, "get_install_dir", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")
    sandbox_calls: list[dict] = []
    commands: list[tuple[list[str], list[str], dict]] = []

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append((prefix, command, kwargs))
        if command[0] == "/usr/bin/curl":
            Path(command[-1]).write_text("#!/bin/sh\n# official OMP installer\n")
        elif command[0] == "/usr/bin/sh":
            _create_omp_install(root)
        elif command[0] == str(root / "bin" / "omp"):
            return 0, "omp 2.0\n", ""
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
    ):
        tools.cmd_tools_install("omp")

    assert commands[0][1] == [
        "/usr/bin/curl",
        "-fsSL",
        agent_omp.OMP_INSTALLER_URL,
        "-o",
        str(root / "tmp" / "install.sh"),
    ]
    assert commands[1][1] == ["/usr/bin/sh", str(root / "tmp" / "install.sh"), "--binary"]
    assert all(prefix[:2] == ["/usr/bin/arapuca", "run"] for prefix, _, _ in commands)
    assert sandbox_calls[0]["allow_network"] is True
    assert tools._is_tool_installed("omp")


def test_opencode_installer_url_targets_the_v2_installer() -> None:
    """The plain /install URL is the OpenCode 1 installer and pins old versions."""
    from arkai import agent_opencode

    assert agent_opencode.OPENCODE_INSTALLER_URL == "https://opencode.ai/v2/install"


def test_opencode_install_downloads_and_runs_official_script_in_sandbox(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from arkai import agent_opencode

    root = tmp_path / "opencode"
    monkeypatch.setattr(agent_opencode, "get_install_dir", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(
        tools.shutil,
        "which",
        lambda name: "/opt/homebrew/bin/brew" if name == "brew" else f"/usr/bin/{name}",
    )
    sandbox_calls: list[dict] = []
    commands: list[tuple[list[str], list[str], dict]] = []

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append((prefix, command, kwargs))
        if command[0] == "/usr/bin/curl":
            Path(command[-1]).write_text("#!/bin/sh\n# official OpenCode installer\n")
        elif command[0] == "/usr/bin/sh":
            _create_opencode_install(root)
        elif command[0] == str(root / ".opencode" / "bin" / "opencode"):
            return 0, "opencode 1.0.0\n", ""
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
    ):
        tools.cmd_tools_install("opencode")

    assert commands[0][1] == [
        "/usr/bin/curl",
        "-fsSL",
        agent_opencode.OPENCODE_INSTALLER_URL,
        "-o",
        str(root / "tmp" / "install.sh"),
    ]
    assert commands[1][1] == ["/usr/bin/sh", str(root / "tmp" / "install.sh"), "--no-modify-path"]
    assert all(prefix[:2] == ["/usr/bin/arapuca", "run"] for prefix, _, _ in commands)
    assert all(kwargs["environment"]["HOME"] == str(root) for _, _, kwargs in commands[:2])
    assert sandbox_calls[0]["allow_network"] is True
    assert "brew install opencode" in capsys.readouterr().out
    assert tools._is_tool_installed("opencode")


def test_opencode_install_without_homebrew_omits_suggestion(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from arkai import agent_opencode

    root = tmp_path / "opencode"
    monkeypatch.setattr(agent_opencode, "get_install_dir", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tools.shutil, "which", lambda _name: None)
    monkeypatch.setattr(tools, "_arapuca_available", lambda: True)

    with (
        patch("builtins.input", return_value="n"),
        patch.object(tools, "_build_sandbox_prefix") as build,
        patch.object(tools, "_run_sandboxed") as run,
    ):
        tools.cmd_tools_install("opencode")

    build.assert_not_called()
    run.assert_not_called()
    output = capsys.readouterr().out
    assert "brew install opencode" not in output
    assert "cancelled" in output.lower()


def test_opencode_install_rejects_intel_mac(tmp_path: Path, monkeypatch) -> None:
    from arkai import agent_opencode

    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(tools.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(agent_opencode, "get_install_dir", lambda: tmp_path / "opencode")

    with (
        patch.object(tools, "_confirm") as confirm,
        patch.object(tools, "_run_sandboxed") as run,
    ):
        with pytest.raises(RuntimeError, match="Apple silicon only"):
            tools.cmd_tools_install("opencode")

    confirm.assert_not_called()
    run.assert_not_called()


def test_strata_remove_executes_rm_inside_sandbox(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "strata"
    _create_strata_install(root)
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)
    sandbox_calls: list[dict] = []

    def run_command(command: list[str], **kwargs) -> tuple[int, str, str]:
        external = command[command.index("--") + 1 :]
        assert external[:2] == ["/usr/bin/env", "PATH=/usr/bin"]
        assert external[2].endswith("/rm")
        assert external[3] == "-rf"
        for entry in external[4:]:
            path = root / entry
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools.utils, "run_command", side_effect=run_command) as run,
    ):
        tools.cmd_tools_remove("strata")

    assert sandbox_calls[0]["allow_network"] is False
    assert run.call_args.args[0][:2] == ["/usr/bin/arapuca", "run"]
    assert not root.exists()


def test_tools_commands_reject_unsupported_tool() -> None:
    with pytest.raises(ValueError, match="Supported tools: strata"):
        tools.cmd_tools_install("unknown")


def test_update_requires_an_arkai_managed_install() -> None:
    with patch.object(tools, "_is_tool_installed", return_value=False):
        with pytest.raises(RuntimeError, match="arkai tools install strata"):
            tools.cmd_tools_update("strata")


@pytest.mark.parametrize("tool_name", ["strata", "pi", "omp", "opencode", "splash"])
def test_install_without_arapuca_fails_closed(tool_name: str, tmp_path: Path, monkeypatch) -> None:
    """Without Arapuca, installs refuse before any prompt, download, or command."""
    root = tmp_path / tool_name
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)
    monkeypatch.setattr(tools, "_arapuca_available", lambda: False)

    with (
        patch.object(tools, "_is_tool_installed", return_value=False),
        patch.object(tools, "_confirm") as confirm,
        patch.object(tools, "_run_sandboxed") as run_sandboxed,
        patch.object(tools, "run_sandboxed_tool") as run_sandboxed_tool,
        patch.object(tools, "_download_installer") as download_installer,
        patch.object(tools, "_download_splash_file") as download_splash,
    ):
        with pytest.raises(RuntimeError, match="requires the Arapuca sandbox"):
            tools.cmd_tools_install(tool_name)

    confirm.assert_not_called()
    run_sandboxed.assert_not_called()
    run_sandboxed_tool.assert_not_called()
    download_installer.assert_not_called()
    download_splash.assert_not_called()
    assert not root.exists()


def test_update_without_arapuca_fails_closed(tmp_path: Path, monkeypatch) -> None:
    """Without Arapuca, updates refuse before any prompt, download, or command."""
    root = tmp_path / "strata"
    _create_strata_install(root, "0.2.2")
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)
    monkeypatch.setattr(tools, "_arapuca_available", lambda: False)
    commands: list[list[str]] = []
    prompts: list[str] = []

    def input_recorder(prompt: str = "") -> str:
        prompts.append(prompt)
        return "yes"

    def run_command(command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append(command)
        return 0, "", ""

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append(command)
        return 0, "Strata 0.2.2\n", ""

    with (
        patch("builtins.input", side_effect=input_recorder),
        patch.object(tools.utils, "run_command", side_effect=run_command),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
        patch.object(
            tools, "_build_sandbox_prefix", return_value=([], {"env": "/usr/bin/env"}, {})
        ),
        patch.object(tools, "_download_installer") as download_installer,
    ):
        with pytest.raises(RuntimeError, match="requires the Arapuca sandbox"):
            tools.cmd_tools_update("strata")

        assert prompts == []
        assert commands == []
        download_installer.assert_not_called()
        assert tools._is_managed_strata_installed()
        assert tools._strata_version() == "Strata 0.2.2"


def test_remove_warns_and_runs_without_sandbox_when_arapuca_is_missing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A missing Arapuca still removes Strata, after a no-sandbox warning."""
    root = tmp_path / "strata"
    _create_strata_install(root)
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tools, "_arapuca_available", lambda: False)

    def run_command(command: list[str], **kwargs) -> tuple[int, str, str]:
        assert "--" not in command
        assert command[0].endswith("/rm")
        assert command[1] == "-rf"
        assert {str(root / entry) for entry in tools._managed_entries("strata")} <= set(command)
        for entry in tools._managed_entries("strata"):
            path = root / entry
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(tools.utils, "run_command", side_effect=run_command),
    ):
        tools.cmd_tools_remove("strata")

    captured = capsys.readouterr()
    assert "🚨 arapuca is not available" in captured.err
    assert "removal will run with no sandbox" in captured.err
    assert "Removed Arkai-managed Strata" in captured.out
    assert not root.exists()


def test_install_with_arapuca_available_does_not_warn(tmp_path: Path, monkeypatch, capsys) -> None:
    """No no-sandbox warning when Arapuca can be resolved."""
    root = tmp_path / "strata"
    monkeypatch.setattr(tools, "get_strata_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(tools, "_arapuca_available", return_value=True),
        patch.object(tools, "_confirm", return_value=False),
    ):
        tools.cmd_tools_install("strata")

    captured = capsys.readouterr()
    assert "🚨" not in captured.err
    assert "cancelled" in captured.out.lower()


def test_build_sandbox_prefix_returns_empty_prefix_without_arapuca(
    tmp_path: Path, monkeypatch
) -> None:
    """Without Arapuca the sandbox prefix is empty and commands run on the host."""
    from arkai import agent

    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")

    with (
        patch.object(tools.config, "load_config", return_value={}),
        patch.object(tools, "_host_tool_paths", return_value={"rm": "/usr/bin/rm"}),
        patch.object(tools.shutil, "which", return_value=None),
        patch.object(tools, "_sandbox_paths", return_value=([], "/usr/bin")),
        patch.object(tools, "_arapuca_available", return_value=False),
        patch.object(agent, "_build_sandbox_cmd", return_value=["/arapuca", "run", "--"]) as build,
    ):
        prefix, tool_paths, environment = tools._build_sandbox_prefix(
            tmp_path, ("rm",), allow_network=False
        )

    assert prefix == []
    assert tool_paths == {"rm": "/usr/bin/rm"}
    assert environment == {}
    build.assert_not_called()


def test_build_sandbox_prefix_uses_arapuca_when_available(tmp_path: Path, monkeypatch) -> None:
    """With Arapuca resolved the sandbox command is built as usual."""
    from arkai import agent

    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")

    with (
        patch.object(tools.config, "load_config", return_value={}),
        patch.object(tools, "_host_tool_paths", return_value={"rm": "/usr/bin/rm"}),
        patch.object(tools.shutil, "which", return_value=None),
        patch.object(tools, "_sandbox_paths", return_value=([], "/usr/bin")),
        patch.object(tools, "_arapuca_available", return_value=True),
        patch.object(agent, "_build_sandbox_cmd", return_value=["/arapuca", "run", "--"]) as build,
    ):
        prefix, _tool_paths, _environment = tools._build_sandbox_prefix(
            tmp_path, ("rm",), allow_network=False
        )

    assert prefix == ["/arapuca", "run", "--"]
    build.assert_called_once()


def test_host_fallback_keeps_the_caller_command_without_symlink_resolution() -> None:
    """The host fallback runs the caller's command, not its symlink-resolved target.

    Distributions like Ubuntu 26 install GNU coreutils through symlinks
    (rm -> gnurm), so resolving the host path yields /usr/bin/gnurm. Only the
    Arapuca sandbox needs the resolved target, since it mounts the real file
    read-only and restricts PATH to the mount directories; the host fallback
    must execute the command exactly as the caller resolved it. The resolved
    tool map is injected instead of built from the host filesystem so the test
    creates no files or symlinks and reproduces on every machine.
    """
    commands: list[list[str]] = []

    def run_command(command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append(command)
        return 0, "", ""

    with (
        patch.object(tools, "_arapuca_available", return_value=False),
        patch.object(
            tools,
            "_build_sandbox_prefix",
            return_value=([], {"env": "/usr/bin/env", "rm": "/usr/bin/gnurm"}, {}),
        ),
        patch.object(tools.utils, "run_command", side_effect=run_command),
    ):
        tools.run_sandboxed_tool(
            Path("/install"),
            ("rm",),
            ["/usr/bin/rm", "-rf", "/install/bin"],
            allow_network=False,
        )

    assert commands[0][0] == "/usr/bin/rm"


def _create_splash_install(root: Path, version: str = "1.7.7") -> Path:
    """Create the managed layout produced by Arkai's Splash installer."""
    libexec = root / "libexec"
    (libexec / "install").mkdir(parents=True, exist_ok=True)
    (libexec / "install" / "models.py").touch()
    (libexec / "python" / "bin").mkdir(parents=True, exist_ok=True)
    (libexec / "python" / "bin" / "python3").touch()
    (libexec / "release.json").write_text(json.dumps({"version": version}))
    binary = root / "bin" / "splash"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    (root / "tmp").mkdir(exist_ok=True)
    return binary


def test_splash_version_comes_from_managed_release_metadata(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "splash"
    _create_splash_install(root, "1.7.7")
    monkeypatch.setattr(tools, "get_splash_root", lambda: root)

    assert tools._is_tool_installed("splash")
    assert tools._tool_version("splash") == "1.7.7"


def test_splash_version_rejects_broken_release_metadata(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "splash"
    _create_splash_install(root, "1.7.7")
    (root / "libexec" / "release.json").write_text("{not json")
    monkeypatch.setattr(tools, "get_splash_root", lambda: root)

    with pytest.raises(RuntimeError, match="Arkai-managed Splash"):
        tools._tool_version("splash")


def test_splash_install_rejects_non_apple_silicon(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tools, "get_splash_root", lambda: tmp_path / "splash")

    with (
        patch.object(tools, "_confirm") as confirm,
        patch.object(tools, "_run_sandboxed") as run,
    ):
        with pytest.raises(RuntimeError, match="Apple silicon macOS only"):
            tools.cmd_tools_install("splash")

    confirm.assert_not_called()
    run.assert_not_called()


def test_splash_install_downloads_verifies_and_extracts_in_sandbox(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Install uses the pinned release archive and its published checksum."""
    from arkai import model_splash

    root = tmp_path / "splash"
    monkeypatch.setattr(tools, "get_splash_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(tools.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(tools.shutil, "which", lambda _name: None)
    monkeypatch.setattr(tools, "_arapuca_available", lambda: True)
    sandbox_calls: list[dict] = []
    commands: list[list[str]] = []
    downloads: list[str] = []

    def download(name: str, destination: Path) -> None:
        downloads.append(name)
        if name.endswith("SHA256SUMS"):
            destination.write_text(
                f"{'a' * 64}  splash-1.7.7-arm64-macos26.tar.gz\n"
                f"{'b' * 64}  splash-1.7.7.arm64_tahoe.bottle.tar.gz\n"
            )

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        commands.append(command)
        text = " ".join(command)
        if "tar" in text and "-xzf" in text:
            extracted = root / "tmp" / "splash-1.7.7-arm64-macos26"
            (extracted / "install").mkdir(parents=True, exist_ok=True)
            (extracted / "python" / "bin").mkdir(parents=True, exist_ok=True)
            (extracted / "install" / "models.py").touch()
            (extracted / "release.json").write_text(json.dumps({"version": "1.7.7"}))
        elif "-a 256" in text:
            return 0, "a" * 64 + "\n", ""
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(tools, "_splash_latest_release", return_value="1.7.7"),
        patch.object(tools, "_download_splash_file", side_effect=download),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
    ):
        tools.cmd_tools_install("splash")

    assert downloads == ["1.7.7/splash-1.7.7-arm64-macos26.tar.gz", "1.7.7/SHA256SUMS"]
    assert sandbox_calls[0]["allow_network"] is True
    assert tools._is_tool_installed("splash")
    assert (root / "libexec" / "release.json").is_file()
    binary = tools.get_splash_binary()
    assert binary.is_file()
    assert "launcher.py" in binary.read_text()
    assert str(root / "libexec" / "python" / "bin" / "python3") in binary.read_text()
    output = capsys.readouterr().out
    assert "Splash install complete (1.7.7)" in output
    assert "inference.backend: splash" in output
    # Model management discovers the same managed executable for serving.
    monkeypatch.setattr(model_splash.utils, "get_pid_dir", lambda: str(tmp_path / "splash"))


def test_splash_latest_release_rejects_tags_with_shell_metacharacters() -> None:
    """A hostile release tag never reaches file names or shell commands."""
    with patch.object(
        tools.requests,
        "get",
        return_value=MagicMock(
            **{
                "raise_for_status.return_value": None,
                "json.return_value": {"tag_name": "1.0; touch /tmp/pwned"},
            }
        ),
    ):
        with pytest.raises(RuntimeError, match="unsupported characters"):
            tools._splash_latest_release()


def test_splash_latest_release_accepts_ordinary_tags() -> None:
    """Plain semver-style tags pass the charset gate unchanged."""
    with patch.object(
        tools.requests,
        "get",
        return_value=MagicMock(
            **{
                "raise_for_status.return_value": None,
                "json.return_value": {"tag_name": "1.7.7"},
            }
        ),
    ):
        assert tools._splash_latest_release() == "1.7.7"


def test_splash_install_refuses_archive_missing_from_checksums(tmp_path: Path, monkeypatch) -> None:
    """A release archive not listed in SHA256SUMS is never extracted."""
    root = tmp_path / "splash"
    monkeypatch.setattr(tools, "get_splash_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(tools.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(tools.shutil, "which", lambda _name: None)
    monkeypatch.setattr(tools, "_arapuca_available", lambda: True)

    def download(name: str, destination: Path) -> None:
        if name.endswith("SHA256SUMS"):
            destination.write_text(f"{'c' * 64}  unrelated.tar.gz\n")

    sandbox_calls: list[dict] = []
    with (
        patch("builtins.input", return_value="yes"),
        patch.object(tools, "_splash_latest_release", return_value="1.7.7"),
        patch.object(tools, "_download_splash_file", side_effect=download),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed") as run,
    ):
        with pytest.raises(RuntimeError, match="does not list"):
            tools.cmd_tools_install("splash")

    run.assert_not_called()
    # Only the empty managed skeleton exists; no release contents were placed.
    assert not any((root / "libexec").iterdir())


def test_splash_install_rejects_checksum_mismatch(tmp_path: Path, monkeypatch) -> None:
    """A digest that disagrees with the published checksum stops the install."""
    root = tmp_path / "splash"
    monkeypatch.setattr(tools, "get_splash_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(tools.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(tools.shutil, "which", lambda _name: None)
    monkeypatch.setattr(tools, "_arapuca_available", lambda: True)
    sandbox_calls: list[dict] = []

    def download(name: str, destination: Path) -> None:
        if name.endswith("SHA256SUMS"):
            destination.write_text(f"{'a' * 64}  splash-1.7.7-arm64-macos26.tar.gz\n")

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        if "-a 256" in " ".join(command):
            return 0, "f" * 64 + "\n", ""
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(tools, "_splash_latest_release", return_value="1.7.7"),
        patch.object(tools, "_download_splash_file", side_effect=download),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
    ):
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            tools.cmd_tools_install("splash")

    # The managed skeleton exists but no release contents were placed into it.
    assert not any((root / "libexec").iterdir())


def test_splash_update_replaces_previous_release(tmp_path: Path, monkeypatch) -> None:
    """Updating swaps libexec for the new release and rewrites the wrapper."""
    root = tmp_path / "splash"
    _create_splash_install(root, "1.7.6")
    monkeypatch.setattr(tools, "get_splash_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(tools.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(tools.shutil, "which", lambda _name: None)
    monkeypatch.setattr(tools, "_arapuca_available", lambda: True)
    sandbox_calls: list[dict] = []

    def download(name: str, destination: Path) -> None:
        if name.endswith("SHA256SUMS"):
            destination.write_text(f"{'a' * 64}  splash-1.7.7-arm64-macos26.tar.gz\n")

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        text = " ".join(command)
        if "tar" in text and "-xzf" in text:
            extracted = root / "tmp" / "splash-1.7.7-arm64-macos26"
            (extracted / "install").mkdir(parents=True, exist_ok=True)
            (extracted / "python" / "bin").mkdir(parents=True, exist_ok=True)
            (extracted / "install" / "models.py").touch()
            (extracted / "release.json").write_text(json.dumps({"version": "1.7.7"}))
        elif "-a 256" in text:
            return 0, "a" * 64 + "\n", ""
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(tools, "_splash_latest_release", return_value="1.7.7"),
        patch.object(tools, "_download_splash_file", side_effect=download),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
    ):
        tools.cmd_tools_update("splash")

    assert tools._tool_version("splash") == "1.7.7"
    # The previous release's engine binary is gone; the new release is in place.
    assert (root / "libexec" / "release.json").is_file()
    assert (root / "libexec" / "install" / "models.py").is_file()
    assert not (root / "tmp" / "splash-1.7.7-arm64-macos26").exists()


def test_splash_install_rejects_unsupported_release(tmp_path: Path, monkeypatch) -> None:
    """A future installer-interface family is refused even if the archive verified."""
    root = tmp_path / "splash"
    monkeypatch.setattr(tools, "get_splash_root", lambda: root)
    monkeypatch.setattr(tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(tools.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(tools.shutil, "which", lambda _name: None)
    monkeypatch.setattr(tools, "_arapuca_available", lambda: True)
    sandbox_calls: list[dict] = []

    def download(name: str, destination: Path) -> None:
        if name.endswith("SHA256SUMS"):
            destination.write_text(f"{'a' * 64}  splash-2.0.0-arm64-macos26.tar.gz\n")

    def run_sandboxed(prefix: list[str], command: list[str], **kwargs) -> tuple[int, str, str]:
        text = " ".join(command)
        if "tar" in text and "-xzf" in text:
            extracted = root / "tmp" / "splash-2.0.0-arm64-macos26"
            (extracted / "install").mkdir(parents=True, exist_ok=True)
            (extracted / "python" / "bin").mkdir(parents=True, exist_ok=True)
            (extracted / "install" / "models.py").touch()
            (extracted / "release.json").write_text(json.dumps({"version": "2.0.0"}))
        elif "-a 256" in text:
            return 0, "a" * 64 + "\n", ""
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(tools, "_splash_latest_release", return_value="2.0.0"),
        patch.object(tools, "_download_splash_file", side_effect=download),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools, "_run_sandboxed", side_effect=run_sandboxed),
    ):
        with pytest.raises(RuntimeError, match="unverified installer interface"):
            tools.cmd_tools_install("splash")


def test_splash_remove_deletes_only_managed_entries(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "splash"
    _create_splash_install(root)
    monkeypatch.setattr(tools, "get_splash_root", lambda: root)
    sandbox_calls: list[dict] = []

    def run_command(command: list[str], **kwargs) -> tuple[int, str, str]:
        assert command[0] == "/usr/bin/arapuca"
        assert command[1] == "run"
        child = command[command.index("--") + 1 :]
        assert child[0] == "/usr/bin/env"
        assert child[1] == "PATH=/usr/bin"
        rm_command = child[2:]
        assert rm_command[0].endswith("/rm")
        assert rm_command[1] == "-rf"
        for entry in rm_command[2:]:
            path = Path(entry)
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(
            tools, "_build_sandbox_prefix", side_effect=_fake_sandbox_builder(sandbox_calls)
        ),
        patch.object(tools.utils, "run_command", side_effect=run_command),
        patch.object(Path, "rmdir", return_value=None),
    ):
        tools.cmd_tools_remove("splash")

    assert not (root / "libexec").exists()
    assert not (root / "bin").exists()


def test_opencode_remove_deletes_only_managed_entries(tmp_path: Path, monkeypatch) -> None:
    """Removing OpenCode keeps working when other managed tools are registered."""
    from arkai import agent_opencode

    root = tmp_path / "opencode"
    binary = _create_opencode_install(root)
    monkeypatch.setattr(agent_opencode, "get_install_dir", lambda: root)

    def run_command(command: list[str], **kwargs) -> tuple[int, str, str]:
        assert command[1] == "-rf"
        for entry in command[2:]:
            path = Path(entry)
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        return 0, "", ""

    with (
        patch("builtins.input", return_value="yes"),
        patch.object(
            tools, "_build_sandbox_prefix", return_value=([], {"env": "/usr/bin/env"}, {})
        ),
        patch.object(tools.utils, "run_command", side_effect=run_command),
        patch.object(Path, "rmdir", return_value=None),
    ):
        tools.cmd_tools_remove("opencode")

    # rmdir is a no-op under test; every managed entry must be gone.
    assert not binary.exists()
    assert not (root / "tmp").exists()
    assert not (root / ".opencode").exists()
