"""Tests for user skill-set directories configured via ``skills.directories``."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from arkai import (
    agent,
    agent_omp,
    agent_opencode,
    agent_pi,
    config,
)


def _skills_cfg(*directories: str) -> dict:
    """Return a minimal configuration with the given skill directories."""
    return {
        "inference": {"model": "model.gguf", "port": 8123},
        "skills": {"directories": list(directories)},
    }


class TestGetSkillsDirectories:
    def test_default_is_empty_list(self):
        assert config.get_skills_directories({}) == []

    def test_explicit_empty_list(self):
        assert config.get_skills_directories(_skills_cfg()) == []

    def test_expands_tilde(self, monkeypatch, tmp_path):
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()

        def _home(cls: type[Path]) -> Path:
            return tmp_path

        monkeypatch.setattr(Path, "home", classmethod(_home))

        assert config.get_skills_directories(_skills_cfg("~/skills")) == [str(skills_dir)]

    def test_relative_path_resolves_against_cwd(self, monkeypatch, tmp_path):
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        monkeypatch.chdir(tmp_path)

        assert config.get_skills_directories(_skills_cfg("./skills")) == [str(skills_dir)]

    def test_deduplicates_preserving_order(self, tmp_path):
        first = tmp_path / "first"
        second = tmp_path / "second"
        first.mkdir()
        second.mkdir()
        cfg = _skills_cfg(str(second), str(first), str(second), str(second))

        assert config.get_skills_directories(cfg) == [str(second), str(first)]

    def test_missing_directory_raises_naming_path(self, tmp_path):
        missing = tmp_path / "missing"
        with pytest.raises(RuntimeError, match=str(missing)):
            config.get_skills_directories(_skills_cfg(str(missing)))

    def test_file_instead_of_directory_raises(self, tmp_path):
        file_path = tmp_path / "file.txt"
        file_path.write_text("not a directory")
        with pytest.raises(RuntimeError, match=str(file_path)):
            config.get_skills_directories(_skills_cfg(str(file_path)))

    def test_non_list_raises(self):
        with pytest.raises(RuntimeError, match="skills.directories must be a list"):
            config.get_skills_directories({"skills": {"directories": "/tmp/skills"}})

    def test_non_string_entry_raises(self):
        with pytest.raises(RuntimeError, match="non-empty strings"):
            config.get_skills_directories({"skills": {"directories": [123]}})

    def test_empty_entry_raises(self):
        with pytest.raises(RuntimeError, match="non-empty strings"):
            config.get_skills_directories({"skills": {"directories": [""]}})

    def test_whitespace_entry_raises(self):
        with pytest.raises(RuntimeError, match="non-empty strings"):
            config.get_skills_directories({"skills": {"directories": ["   "]}})

    def test_skills_not_a_mapping_raises(self):
        with pytest.raises(RuntimeError, match="skills must be a mapping"):
            config.get_skills_directories({"skills": "nope"})


class TestValidateSkillsConfig:
    def test_missing_directory_is_an_error(self, tmp_path, capsys):
        missing = tmp_path / "missing"
        cfg = {
            "agent": {"name": "opencode", "mode": "local"},
            "inference": {"model": "model.gguf"},
            "skills": {"directories": [str(missing)]},
        }

        assert config.validate_config(cfg) is False
        assert str(missing) in capsys.readouterr().err

    def test_existing_directory_is_valid(self, tmp_path):
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        cfg = {
            "agent": {"name": "opencode", "mode": "local"},
            "inference": {"model": "model.gguf"},
            "skills": {"directories": [str(skills_dir)]},
        }

        assert config.validate_config(cfg) is True

    def test_non_list_directories_is_an_error(self, capsys):
        cfg = {
            "agent": {"name": "opencode", "mode": "local"},
            "inference": {"model": "model.gguf"},
            "skills": {"directories": "/tmp/skills"},
        }

        assert config.validate_config(cfg) is False
        assert "skills.directories" in capsys.readouterr().err

    def test_non_string_entry_is_an_error(self, capsys):
        cfg = {
            "agent": {"name": "opencode", "mode": "local"},
            "inference": {"model": "model.gguf"},
            "skills": {"directories": [1]},
        }

        assert config.validate_config(cfg) is False
        assert "skills.directories" in capsys.readouterr().err

    def test_skills_not_a_mapping_is_an_error(self, capsys):
        cfg = {
            "agent": {"name": "opencode", "mode": "local"},
            "inference": {"model": "model.gguf"},
            "skills": "nope",
        }

        assert config.validate_config(cfg) is False
        assert "skills" in capsys.readouterr().err


def test_opencode_config_includes_skills_directories(tmp_path: Path, monkeypatch) -> None:
    """OpenCode's per-run config lists configured skill directories."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()

    cfg = _skills_cfg(str(skills_dir))
    spec = agent_opencode.build_launch_spec("/agent", cfg, None, False, None)

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    assert config_data["skills"] == [str(skills_dir)]
    config_path.unlink()


def test_opencode_config_omits_skills_when_unconfigured(tmp_path: Path, monkeypatch) -> None:
    """OpenCode's per-run config omits the skills key when none are configured."""
    sessions = tmp_path / "sessions"
    monkeypatch.setattr(agent_opencode.os.path, "expanduser", lambda _: str(sessions))

    spec = agent_opencode.build_launch_spec("/agent", _skills_cfg(), None, False, None)

    config_path = Path(spec.environment["OPENCODE_CONFIG"])
    config_data = json.loads(config_path.read_text())
    assert "skills" not in config_data
    config_path.unlink()


def test_pi_passes_skill_flags_once_per_directory(tmp_path: Path, monkeypatch) -> None:
    """Pi receives one --skill flag per configured directory."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_agent_dir", lambda: agent_dir)

    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi", _skills_cfg(str(first), str(second)), None, False, str(tmp_path)
        )

    assert spec.command.count("--skill") == 2
    assert spec.command[spec.command.index("--skill") + 1] == str(first)
    second_flag = spec.command.index("--skill", spec.command.index("--skill") + 1)
    assert spec.command[second_flag + 1] == str(second)
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_pi_passes_skill_flags_with_prompt(tmp_path: Path, monkeypatch) -> None:
    """Pi's --skill flags precede prompt handling."""
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_agent_dir", lambda: agent_dir)

    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec(
            "/bin/pi",
            _skills_cfg(str(skills_dir)),
            None,
            False,
            str(tmp_path),
            prompt="hello",
        )

    assert spec.command.count("--skill") == 1
    skill_index = spec.command.index("--skill")
    prompt_index = spec.command.index("-p")
    assert skill_index < prompt_index
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_pi_omits_skill_flags_when_unconfigured(tmp_path: Path, monkeypatch) -> None:
    """Pi is invoked without --skill when no directories are configured."""
    agent_dir = tmp_path / "pi-agent"
    monkeypatch.setattr(agent_pi, "get_agent_dir", lambda: agent_dir)

    with patch("arkai.wtmcp.is_wtmcp_running", return_value=False):
        spec = agent_pi.build_launch_spec("/bin/pi", _skills_cfg(), None, False, str(tmp_path))

    assert "--skill" not in spec.command
    for path in spec.cleanup_paths:
        path.unlink(missing_ok=True)


def test_omp_overlay_includes_custom_directories(tmp_path: Path, monkeypatch) -> None:
    """OMP's per-run overlay carries skills.customDirectories."""
    agent_dir = tmp_path / "omp-agent"
    agent_dir.mkdir()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: agent_dir)

    spec = agent_omp.build_launch_spec("/bin/omp", _skills_cfg(str(skills_dir)), None, False, None)

    overlay = Path(spec.command[spec.command.index("--config") + 1])
    data = agent.utils.load_yaml(str(overlay))
    assert data == {
        "spelling": {"typoDetection": False, "autocomplete": False},
        "skills": {"customDirectories": [str(skills_dir)]},
    }
    assert overlay in spec.cleanup_paths
    overlay.unlink(missing_ok=True)


def test_omp_overlay_is_spelling_only_when_unconfigured(tmp_path: Path, monkeypatch) -> None:
    """OMP's per-run overlay stays byte-identical to spelling-only when no skills are set."""
    agent_dir = tmp_path / "omp-agent"
    agent_dir.mkdir()
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: agent_dir)

    spec = agent_omp.build_launch_spec("/bin/omp", _skills_cfg(), None, False, None)

    overlay = Path(spec.command[spec.command.index("--config") + 1])
    assert agent.utils.load_yaml(str(overlay)) == {
        "spelling": {"typoDetection": False, "autocomplete": False}
    }
    overlay.unlink(missing_ok=True)


def test_build_sandbox_cmd_mounts_skills_directories_read_only(tmp_path: Path, monkeypatch) -> None:
    """Configured skill directories are mounted read-only in sandboxes."""
    monkeypatch.setattr(agent.utils, "resolve_binary", lambda _: "/bin/arapuca")
    monkeypatch.setattr(agent.platform, "system", lambda: "Linux")
    workdir = tmp_path / "project"
    workdir.mkdir()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()

    command = agent._build_sandbox_cmd(
        _skills_cfg(str(skills_dir)),
        str(workdir),
        None,
        None,
        allow_network=False,
        allow_inference=False,
    )

    volumes = [
        command[index + 1] for index, argument in enumerate(command[:-1]) if argument == "-v"
    ]
    assert f"{skills_dir}:ro" in volumes


def test_build_sandbox_cmd_does_not_duplicate_mounted_skills_directory(
    tmp_path: Path, monkeypatch
) -> None:
    """A skills directory already mounted via volumes is not mounted twice."""
    monkeypatch.setattr(agent.utils, "resolve_binary", lambda _: "/bin/arapuca")
    monkeypatch.setattr(agent.platform, "system", lambda: "Linux")
    workdir = tmp_path / "project"
    workdir.mkdir()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    cfg = _skills_cfg(str(skills_dir))
    cfg["sandbox"] = {"volume": [f"{skills_dir}:ro"]}

    command = agent._build_sandbox_cmd(
        cfg,
        str(workdir),
        None,
        None,
        allow_network=False,
        allow_inference=False,
    )

    volumes = [
        command[index + 1] for index, argument in enumerate(command[:-1]) if argument == "-v"
    ]
    assert volumes.count(f"{skills_dir}:ro") == 1


def test_build_sandbox_cmd_missing_skills_directory_aborts(tmp_path: Path, monkeypatch) -> None:
    """A missing skills directory aborts sandbox construction before launch."""
    monkeypatch.setattr(agent.utils, "resolve_binary", lambda _: "/bin/arapuca")
    workdir = tmp_path / "project"
    workdir.mkdir()
    missing = tmp_path / "missing"

    with pytest.raises(RuntimeError, match=str(missing)):
        agent._build_sandbox_cmd(
            _skills_cfg(str(missing)),
            str(workdir),
            None,
            None,
        )


def test_omp_sandbox_keeps_skills_directories_in_sandbox_config(
    tmp_path: Path, monkeypatch
) -> None:
    """OMP keeps configured skills directories in the config passed to the sandbox builder."""
    agent_dir = tmp_path / "omp-agent"
    agent_dir.mkdir()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: agent_dir)
    with patch.object(agent, "_build_sandbox_cmd", return_value=["arapuca", "run", "--"]) as build:
        agent_omp.build_launch_spec(
            "/bin/omp", _skills_cfg(str(skills_dir)), None, True, str(tmp_path)
        )

    # The sandbox builder itself receives the skills directory through cfg;
    # build_sandbox_cmd derives the read-only mount from it.
    assert build.call_args.args[0]["skills"]["directories"] == [str(skills_dir)]


def test_omp_prompt_overlay_contains_skills_directory(tmp_path: Path, monkeypatch) -> None:
    """OMP prompt mode writes the skills customDirectories overlay."""
    agent_dir = tmp_path / "omp-agent"
    agent_dir.mkdir()
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    monkeypatch.setattr(agent_omp, "get_agent_dir", lambda: agent_dir)

    spec = agent_omp.build_launch_spec(
        "/bin/omp",
        _skills_cfg(str(skills_dir)),
        None,
        False,
        None,
        prompt="do the task",
    )

    overlay = Path(spec.command[spec.command.index("--config") + 1])
    data = agent.utils.load_yaml(str(overlay))
    assert data["skills"]["customDirectories"] == [str(skills_dir)]
    overlay.unlink(missing_ok=True)
