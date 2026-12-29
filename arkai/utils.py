"""Shared utilities: paths, processes, GPU detection, YAML, errors."""

import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from enum import Enum
from pathlib import Path

import yaml


class MessageLevel(Enum):
    """Message verbosity level."""

    ERROR = 0
    WARN = 1
    INFO = 2


_message_level = MessageLevel.INFO


def set_message_level(level: MessageLevel) -> None:
    """Set global message verbosity level.

    Args:
        level: MessageLevel to set
    """
    global _message_level
    _message_level = level


def get_message_level() -> MessageLevel:
    """Get current message verbosity level.

    Returns:
        Current MessageLevel
    """
    return _message_level


def get_config_home() -> str:
    """Return config directory path (~/.arkai or XDG_CONFIG_HOME/arkai)."""
    xdg = os.getenv("XDG_CONFIG_HOME")
    if xdg:
        return os.path.join(xdg, "arkai")

    home = os.getenv("HOME")
    if not home:
        raise RuntimeError("HOME environment variable not set")

    # macOS: ~/.config/arkai
    return os.path.join(home, ".config", "arkai")


def get_data_home() -> str | None:
    """Return data directory path (~/.local/share/arkai, never XDG_DATA_HOME)."""
    home = os.getenv("HOME")
    if not home:
        raise RuntimeError("HOME not set")

    return os.path.join(home, ".local", "share", "arkai")


def get_pid_dir() -> str:
    """Return PID directory path (~/.local/state/arkai)."""
    home = os.getenv("HOME")
    if not home:
        raise RuntimeError("HOME environment variable not set")

    return os.path.join(home, ".local", "state", "arkai")


def detect_gpu() -> str:
    """Detect GPU type: metal (arm64 macOS), cuda, rocm, or cpu."""
    system = platform.system()

    if system == "Darwin":
        # Check for arm64 (Apple Silicon)
        code, stdout, _ = run_command(["sysctl", "-n", "hw.optional.arm64"])
        if code == 0 and stdout.strip() == "1":
            return "metal"

    elif system == "Linux":
        # Check NVIDIA CUDA
        if shutil.which("nvidia-smi"):
            code, _, _ = run_command(["nvidia-smi"])
            if code == 0:
                return "cuda"

        # Check AMD ROCm
        if shutil.which("rocm-smi"):
            code, _, _ = run_command(["rocm-smi"])
            if code == 0:
                return "rocm"

    return "cpu"


def is_port_in_use(port: int) -> bool:
    """Check if port is already bound."""
    code, _, _ = run_command(["lsof", "-i", f":{port}"], capture=False)
    return code == 0


def run_command(
    cmd: list,
    capture: bool = True,
    timeout: int | None = 30,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run subprocess command, return (exit_code, stdout, stderr).

    Raises RuntimeError on timeout or command not found.

    Args:
        cmd: Command to run as list of strings
        capture: Whether to capture output (default True)
        timeout: Timeout in seconds (default 30); None for no timeout
        env: Optional environment variables for the command
    """
    try:
        result = subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            timeout=timeout,
            env=env,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"Command timeout: {' '.join(cmd)}") from e
    except FileNotFoundError as e:
        raise RuntimeError(f"Command not found: {cmd[0]}") from e


def load_yaml(path: str) -> dict:
    """Load and parse YAML file; raises exception if not found or invalid."""
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
            return data or {}
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {path}")
    except yaml.YAMLError as e:
        raise RuntimeError(str(e))


def save_yaml(path: str, data: dict) -> None:
    """Write data to YAML file, creating parent directories if needed. Raises on failure."""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
    except (OSError, yaml.YAMLError) as e:
        raise RuntimeError(f"Failed to write YAML to {path}: {e}") from e


def merge_configs(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base; override wins."""
    result = base.copy()
    for key, value in override.items():
        if key == "api_key":
            # Credential sources are tagged unions; merge the selected source as a whole.
            result[key] = value
        elif key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result


def read_pid(path: str) -> int | None:
    """Read PID from file; return None if not found or invalid."""
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def write_pid(path: str, pid: int) -> None:
    """Write PID to file, creating parent directories if needed. Raises on failure."""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(str(pid))
    except OSError as e:
        raise RuntimeError(f"Failed to write PID to {path}: {e}") from e


def kill_process(pid: int) -> bool:
    """Kill process by PID; return True if successful."""
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except (ProcessLookupError, OSError):
        return False


def is_process_running(pid: int) -> bool:
    """Return whether a process exists for the given PID."""
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, OSError):
        return False


def _reap_child_process(pid: int) -> bool:
    """Reap a stopped child process and report whether it was reaped."""
    try:
        waited_pid, _ = os.waitpid(pid, os.WNOHANG)
        return waited_pid == pid
    except (ChildProcessError, OSError):
        # The process may have been started by another process, so it is not
        # necessarily waitable by this process.
        return False


def wait_for_process_stop(pid: int, timeout_secs: float = 10.0) -> bool:
    """Wait for a process to stop after SIGTERM, escalating to SIGKILL if needed.

    Call this after sending SIGTERM via kill_process(). Polls for termination up to
    timeout_secs, then sends SIGKILL and waits a further 2 seconds.

    Args:
        pid: Process ID to wait for
        timeout_secs: Seconds to poll before escalating to SIGKILL

    Returns:
        True if the process has stopped, False if still alive after SIGKILL
    """
    poll_interval = 0.5
    polls = max(1, int(timeout_secs / poll_interval))

    for _ in range(polls):
        if _reap_child_process(pid):
            return True
        if not is_process_running(pid):
            return True
        time.sleep(poll_interval)

    # Escalate to SIGKILL
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        return True

    for _ in range(4):
        if _reap_child_process(pid):
            return True
        if not is_process_running(pid):
            return True
        time.sleep(0.5)

    return False


def error(msg: str, code: int = 1) -> None:
    """Print error to stderr and exit with code."""
    if _message_level.value >= MessageLevel.ERROR.value:
        print(f"Error: {msg}", file=sys.stderr)


def warn(msg: str) -> None:
    """Print warning to stderr."""
    if _message_level.value >= MessageLevel.WARN.value:
        print(f"Warning: {msg}", file=sys.stderr)


def info(msg: str) -> None:
    """Print info message to stdout."""
    if _message_level.value >= MessageLevel.INFO.value:
        print(msg, flush=True)


def progress(msg: str) -> None:
    """Replace the current terminal line with an immediate progress update."""
    if _message_level.value >= MessageLevel.INFO.value:
        print(f"\r\033[K{msg}", end="", flush=True)


VALID_VOLUME_FLAGS = {"ro", ""}


def expand_home_path(value: str) -> str:
    """Expand a leading ``~/`` using the current user's home directory."""
    if value.startswith("~/"):
        return f"{Path.home()}{value[1:]}"
    return value


def expand_home_volume(volume: str) -> str:
    """Expand and resolve the path of a volume mount while preserving its flag."""
    path, separator, flag = volume.partition(":")
    path = expand_home_path(path)
    if path.startswith("/"):
        path = str(Path(path).resolve())
    return f"{path}{separator}{flag}"


def clean_volumes(volumes) -> list:
    """Trim and validate a list of volume mount strings.

    Returns the cleaned list (trimmed, non-empty entries, order preserved).
    Raises ValueError with the validation message on bad input.
    """
    if volumes is None:
        return []
    if not isinstance(volumes, list):
        raise ValueError("volumes must be a list of strings")
    cleaned = []
    for entry in volumes:
        if not isinstance(entry, str):
            raise ValueError(f"Volume entry must be a string, got {entry!r}")
        entry = entry.strip()
        if entry:
            cleaned.append(entry)
    error = validate_volumes(cleaned)
    if error:
        raise ValueError(error)
    return cleaned


def validate_volumes(volumes: list) -> str | None:
    """Validate a list of volume mount strings.

    Args:
        volumes: List of volume strings in format "/path" or "/path:ro"

    Returns:
        Error message string if invalid, None if valid.
    """
    seen_paths: dict = {}
    for vol in volumes:
        if not isinstance(vol, str) or not vol:
            return f"Volume entry must be a non-empty string, got {vol!r}"
        parts = vol.split(":", 1)
        path = parts[0]
        flag = parts[1] if len(parts) > 1 else ""
        if not path.startswith(("/", "~/")):
            return f"Volume path must be absolute or start with '~/': got {path!r}"
        if flag not in VALID_VOLUME_FLAGS:
            return f"Unsupported volume flag {flag!r} in {vol!r}; supported: 'ro'"
        if path in seen_paths:
            if seen_paths[path] != flag:
                return (
                    f"Volume path {path!r} specified with conflicting flags: "
                    f"{seen_paths[path]!r} and {flag!r}"
                )
        else:
            seen_paths[path] = flag
    return None


def validate_environment(environment: object) -> str | None:
    """Validate a sandbox environment dict.

    Args:
        environment: Value from config; must be a dict with scalar values.

    Returns:
        Error message string if invalid, None if valid.
    """
    if not isinstance(environment, dict):
        return f"environment must be a mapping, got {type(environment).__name__}"
    for key, value in environment.items():
        if isinstance(value, (dict, list)):
            return f"environment value for key {key!r} must be a scalar, got {type(value).__name__}"
    return None


_TOKEN_SIZE_PATTERN = re.compile(r"^([0-9]+)([km])?$")


def parse_token_size(value: object) -> int | None:
    """Parse a token count from an integer or a K/M size-unit string.

    Supports:
    - Plain integers (e.g., 65536)
    - String with 'k' suffix for kilotokens (e.g., "50k" = 51200)
    - String with 'm' suffix for megatokens (e.g., "1M" = 1048576)

    Args:
        value: The value to parse (int, str, or other)

    Returns:
        Parsed integer value, or None if parsing fails.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        if not isinstance(value, str):
            return None
        match = _TOKEN_SIZE_PATTERN.fullmatch(value.strip().lower())
        if match is None:
            return None
        number = int(match.group(1))
        suffix = match.group(2)
        if suffix == "k":
            number *= 1024
        elif suffix == "m":
            number *= 1024 * 1024
        value = number
    return value if value > 0 else None


def resolve_binary(binary_path: str, search_path: bool = True) -> str:
    """Resolve binary path: expand tilde, return absolute path.

    If path is absolute or relative with directory separators, use as-is.
    If path is a simple name and ``search_path`` is true, try to find it in PATH.
    When ``search_path`` is false, an explicitly configured simple name is
    returned unchanged for the process launcher to resolve.
    Error if not found.

    Args:
        binary_path: Path to binary (e.g., "llama-server", "/usr/bin/llama-server",
                     "~/custom/bin/llama")

    Returns:
        Absolute path to binary

    Raises:
        RuntimeError if binary not found
    """
    # Expand tilde
    expanded = os.path.expanduser(binary_path)

    # If already absolute, verify it exists
    if os.path.isabs(expanded):
        if os.path.exists(expanded) and os.access(expanded, os.X_OK):
            return expanded
        raise RuntimeError(f"Binary not found or not executable: {expanded}")

    # If contains directory separator, treat as relative path
    if os.sep in expanded:
        abs_path = os.path.abspath(expanded)
        if os.path.exists(abs_path) and os.access(abs_path, os.X_OK):
            return abs_path
        raise RuntimeError(f"Binary not found or not executable: {abs_path}")

    if not search_path:
        return expanded

    # Simple name: search in PATH
    found = shutil.which(expanded)
    if found:
        return found

    raise RuntimeError(f"Binary not found in PATH: {expanded}")
