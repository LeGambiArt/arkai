"""Strata model references and the Strata CLI-backed model store.

Strata selects models by family and size (``strata launch --family F
--model S``) rather than a provider-qualified repository. Arkai keeps its
reference grammar consistent with the other providers: ``strata:family:size``
qualified, ``family:size`` when the backend is Strata, and a bare catalog ID
as the legacy form. Strata owns its model cache; Arkai never deletes files it
does not own.
"""

import json
import re
from typing import Any

from arkai import inference, utils

_FAMILY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_SIZE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def strata_model_parts(reference: str) -> tuple[str, str] | None:
    """Return ``(family, size)`` for a Strata family selection, or None.

    Accepts the qualified ``strata:family:size`` form and the bare
    ``family:size`` form. A single token without a colon is the legacy
    catalog-ID form and returns None. Anything else raises ``ValueError``.
    """
    if not isinstance(reference, str) or not reference:
        raise ValueError("Strata model reference is empty")
    value = reference
    if value.startswith("strata:"):
        value = value[len("strata:") :]
        if ":" not in value:
            raise ValueError(
                "Strata model must be strata:family:size, family:size, or a catalog ID"
            )
    parts = value.split(":")
    if len(parts) > 2:
        raise ValueError("Strata model must be strata:family:size, family:size, or a catalog ID")
    if len(parts) != 2:
        return None
    family, size = parts
    if not _FAMILY.fullmatch(family) or not _SIZE.fullmatch(size):
        raise ValueError("Strata model must name a family and a size, such as strata:qwen:iq2_xs")
    return family, size


def is_strata_qualified(reference: str) -> bool:
    """Return whether the reference is explicitly Strata-qualified."""
    return isinstance(reference, str) and reference.startswith("strata:")


def strata_model_reference(reference: str) -> str:
    """Normalize any accepted Strata selection to the qualified form."""
    parts = strata_model_parts(reference)
    if parts is None:
        return reference
    family, size = parts
    return f"strata:{family}:{size}"


def check_backend(reference: str, backend: str | None) -> None:
    """Refuse an explicitly qualified reference on another backend."""
    if is_strata_qualified(reference) and backend is not None and backend != "strata":
        raise ValueError(
            f"'{reference}' requires inference.backend: strata (selected backend: {backend})"
        )


def _strata_binary() -> str:
    """Resolve the Strata CLI through the same chain used to launch it."""
    path = inference._strata_cli_path()
    if path is None:
        raise RuntimeError(
            "Strata is not installed; use 'arkai tools install strata' or set inference.path"
        )
    return path


class StrataModelStore:
    """Manage Strata selections through Strata's supported CLI."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg

    def _run(self, command: list[str], description: str, timeout: int = 120) -> dict:
        """Run one Strata CLI command and parse its JSON response."""
        binary = _strata_binary()
        code, stdout, stderr = utils.run_command([binary, *command], capture=True, timeout=timeout)
        if code != 0:
            detail = (stderr or "").strip() or (stdout or "").strip() or f"exit code {code}"
            raise RuntimeError(f"Could not {description}: {detail}")
        try:
            result = json.loads(stdout)
        except ValueError as error:
            raise RuntimeError(
                f"Strata returned an invalid response while: {description}"
            ) from error
        if not isinstance(result, dict):
            raise RuntimeError(f"Strata returned an invalid response while: {description}")
        return result

    def list_models(self) -> list[dict[str, Any]]:
        """List installed Strata models through 'strata models list'."""
        result = self._run(["models", "list", "--output", "json"], "list Strata models")
        models = result.get("models")
        if not isinstance(models, list):
            raise RuntimeError("Strata returned an invalid model list")
        return models

    def download(self, reference: str) -> str:
        """Download a selection into Strata's model store through its launch plan."""
        from arkai.inference_strata import StrataBackend

        parts = strata_model_parts(reference)
        if parts is None:
            raise ValueError(
                "Strata download requires a family selection such as strata:qwen:iq2_xs"
            )
        family, size = parts
        backend = StrataBackend()
        binary = _strata_binary()
        plan_command = [
            binary,
            "launch",
            "--family",
            family,
            "--model",
            size,
            "--plan",
            "--access",
            "local",
            "--tune",
            "skip",
            "--no-tui",
            "--output",
            "json",
        ]
        code, stdout, stderr = utils.run_command(plan_command, capture=True, timeout=120)
        if code != 0:
            detail = (stderr or "").strip() or (stdout or "").strip() or f"exit code {code}"
            raise RuntimeError(f"Could not check the Strata launch plan: {detail}")
        response = backend.parse_json_output(stdout, "checking the launch plan")
        if response.get("ok") is not True or not isinstance(response.get("plan"), dict):
            raise RuntimeError("Strata's launch plan did not report provisioning requirements")
        plan = response["plan"]
        download = plan.get("download")
        if not isinstance(download, dict):
            raise RuntimeError("Strata's launch plan did not report provisioning requirements")
        amount = download.get("gb")
        needs_provisioning = (
            not isinstance(amount, (int, float))
            or amount > 0
            or download.get("engine_usable") is not True
            or download.get("engine_missing") is True
        )
        if not needs_provisioning:
            utils.info(f"strata:{family}:{size} is already available in Strata's model store")
            return f"strata:{family}:{size}"
        download_text = download.get("text")
        if isinstance(download_text, str) and download_text:
            utils.info(download_text)
        # Provision through the launch flow with Strata's own consent flag,
        # then stop the transient profile.
        launch_command = [
            binary,
            "launch",
            "--family",
            family,
            "--model",
            size,
            "--access",
            "local",
            "--tune",
            "skip",
            "--no-tui",
            "--output",
            "json",
            "--yes",
        ]
        code, stdout, stderr = utils.run_command(launch_command, capture=True, timeout=None)
        if code != 0:
            detail = (stderr or "").strip() or (stdout or "").strip() or f"exit code {code}"
            raise RuntimeError(f"Strata model download failed: {detail}")
        response = backend.parse_json_output(stdout, "downloading the model")
        if response.get("ok") is not True:
            raise RuntimeError("Strata model download failed")
        profile = response.get("profile")
        if isinstance(profile, str) and profile.startswith("launch-"):
            stop_command = backend.build_stop_command(binary, profile)
            utils.run_command(stop_command, capture=True, timeout=30)
        utils.info(f"Downloaded strata:{family}:{size} into Strata's model store")
        return f"strata:{family}:{size}"

    def resolve(self, reference: str) -> str:
        """Report whether a selection exists in Strata's installed models."""
        parts = strata_model_parts(reference)
        if parts is None:
            raise ValueError(
                "Strata resolve requires a family selection such as strata:qwen:iq2_xs"
            )
        family, size = parts
        for entry in self.list_models():
            if not isinstance(entry, dict):
                continue
            entry_family = entry.get("family")
            entry_size = entry.get("model") or entry.get("size")
            if entry_family == family and entry_size == size:
                path = entry.get("path")
                if isinstance(path, str) and path:
                    return path
                return f"strata:{family}:{size} (managed by Strata)"
        raise RuntimeError(
            f"Strata model not found: strata:{family}:{size}; "
            "download it with `arkai model download --backend strata "
            "strata:" + f"{family}:{size}`"
        )

    def remove(self, reference: str) -> None:
        """Refuse removal: Strata owns its model store."""
        raise RuntimeError(
            "Strata manages its own model store; remove models with the Strata "
            "app or CLI. Arkai only removes models it owns."
        )
