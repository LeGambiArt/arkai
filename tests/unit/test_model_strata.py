"""Tests for Strata model references and the CLI-backed Strata model store."""

from unittest.mock import patch

import pytest

import arkai.inference as inference_module
from arkai import model_strata
from arkai.model_strata import StrataModelStore


def _patch_binary(path):
    """Resolve the Strata CLI to a fixed path (or None for 'not installed')."""
    return patch.object(inference_module, "_strata_cli_path", return_value=path)


def _patch_run_command(result=None, side_effect=None):
    """Replace the store's command runner with a canned response."""
    return patch.object(
        model_strata.utils,
        "run_command",
        return_value=result,
        side_effect=side_effect,
    )


@pytest.mark.parametrize(
    "reference,expected",
    [
        ("strata:qwen:iq2_xs", ("qwen", "iq2_xs")),
        ("qwen:iq2_xs", ("qwen", "iq2_xs")),
        ("strata:unsloth:UD-Q5_K_XL", ("unsloth", "UD-Q5_K_XL")),
        ("ornith:Q4_K_M", ("ornith", "Q4_K_M")),
        ("nvfp4:NVFP4", ("nvfp4", "NVFP4")),
        ("strata:gyro:Gyro-S", ("gyro", "Gyro-S")),
    ],
)
def test_family_selection_forms_parse_to_family_and_size(reference, expected):
    """Qualified and bare family selections are equivalent."""
    assert model_strata.strata_model_parts(reference) == expected


@pytest.mark.parametrize("reference", ["q2_0", "qwen3.8-flash-next-q2_0"])
def test_legacy_catalog_ids_are_not_family_selections(reference):
    """A single token without a colon is the legacy catalog-ID form."""
    assert model_strata.strata_model_parts(reference) is None


@pytest.mark.parametrize(
    "reference",
    [
        "strata:qwen",
        "strata:qwen:iq2_xs:extra",
        "qwen:iq2_xs:extra",
        "qwen:",
        ":iq2_xs",
        "strata::iq2_xs",
        "strata:qwen:",
        "",
        "strata:qwen:../evil",
        "strata:../evil:iq2_xs",
    ],
)
def test_malformed_references_are_rejected(reference):
    """Malformed selections cannot reach the Strata CLI."""
    with pytest.raises(ValueError, match="Strata model"):
        model_strata.strata_model_parts(reference)


@pytest.mark.parametrize(
    "reference,expected",
    [
        ("strata:qwen:iq2_xs", "strata:qwen:iq2_xs"),
        ("qwen:iq2_xs", "strata:qwen:iq2_xs"),
        ("q2_0", "q2_0"),
    ],
)
def test_normalization_qualifies_family_selections(reference, expected):
    """State comparisons use one canonical form per selection."""
    assert model_strata.strata_model_reference(reference) == expected


def test_qualified_reference_is_detected():
    """An explicit strata: prefix marks the reference as Strata-qualified."""
    assert model_strata.is_strata_qualified("strata:qwen:iq2_xs")
    assert not model_strata.is_strata_qualified("qwen:iq2_xs")
    assert not model_strata.is_strata_qualified("q2_0")


def test_check_backend_refuses_qualified_reference_on_other_backends():
    """A strata: reference cannot silently select another backend's model."""
    with pytest.raises(ValueError, match="inference.backend: strata"):
        model_strata.check_backend("strata:qwen:iq2_xs", "llama-cpp")
    model_strata.check_backend("strata:qwen:iq2_xs", "strata")
    model_strata.check_backend("strata:qwen:iq2_xs", None)


def test_store_list_parses_installed_models():
    """Listing surfaces Strata's installed families and sizes as references."""
    store = StrataModelStore({})
    response = (
        '{"models": [{"family": "qwen", "model": "iq2_xs", "installed": true},'
        ' {"family": "ornith", "model": "Q4_K_M", "installed": false}]}'
    )
    with (
        _patch_binary("/bin/strata"),
        _patch_run_command((0, response, "")),
    ):
        models = store.list_models()
    assert [entry["family"] for entry in models] == ["qwen", "ornith"]


def test_store_list_reports_invalid_responses():
    """A non-list model inventory is refused, not partially trusted."""
    store = StrataModelStore({})
    with (
        _patch_binary("/bin/strata"),
        _patch_run_command((0, '{"models": "nope"}', "")),
    ):
        with pytest.raises(RuntimeError, match="invalid model list"):
            store.list_models()


def test_store_download_requires_a_family_selection():
    """The legacy catalog ID cannot be pre-provisioned through model download."""
    with pytest.raises(ValueError, match="family selection"):
        StrataModelStore({}).download("q2_0")


def test_store_download_provisions_directly_without_a_gate():
    """A plan that needs downloads provisions without an extra consent flag."""
    plan = '{"ok": true, "plan": {"download": {"gb": 22, "engine_usable": true}}}'
    launch = '{"ok": true, "profile": "launch-qwen-iq2-xs"}'
    store = StrataModelStore({})

    def run_command(command, **_kwargs):
        if "--plan" in command:
            return 0, plan, ""
        if "--stop" in command:
            return 0, "", ""
        return 0, launch, ""

    with (
        _patch_binary("/bin/strata"),
        _patch_run_command(side_effect=run_command),
        patch(
            "arkai.inference_strata.utils.resolve_binary",
            return_value="/bin/strata",
        ),
    ):
        assert store.download("strata:qwen:iq2_xs") == "strata:qwen:iq2_xs"


def test_store_download_reports_already_available_selection():
    """A fully provisioned selection needs no download and starts nothing."""
    plan = (
        '{"ok": true, "plan": {"download": {"gb": 0, "engine_usable": true,'
        ' "engine_missing": false}}}'
    )
    store = StrataModelStore({})
    with (
        _patch_binary("/bin/strata"),
        _patch_run_command((0, plan, "")) as run,
    ):
        assert store.download("qwen:iq2_xs") == "strata:qwen:iq2_xs"
    # Only the plan ran; no launch was attempted.
    assert len(run.call_args_list) == 1
    assert "--plan" in run.call_args_list[0].args[0]


def test_store_download_provisions_and_stops_profile():
    """The download launches and stops the transient provisioning profile."""
    plan = (
        '{"ok": true, "plan": {"download": {"gb": 22, "engine_usable": false,'
        ' "engine_missing": true}}}'
    )
    launch = '{"ok": true, "profile": "launch-qwen-iq2-xs"}'
    store = StrataModelStore({})
    commands = []

    def run_command(command, **_kwargs):
        commands.append(command)
        if "--plan" in command:
            return 0, plan, ""
        if "--stop" in command:
            return 0, "", ""
        return 0, launch, ""

    with (
        _patch_binary("/bin/strata"),
        _patch_run_command(side_effect=run_command),
        patch(
            "arkai.inference_strata.utils.resolve_binary",
            return_value="/bin/strata",
        ),
    ):
        assert store.download("strata:qwen:iq2_xs") == "strata:qwen:iq2_xs"
    assert "--yes" in commands[1]
    assert commands[2][1] == "launch"
    assert "--stop" in commands[2]


def test_store_download_surfaces_launch_failure():
    """A failed provisioning launch is reported with Strata's output."""
    plan = '{"ok": true, "plan": {"download": {"gb": 5}}}'
    store = StrataModelStore({})

    def run_command(command, **_kwargs):
        if "--plan" in command:
            return 0, plan, ""
        return 1, "", "engine download failed"

    with (
        _patch_binary("/bin/strata"),
        _patch_run_command(side_effect=run_command),
    ):
        with pytest.raises(RuntimeError, match="engine download failed"):
            store.download("strata:qwen:iq2_xs")


def test_store_resolve_reports_path_or_managed_state():
    """Resolve surfaces Strata's path when reported, else the managed reference."""
    response = (
        '{"models": [{"family": "qwen", "model": "iq2_xs", "path": "/strata/qwen"},'
        ' {"family": "ornith", "model": "Q4_K_M"}]}'
    )
    store = StrataModelStore({})
    with (
        _patch_binary("/bin/strata"),
        _patch_run_command((0, response, "")),
    ):
        assert store.resolve("qwen:iq2_xs") == "/strata/qwen"
        assert store.resolve("strata:ornith:Q4_K_M") == "strata:ornith:Q4_K_M (managed by Strata)"
        with pytest.raises(RuntimeError, match="not found"):
            store.resolve("strata:missing:size")


def test_store_remove_refuses_to_touch_strata_owned_files():
    """Arkai never deletes files owned by Strata's model store."""
    with pytest.raises(RuntimeError, match="Strata manages its own model store"):
        StrataModelStore({}).remove("strata:qwen:iq2_xs")


def test_store_requires_a_resolvable_strata_cli():
    """An absent Strata CLI gives an actionable store error."""
    with _patch_binary(None):
        with pytest.raises(RuntimeError, match="not installed"):
            StrataModelStore({}).list_models()
