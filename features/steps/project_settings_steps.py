"""Steps for the GUI project-scope configuration editor."""

from typing import Any
from unittest.mock import patch

import yaml
from behave import given, then, when

import arkai.config as arkai_config
from arkai import config_web


def _real_get_config_value(config: dict, key: str, default: Any = None) -> Any:
    """Navigate the passed config dict (mirrors arkai.config.get_config_value).

    The behave environment replaces get_config_value with a mock rooted at
    context.config_data; merged-config validation needs the real navigation.
    """
    value = config
    for part in key.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return default
    return value


@given("a project config file exists with:")  # ty: ignore[call-non-callable]
def step_project_config_exists(context):
    context.config_data = yaml.safe_load(context.text) if context.text else {}
    context.project_hash = config_web.compute_hash(context.config_data)
    context.existing_files.add(".arkai.yaml")


@given("no project config file exists")  # ty: ignore[call-non-callable]
def step_no_project_config(context):
    context.config_data = None
    context.project_hash = config_web.compute_hash({})
    context.existing_files.discard(".arkai.yaml")


@given("the project config file is modified on disk to:")  # ty: ignore[call-non-callable]
def step_project_config_modified(context):
    context.config_data = yaml.safe_load(context.text) if context.text else {}
    context.existing_files.add(".arkai.yaml")


@given("the global configuration layer is:")  # ty: ignore[call-non-callable]
def step_global_layer(context):
    context.global_base = yaml.safe_load(context.text) if context.text else {}


@when("I load the project config")  # ty: ignore[call-non-callable]
def step_load_project_config(context):
    context.project_result = config_web.load_project_config(".")
    context.project_hash = context.project_result["hash"]


@when("I save the project config with config:")  # ty: ignore[call-non-callable]
def step_save_project_config(context):
    config_data = yaml.safe_load(context.text) if context.text else {}
    body_hash = getattr(context, "project_hash", None)
    if body_hash is None:
        body_hash = config_web.compute_hash(
            context.config_data if isinstance(context.config_data, dict) else {}
        )
    body = {
        "hash": body_hash,
        "config": config_data if isinstance(config_data, dict) else {},
        "custom_keys": getattr(context, "request_custom_keys", []),
    }
    if getattr(context, "request_delete", False):
        body["delete"] = True
    context.project_error = None
    context.project_result = None
    with (
        patch.object(arkai_config, "get_config_value", _real_get_config_value),
        patch.object(config_web, "global_user_config", lambda: getattr(context, "global_base", {})),
    ):
        try:
            context.project_result = config_web.save_project_config(body, ".")
        except config_web.GlobalConfigError as error:
            context.project_error = error


@then("the project configuration save succeeds")  # ty: ignore[call-non-callable]
def step_save_succeeds(context):
    assert context.project_error is None, f"save failed: {context.project_error}"
    assert context.project_result and context.project_result["written"] is True
    context.project_hash = context.project_result["hash"]
    context.request_custom_keys = []


@then('the project configuration save fails with "{text}"')  # ty: ignore[call-non-callable]
def step_save_fails(context, text):
    assert context.project_error is not None, "save unexpectedly succeeded"
    assert not context.project_error.conflict, "save conflicted instead of failing validation"
    assert any(
        text in error["message"] or text in error["key"] for error in context.project_error.errors
    ), f"expected {text!r} in {context.project_error.errors}"


@then("the project configuration save writes nothing")  # ty: ignore[call-non-callable]
def step_save_writes_nothing(context):
    assert context.project_error is None, f"save failed: {context.project_error}"
    assert context.project_result and context.project_result["written"] is False
    assert context.config_data is None, "an empty selection must not create or modify .arkai.yaml"


@when("I save the project config with an explicit delete request and config:")  # ty: ignore[call-non-callable]
def step_save_project_config_delete(context):
    context.request_delete = True
    try:
        step_save_project_config(context)
    finally:
        context.request_delete = False


@then("the project configuration save deletes the file")  # ty: ignore[call-non-callable]
def step_save_deletes_file(context):
    assert context.project_error is None, f"save failed: {context.project_error}"
    assert context.project_result and context.project_result.get("deleted") is True
    assert ".arkai.yaml" not in context.existing_files, ".arkai.yaml was unexpectedly left behind"


@then("the project configuration save conflicts")  # ty: ignore[call-non-callable]
def step_save_conflicts(context):
    assert context.project_error is not None, "save unexpectedly succeeded"
    assert context.project_error.conflict is True


@then("the project configuration file contains:")  # ty: ignore[call-non-callable]
def step_project_config_contains(context):
    expected = yaml.safe_load(context.text) if context.text else {}
    assert context.config_data == expected, (
        f"project config mismatch:\nsaved:    {context.config_data}\nexpected: {expected}"
    )
