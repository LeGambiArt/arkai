"""Steps for the GUI global (user-scope) configuration editor."""

import os
from typing import Any
from unittest.mock import patch

import yaml
from behave import given, then, when

import arkai.config as arkai_config
from arkai import config_web, utils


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


def _global_path():
    return os.path.join(utils.get_config_home(), "arkai.yaml")


def _expect_file(context):
    context.existing_files.add(_global_path())


@given("a global config file exists with:")  # ty: ignore[call-non-callable]
def step_global_config_exists(context):
    _expect_file(context)
    context.config_data = yaml.safe_load(context.text) if context.text else {}
    context.settings_hash = config_web.compute_hash(context.config_data)


@given("no global config file exists")  # ty: ignore[call-non-callable]
def step_no_global_config(context):
    context.config_data = None
    context.settings_hash = config_web.compute_hash({})
    context.existing_files.discard(_global_path())


@given("the global config file is modified on disk to:")  # ty: ignore[call-non-callable]
def step_global_config_modified(context):
    context.config_data = yaml.safe_load(context.text) if context.text else {}
    context.existing_files.add(_global_path())


@when("I load the global config")  # ty: ignore[call-non-callable]
def step_load_global_config(context):
    context.settings_result = config_web.load_global_config()
    context.settings_hash = context.settings_result["hash"]


@when("I save the global config with config:")  # ty: ignore[call-non-callable]
def step_save_global_config(context):
    config_data = yaml.safe_load(context.text) if context.text else {}
    body_hash = getattr(context, "settings_hash", None)
    if body_hash is None:
        body_hash = config_web.compute_hash(
            context.config_data if isinstance(context.config_data, dict) else {}
        )
    body = {
        "hash": body_hash,
        "config": config_data if isinstance(config_data, dict) else {},
        "custom_keys": getattr(context, "request_custom_keys", []),
    }
    context.settings_error = None
    context.settings_result = None
    with patch.object(arkai_config, "get_config_value", _real_get_config_value):
        try:
            context.settings_result = config_web.save_global_config(body)
        except config_web.GlobalConfigError as error:
            context.settings_error = error


@given("the request custom keys are:")  # ty: ignore[call-non-callable]
@when("the request custom keys are:")  # ty: ignore[call-non-callable]
def step_request_custom_keys(context):
    parsed = yaml.safe_load(context.text) if context.text else []
    assert isinstance(parsed, list), "custom keys must be a list of {key, yaml} entries"
    context.request_custom_keys = parsed


@then("the global configuration save succeeds")  # ty: ignore[call-non-callable]
def step_save_succeeds(context):
    assert context.settings_error is None, f"save failed: {context.settings_error}"
    assert context.settings_result and context.settings_result["written"] is True
    # A successful save rotates the hash for subsequent saves in this scenario.
    context.settings_hash = context.settings_result["hash"]
    context.request_custom_keys = []


@then('the global configuration save fails with "{text}"')  # ty: ignore[call-non-callable]
def step_save_fails(context, text):
    assert context.settings_error is not None, "save unexpectedly succeeded"
    assert not context.settings_error.conflict, "save conflicted instead of failing validation"
    assert any(
        text in error["message"] or text in error["key"] for error in context.settings_error.errors
    ), f"expected {text!r} in {context.settings_error.errors}"


@then("the global configuration save conflicts")  # ty: ignore[call-non-callable]
def step_save_conflicts(context):
    assert context.settings_error is not None, "save unexpectedly succeeded"
    assert context.settings_error.conflict is True


@then("the global configuration file contains:")  # ty: ignore[call-non-callable]
def step_global_config_contains(context):
    expected = yaml.safe_load(context.text) if context.text else {}
    assert context.config_data == expected, (
        f"global config mismatch:\nsaved:    {context.config_data}\nexpected: {expected}"
    )
