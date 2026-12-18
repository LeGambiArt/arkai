"""Step definitions for skills.directories configuration scenarios."""

import ast

from behave import given


@given('a valid .arkai.yaml file with skills directories "{directory}"')  # ty: ignore[call-non-callable]
def step_valid_config_with_skills_directories(context, directory):
    """Configure a valid arkai.yaml with a single skills directory."""
    context.config_file = ".arkai.yaml"
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"backend": "llama-cpp", "model": "test.gguf"},
        "skills": {"directories": [directory]},
    }


@given("a valid .arkai.yaml file with skills directories [{entries}]")  # ty: ignore[call-non-callable]
def step_valid_config_with_skills_directories_list(context, entries):
    """Configure a valid arkai.yaml with a list of skills directory entries."""
    try:
        parsed = ast.literal_eval(f"[{entries}]")
    except (ValueError, SyntaxError):
        parsed = [entry.strip() for entry in entries.split(",")]
    context.config_file = ".arkai.yaml"
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"backend": "llama-cpp", "model": "test.gguf"},
        "skills": {"directories": parsed},
    }


@given('a valid .arkai.yaml file with skills directories value "{value}"')  # ty: ignore[call-non-callable]
def step_valid_config_with_skills_directories_value(context, value):
    """Configure a valid arkai.yaml with a non-list skills.directories value."""
    context.config_file = ".arkai.yaml"
    context.config_data = {
        "agent": {"name": "opencode"},
        "inference": {"backend": "llama-cpp", "model": "test.gguf"},
        "skills": {"directories": value},
    }


@given('the directory "{directory}" exists')  # ty: ignore[call-non-callable]
def step_directory_exists(context, directory):
    """Register a mocked skills directory as existing.

    Behave's filesystem mocks prevent real directory creation, so the
    directory is registered in context.existing_files with a trailing
    separator, which the mocked os.path.isdir recognizes.
    """
    normalized = directory.rstrip("/")
    context.existing_files.add(f"{normalized}/")
