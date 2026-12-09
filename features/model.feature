Feature: Model Management
  Scenario: Download a complete native Splash installation
    Given the Splash model installer bridge is available
    When I download a model through the Splash store
    Then the native model operation is "download"

  Scenario: Include native installations in the normal model inventory
    Given the Splash model installer bridge is available
    When I list the combined Arkai model inventory
    Then the native model reference is listed

  Scenario: Resolve and remove native Splash selections
    Given the Splash model installer bridge is available
    When I resolve a model through the Splash store
    Then the native model operation is "resolve"
    When I remove a model through the Splash store
    Then the native model operation is "remove"

  Scenario: Preview native cache collection
    Given the Splash model installer bridge is available
    When I preview native Splash cache pruning
    Then the native model operation is "prune"
    And native cache pruning is a dry run

  Scenario: List available models
    Given a clean models directory
    When I run "arkai model list"
    Then the exit code is 0
    And the output contains "No models found"

  Scenario: Download a model from HuggingFace
    Given a clean models directory
    When I run "arkai model download hf:ibm-granite/granite-4.1-8b-instruct-GGUF"
    Then the exit code is 0
    And a .gguf file exists in the models directory
    And the output contains "Downloaded"

  Scenario: Download one HuggingFace quantization
    Given a clean models directory
    When I run "arkai model download hf:unsloth/Qwen-3.8-27B-GGUF:UD-Q4_K_M"
    Then the exit code is 0
    And a .gguf file exists in the models directory
    And the output contains "Downloaded"

  Scenario: Remove a model
    Given a model file "test-model.gguf" in the models directory
    When I run "arkai model remove test-model.gguf"
    Then the exit code is 0
    And the file "test-model.gguf" does not exist in the models directory

  Scenario: Remove a provider-cached model
    Given a cached provider model "hf:mlx-community/Qwen3-4B-4bit"
    When I run "arkai model remove hf:mlx-community/Qwen3-4B-4bit"
    Then the exit code is 0
    And the output contains "Removed hf:mlx-community/Qwen3-4B-4bit"

  Scenario: Remove non-existent model fails
    Given a clean models directory
    When I run "arkai model remove nonexistent.gguf"
    Then the exit code is 1
    And the error contains "Model not found"

  Scenario: List models shows details
    Given a model file "model1.gguf" in the models directory
    And a model file "model2.gguf" in the models directory
    When I run "arkai model list"
    Then the exit code is 0
    And the output contains "model1.gguf"
    And the output contains "model2.gguf"

  Scenario: List Git-cloned HuggingFace models with long names
    Given a clean models directory
    When I run "arkai model list" with HuggingFace models
    Then the exit code is 0
    And the output contains "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"
    And the output contains "Provider models"

  Scenario: Convert command requires model argument
    When I run "arkai model convert" without model argument
    Then the exit code is 2
    And the error contains "required"

  Scenario: Cached HuggingFace model fails clearly without Git-LFS
    Given a cached HuggingFace model with Git-LFS pointer files
    When I resolve model "hf:org/model"
    Then the exit code is 1
    And the error contains "Install Git LFS"

  Scenario: Download a Strata family selection
    Given the Strata model store is available
    When I download the Strata selection "strata:qwen:iq2_xs"
    Then the exit code is 0
    And the Strata plan was requested for family "qwen" and size "iq2_xs"

  Scenario: Download a Strata selection that needs provisioning
    Given the Strata model store needs downloads
    When I download the Strata selection "strata:qwen:iq2_xs"
    Then the exit code is 0
    And the Strata plan was requested for family "qwen" and size "iq2_xs"
    And the Strata provisioning launch ran with consent

  Scenario: List Strata models in the combined inventory
    Given the Strata model store is available
    When I list the Strata model inventory
    Then the exit code is 0
    And the output contains "Strata models:"
    And the output contains "strata:qwen:iq2_xs"

  Scenario: Resolve a Strata selection
    Given the Strata model store is available
    When I resolve the Strata selection "qwen:iq2_xs"
    Then the exit code is 0
    And the output contains "/strata/qwen"

  Scenario: Remove a Strata selection is refused
    Given the Strata model store is available
    When I remove the Strata selection "strata:qwen:iq2_xs"
    Then the exit code is 1
    And the error contains "Strata manages its own model store"
