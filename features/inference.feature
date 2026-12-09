Feature: Inference Engine Management
  Scenario: Stop inference server when not running
    Given a valid .arkai.yaml file
    When I run "arkai inference stop"
    Then the exit code is 0
    And the output contains "not running"

  Scenario: Check engine status when stopped
    Given a valid .arkai.yaml file
    When I run "arkai inference status"
    Then the exit code is 0
    And the output contains "Inference: stopped"

  Scenario: Start fails if port in use
    Given a valid .arkai.yaml file
    And port 8081 is in use
    When I run "arkai inference start"
    Then the exit code is 1
    And the error contains "Port 8081 already in use"

  Scenario: Start fails if custom port in use
    Given a valid .arkai.yaml file
    And port 9090 is in use
    When I run "arkai inference start --port 9090"
    Then the exit code is 1
    And the error contains "Port 9090 already in use"

  Scenario: Start fails if model not found
    Given a valid .arkai.yaml file
    When I run "arkai inference start --model nonexistent.gguf"
    Then the exit code is 1
    And the error contains "Model not found"

  Scenario: Status shows running server
    Given a valid .arkai.yaml file
    And the inference server is running
    When I run "arkai inference status"
    Then the exit code is 0
    And the output contains "Inference: running"

  Scenario: Stop running inference server removes PID file on clean exit
    Given a valid .arkai.yaml file
    And the inference server is running
    When I run "arkai inference stop"
    Then the exit code is 0
    And the inference PID file does not exist

  Scenario: MLX backend is accepted by configuration validation
    Given a valid .arkai.yaml file with inference backend "mlx"
    When I run "arkai config validate"
    Then the exit code is 0

  Scenario: MLX inference fails with an actionable missing dependency error
    Given a valid .arkai.yaml file with inference backend "mlx"
    And MLX-LM is not importable
    When I run "arkai inference start"
    Then the exit code is 1
    And the error contains "MLX-LM is not installed in the active Python environment"
    And the error contains "pip install -e '.[mlx]'"

  Scenario: Validate inference profiles
    Given a valid .arkai.yaml file with inference profiles
    When I run "arkai config validate"
    Then the exit code is 0

  Scenario: Validate a Strata inference configuration
    Given a valid Strata inference config
    When I run "arkai config validate"
    Then the exit code is 0

  Scenario: Require approval before Strata downloads model files
    Given a valid Strata inference config
    And Arkai-managed Strata is installed for inference
    And the Strata launch plan requires model downloads
    When I run "arkai inference start"
    Then the exit code is 1
    And the error contains "arkai inference start --allow-provisioning"
    And no Strata launch was started

  Scenario: Approve Strata model provisioning explicitly
    Given a valid Strata inference config
    And Arkai-managed Strata is installed for inference
    And the Strata launch plan requires model downloads
    When I run "arkai inference start --allow-provisioning"
    Then the exit code is 0
    And the Strata launch used Arkai's managed executable
    And Strata received download approval

  Scenario: Reuse a running Strata profile without taking ownership
    Given a valid Strata inference config
    And Arkai-managed Strata is installed for inference
    And Strata reports an identical profile already running
    When I run "arkai inference start"
    Then the exit code is 0
    And Arkai records the Strata profile as reused
    When I run "arkai inference stop"
    Then the exit code is 0
    And Arkai did not stop the reused Strata profile

  Scenario: Start Strata with a family selection
    Given a valid Strata inference config with a family selection
    And Arkai-managed Strata is installed for inference
    When I run "arkai inference start"
    Then the exit code is 0
    And the Strata launch used Arkai's managed executable
    And the Strata launch selected family "qwen" and size "iq2_xs"

  Scenario: Strata family selection forms are interchangeable
    Given a valid Strata inference config with a family selection
    And Arkai-managed Strata is installed for inference
    And Strata reports an identical profile already running
    When I run "arkai inference start"
    Then the exit code is 0
    And Arkai records the Strata profile as reused
