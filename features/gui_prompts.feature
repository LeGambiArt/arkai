@gui_prompts
Feature: GUI "New prompt" background runs
  The browser GUI can launch `arkai agent prompt` in the background from a
  toolbar "New prompt" button. Each run is tracked in memory, shown as a
  toolbar button colored by status, and its output is streamed to the GUI.

  Scenario: Creating a run with an empty prompt fails
    When I create a prompt run with an empty prompt
    Then the prompt run creation fails with "prompt is required"

  Scenario: Creating a run with an unknown agent fails
    When I create a prompt run with prompt "hi" and agent "not-an-agent"
    Then the prompt run creation fails with "agent must be one of"

  Scenario: A successful prompt run records the answer and exit code
    Given the prompt subprocess script is stdout "answer\n" and stderr "noise\n" with exit code 0
    When I create a prompt run for prompt "say hi"
    Then the prompt run finishes with status "done" and exit code 0
    And the recorded answer is "answer"
    And the combined output contains "noise"

  Scenario: A failing prompt run records the error output and exit code
    Given the prompt subprocess script only writes stderr "fatal: boom\n" with exit code 1
    When I create a prompt run for prompt "say hi"
    Then the prompt run finishes with status "error" and exit code 1
    And the recorded error is "fatal: boom"

  Scenario: A local inference run spawns arkai agent prompt --local
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run with prompt "say hi" and target "local"
    Then the spawned command contains "--local"
    And the prompt is passed as a single argument

  Scenario: A cloud prompt run spawns arkai agent prompt --cloud vertex
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run with prompt "say hi" and cloud service "vertex"
    Then the spawned command passes "--cloud" as "vertex"

  Scenario: A model override spawns arkai agent prompt --model
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run with prompt "say hi" and model "my-model"
    Then the spawned command passes "--model" as "my-model"

  Scenario: Dismissing a finished prompt run removes it
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run for prompt "say hi"
    And the prompt run finishes
    And I dismiss the prompt run
    Then the prompt run is no longer registered

  Scenario: Closing a running prompt run terminates its process group
    Given the prompt subprocess script blocks until killed with exit code 0
    When I create a prompt run for prompt "say hi"
    And I close the prompt run
    Then the process group was terminated with SIGTERM
    And the prompt run is no longer registered

  Scenario: The display name is optional and a long name is rejected
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run with an empty name
    Then the prompt run name is empty
    When I create a prompt run with prompt "say hi" and name of 81 characters
    Then the prompt run creation fails with "name must be at most 80 characters"

  Scenario: The toolbar payload does not leak the prompt text
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run for prompt "secret-prompt-text-123"
    And the prompt run finishes
    Then the prompt run dictionary does not contain "secret-prompt-text-123"

  Scenario: A run with a CWD spawns the subprocess in that directory
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run with prompt "say hi" in directory "proj"
    Then the spawned command runs in directory "proj"

  Scenario: A run with an invalid CWD fails
    When I create a prompt run with an invalid cwd "/definitely/not/here-arkai"
    Then the prompt run creation fails with "cwd is not a directory"

  Scenario: A run with volumes spawns arkai agent prompt with --volume flags
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run with prompt "say hi" and volumes "/data:ro" and "~/logs"
    Then the spawned command mounts volumes "/data:ro" and "~/logs"

  Scenario: A run with an invalid volume fails
    When I create a prompt run with prompt "say hi" and volume "relative/path"
    Then the prompt run creation fails with "Volume path must be absolute"

  Scenario: Credential environment variables are passed to the run
    Given the prompt subprocess script only writes stdout "ok\n" with exit code 0
    When I create a prompt run with prompt "say hi" and credential env MY_KEY=secret-value
    Then the spawned process environment contains MY_KEY=secret-value
