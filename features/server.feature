Feature: Arkai GUI Server Lifecycle
  Scenario: Start server succeeds
    Given a valid .arkai.yaml file
    And the server is not running
    When I run "arkai server start --no-browser"
    Then the exit code is 0
    And the output contains "Arkai GUI: http://127.0.0.1:8765/?token="

  Scenario: Start server when server.enabled is false fails
    Given a valid .arkai.yaml file with server enabled false
    And the server is not running
    When I run "arkai server start --no-browser"
    Then the exit code is 1
    And the error contains "server.enabled"

  Scenario: Start server with out-of-range port fails
    Given a valid .arkai.yaml file
    And the server is not running
    When I run "arkai server start --port 1"
    Then the exit code is 1
    And the error contains "server.port"

  Scenario: Start server with invalid server.token fails
    Given a valid .arkai.yaml file with server token "bad token"
    And the server is not running
    When I run "arkai server start --no-browser"
    Then the exit code is 1
    And the error contains "server.token"

  Scenario: Start server with non-string server.token fails
    Given a valid .arkai.yaml file with server token 123
    And the server is not running
    When I run "arkai server start --no-browser"
    Then the exit code is 1
    And the error contains "server.token"

  Scenario: Start server with invalid --token fails
    Given a valid .arkai.yaml file
    And the server is not running
    When I run "arkai server start --no-browser --token bad&token=x"
    Then the exit code is 1
    And the error contains "server.token"

  Scenario: Validate configuration with bad server.port fails
    Given a valid .arkai.yaml file with server port 1
    When I run "arkai config validate"
    Then the exit code is 2
    And the error contains "server.port"

  Scenario: Stop server when not running
    Given a valid .arkai.yaml file
    And the server is not running
    When I run "arkai server stop"
    Then the exit code is 0
    And the output contains "not running"

  Scenario: Stop running server
    Given a valid .arkai.yaml file
    And the server is running
    When I run "arkai server stop"
    Then the exit code is 0
    And the output contains "stopped"
    And the server pid and state files are removed

  Scenario: Status of running server
    Given a valid .arkai.yaml file
    And the server is running
    When I run "arkai server status"
    Then the exit code is 0
    And the output contains "Server: running"
    And the output contains "test-token-abc123"
    And the output URL line ends with "http://127.0.0.1:9995/?token=test-token-abc123"

  Scenario: Status of stopped server
    Given a valid .arkai.yaml file
    And the server is not running
    When I run "arkai server status"
    Then the exit code is 0
    And the output contains "Server: stopped"

  Scenario: Forget cached credentials clears the cache
    Given the GUI server is running with cached cloud credentials
    When I POST /api/credentials/forget
    Then the cache is cleared

  Scenario: Start session with reset_session passes -S to the agent command
    Given a valid .arkai.yaml file
    And a session start capturing the launched agent command
    When I attempt to start a session with reset_session
    Then the launched agent command contains "-S"

  Scenario: Start session with reset_session and a name is rejected
    Given a valid .arkai.yaml file
    And a session start capturing the launched agent command
    When I attempt to start a session with reset_session and name "refactor"
    Then the session start is rejected with "reset_session cannot be combined with a session name"
    And the launched agent command is not set

  Scenario: Start session passes requested volumes as --volume flags
    Given a valid .arkai.yaml file
    And a session start capturing the launched agent command
    When I attempt to start a session with volumes
    Then the launched agent command mounts volumes "/data:ro" and "~/logs"

  Scenario: Start session with an invalid volume is rejected
    Given a valid .arkai.yaml file
    And a session start capturing the launched agent command
    When I attempt to start a session with volume "relative/path"
    Then the session start is rejected with "Volume path must be absolute or start with '~/': got 'relative/path'"
    And the launched agent command is not set

  Scenario: Start session answers 400 when a keychain credential cannot be read
    Given starting a session with an unreadable keychain credential
    When I attempt to start a session
    Then the error contains "gw"
    And forkpty is not called

  Scenario: New session dialog gets the user configuration before a project is entered
    Given a valid .arkai.yaml file
    When I request the effective session configuration without a project
    Then the effective session configuration reports the user configuration
