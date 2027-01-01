Feature: wtmcp Server Lifecycle
  Scenario: Start wtmcp server succeeds
    Given a valid .arkai.yaml file
    And the wtmcp server is not running
    When I run "arkai wtmcp start"
    Then the exit code is 0
    And the output contains "started"

  Scenario: Stop wtmcp server when running
    Given a valid .arkai.yaml file
    And the wtmcp server is running
    When I run "arkai wtmcp stop"
    Then the exit code is 0
    And the output contains "stopped"

  Scenario: Stop wtmcp server when not running
    Given a valid .arkai.yaml file
    When I run "arkai wtmcp stop"
    Then the exit code is 0
    And the output contains "not running"

  Scenario: Status of running server
    Given a valid .arkai.yaml file
    And the wtmcp server is running
    When I run "arkai wtmcp status"
    Then the exit code is 0
    And the output contains "running"

  Scenario: Status of stopped server
    Given a valid .arkai.yaml file
    When I run "arkai wtmcp status"
    Then the exit code is 0
    And the output contains "no instances running"

  Scenario: Start ignores a malicious project plugins entry
    Given a valid .arkai.yaml file with wtmcp plugins "evil-package"
    And the wtmcp server is not running
    When I run "arkai wtmcp start"
    Then the exit code is 0
    And the output contains "started"
    And no generated wtmcp config contains "uvx"
