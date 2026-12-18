Feature: Skills Directories
  As a user
  I want to list skill-set directories once in arkai config
  So that they are available to every managed agent launch

  Scenario: Validate configuration with an existing skills directory
    Given a valid .arkai.yaml file with skills directories "/skills/team"
    And the directory "/skills/team" exists
    When I run "arkai config validate"
    Then the exit code is 0
    And the output contains "Configuration valid"

  Scenario: Validate configuration with a missing skills directory
    Given a valid .arkai.yaml file with skills directories "/skills/missing"
    When I run "arkai config validate"
    Then the exit code is 2
    And the error contains "/skills/missing"
    And the error contains "skills.directories"

  Scenario: Validate configuration with a non-list skills directories value
    Given a valid .arkai.yaml file with skills directories value "not-a-list"
    When I run "arkai config validate"
    Then the exit code is 2
    And the error contains "skills.directories must be a list"

  Scenario: Validate configuration with an empty skills directories entry
    Given a valid .arkai.yaml file with skills directories [""]
    When I run "arkai config validate"
    Then the exit code is 2
    And the error contains "skills.directories entries must be non-empty strings"

  Scenario: Validate configuration with skills disabled
    Given a valid .arkai.yaml file
    When I run "arkai config validate"
    Then the exit code is 0
    And the output contains "Configuration valid"
