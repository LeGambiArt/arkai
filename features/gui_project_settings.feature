@gui_project_settings
Feature: GUI project configuration editor
  The browser GUI can edit the project-scope YAML file (`<project>/.arkai.yaml`)
  from the New session dialog. Saving validates only the selected managed keys
  as an overlay on top of the global (user-scope) configuration, detects
  concurrent edits via a semantic hash, and writes only the checked values.

  Scenario: Saving a valid project config writes only the selected managed keys
    Given no project config file exists
    When I save the project config with config:
      """
      server:
        token: ok-TOKEN_123.~x
        open_browser: false
      """
    Then the project configuration save succeeds
    And the project configuration file contains:
      """
      server:
        token: ok-TOKEN_123.~x
        open_browser: false
      """

  Scenario: A project value that is invalid against the global layer is rejected
    Given the global configuration layer is:
      """
      rag:
        chunk_size: 512
        chunk_overlap: 600
      """
    And no project config file exists
    When I save the project config with config:
      """
      rag:
        chunk_size: 256
      """
    Then the project configuration save fails with "chunk_overlap"

  Scenario: A project value consistent with the global layer is accepted
    Given the global configuration layer is:
      """
      rag:
        chunk_size: 512
        chunk_overlap: 600
      """
    And no project config file exists
    When I save the project config with config:
      """
      rag:
        chunk_size: 1024
      """
    Then the project configuration save succeeds
    And the project configuration file contains:
      """
      rag:
        chunk_size: 1024
      """

  Scenario: Saving an unsafe server token is rejected
    Given no project config file exists
    When I save the project config with config:
      """
      server:
        token: "bad token"
      """
    Then the project configuration save fails with "server.token"

  Scenario: Saving after the file changed on disk is rejected as a conflict
    Given a project config file exists with:
      """
      inference:
        port: 8081
      """
    And the project config file is modified on disk to:
      """
      inference:
        port: 9000
      """
    When I save the project config with config:
      """
      inference:
        port: 8000
      """
    Then the project configuration save conflicts
    And the project configuration file contains:
      """
      inference:
        port: 9000
      """

  Scenario: Saving an empty selection does not create a project config file
    Given no project config file exists
    When I save the project config with config:
      """
      {}
      """
    Then the project configuration save writes nothing

  Scenario: An explicit delete removes all project overrides
    Given a project config file exists with:
      """
      server:
        port: 8765
      """
    When I save the project config with an explicit delete request and config:
      """
      {}
      """
    Then the project configuration save deletes the file

  Scenario: An explicit delete request with no existing file is a no-op
    Given no project config file exists
    When I save the project config with an explicit delete request and config:
      """
      {}
      """
    Then the project configuration save writes nothing
