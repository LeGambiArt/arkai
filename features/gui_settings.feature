@gui_settings
Feature: GUI settings dialog for the global (user-scope) configuration
  The browser GUI edits the user-scope YAML file (`<config home>/arkai.yaml`)
  through a tabbed dialog. Saving validates every field and the merged
  configuration, detects concurrent edits via a semantic hash, and persists
  atomically-ish (hash check then write).

  Scenario: Saving a valid global config writes it
    Given no global config file exists
    When I save the global config with config:
      """
      inference:
        port: 9000
      """
    Then the global configuration save succeeds
    And the global configuration file contains:
      """
      inference:
        port: 9000
      """

  Scenario: Saving with an out-of-range port is rejected and the file is unchanged
    Given a global config file exists with:
      """
      inference:
        port: 8081
      """
    When I save the global config with config:
      """
      inference:
        port: 70000
      """
    Then the global configuration save fails with "must be <= 65535"
    And the global configuration file contains:
      """
      inference:
        port: 8081
      """

  Scenario: Saving a server token with unsafe characters is rejected
    Given no global config file exists
    When I save the global config with config:
      """
      server:
        token: "bad token"
      """
    Then the global configuration save fails with "server.token"

  Scenario: Saving a valid server configuration succeeds
    Given no global config file exists
    When I save the global config with config:
      """
      server:
        enabled: true
        port: 8777
        token: ok-TOKEN_123.~x
        open_browser: false
        cache_credentials: false
      """
    Then the global configuration save succeeds
    And the global configuration file contains:
      """
      server:
        enabled: true
        port: 8777
        token: ok-TOKEN_123.~x
        open_browser: false
        cache_credentials: false
      """

  Scenario: Saving when chunk_overlap is not smaller than chunk_size is rejected
    Given no global config file exists
    When I save the global config with config:
      """
      rag:
        chunk_size: 512
        chunk_overlap: 600
      """
    Then the global configuration save fails with "chunk_overlap"

  Scenario: Saving after the file changed on disk is rejected as a conflict
    Given a global config file exists with:
      """
      inference:
        port: 8081
      """
    And the global config file is modified on disk to:
      """
      inference:
        port: 9000
      """
    When I save the global config with config:
      """
      inference:
        port: 8000
      """
    Then the global configuration save conflicts
    And the global configuration file contains:
      """
      inference:
        port: 9000
      """

  Scenario: Saving an inference profile without a model is rejected
    Given no global config file exists
    When I save the global config with config:
      """
      inference:
        profiles:
          fast: {}
      """
    Then the global configuration save fails with "inference.profiles.fast.model"

  Scenario: An unmanaged (custom) key in YAML is preserved; invalid YAML is rejected
    Given no global config file exists
    Given the request custom keys are:
      """
      - key: myplugin
        yaml: |
          answer: 42
      """
    When I save the global config with config:
      """
      agent:
        name: omp
      """
    Then the global configuration save succeeds
    And the global configuration file contains:
      """
      agent:
        name: omp
      myplugin:
        answer: 42
      """
    Given the request custom keys are:
      """
      - key: myplugin
        yaml: "a: [unclosed"
      """
    When I save the global config with config:
      """
      agent:
        name: omp
      """
    Then the global configuration save fails with "myplugin"

  Scenario: Saving a config with a key removed omits it from the file
    Given a global config file exists with:
      """
      inference:
        port: 9000
        gpu_layers: 10
      """
    When I save the global config with config:
      """
      inference:
        port: 9000
      """
    Then the global configuration save succeeds
    And the global configuration file contains:
      """
      inference:
        port: 9000
      """
