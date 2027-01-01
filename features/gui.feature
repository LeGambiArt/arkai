@gui
Feature: Arkai GUI workspaces command group
  The `arkai gui` command group lists registered workspaces and opens the
  browser GUI in a workspace. `arkai server start` no longer opens a browser.

  Scenario: List registered workspaces with session counts
    Given the GUI server is running
    And a workspace registry with "Research" registered
    And the workspace "Research" has 4 running sessions
    And the workspace "Workspace" has 1 running sessions
    When I run "arkai gui list"
    Then the exit code is 0
    And the output contains "Workspace (1 session) http://127.0.0.1:9995/?workspace=tok-default"
    And the output contains "Research (4 sessions) http://127.0.0.1:9995/?workspace=tok-research"

  Scenario: Open a named workspace without opening a browser
    Given the GUI server is running
    And a workspace registry with "Research" registered
    When I run "arkai gui workspace Research --no-browser"
    Then the exit code is 0
    And the output contains "workspace=tok-research"
    And a browser is not opened
    And the workspace "Research" is registered

  Scenario: Open the default workspace
    Given the GUI server is running
    When I run "arkai gui workspace --no-browser"
    Then the exit code is 0
    And the output contains "workspace=tok-default"

  Scenario: Create a session in a workspace and open it
    Given the GUI server is running
    And the directory "/Home/User/project" exists
    And a workspace registry with "Research" registered
    When I run "arkai gui session --no-browser --workspace Research /Home/User/project"
    Then the exit code is 0
    And the output contains "workspace=tok-research"
    And a session was created in workspace "Research"

  Scenario: Session CLI passes --no-sandbox to the server payload
    Given the GUI server is running
    And the directory "/Home/User/project" exists
    And a workspace registry with "Research" registered
    When I run "arkai gui session --no-browser --no-sandbox --workspace Research /Home/User/project"
    Then the exit code is 0
    And the session was requested without sandbox

  Scenario: GUI CLI requests carry the server auth token
    Given the GUI server is running
    And the directory "/Home/User/project" exists
    When I run "arkai gui session --no-browser --workspace Workspace /Home/User/project"
    Then the exit code is 0
    And every request carried the server auth token

  Scenario: Opened workspace URLs authorize the tab without printing the token
    Given the GUI server is running
    When I run "arkai gui workspace --no-browser"
    Then the exit code is 0
    And the printed URL contains a token fragment
    And the printed URL does not contain the token in the query

  Scenario: Session CLI passes --force-sandbox to the server payload
    Given the GUI server is running
    And the directory "/Home/User/project" exists
    And a workspace registry with "Research" registered
    When I run "arkai gui session --no-browser --force-sandbox --workspace Research /Home/User/project"
    Then the exit code is 0
    And the session was requested with sandbox

  Scenario: Session that fails to start still prints the GUI link
    Given the GUI server is running
    And the directory "/Home/User/project" exists
    And a workspace registry with "Research" registered
    And the session POST fails with a read timeout
    When I run "arkai gui session --no-browser --workspace Research /Home/User/project"
    Then the exit code is 1
    And the output contains "Arkai GUI: "
    And the output contains "workspace=tok-research"
    And the error contains "failed to reach Arkai GUI server"

  Scenario: Session with an unknown workspace fails instead of creating one
    Given the GUI server is running
    And the directory "/Home/User/project" exists
    When I run "arkai gui session --no-browser --workspace Impostor /Home/User/project"
    Then the exit code is 1
    And the error contains "workspace not found"

  Scenario: Session with a missing directory fails clearly
    Given the GUI server is running
    When I run "arkai gui session --no-browser /Home/User/nope"
    Then the exit code is 1
    And the error contains "directory is not a directory"

  Scenario: Opening a workspace without a running server fails with a hint
    Given the server is not running
    When I run "arkai gui workspace Research --no-browser"
    Then the exit code is 1
    And the error contains "arkai server start"

  Scenario: Server start prints the URL and does not open a browser
    Given a valid .arkai.yaml file
    And the server is not running
    When I run "arkai server start"
    Then the exit code is 0
    And the output contains "Arkai GUI: http://127.0.0.1:8765/"
    And a browser is not opened
