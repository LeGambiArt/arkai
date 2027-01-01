@gui_js
Feature: Arkai GUI behavior (JavaScript)
  The browser GUI validates configuration before saving, renders prompt markdown safely,
  and renames the active workspace through the server.

  Scenario: A valid global configuration is saved
    Given the GUI page is loaded with a global configuration where inference.port is 9000
    When I open the Settings dialog
    And I set the "Port" field in the "Inference" group to "9100"
    And I save the settings
    Then the settings dialog is closed
    And the PUT "/api/global-config" payload has inference.port 9100
    And a toast shows "Global configuration saved"

  Scenario: An out-of-range port blocks saving before the server is contacted
    Given the GUI page is loaded with a global configuration where inference.port is 9000
    When I open the Settings dialog
    And I set the "Port" field in the "Inference" group to "70000"
    And I save the settings
    Then the settings dialog remains open
    And the field row for "inference.port" shows the error "must be <= 65535"
    And no PUT request is made to "/api/global-config"

  Scenario: A conflicting global configuration save is refused with a banner
    Given the GUI page is loaded with a global configuration where inference.port is 9000
    And the next PUT "/api/global-config" responds with status 409
    When I open the Settings dialog
    And I set the "Port" field in the "Inference" group to "9100"
    And I save the settings
    Then the settings dialog remains open
    And the settings banner contains "The file changed on disk since you opened this dialog"
    And the Save button is enabled again

  Scenario: Raw HTML in answer markdown is escaped
    Given the GUI page is loaded with a global configuration where inference.port is 9000
    When the GUI renders markdown:
      """
      <img src=x onerror=alert(1)>
      """
    Then the markdown output does not contain an "img" element
    And the markdown output contains "&lt;img"

  Scenario: A javascript link in answer markdown is neutralized
    Given the GUI page is loaded with a global configuration where inference.port is 9000
    When the GUI renders markdown:
      """
      [click](javascript:alert(1))
      """
    Then the markdown output contains no link with an href starting with "javascript:"

  Scenario: External links in answer markdown open in a new tab without leaking the opener
    Given the GUI page is loaded with a global configuration where inference.port is 9000
    When the GUI renders markdown:
      """
      [click](https://example.com)
      """
    Then the markdown link has href "https://example.com"
    And the markdown link has target "_blank"
    And the markdown link rel contains "noopener" and "noreferrer"

  Scenario: Form controls in answer markdown are stripped
    Given the GUI page is loaded with a global configuration where inference.port is 9000
    When the GUI renders markdown:
      """
      <form action="https://evil.example/phish"><input name="token"><button>Sign in</button></form>
      """
    Then the markdown output does not contain an "form" element
    And the markdown output does not contain an "input" element
    And the markdown output does not contain an "button" element
    And the markdown output does not contain an "select" element
    And the markdown output does not contain an "textarea" element

  Scenario: A token in the URL fragment authorizes the tab and is scrubbed
    Given the GUI page is loaded at a URL with auth token "tok-from-url"
    When the GUI renames the workspace to "Research"
    Then the workspace rename request carries the token header "tok-from-url"
    And the browser address bar contains no token fragment
    And the token is stored in sessionStorage

  Scenario: Without a token fragment mutating requests carry no token header
    Given the GUI page is loaded with a global configuration where inference.port is 9000
    When the GUI renames the workspace to "Research"
    Then the workspace rename request carries no token header

  Scenario: Renaming the workspace updates the top bar
    Given the GUI page is loaded with workspace "Workspace" and token "tok-default"
    When I open the rename workspace dialog
    And I enter "Research" in the workspace name field
    And I submit the workspace rename
    Then a PUT request is made to "/api/workspaces" with token "tok-default" and name "Research"
    And the workspace button shows "Research"

  Scenario: Ctrl+Alt+T opens a terminal in the active session tile
    Given the GUI page is loaded with one running session
    When I press Ctrl+Alt+T
    Then a terminal pane opens in the session tile
    And a POST request is made to "/api/sessions" with kind "terminal" and parent "session-1"

  Scenario: Ctrl+Alt+T with no active session does nothing
    Given the GUI page is loaded with no sessions
    When I press Ctrl+Alt+T
    Then no POST request is made to "/api/sessions"

  Scenario: Ctrl+Alt+T with a modal open does not open a terminal
    Given the GUI page is loaded with one running session
    When I press Ctrl+Alt+T with the Settings dialog open
    Then no POST request is made to "/api/sessions"

  Scenario: The help button opens a dialog that lists shortcuts and GUI functionality
    Given the GUI page is loaded with no sessions
    When I open the help dialog
    Then the help dialog lists the keyboard shortcuts
    And the help dialog describes what the GUI offers
    When I close the help dialog
    Then the help dialog is closed
