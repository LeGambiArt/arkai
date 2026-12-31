Feature: Agent Execution
  Scenario: Agent requires TTY
    Given a valid .arkai.yaml file
    When I run "arkai agent start" with stdin piped
    Then the exit code is 1
    And the error contains "agent start requires a TTY"

  Scenario: Agent skips MCP with --no-mcp flag
    Given a valid .arkai.yaml file
    When I run "arkai agent start" with "--no-mcp" in a TTY
    Then the exit code is 0
    And wtmcp was not started

  Scenario: Agent skips MCP when config disables it
    Given a valid .arkai.yaml file with mcp disabled
    When I run "arkai agent start" in a TTY
    Then the exit code is 0
    And wtmcp was not started

  Scenario: Agent skips MCP when wtmcp is disabled
    Given a valid .arkai.yaml file with wtmcp disabled
    When I run "arkai agent start" in a TTY
    Then the exit code is 0
    And wtmcp was not started

  Scenario: Agent requires sandbox with --force-sandbox flag when config disables it
    Given a valid .arkai.yaml file with sandbox disabled
    When I run "arkai agent start" with "--force-sandbox" in a TTY
    Then the exit code is 0
    And the agent was sandboxed

  Scenario: Agent skips sandbox with --no-sandbox flag
    Given a valid .arkai.yaml file
    When I run "arkai agent start" with "--no-sandbox" in a TTY
    Then the exit code is 0
    And the agent was not sandboxed

  Scenario: Agent skips sandbox when config disables it
    Given a valid .arkai.yaml file with sandbox disabled
    When I run "arkai agent start" in a TTY
    Then the exit code is 0
    And the agent was not sandboxed

  Scenario: Agent skips sandbox when sandbox.enabled is false
    Given a valid .arkai.yaml file with sandbox enabled set to false
    When I run "arkai agent start" in a TTY
    Then the exit code is 0
    And the agent was not sandboxed

  Scenario: Sandboxed agent commands satisfy Arapuca's network flag rules
    Given a valid .arkai.yaml file
    When I run "arkai agent start" in a TTY
    Then the exit code is 0
    And the sandbox command does not combine arapuca network flags

  Scenario: Sandboxed agent prompt satisfies Arapuca's network flag rules
    Given a valid .arkai.yaml file
    When I run "arkai agent prompt" with a sandboxed prompt
    Then the exit code is 0
    And the sandbox command does not combine arapuca network flags

  Scenario: Sandboxed agent starts in a directory containing an env subdirectory
    Given a valid .arkai.yaml file
    And the working directory contains an env subdirectory
    When I run "arkai agent start" in a TTY
    Then the exit code is 0
    And the sandbox command uses an absolute env path

  Scenario: Agent accepts -m/--model flag without inference.model in config
    Given a .arkai.yaml file with no model configured
    When I run "arkai agent start" with "-m test-model.gguf" in a TTY
    Then the exit code is 0

  Scenario: Agent uses the Strata model when its model list is empty
    Given a valid Strata inference config
    When I run "arkai agent start" against Strata with an empty model list in a TTY
    Then the exit code is 0
    And the agent config uses Strata model "q2_0"

  Scenario: Custom cloud models default to a 256k context window
    Given a custom cloud provider with a model that has no context window
    When I run "arkai agent start" with "--cloud custom" in a TTY
    Then the agent model catalog uses the default cloud context window

  Scenario: Agent start uses the configured cloud provider by default
    Given a custom cloud provider configured as the default
    When I run "arkai agent start" in a TTY
    Then the configured cloud provider is used

  Scenario: Agent prompt uses the configured cloud provider by default
    Given a custom cloud provider configured as the default
    When I run "arkai agent prompt" with a configured cloud
    Then the configured cloud provider is used for the prompt

  Scenario: Agent prompt requires a default for multiple cloud configurations
    Given multiple cloud configurations without a default
    When I run "arkai agent prompt" without a cloud default
    Then the exit code is 1
    And the error contains "agent.mode is 'cloud' but agent.cloud.default is not configured"

  Scenario: Agent start forces local inference with --local
    Given a custom cloud provider configured as the default
    When I run "arkai agent start" with "--local" in a TTY
    Then the agent uses local inference

  Scenario: Agent prompt forces local inference with --local
    Given a custom cloud provider configured as the default
    When I run "arkai agent prompt" with "--local"
    Then the agent prompt uses local inference

  Scenario: Custom cloud model size units are expanded in the model catalog
    Given a custom cloud provider with a model using size-unit metadata
    When I run "arkai agent start" with "--cloud custom" in a TTY
    Then the agent model catalog expands size units to token counts

  Scenario: A custom cloud provider can fetch its model list from the gateway
    Given a custom cloud provider with model discovery enabled
    When I run "arkai agent start" with "--cloud custom" in a TTY
    Then the agent configuration registers the discovered models

  Scenario: A custom cloud provider launches with configured models when the listing is unreachable
    Given a custom cloud provider with model discovery enabled
    When the gateway model listing cannot be fetched
    And I run "arkai agent start" with "--cloud custom" in a TTY
    Then the agent configuration registers the default model only
    And the launch warns that the model list could not be fetched

  Scenario: Crush uses a custom cloud provider
    Given the Crush agent with a custom cloud provider
    When I run "arkai agent start" with "--agent crush --cloud custom" in a TTY
    Then the Crush configuration registers the custom provider

  Scenario: Custom cloud providers can use the OpenAI Responses protocol
    Given a custom cloud provider using the openai-responses protocol
    When I run "arkai agent start" with "--cloud custom" in a TTY
    Then the agent configuration maps the provider to the Responses client

  Scenario: A custom cloud model can override the provider protocol
    Given a custom cloud provider whose model overrides the provider protocol
    When I run "arkai agent start" with "--agent pi --cloud custom" in a TTY
    Then the agent configuration maps the model to its own protocol

  Scenario: Pi registers Arkai's Gemini thought-signature extension for custom clouds
    Given a custom cloud provider with a model that has no context window
    When I run "arkai agent start" with "--agent pi --cloud custom" in a TTY
    Then the agent registers the Gemini thought-signature extension

  Scenario: OpenCode rejects a custom cloud model protocol that differs from its provider
    Given a custom cloud provider whose model overrides the provider protocol
    When I run "arkai agent start" with "--cloud custom" in a TTY
    Then the exit code is 1
    And the error contains "per-model protocols"

  Scenario: Agent lists Arkai sessions without starting agent infrastructure
    Given a saved Arkai agent session named "session-to-list"
    When I list Arkai agent sessions
    Then the exit code is 0
    And the output contains "session-to-list"
    And listing does not start agent infrastructure

  Scenario: Agent resumes a named Arkai session
    Given a saved Arkai agent session named "session-to-resume"
    When I resume the Arkai session "session-to-resume" in a TTY
    Then the exit code is 0
    And the named Arkai session was resumed

  Scenario: Agent start resumes the directory's last session
    Given a saved Arkai agent session named "directory-session"
    When I run "arkai agent start" in a TTY after a saved session for the directory
    Then the exit code is 0
    And the last directory session was resumed

  Scenario: Agent start reuses a shared session with another shared agent
    Given a saved Arkai agent session named "shared-session"
    When I run "arkai agent start" with "--agent pi" in a TTY after a saved session for the directory
    Then the exit code is 0
    And the shared session is reused with the requested agent

  Scenario: Agent start creates a session when the directory has none
    When I run "arkai agent start" in a TTY with no saved directory session
    Then the exit code is 0
    And a new Arkai session was created and started

  Scenario: Agent start resets the directory session with -S
    Given a saved Arkai agent session named "directory-session"
    When I run "arkai agent start" with "-S" in a TTY resetting the directory session
    Then the exit code is 0
    And the directory session was reset and replaced by a new one

  Scenario: Agent resumes a named session belonging to another shared agent
    Given a saved Arkai agent session named "session-to-share"
    When I resume Arkai session "session-to-share" using agent "pi" in a TTY
    Then the exit code is 0
    And the shared session is reused with the requested agent

  Scenario: OMP starts fresh when its cached native session was removed
    Given a saved Arkai OMP session whose cached native session was removed
    When I run "arkai agent start --agent omp --no-sandbox" in a TTY against the isolated OMP session store
    Then the exit code is 0
    And OMP started without a resume flag and recorded the new native session ID

  Scenario: OpenCode falls back to the system binary when not installed as an Arkai tool
    Given a valid .arkai.yaml file
    When I run "arkai agent start --agent opencode --no-mcp --no-sandbox" in a TTY without an Arkai-managed OpenCode install
    Then the exit code is 0
    And the system OpenCode executable was launched

  Scenario: OpenCode omits --continue when its native database has no resumable sessions
    Given a saved Arkai OpenCode session with an empty OpenCode database
    When I run "arkai agent start --agent opencode --no-mcp --no-sandbox" in a TTY against the isolated OpenCode session store
    Then the exit code is 0
    And OpenCode started without a continue flag

  Scenario: Pi installation can be cancelled
    When I cancel the pi agent installation
    Then the pi agent installation was not run

  Scenario: Pi prompt returns the complete answer when launched from a TTY
    Given a fake Pi agent and local inference server for prompt testing
    When I run a Pi prompt from a TTY with MCP disabled
    Then the Pi prompt exits successfully
    And the prompt output contains the complete final answer
    And the blocked project MCP warning is not displayed
