# Design: MCP integration

## Scope

Arkai's MCP integration starts and supervises `wtmcp` for agent sessions.
It does not implement MCP protocol handling itself; `wtmcp` owns that
service. Plugin selection is owned by wtmcp's own configuration; Arkai
does not inject or manage plugin entries.

## Configuration flow

The wtmcp executable, port, working directory, and optional base config
are resolved from Arkai configuration. The `wtmcp` namespace is
global-only: it is read from the user configuration file and the built-in
defaults, and a project `.arkai.yaml` cannot set it. When a base
configuration is explicitly provided (`--wtmcp-config` or `wtmcp.config`
in the user config), Arkai copies it to a generated config file passed
to wtmcp; otherwise wtmcp is allowed to use its own configuration
defaults.

## Process lifecycle

The supervisor launches the wtmcp child, publishes its PID, forwards
termination signals, and removes its PID file at exit. Arkai records
whether it started the service so an existing instance is not stopped by
an unrelated agent launch. Temporary merged configuration and process
state are cleaned up when the service stops.

## Implementation map

- CLI and server lifecycle: `arkai/wtmcp.py`
- Agent lifecycle integration: `arkai/agent.py`
- Child supervision: `arkai/wtmcp_supervisor.py`
- Unit/BDD coverage: `tests/unit/test_wtmcp.py`, `features/wtmcp_server.feature`
- User instructions: [MCP integration](../guides/mcp.md)
