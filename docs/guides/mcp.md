# MCP integration

Arkai can start and supervise `wtmcp` for an agent session. Install
`wtmcp` separately and configure its executable or port if the defaults
do not fit your setup. `arkai agent start` enables the integration by
default; use `--no-mcp` to skip it for one run.

wtmcp settings live in the user configuration file
(`~/.config/arkai/arkai.yaml`) under `wtmcp:` — `enabled`, `path`,
`port`, `workdir`, and `config` — and are global-only: a project
`.arkai.yaml` cannot change them. When no explicit base config is
provided, Arkai leaves wtmcp's own defaults untouched.

```yaml
wtmcp:
  enabled: true
  port: 8080
```

Manage the server with:

```bash
arkai wtmcp status
arkai wtmcp start
arkai wtmcp stop
```

Use `arkai wtmcp start --wtmcp-config <path>` to pass an explicit base
configuration for one run. Plugin selection is handled by wtmcp's own
configuration and is not managed by Arkai. The [MCP design](../design/mcp-integration.md)
describes config merging and process supervision.
