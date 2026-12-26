# GUI browser session server

Arkai can run a local web GUI for starting and interacting with coding
agent sessions. The GUI is served by a small HTTP server that ships with
the `arkai` package; it binds to `127.0.0.1` only and is meant for use on
your own machine.

## Start and stop

```bash
arkai server start            # prints the URL, opens a browser tab
arkai server start --port 8766 --no-browser
arkai server status           # shows the URL including the access token
arkai status                  # also prints the Server line with the token
arkai server stop             # stops the server and its agent sessions
```

The URL looks like `http://127.0.0.1:8765/?token=...`. Every request,
including static assets, requires the token (query parameter `?token=` or
the `X-Arkai-Gui-Token:` header). Bind is always loopback; the server
never listens on a non-loopback interface.

## Access token handling

The token is random per start unless you pin one with `server.token` or
`arkai server start --token`. It is printed by `arkai server status` and
by `arkai status` (for now, deliberately). That means it lands in your
terminal scrollback and in anything that captures those commands' output.
It is also stored in plaintext in the server state file
`~/.local/state/arkai/server-<port>.state` (mode `0600`) and, if you set
`server.token`, in the configuration file. Do not commit the state file,
do not share `arkai status` output, and prefer the random per-start token
over a pinned one. The token is the only authentication; anyone who can
reach the port and knows the token can drive your agent sessions.
Pinned tokens must match `[A-Za-z0-9._~-]+`; other values are rejected by
`arkai server start` and `arkai config validate`.

## Cloud credentials

Each session tile is an `arkai agent start` process, so without help every new session would re-resolve keychain-backed cloud provider credentials and could prompt for the keychain password again. The GUI server can resolve keychain credentials once per server run and pass them to session children in memory only; it never writes them to disk. The new-session dialog shows a credentials status line with "Unlock cloud credentials" (reads the keychain for the project currently typed in the dialog and caches the results) and "Forget cached credentials" (drops every cached key server-wide) buttons. Set `server.cache_credentials: false` to disable caching: the server then neither injects nor reads cached credentials for session starts, and the dialog buttons are disabled — set it to `true` (default) to re-enable. A project's `.arkai.yaml` that overrides the provider's `api_key` keychain item with a different `service`/`account` triggers exactly one fresh read; a project pointing at the same item is served from the cache; a project switching to `source: environment` or removing `api_key` triggers no keychain access at all. Cached entries survive config edits for the server process lifetime, so a re-`keyring set` after unlock is invisible to the server until you forget or restart it.

## Requirements

The xterm.js terminal assets load from the jsDelivr CDN at
`cdn.jsdelivr.net` when the page opens. Viewing the GUI therefore needs
network access; there is no bundled offline fallback. If the CDN is
unreachable the page loads without a working terminal.

The server itself is otherwise standard-library only; no extra Python
dependencies are installed for it.

## Sessions and shutdown

The new-session dialog has a **Reset session for this directory** checkbox (disabled once a session name is entered, since the two are exclusive). Ticking it makes the server launch the tile with `arkai agent start -S`, deleting the directory's saved session — metadata, native threads, transcripts and OMP prompt history — before starting a fresh one. It is the GUI equivalent of the CLI's `-S` / `--reset-session` and is irreversible.

Each tile in the GUI is an `arkai agent start` process running under a
PTY owned by the server. `arkai server stop` terminates the server's
agent sessions: it sends SIGTERM to each session's process group, waits
briefly, then SIGKILLs any session that has not exited. Stopping the
server never orphans a session it started.

The server writes a log to `~/.local/state/arkai/server-<port>.log`
(mode `0600`). Stopping the server removes the pid and state files but
leaves the log in place.

Hovering a tile gives its terminal keyboard focus (focus follows
mouse): moving the pointer over a tile without clicking makes that tile
active and routes keyboard input to its terminal.
Pressing `Ctrl+Alt+Arrow` moves focus to the tile in that direction (tiles are compared by their top-left corners; the nearest tile in the direction wins). The pointer is moved to the center of the newly focused tile so focus follows mouse stays consistent. On GNOME, disable the default Ctrl+Alt+Arrow workspace shortcuts for this to work.

## Tiling and docking

Tiles are arranged automatically: with no docked tiles they split the
window evenly using a BSP layout. To pin a tile in place, drag it by its
title bar to within about 48 px of a window edge — a translucent overlay
previews where it will land, and releasing docks it to that edge, filling
one share of the window across the edge axis (full height for left/right,
full width for top/bottom). The client area is divided into equal shares:
one per docked edge plus one for the undocked tiles, so the area is always
fully covered. Multiple tiles docked to the same edge share that strip
evenly, and the remaining undocked tiles auto-tile the leftover area.
Closing a tile reflows the remaining tiles to fill the client area.
Releasing a drag away from any edge returns the tile to the automatic
layout; dock state is kept in memory only and is lost on page reload.
For example, docking one tile to the left edge leaves the other tiles
tiling the right half.

## Editing the global configuration

The "Settings" button in the top bar (next to "New session") opens a
tabbed dialog for the **global (user-scope) configuration** — the YAML
file the `arkai` CLI treats as its user layer (`$XDG_CONFIG_HOME/arkai/arkai.yaml`,
or `~/.config/arkai/arkai.yaml` when `XDG_CONFIG_HOME` is unset). It edits
the same fields as `arkai config edit --global`, creates and removes
whole `inference.profiles`, `sandbox.profiles`, and
`agent.cloud.custom.providers` sets, and lets you edit unmanaged ("custom")
keys as raw YAML in the "Custom keys" tab. Fields are prefilled with the
effective values (your user file's value when set, otherwise the built-in
default — the defaults are never written to the file by themselves). Saving
persists only keys you edited or that were already present; **Clear** deletes
a key so the built-in default applies again; dropdowns keep an "(unset)"
entry to do the same. Nothing is written until
you press **Save**; **Cancel** discards all edits. Save re-validates every
field and the merged configuration, detects out-of-band edits to the file
(via a semantic hash; conflicts refuse the save and offer a Reload), and
rejects anything invalid with inline errors. The project-scope `.arkai.yaml`
is neither read nor written by this dialog.
The **Server** tab edits the `server.*` keys (`enabled`, `port`, `token`, `open_browser`, `cache_credentials`) that were previously only editable with `arkai config edit --global` or by hand.

### Project configuration

The **New session** dialog has a **Project configuration…** button (enabled once a valid project path is entered). It opens the same tabbed editor targeting `<project>/.arkai.yaml` instead of the global file. Each field carries a **Save to project** checkbox; only checked values are written to `.arkai.yaml`, and they override the global configuration for that project. Editing a field checks its box automatically. Clearing a checked field omits it (the override is removed); ticking the box on a prefilled field writes its effective value; clearing the last remaining override and saving deletes `.arkai.yaml`, while unchecking a value leaves the global configuration in effect — unchecking everything without clearing anything writes nothing. Collections (profiles, providers) and custom keys are checked as a whole subtree. Nothing is written until you press **Save**; concurrent on-disk edits are rejected via the same hash check as the global editor.

## Configuration

See the `server.*` keys in the
[configuration guide](configuration.md) and the
[full configuration reference](../arkai-full-config.yaml):

- `server.enabled` (default `true`) — set `false` to refuse
  `arkai server start`.
- `server.port` (default `8765`) — loopback port, 1024–65535.
- `server.token` (default `null`) — optional fixed token.
- `server.open_browser` (default `true`) — open a browser tab on start.

## Picking a project directory

The "Browse…" button next to the project path field asks the server to
open a native directory picker on the machine running the GUI server
(`osascript` on macOS, `zenity` or `kdialog` on Linux, PowerShell
`FolderBrowserDialog` on Windows). The selected absolute path is returned
to the page and filled into the field. This requires the server to run in
a GUI session; if no picker is available the page shows the error and the
path field remains editable by hand.

## What it is not

The GUI is a local convenience, not a multi-user service. It has no
account model, no TLS, and no authorization beyond the token, and it
spawns real agent processes on your machine. Treat the machine and the
token accordingly.
