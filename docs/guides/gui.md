# GUI browser session server

Arkai can run a local web GUI for starting and interacting with coding
agent sessions. The GUI is served by a small HTTP server that ships with
the `arkai` package; it binds to `127.0.0.1` only and is meant for use on
your own machine.

## Authorization

Mutating requests — creating or closing sessions and prompt runs, writing
configuration, driving terminal input, opening native file dialogs, warping
the pointer — require a per-server-instance token, while read-only requests
(sessions and workspace listings, event streams) stay open. `arkai server
start` mints the token into an owner-readable file
(`~/.local/state/arkai/server-<port>.token`), and the file's permissions
are the trust boundary: any local process that can act with your
privileges can read it, while another user or an unprivileged sandboxed
process cannot. The `arkai gui` commands read the file and send it as the
`X-Arkai-Token` header, and the URLs they open carry it once as a `#token=`
fragment the page consumes into `sessionStorage` and scrubs from the
address bar. A request without a valid token gets a 401; open the GUI with
`arkai gui workspace` to get an authorized tab.

## Workspace

The top bar shows the current workspace next to "Arkai GUI", followed by a monitor-with-plus icon button. Workspaces are URL-scoped views over the same local GUI server: each workspace is a named, filtered view of the session tiles. Identity is an opaque token minted at creation and carried in the `?workspace=<token>` URL parameter, not the name; the browser tab title and the top bar show only the display name. The default workspace is `Workspace`.

Click the workspace name to rename the current workspace (the token — and every session in it — is unaffected), or the new-workspace button and choose a name to create a new workspace in a fresh browser tab. Renaming to a name already used by another workspace is rejected. An unknown workspace token in the URL opens the default workspace and rewrites the URL.

The workspace is shown in the top bar and in the browser tab title as "Arkai - <workspace>". With no `workspace` parameter in the URL, the tab opens the default workspace; the URL parameter wins when present. Running sessions are not moved between workspaces. The current workspace's session tiles are shown; sessions started in other workspaces are hidden.

The session tiles are held in memory and are never restored across restarts, so the workspace list is reset as well: starting the GUI server (`arkai server start`) discards every persisted workspace and the next access re-creates only the default `Workspace`. Workspaces do survive a GUI client reload (the tiles reconnect to the still-running server). Note the registry is shared, so starting an additional instance on another port discards the workspaces of the already-running instance too.

## Workspaces from the command line

```bash
arkai server start                 # does not open a browser
arkai gui list                     # one per line: "Name (N sessions) URL"
arkai gui workspace                # open the default workspace
arkai gui workspace Research       # open or create Research
arkai gui workspace Research --no-browser
arkai gui session [directory]      # cwd when omitted, default workspace
arkai gui session --workspace Research --agent pi --model foo \
    --name refactor --reset-session --volume /data:ro --theme dark \
    --local .
```

`arkai gui list` queries the running GUI server for the workspace registry and its running-session counts, printing one line per workspace: `Name (N sessions) <url>` (`1 session` in the singular). The URL points at the workspace in the GUI (`http://127.0.0.1:<port>/?workspace=<token>`) and is printed in bright cyan as a clickable OSC 8 hyperlink on terminals that support them; it is plain when output is piped. If the server is stopped it falls back to the local registry, prints zero counts, and the URL uses the port a `arkai server start` without `--port` would bind (`server.port` in the global configuration, default 8765). A malformed registry is an error, not an empty list.

`arkai gui workspace [NAME]` (default `Workspace`) and `arkai gui session [DIRECTORY]` (default: the current directory) talk to a running GUI server. They require `arkai server start` to have been run first; if none is running they fail with a hint. If several GUI servers are running, `--port` is required to select one. Both commands print the `Arkai GUI: <url>` line and open a browser tab by default; `--no-browser` prints the URL instead.

`arkai gui session` creates a session in the given workspace and then opens the workspace URL. Options mirror the new-session dialog: `--agent` (one of the valid agents; omitted means the effective project `agent.name` from configuration), `--model`, `--name`, `--reset-session`, `--volume` (repeatable, `PATH[:ro]`), `--theme dark|light`, `--local`, and `--cloud SERVICE` (`openai`, `vertex` or `custom`; mutually exclusive with `--local`). `--no-sandbox` and `--force-sandbox` (mutually exclusive) override the sandbox for that session, matching the dialog checkbox. The `--workspace` value must be an existing workspace name; an unknown name is an error listing the available workspaces, never an implicit create. The session's workspace is fixed at creation; re-creating a session in another workspace requires repeating `--workspace`.

## Theme

The top bar has a theme toggle (moon = dark, sun = light, computer/monitor = auto) cycling three modes: dark (the default), light, and auto, which follows the operating system's `prefers-color-scheme`. The icon shows the selected mode, not the resolved palette. The choice is remembered per browser in `localStorage`; it is not written to any configuration file. Terminals and code-block highlighting in the prompt dialog follow the same theme.

Sessions created from the GUI launch agents that follow the resolved GUI theme at startup. Running sessions are not re-themed when you toggle the top-bar button; create a new session to get the new appearance. At session creation the GUI sends the resolved (`light` or `dark`, never `auto`) theme to the server, which passes `ARKAI_THEME=light|dark` and `COLORFGBG` in the session environment (`ARKAI_GUI=1` already marks GUI-launched sessions). Per agent, on startup: pi launches with `--use-theme system`; opencode launches with inline CLI config `theme.mode=system` (merged over your `cli.json`); omp auto-follows the terminal background (OSC 11 / `COLORFGBG`). Setting `agent.theme` in the configuration overrides this for pi and opencode. `arkai agent start` in a plain terminal is unchanged.

## Help

The top bar has a `?` button between the full-screen toggle and Settings. It opens a help dialog with a brief description of what the GUI offers (sessions, prompts, tiles, workspaces, theme and full screen) and a table of the keyboard shortcuts: `Ctrl+Alt+Arrow` (tile focus), `Ctrl+Alt+[` / `Ctrl+Alt+]` (cycle panes), `Ctrl+Alt+T` (new terminal in the active tile), and `Esc` (close or leave full screen, unless a terminal pane has Keyboard Lock on Chromium). The shortcuts are fixed, not configurable; the dialog lists what the page itself implements, so browser reservations still apply. Close it with the `x`, the `Close` button, or by clicking the backdrop's cancel target.

## Full screen

The top bar has a full-screen toggle next to the theme button (corner-expand icon). Clicking it asks the browser to show the GUI in full screen via the Fullscreen API; the icon switches to corner-compress and clicking again (or pressing `Esc`) exits. The button reflects the actual state: it tracks `fullscreenchange`, so entering or leaving full screen by any means (including the browser's own shortcuts) updates the icon, and is disabled when the browser does not support the Fullscreen API. No configuration is written.

While in full screen, the browser normally reserves `Esc` to exit full screen. Because `Esc` is a common key in terminals (vi, TUIs), Chromium's Keyboard Lock API is used to route `Esc` to the page whenever a session terminal pane has keyboard focus; at other times `Esc` keeps its browser meaning and exits full screen. In the locked state a long-press of `Esc` still exits full screen (browser-enforced), and the toolbar toggle always works. Firefox and Safari do not support the Keyboard Lock API, so there `Esc` always exits full screen and cannot be delivered to a terminal — exit full screen first if you need `Esc` in a terminal.

## Start and stop

```bash
arkai server start            # prints the URL; does not open a browser
arkai gui workspace           # open the default workspace in a browser
arkai gui session             # create a session and open it
arkai server start --port 8766
arkai server status           # shows the URL (no token)
arkai status                  # also prints the Server line
arkai server stop             # stops the server and its agent sessions
```

`arkai server start` no longer opens a browser tab and has no browser flag.
Run `arkai gui workspace` or `arkai gui session` after it to open the GUI.

The URL looks like `http://127.0.0.1:8765/`. The GUI server binds to
`127.0.0.1` only; the server never listens on a non-loopback interface.
Requests are accepted only on the loopback interface with a loopback `Host`
header, which prevents other machines from reaching the GUI.

## Cloud credentials

Each session tile is an `arkai agent start` process, so without help every new session would re-resolve keychain-backed cloud provider credentials and could prompt for the keychain password again. The GUI server can resolve keychain credentials once per server run and pass them to session children in memory only; it never writes them to disk. Credentials are resolved lazily on first use — start a session or run a prompt and the keychain is read then, prompting once for all missing items if needed. The read is wrapped in a process-wide single-flight with a hard 120-second bound: concurrent session/prompt starts share one keychain dialog instead of prompting separately, and no request waits longer than 120 seconds for an answer. Clients that create sessions or prompts therefore wait (up to two minutes) for that first resolution. `arkai gui session` waits for the server's answer; it prints the `Arkai GUI:` link to stdout even if the server reports a failure (for example, the keychain prompt went unanswered), so a session that may have been created is always reachable from the terminal that started it. Cached keys stay in the server process for its lifetime; open **Settings** and use the **Forget credentials** button next to the `server.cache_credentials` toggle to drop every cached key server-wide (the keychain itself is not modified). Set `server.cache_credentials: false` to disable caching: the server then neither injects nor reads cached credentials for session starts or prompt runs, and credentials are resolved — and may prompt — on every launch. A project's `.arkai.yaml` that overrides the provider's `api_key` keychain item with a different `service`/`account` triggers exactly one fresh read; a project pointing at the same item is served from the cache; a project switching to `source: environment` or removing `api_key` triggers no keychain access at all. Cached entries survive config edits for the server process lifetime, so a re-`keyring set` is invisible to the server until you forget or restart it.

## Requirements

All front-end assets are served by Arkai itself; nothing loads from a CDN
and the GUI works fully offline. The terminal (xterm.js 5.5.0 with the
fit addon) and the Markdown rendering libraries used by the prompt dialog
(markdown-it, DOMPurify and highlight.js, including the `github.min.css`
(light) and `github-dark.min.css` (dark) code themes) are vendored under
`arkai/static/vendor/`. To update them, replace the files in that
directory; `PROVENANCE.txt` there records the npm package, file and
SHA-256 each file was taken from.

Every response from the GUI server carries a Content-Security-Policy that
only allows scripts from the GUI's own origin, plus `X-Frame-Options: DENY`,
so a compromised third-party host cannot inject script into the page and
no other page can embed the GUI.

The server itself is otherwise standard-library only; no extra Python
dependencies are installed for it.

## Sessions and shutdown

The new-session dialog shows a **Run the agent in the arapuca sandbox** checkbox, prefilled from the effective configuration the dialog reports for the project (`sandbox.enabled`, and the deprecated inverse `sandbox.disable`, evaluated exactly as `arkai agent start` would): checked when the sandbox would run, unchecked when it would not. While no configuration is loaded the box keeps its default checked state. The dialog always submits the box's state, so starting from an untouched prefilled dialog passes `--force-sandbox` or `--no-sandbox` to the agent either way. A session's saved launch options record whether the sandbox ends up disabled (`no_sandbox`, also set for unflagged runs that found it disabled in configuration) and whether `--force-sandbox` held it open; resuming that session re-applies those saved values, so a later configuration change does not retroactively alter it. Ticking the box while the configuration disables the sandbox keeps the sandbox despite `sandbox.enabled: false` (or the deprecated inverse `sandbox.disable: true`). The `arkai gui session` command accepts `--no-sandbox` and `--force-sandbox` (mutually exclusive, same semantics); omitted, it leaves the sandbox to the configuration rather than to the dialog default.

Each session tile carries a pill in its title bar naming the sandbox state of the session: **sandboxed** (green) when the agent runs inside the arapuca sandbox, **unsandboxed** (red) when it does not. The state is the effective sandbox at creation, including any dialog or `arkai gui session` override; it reflects the effective setting, not the sandbox's actual enforcement, and does not change over the session's lifetime.

The new-session dialog has a **Reset session for this directory** checkbox (disabled once a session name is entered, since the two are exclusive). Ticking it makes the server launch the tile with `arkai agent start -S`, deleting the directory's saved session — metadata, native threads, transcripts and OMP prompt history — before starting a fresh one. It is the GUI equivalent of the CLI's `-S` / `--reset-session` and is irreversible.

The dialog also has a **Volumes** section for extra sandbox mounts the session should see. A **+** button aligned with the section label opens a small menu (**Folder…** / **File…**); either choice opens a native picker on the machine running the GUI server (`osascript` on macOS, `zenity` or `kdialog` on Linux, PowerShell on Windows) and adds the chosen path as a row. Each row holds one mount, with a **read only** checkbox that appends `:ro` (read-write is the default) and a trashcan button to remove it. Paths may also be typed by hand; they follow the CLI's `--volume` format (`/path` or `~/path`). The entries are passed to the launched `arkai agent start` as repeated `--volume` flags and are merged with whatever volumes the active sandbox profile mounts, so the agent can reach host paths that are not part of the project. Volumes are validated before the session starts — entries must be absolute (or start with `~/`), may only use the `:ro` flag, and the same path may not appear with conflicting flags — and invalid entries block the start with an error message. Mounts requested here are per-session and are not saved to the sandbox profile.

The **New prompt** dialog has the same **Volumes** section and accepts mounts in the same `--volume` format. The selected volumes are passed to the `arkai agent prompt` run as repeated `--volume` flags on top of the active sandbox profile, are validated the same way, and are not saved to the sandbox profile.

Each tile in the GUI is an `arkai agent start` process running under a
PTY owned by the server. `arkai server stop` terminates the server's
agent sessions: it sends SIGTERM to each session's process group, waits
briefly, then SIGKILLs any session that has not exited. Stopping the
server never orphans a session it started.

Each tile has a terminal button (the terminal icon in the tile's title
bar, 50% larger than a standard icon button) that opens a new plain login shell
in the same tile, rooted in the session's project directory; clicking it
again opens another one, so a tile can hold several terminals side by
side with the agent. Terminals are numbered (`Terminal 1`, `Terminal 2`,
…) in pane order, and the pane bar's close button removes just that
terminal. The tile body splits to hold the agent and the shells side by
side (or stacked, following the longer axis) using the same BSP layout
as the workspace area, and all shell panes are closed together with the
session — via the agent's close button or automatically when the agent
exits. Terminal shells are tracked by the server as sessions of kind
`terminal` bound to their agent session; they share the same PTY/SSE
plumbing, reconnect on reload like tiles do, and are not counted as
sessions. Closing a terminal closes that pane immediately and signals
the login shell with SIGHUP in the background. Terminal and agent panes
render at the same font size. GUI terminals are spawned as login shells; when the login shell is zsh, arkai passes `-o emacs` so Ctrl+A and Ctrl+E reach the shell’s line editor as beginning/end of line instead of triggering zsh’s vi keymap (selected when `EDITOR` contains “vi”).

The server writes a log to `~/.local/state/arkai/server-<port>.log`
(mode `0600`). Stopping the server removes the pid and state files but
leaves the log in place.

Hovering a tile gives its terminal keyboard focus (focus follows
mouse): moving the pointer over a tile without clicking makes that tile
active and routes keyboard input to its terminal. After a keyboard
navigation (`Ctrl+Alt+Arrow` or pane cycling) focus stays on the target
until the pointer actually moves again; mere warping of the pointer does
not hand focus back to whatever is underneath it.
Pressing `Ctrl+Alt+Arrow` moves focus to the tile in that direction (tiles are compared by their top-left corners; the nearest tile in the direction wins). The pointer is moved to the center of the newly focused tile; that placement does not itself re-trigger focus follows mouse — only a real pointer move does. On GNOME, disable the default Ctrl+Alt+Arrow workspace shortcuts for this to work.
Pressing `Ctrl+Alt+]` cycles the panes of the focused tile forward (and `Ctrl+Alt+[` backward) in pane order, wrapping at the ends; it is a no-op in a tile with a single pane. The combo is matched on the character the active keymap produces, not the physical key position. It works on layouts with direct or explicit-Ctrl+Alt bracket production (e.g. QWERTY, Linux AltGr layouts when Alt is held physically rather than via AltGr); text produced through AltGr/Option keeps its usual meaning and does not cycle. On macOS the Option-translated quote glyphs those keys yield are accepted as well. There is no single bracket-based binding that works on every keyboard map without user configuration: on Windows, AltGr is delivered as Ctrl+Alt and is indistinguishable from the combo at the browser level, so AltGr-produced brackets always type.
Pressing `Ctrl+Alt+T` opens a new terminal in the active tile, the same as the tile's terminal button. It is a no-op when no tile is active, when a modal dialog is open, or while a drag is in progress, and it requires the tile's session to be running. On macOS, Option+T produces `†` and is accepted as the same combo; on Linux and Windows, AltGr+T keeps its typing meaning (AltGraph is rejected).
Pressing `Shift+Enter` inside a tile's terminal sends a newline to the agent process instead of submitting the current input, matching the `Shift+Enter` behavior of a regular terminal. The browser terminal cannot report modifier state for Enter on its own, so the GUI forwards the xterm `modifyOtherKeys` sequence (`ESC [ 27 ; 2 ; 13 ~`), which the pi, omp and opencode TUIs recognise; plain `Enter` still submits.

## The New prompt button

The **New prompt** button in the top bar launches `arkai agent prompt` in the
background — a one-shot, non-interactive agent run — without opening a session
tile. Clicking it opens a dialog with these fields:

- **Prompt** — the text passed to the agent as its final argument.
- **Working directory** *(optional)* — directory to run the prompt in. Leave
  empty to use the default working directory. When a directory is set, the
  dialog loads the effective configuration for that directory (defaults < user
  config < `.arkai.yaml` in the directory); the agent list and the mode hint
  next to **Inference Engine** are taken from that configuration. Invalid paths
  block the run. A **Browse…** button opens the system folder picker.
- **Prompt Name** *(optional)* — shown on the toolbar button for this run. If left
  empty, buttons are labelled `Prompt 1`, `Prompt 2`, …
- **Agent** — the agent to run (same set as the new-session dialog), defaulting
  to the configured `agent.name`.
- **Inference Engine** — three mutually exclusive targets:
  - **Configured default** — no inference flags; the agent uses your
    `agent.mode` from configuration (shown next to the option, with the cloud
    default when the mode is `cloud`).
  - **Local inference server** — passes `--local`.
  - **Cloud** — passes `--cloud openai`, `--cloud vertex` or `--cloud custom`.
    Unconfigured providers fail inside `arkai agent prompt` and the error text
    is shown when the run finishes.
- **Model** *(optional)* — passed as `--model <name>`; empty means the
  configured default.

Runs appear in the toolbar as pill buttons with a colored status dot
(accent = running, green = done, red = failed, yellow = dismissed) and update
in place as they progress. Clicking a running pill opens a dialog with two tabs:
**Answer** (selected by default) and **Prompt**. The **Answer** tab streams the
run's combined output live while it is running and shows the answer (stdout) or
the error message (stderr for a failed run) once finished, with a **Copy to
clipboard** button. The **Prompt** tab shows the requested prompt in a
scrollable, read-only view; because the server never returns the prompt
text, this tab is populated from the request made in the current page — runs
restored after a page reload show a note instead. While a run is active a toast
reports whether it finished or failed, even if no dialog is open.

Both tabs render their text as Markdown (headings, lists, tables, block quotes,
links, and fenced code blocks with highlight.js syntax highlighting); raw HTML
in the text is not rendered. Copy to clipboard still copies the raw source.
The live output stream in the **Answer** tab is shown as a plain terminal while
the run is in flight and switches to the rendered Markdown answer when it
finishes.

The **Dismiss** button removes a run's toolbar button; if the run is still
active it first asks for confirmation and then stops it (SIGTERM to the process
group, escalating to SIGKILL after 3 seconds). **Close** just closes the
dialog — the run keeps going and its button stays in the toolbar.

Prompt runs honor `server.cache_credentials` the same way sessions do: when
the keychain-backed custom cloud provider is configured, cached credentials are
injected into the run's environment in memory only, resolved lazily on the
first run that needs them. Set `server.cache_credentials: false` to disable
injection and prompt per run.

Runs are tracked in memory only: toolbar buttons and finished results disappear
when the server restarts, the same as session tiles. `arkai server stop`
terminates any in-flight prompt runs along with the sessions it owns.

Configuration keys and CLI behavior are unchanged by this feature. The dialog's
`/api/prompt-config` endpoint is internal to the GUI.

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
The **Server** tab (shown only in the global dialog, never in the project dialog) edits the `server.*` keys (`enabled`, `port`, `cache_credentials`) that were previously only editable with `arkai config edit --global` or by hand. The `cache_credentials` row carries a **Forget credentials** button that drops every keychain credential cached by this server process (nothing is deleted from the keychain); it takes effect immediately and does not touch the saved configuration.

### Project configuration

The **New session** dialog has a **Project configuration…** button (enabled once a valid project path is entered). It opens the same tabbed editor targeting `<project>/.arkai.yaml` instead of the global file. Each field carries a **Save to project** checkbox; only checked values are written to `.arkai.yaml`, and they override the global configuration for that project. Editing a field checks its box automatically. Clearing a checked field omits it (the override is removed); ticking the box on a prefilled field writes its effective value; clearing the last remaining override and saving deletes `.arkai.yaml`, while unchecking a value leaves the global configuration in effect — unchecking everything without clearing anything writes nothing. Collections (profiles, providers) and custom keys are checked as a whole subtree. Nothing is written until you press **Save**; concurrent on-disk edits are rejected via the same hash check as the global editor.

## Configuration

See the `server.*` keys in the
[configuration guide](configuration.md) and the
[full configuration reference](../arkai-full-config.yaml):

- `server.enabled` (default `true`) — set `false` to refuse
  `arkai server start`.
- `server.port` (default `8765`) — loopback port, 1024–65535.
- `server.cache_credentials` (default `true`) — cache keychain-resolved
  cloud credentials in the server process for the run.

## Picking paths with native dialogs

The "Browse…" button next to the project path field asks the server to
open a native directory picker on the machine running the GUI server
(`osascript` on macOS, `zenity` or `kdialog` on Linux, PowerShell
`FolderBrowserDialog` on Windows). The selected absolute path is returned
to the page and filled into the field. The volumes sections (new-session and new-prompt dialogs) work the
same way: each **+** button opens a menu with **Folder…** (that same
folder picker) and **File…** (a file chooser: `choose file` on macOS,
`zenity --file-selection` or `kdialog --getopenfilename` on Linux,
PowerShell `OpenFileDialog` on Windows). Either chosen path is added to
the volumes list as a row; a directory picked via **Folder…** is mounted
as a directory, a file picked via **File…** as a file. This requires the
server to run in a GUI session; if no picker is available the page shows
the error and the fields remain editable by hand.

## What it is not

The GUI is a local convenience, not a multi-user service. It has no
account model, no TLS, and no mode of authorization, and it
spawns real agent processes on your machine. Treat the machine accordingly.
