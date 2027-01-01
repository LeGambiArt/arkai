# Managed tools

Arkai can install, update, and remove a small set of tools under its own
state directory without changing your global `PATH` or replacing separate
installations:

```bash
arkai tools install       # list supported installers
arkai tools install pi
arkai tools install omp
arkai tools install opencode
arkai tools install strata
arkai tools install splash
arkai tools list
arkai tools update pi
arkai tools remove pi
```

Supported managed installs are Pi, OMP, OpenCode, Strata, and Splash. Pi,
OMP, and OpenCode are agents; Strata and Splash are inference backends.
Node.js and npm are required for the Pi installer. The automatic OMP
installer supports macOS and Linux. When Homebrew is available, `arkai
tools install opencode` also reminds you that `brew install opencode`
installs OpenCode system-wide, and `arkai tools install splash` mentions
`brew install incoai/tap/splash`. Arkai manages OpenCode and Splash on
macOS only on Apple silicon; on Intel Macs use Homebrew or each project's
official instructions. Follow each project's official instructions if
Arkai's installer does not support your platform.

On macOS, copying from sandboxed Pi to the system clipboard may not work
in Terminal.app, which does not support OSC 52 clipboard writes. Use a
terminal that supports OSC 52, such as iTerm2, kitty, or Alacritty.

Installs, updates, and removals require confirmation and run through
Arkai's configured `arapuca` sandbox. Installs and updates download and
run each tool's installer, so they **require** `arapuca`: when it cannot
be resolved, Arkai refuses the operation with an error before any
confirmation prompt or download. Removals keep a warn-and-proceed host
fallback: without `arapuca`, Arkai warns that the removal will run with
no sandbox and executes it on the host, limited to Arkai-owned files.
See the [managed tools design](../design/managed-tools.md) for install
boundaries and ownership rules.
