# Skills

A skill is a directory containing a `SKILL.md` file with instructions for a
specific kind of task. The agent advertises each available skill by name and
description, then loads the full body only when the task calls for it, so a
skill belongs on disk rather than pasted into prompts. Supporting scripts,
references, and assets can sit beside `SKILL.md`.

This page covers how to author and place user skills for the three agents
Arkai manages, what changes when Arkai launches the agent, and how to debug a
skill that does not show up.

## Author a skill

```text
pdf-tools/
├── SKILL.md
├── scripts/
│   └── extract.sh
└── references/
    └── formats.md
```

`SKILL.md` starts with frontmatter followed by direct instructions:

```markdown
---
name: pdf-tools
description: Extract text and tables from PDF files. Use when reading, converting, or inspecting PDFs.
---

# PDF tools

Read `references/formats.md` before converting a document. Run scripts
relative to this skill directory.
```

The `description` determines when the model considers loading the skill.
State both what it does and when it applies, and avoid vague phrasing such as
"Helps with PDFs". Skills without a description are not advertised to the
model even if they are discovered.

Use portable frontmatter (`name`, `description`, `license`, `compatibility`)
when the same skill needs to work for more than one agent. Names are
lowercase letters, numbers, and hyphens, at most 64 characters; descriptions
at most 1024. Each agent below implements the [Agent Skills
specification](https://agentskills.io/specification) but differs in how strict
it is about the details.

## Where each agent looks

Arkai does not install or modify skills. Each agent discovers skills on its
own when it starts, subject to the directories that exist and, for project
resources, trust decisions.

| Skill source | OpenCode | Pi | OMP |
|---|---|---|---|
| Global (user) | `~/.config/opencode/skills/<name>/SKILL.md` | `<agent-dir>/skills/` (default `~/.pi/agent/skills/`) | `<agent-dir>/skills/` (default `~/.omp/agent/skills/`) |
| Global compat | `~/.claude/skills`, `~/.agents/skills` | `~/.agents/skills/` | `~/.agents/skills`, `~/.agent/skills`, `~/.claude/skills`, `~/.codex/skills` |
| Project | `.opencode/skills/<id>/SKILL.md` | `.pi/skills/` | `.omp/skills/` |
| Project (walk-up) | cwd toward filesystem root | cwd through ancestors, `.agents/skills`, stopping at repo root; `.pi/skills` only in cwd | cwd through ancestors to repo root: `.omp/skills`, `.agents/skills`, `.agent/skills`, `.claude/skills`, `.opencode/skills` |
| Config paths | `skills` array in `opencode.json[c]` | `skills` array in `settings.json` (globs and exclusions supported) | `skills.customDirectories` setting |
| Explicit paths | `@skill-id` in a prompt to force-load | `--skill <path>` (repeatable); `--skill` beats `--no-skills` | `skills.manualSkills` setting |
| Disable discovery | not applicable | `--no-skills` (`-ns`) | `skills.enabled = false` |

Skills are discovered recursively for `SKILL.md` files. Hidden directories
and `node_modules` are skipped.

## OpenCode

User skills live in `~/.config/opencode/skills/<id>/SKILL.md`:

```bash
mkdir -p ~/.config/opencode/skills/git-release
$EDITOR ~/.config/opencode/skills/git-release/SKILL.md
```

Project skills live in `.opencode/skills/<id>/SKILL.md` relative to the
project root. For project sources, OpenCode searches from the current
directory toward the filesystem root and includes matching directories at
every level, plus the compatibility sources `.claude/skills` and
`.agents/skills` at each level. Precedence, from lowest to highest: built-in
skills, `.claude/skills`, `.agents/skills`, `~/.config/opencode/skills`,
project `.opencode/skills`, then explicit config paths.

Add more skills with the `skills` array in any `opencode.json` or
`opencode.jsonc`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "skills": [
    "./team-skills",
    "~/shared/opencode-skills",
    "/opt/company-skills",
    "https://example.com/opencode/skills/",
  ],
}
```

Relative paths resolve from the current working directory, `~/` paths expand
from the user's home directory, and absolute paths are used as written.
HTTP(S) URLs are loaded as remote catalogs (an `index.json` plus files).
Skills without a `description` are registered but not advertised. Use
`@skill-id` in a prompt to force a skill to load, and list what a running
server sees with:

```bash
opencode api GET /api/skill -H "x-opencode-directory: $PWD"
```

### Arkai specifics for OpenCode

Arkai launches OpenCode with a private, per-run `OPENCODE_CONFIG` file
(`arkai/agent_opencode.py`). The user's global
`~/.config/opencode/opencode.json[c]` is not replaced, so global and
config-level `skills` entries still load.

The supported way to expose skill sets is `skills.directories` in the Arkai
configuration. Arkai adds the configured directories to the per-run config as
a `skills` array on every launch (local and sandboxed):

```yaml
skills:
  directories:
    - ~/team-skills
    - ./team-skills
    - /opt/company-skills
```

Entries may be absolute, start with `~/` (expanded from the home directory),
or be relative to the current working directory (absolute recommended).
Duplicates after expansion are removed. Every entry must be an existing
directory; a missing path aborts the launch with an error naming the path.
Directories are exposed read-only and, in a sandbox, mounted read-only
automatically. See [Sandboxing](sandboxing.md).

With the sandbox enabled, Arkai sets `OPENCODE_DISABLE_PROJECT_CONFIG=true`
for the run, which suppresses the project layer; the per-run config remains
authoritative. In that mode, put user skills in `~/.config/opencode/skills`
or use `skills.directories`; project-side `.opencode/skills` will not load.

## Pi

User skills live in Pi's agent directory, `<agent-dir>/skills/`. The default
agent directory is `~/.pi/agent`; set `PI_CODING_AGENT_DIR` to move it.
Project skills live in `.pi/skills/`. Pi also reads the Agent Skills
locations `~/.agents/skills/` for user skills and `.agents/skills/` from the
working directory through its ancestors, stopping at the repository root.

```bash
mkdir -p ~/.pi/agent/skills/git-release
$EDITOR ~/.pi/agent/skills/git-release/SKILL.md
```

Project `.pi/skills` and project `.agents/skills` are protected by project
trust: Pi asks before loading them on first run. Use `pi --approve` or
`pi --no-approve` to decide for that run. User skills under
`~/.pi/agent/skills` and `~/.agents/skills` load without a prompt.

Add skill paths in `settings.json` under the agent directory or in a project
`.pi/settings.json`:

```json
{
  "skills": [
    "~/team-skills",
    "!~/team-skills/experimental"
  ],
  "enableSkillCommands": true
}
```

Resource arrays support glob exclusions (`!pattern`), exact inclusion
(`+path`), and exact exclusion (`-path`). Pi loads resources listed in both
user-level and project settings; project entries override user entries on
name collisions. `enableSkillCommands` defaults to `true`. Disable skill
discovery for one run with `--no-skills` (`-ns`); explicitly supplied
`--skill <path>` paths still load. Force a skill in interactive mode with
`/skill:name`.

### Arkai specifics for Pi

Arkai sets `PI_CODING_AGENT_DIR` per launch:

- Local (non-cloud) managed launches use `~/.local/state/arkai/pi/agent`, so
  `~/.pi/agent/skills` is **not** read. Vertex and OpenAI cloud launches use
  `~/.pi/agent`, so user skills are visible. Custom cloud launches create a
  private `arkai-pi-custom-*` directory seeded from `~/.pi/agent`; its
  `skills/` directory is symlinked in, so user skills remain visible there.
- Use `~/.agents/skills/` to keep user skills visible in every launch mode.

Project `.pi/skills` and project `.agents/skills` load only after Pi's trust
decision. Use Pi's trust prompt to allow them, or decline and keep those
skills out of the project. See [Sandboxing](sandboxing.md) for how Arkai
scopes the filesystem in sandboxed launches.

The supported way to expose skill sets is `skills.directories` in the Arkai
configuration. Arkai passes each configured directory as a `--skill <path>`
flag on every launch:

```yaml
skills:
  directories:
    - ~/team-skills
    - /opt/company-skills
```

Entries may be absolute, start with `~/` (expanded from the home directory),
or be relative to the current working directory (absolute recommended).
Duplicates after expansion are removed. Every entry must be an existing
directory; a missing path aborts the launch with an error naming the path.
Directories are exposed read-only and, in a sandbox, mounted read-only
automatically. `--skill` beats `--no-skills`, so configured directories load
even when discovery is disabled.

## OMP

User skills live in `<agent-dir>/skills/`, which defaults to
`~/.omp/agent/skills/`. Project skills live in `.omp/skills/`. OMP also
reads the Agent Skills locations `.agents/skills`, `.agent/skills`,
`.claude/skills`, `.codex/skills`, and `.opencode/skills` from every
directory between cwd and the repository root, plus `~/.agents/skills`,
`~/.agent/skills`, `~/.claude/skills`, and `~/.codex/skills` at the user
level, all toggleable. OMP prefers its native sources on name collisions.

```bash
mkdir -p ~/.omp/agent/skills/git-release
$EDITOR ~/.omp/agent/skills/git-release/SKILL.md
```

Set OMP skill toggles with `omp config set` (writes `config.yml` in the agent
directory) or in `.omp/config.yml` for one project:

```bash
omp config set skills.enabled true
omp config set skills.enableAgentsUser true
omp config set skills.enableClaudeProject false
omp config set skills.ignoredSkills '["experimental"]'
```

Notable keys, all defaulting to `true` unless noted:

- `skills.enabled` — master switch; `false` disables skill discovery.
- `skills.enableAgentsUser`, `skills.enableAgentsProject` — `.agents` and
  `.agent` sources at the user and project levels.
- `skills.enableClaudeUser`, `skills.enableClaudeProject` — `.claude/skills`.
- `skills.enableCodexUser` — `.codex/skills` (project scope has no toggle).
- `skills.enablePiUser`, `skills.enablePiProject` — Pi-format skill sources.
- `skills.enableSkillCommands` — register skills as `/skill:name` commands.
- `skills.customDirectories` — extra directories to scan (array of paths);
  the cleanest way to make an arbitrary directory always visible.
- `skills.manualSkills` — paths to load without discovery.
- `skills.includeSkills` — glob allow-list applied during discovery (empty
  means all).
- `skills.ignoredSkills` — glob deny-list applied during discovery.
- `skills.registryUrl` — the `omp skill` registry endpoint.

`/skill:name` invokes a skill in interactive mode. `omp skill install`,
`omp skill search`, and `omp skill publish` use the configured registry to
fetch skills as packages; `skills.json` in the agent directory records
installed registry skills.

### Arkai specifics for OMP

Arkai sets `PI_CONFIG_DIR=.local/state/arkai/omp` and
`PI_CODING_AGENT_DIR=~/.local/state/arkai/omp/agent` for local launches, so
`~/.omp/agent/skills` is **not** read. Vertex and OpenAI cloud launches use
`~/.omp/agent`, so user skills are visible. Custom cloud launches create a
private `arkai-omp-custom-*` directory seeded from `~/.omp/agent`, with
`skills/` symlinked in.

The supported way to expose skill sets is `skills.directories` in the Arkai
configuration. Arkai writes a per-run `--config` overlay containing
`skills.customDirectories` with the configured directories on every launch:

```yaml
skills:
  directories:
    - ~/team-skills
    - /opt/company-skills
```

Entries may be absolute, start with `~/` (expanded from the home directory),
or be relative to the current working directory (absolute recommended).
Duplicates after expansion are removed. Every entry must be an existing
directory; a missing path aborts the launch with an error naming the path.
Directories are exposed read-only and, in a sandbox, mounted read-only
automatically.

For launches that do not use the global agent directory, you may also:

- Use `~/.agents/skills/` — always visible (it is not under the agent
  directory).
- Run `omp config set skills.customDirectories '["~/my-skills"]'` — scan an
  arbitrary directory in every OMP run.

## Sandboxing and skills

In a sandboxed launch the filesystem Arkai exposes is the working directory
(read-write), the per-run agent directory, any volumes you ask for, and the
directories listed in `skills.directories` (mounted read-only
automatically). Skill directories under `$HOME` that are not listed in
`skills.directories` are not mounted. The practical effect per agent is:

- OpenCode: user config-dir skills are not visible unless
  `~/.config/opencode` is mounted; rely on a config that is mounted or on
  Arkai-provided per-run config.
- Pi: `~/.pi/agent/skills` is never the agent directory Arkai sets for
  local launches; `~/.agents/skills` must be mounted to be visible in the
  sandbox. Project `.pi/skills` are trust-gated inside the sandbox too.
- OMP: the managed agent directory is mounted; `~/.agents/skills` and
  `~/.claude/skills` must be mounted to be visible.

Mount the directories from `skills.directories` automatically by setting them
once in the Arkai configuration; no per-run flags are needed:

```yaml
skills:
  directories:
    - ~/team-skills
```

For directories that should not be exposed on every launch, mount them
selectively with `--volume <path>:ro` for one run, or set them in
a sandbox profile:

```bash
arkai agent start --agent pi --volume ~/.agents/skills:ro
```

```yaml
sandbox:
  profiles:
    with-skills:
      volume:
        - ~/.agents/skills:ro
        - ./team-skills:ro
```

See [Sandboxing](sandboxing.md).

## Debugging a skill that does not load

1. Confirm the path matches the table above, and that `SKILL.md` is named
   exactly that (case sensitive).
2. Check that `description` is present and non-empty; without it the skill
   is discovered but not advertised.
3. For project sources in Pi, check the project trust decision; declining
   trust hides `.pi/skills` and project `.agents/skills`.
4. For OpenCode, list what the running server sees:

   ```bash
   opencode api GET /api/skill -H "x-opencode-directory: $PWD"
   ```

5. For Pi, inspect the startup diagnostics and confirm the skill appears in
   the skills resource category. Name collisions keep the first discovered
   skill and produce a warning.
6. For OMP, run `omp config list --json` and inspect `skills.*` values in
   the agent directory and the current project.
7. In a sandboxed launch, confirm the skill directory is mounted
   (`arkai sandbox show active`) before debugging further.

## Reusing the same skill across agents

Place the skill in `~/.agents/skills/<name>/SKILL.md`. OpenCode, Pi, and OMP
all read it at the user level (subject to the toggles above), and it is the
only user-level location all three share without configuration.

## Related pages

- [Sandboxing](sandboxing.md) — how Arkai scopes the filesystem and network.
- [Running agents](agents.md) — launch options, sessions, and overrides.
- [Configuration](configuration.md) — configuration files, defaults, and keys.
- [Managed tools](tools.md) — installing Pi, OMP, and OpenCode through Arkai.
