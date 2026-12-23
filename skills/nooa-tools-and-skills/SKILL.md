---
name: nooa-tools-and-skills
description: Give a NOOA agent capabilities — methods as tools, built-in tools (ShellTools, TodoManager), MCP servers, agent skills (Skill/TextSkill/SkillRegistry), and multimodal media. Use when adding tools or external integrations to an agent, wiring MCP, or packaging reusable guidance as an agent skill.
compatibility: nooa package; [mcp] extra for MCP
---

# Tools, Skills, and Integrations

For model onboarding or diagnostics, use
[nooa-connect](../nooa-connect/SKILL.md), the canonical permission-first headless
guide. Adding tools/skills does not authorize model checks or model config writes.

## Methods are the tools

There is no tool-registration abstraction: **any visible method or attribute on `self` is callable from CodeAct-generated code**, with `doc(self)` telling the LLM what exists. Mix deterministic helpers (SW1) with generation methods (SW3):

```python
class InventoryAgent(Agent, llm=llm):
    """Checks inventory using deterministic helpers."""

    def get_stock(self, item: str) -> int:          # SW1: a "tool"
        return self.inventory.get(item, {}).get("stock", 0)

    async def can_fulfill(self, items: list[str], budget: float) -> Result:
        """Check whether the order fits the budget. Use self.get_stock()."""
        ...                                          # SW3: LLM orchestrates the helpers
```

Design rubric: exact semantics (matching rules, parsing, arithmetic) → deterministic helper; fuzzy judgment → generation method. Give helpers precise names, type hints, and docstrings — those are their tool schema.

## Built-in tools

```python
from nooa.tools import ShellTools, TodoManager

class DevAgent(Agent, llm=llm):
    def __init__(self):
        super().__init__()
        self.shell = ShellTools(cwd=".")          # persistent shell + file ops
        self.todos = TodoManager()                # t = self.todos.add("step", deps=[...]); self.todos.done(t.id)
```

`ShellTools` is the one shell/file tool (it replaced the removed `BashTool`/`FileTool`). One persistent bash session — `cd`, `export`, and cwd survive across calls — and five methods:

```python
r = await shell.run("grep -rn 'def foo' src/")   # ShellResult: str subclass; .stdout/.stderr/.returncode/.success
await shell.run("python -", stdin=script)        # pass payloads via stdin= instead of quoting heredocs
region = await shell.read("f.py", lines=(10, 25))  # view a file region -> Match
await shell.replace(r.matches[0], new_code)      # edit at a Match anchor (pure grep/rg results carry .matches)
await shell.replace("f.py", old, new)           # edit by unique substring (old must occur once)
await shell.write_file("out.py", content)        # create/overwrite
```

Tools attached as public attributes are automatically visible; the LLM discovers their APIs via `doc(self.shell)`.

For an object the LLM might misuse, prefer wrapping the dangerous surface in a small deterministic method over exposing the raw object.

## Agent skills (`Skill` / `TextSkill` / `SkillRegistry`)

Skills inject curated guidance + optional helper APIs into an agent. Three forms:

```python
from nooa import Skill, TextSkill

class MyAgent(Agent, llm=llm):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 1. Subclass with a docstring-as-usage-guide (methods become the API)
        self.git = GitWorkflow()                        # class GitWorkflow(Skill): """guide..."""
        # 2. Wrap a third-party library for discovery
        self.pd = Skill(pd)                             # LLM uses self.pd.read_csv(...)
        # 3. A SKILL.md directory on disk
        self.frontend = TextSkill(path=Path("skills/frontend-design"))
```

- Agents see a `# Skills` block (one-liner per skill) in their execution context and call `doc(self.<skill>)` for the full guide.
- `TextSkill(path=...)` returns a `TextSkill` (a generated subclass whose docstring comes from `SKILL.md`). `files: list[SkillFile]` lists packaged files using skill-root-relative paths, and `shell: ShellTools` starts in the skill root; like any `ShellTools`, it keeps its directory between calls (use `skill.source_dir / file.path` after a `cd`) and does not restrict paths to the skill root. A `TextSkill` you construct yourself needs `await skill.detach()` to close its shell.
- Read bundled files with `await skill.shell.read(file.path)` and run scripts with `await skill.shell.run("python3 scripts/task.py")`. The old `read_file()` / `run_script()` helpers are intentionally absent; all file and process behavior goes through ShellTools.
- SKILL.md frontmatter: required `name`, `description`; optional `compatibility`, `metadata`, `user-invocable`, `allowed-tools` — Claude-Code-compatible format.
- `SkillRegistry(agent)` supports explicit `register(...)` / `activate(...)`
  and bulk `discover_skills_dirs(...)`. Register model-facing `TextSkill`
  objects under a non-`cmd.*` name so the active Skills block advertises their
  descriptions. Discovered SKILL.md directories use the `cmd.*` namespace for
  host/user commands and are intentionally omitted from that model-facing
  summary. **`SkillManager` does not exist.**
- `@slash_command` on a `Skill` method marks it user-invocable via a host that reads the agent's `slash_commands` queue (see `InteractiveAgent`).
- Docstring conventions: see `skills/nooa-agent-authoring/SKILL.md` and `AGENTS.md`.

## MCP servers

Core library keeps MCP optional: `uv sync --extra mcp` (or `uv add 'nooa[mcp]'`).

```python
from nooa.mcp import MCPManager, MCPTool

class ConfluenceAgent(Agent, llm=llm):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.confluence: MCPTool = MCPManager.create_from_server("my-mcp-server")
        # Or inline, no .mcp.json:
        # self.confluence: MCPTool = MCPManager.create_from_server(
        #     "name", url="https://.../mcp",
        #     transport="streamable-http", headers={...},
        # )

    async def respond(self, prompt: str) -> str:
        """Answer using the Confluence tool."""
        ...
```

MCP tools appear alongside regular methods — the LLM calls them like any other attribute. Servers are configured in `.mcp.json` (VS Code/Claude Code format). Transports: stdio, SSE, streamable-http; OAuth supported through the MCP SDK's provider (`nooa.mcp.oauth_provider`).

Each returned `MCPTool` owns a client/connection. Treat it as stateful and keep
it per agent instance, just like `ShellTools`. Over stdio and streamable HTTP
it keeps one session with its server open from its first call, whichever event
loop or thread the calls come from (the session belongs to the tool's owner,
which runs on a thread of its own), so the server's per-session state (a
browser page, a stdio process) lasts across calls. Over SSE it opens a new session for each call: no server-session
state carries over from one call to the next. Close it with
`await nooa.mcp.close_tool(tool)` (for good); a tool that is dropped closes its session too.
Calls are fire and forget: a call is never sent twice. One whose session could not open
fails "was not sent"; one that failed after it was sent fails "its outcome is unknown, so it
was not repeated": check whether it took effect before calling it again. Only a tool the
server marks read-only (`readOnlyHint`) is resent, once, when the server lost its session (HTTP 404).

Agent documentation parses `__init__` and infers direct constructor assignments
such as `self.shell = ShellTools(...)` or `self.frontend = TextSkill(...)`.
Annotate the assignment in place when a factory, injected parameter, or other
expression obscures the type, as in the MCP example above. Class-level
annotations are an optional, source-independent alternative. `SkillRegistry`
activation handles dynamically discovered skills explicitly.

`${VAR}` placeholders in `.mcp.json` and inline `servers` configuration remain
literal. If a server needs a secret, resolve it in trusted caller code and pass
the resulting URL, header, argument, or environment value directly to
`MCPManager.create_from_server()`.

### OAuth settings for a URL server

For an HTTP or SSE server without an `Authorization` header,
`create_from_server` signs in through the MCP SDK's OAuth provider. Besides
`oauth_client_id`, `oauth_redirect_uri` and `oauth_scope`, a `.mcp.json` (or
inline `servers`) entry takes:

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `oauth_grant` | `"authorization_code"`, `"client_credentials"` | `"authorization_code"` | `authorization_code`: a person signs in in the browser. `client_credentials`: a machine identity; tokens come from the configured client ID and secret with no browser and no client registration, and renew unattended. Needs `oauth_client_id` and `oauth_client_secret`; any other value is an error. |
| `oauth_client_secret` | string | none | The secret of the pre-registered `oauth_client_id`. Without it, a configured client is a public client. |
| `oauth_authorization_server` | issuer URL | none: the MCP server's own origin | Pins the only authorisation server the client uses. A server that names another one is refused. |

```json
{"mcpServers": {"ci-tools": {
  "url": "https://mcp.example.com/mcp",
  "oauth_grant": "client_credentials",
  "oauth_client_id": "ci-bot",
  "oauth_client_secret": "...",
  "oauth_authorization_server": "https://login.example.com/tenant"
}}}
```

Security: the client secret is sent only to the pinned
`oauth_authorization_server`, or, without a pin, only to an authorisation
server on the MCP server's own origin (`scheme://host[:port]`); a server that
advertises any other authorisation server gets an error, never the secret.
Refresh tokens also go only to the issuer that issued them. Tokens are cached in
`~/.config/nooa/mcp_oauth.json`; a machine token is cached apart from a
person's sign-in for the same URL, and the two grants never use each other's
tokens. `${VAR}` stays literal here too: pass a real secret from trusted code
through inline `servers` rather than writing it into a shared `.mcp.json`.
Atom's `.mcp.json` and `atom.mcp_servers` do not accept these three settings.

## Multimodal media

To configure a route or test its media permissions, get the user's permission
and follow [nooa-connect](../nooa-connect/SKILL.md). It is the complete headless
Connect guide for agents; use an existing configured route for the code below.

```python
from nooa.media import Image, Audio, Video, File

class MediaAgent(Agent, llm=llm):
    async def describe(self, image: Image) -> str:
        """Describe what you see."""
        ...

img = Image.from_file("photo.png")     # also .from_bytes(media_type=...), .from_url(...)
await MediaAgent().describe(img)
```

The model takes the media kinds listed in its entry's `capabilities.media_input`
(such as `image` and `pdf`). Kinds left out are replaced with text notices in
requests.

Predict and default CodeAct attach direct media arguments. While CodeAct runs,
use `show(obj)` for media created by generated code or tools. Outside execution,
`show()` prints a not-captured notice. `File` supports PDFs with MIME type
`application/pdf`. See [nooa-media](../nooa-media/SKILL.md) for examples and limits.

## Pitfalls

- A tool attribute assigned as a bare function/lambda isn't introspectable — use class methods or proper objects.
- Skills/tools attached to `self` are per-instance; create them in `__init__`
  (after `super().__init__()`). An object assigned on the class is shared by
  every agent instance.
- Hide internal-only tools with `Annotated[T, hidden]` so they don't pollute every prompt.
- External API fragility: wrap flaky calls in a small deterministic method with clear errors, so CodeAct sees a clean failure it can react to.

## Related skills

- `nooa-agent-authoring` — visibility rules and method design that make tools discoverable.
- `nooa-capturing-traces` — every tool invocation becomes a `tool_execution.*` span you can inspect.
