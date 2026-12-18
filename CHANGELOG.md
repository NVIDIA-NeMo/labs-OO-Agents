# Changelog

All notable changes to this project are documented here. The format is loosely
based on [Keep a Changelog](https://keepachangelog.com/), and the project aims
to follow semantic versioning.

## [Unreleased]

- Gym episodes (`nooa_bench.gym`): an applied history summary names the model call it came
  from also when the summarizer read the text from a tool call (a `return_result` call or
  a code cell that returns a string literal). Before, such a summary was recorded with no
  source and its call was left over, so Gym reported it as a failed compaction.
- Removed the legacy CodeAct OS sandbox backend and `nooa.runtime.sandbox`.
  Legacy backend/config and ARC per-cell isolation requests now fail explicitly.
  In-process cell timeouts are cooperative, without hard per-cell deadlines or
  kernel limits. Whole-agent/container and OpenShell isolation remain available;
  see [migration details](docs/codeact-sandbox-removal.md).
- Gym worker (`nooa_bench`): MCP servers Gym grants a rollout are connected with
  `use_oauth_cache=False` (#740), and the worker closes the ones it connected when the
  episode ends. `connect_mcp_servers` releases the servers it had connected when a
  required one fails.
- Gym episodes (`nooa_bench.gym`): the stored output items and conversation now keep the
  policy's reasoning between tool calls. Each earlier call's `reasoning` items are placed
  right before the tool call that followed them in that response (matched on `call_id`),
  where before only a run with `replay_reasoning` on carried them. Reasoning the request
  already holds is not doubled. Reasoning the policy produced before a reply with no tool
  call is not kept. Readers of traces and training data will see extra `reasoning` items.
- Gym worker (`nooa_bench.gym_worker`): two changes to what the worker reads and writes.
  - The worker writes the episode so far after every model call, without the
    request bodies, under the stop reason `checkpoint`. A worker that is killed
    without warning (SIGKILL, or the kernel ending it for memory) still leaves
    the work so far in its result file. A `checkpoint` result is not a finished
    episode. A worker that ends by its own code without a final result removes
    it, so SIGINT, an internal cancellation or a crash leave no result, as
    before. `run_gym_episode` takes `checkpoint=` for callers of their own.
  - The payload may name its `payload_version` (now 1). The worker refuses a
    version it does not read, so a Gym agent and a NOOA that do not match fail
    at once and say why, and the result's `runtime` names the version written.
- Dependencies (#740): `nooa[mcp]` needs `mcp>=2.3,<2.4` and `httpx2>=2.10`
  (mcp 1.x is no longer supported); `nooa.mcp` and nooa-atom's sign-in raise
  `httpx2` errors and the SDK's `MCPError` (was `McpError`).
- Behaviour change (#740): an `MCPTool` keeps one session instead of one per
  call, so per-session server state (a browser page, a stdio process) survives
  between calls. The session, the client and its token refresh belong to the
  tool's owner. The owner runs on a daemon thread of its own (`mcp-<server>`)
  and takes every call and close from one inbox, in order, from any event loop
  or thread. Shallow copies of a tool share it.
  `await nooa.mcp.close_tool(tool)` (also `forget_tool`) closes the tool for
  good and waits until nothing of it runs. `nooa.mcp.release_tool(tool)` does
  the same without waiting (its `retire=` flag is gone: every close retires).
  SSE keeps one session too: the SDK's SSE transport reports a refused POST
  (401, 500) to nobody, so that call fails at its timeout, the next one at
  once ("Connection closed"), and the one after opens a new session.
  Fire and forget: the owner sends a call once its session is open and never
  sends it again. (nooa-atom's OAuth provider may resend the same POST once
  after the server refused that very POST with 401 and the token refreshed:
  a refused request did not run.) A failed opening sends nothing
  (`nooa.mcp.tool.MCPCallNotSent`); a 401 while opening refreshes the token
  once for all waiting calls, and a second 401 (or a failed refresh) is
  `MCPCallNotSent` with the re-authentication hint. Any
  failure after sending, a 401 included, is `MCPCallOutcomeUnknown` ("... its
  outcome is unknown, so it was not repeated. Check whether it took effect
  before calling it again."). The one exception: after an HTTP 404 for a
  session the server forgot, a call to a tool the server marked read-only
  (`readOnlyHint`) is resent once on a new session.
  The next call opens a new session when the last one broke. That happens on
  a transport error, on the SDK's own "Connection closed" (code -32000, those
  exact words), on HTTP 404 to a POST that carried the server's `Mcp-Session-Id`, and on HTTP
  401 when the client has no `httpx2.Auth`
  (`nooa.mcp.client.SessionWatch`, one httpx2 response hook). Every other
  call in flight on a session that ended fails with its outcome unknown. A
  server's own JSON-RPC error answer keeps the session, and so does a call's
  timeout: it fails that call alone ("... it may still be running, and the
  session goes on ...", outcome unknown).
  Any other HTTP failure is reported by the SDK, in its words. A 429 or a 503
  to a call reads "Server returned an error response", without the status
  (previously "refused the request with HTTP 429"). So does an HTTP error to
  `initialize` (`SessionOpenRefused` and `SessionOpenFailed` are gone; the call
  is `MCPCallNotSent`). Any other HTTP error to a notification, or to the
  client's reply to a server's request (all but the 404 and 401 above), is
  ignored; a call that waits on that reply fails at its timeout. A request
  that cannot connect ends the transport,
  and the other calls in flight on it fail with their outcome unknown. The
  SDK's call timeout is a call's clock; the session's httpx2 client reads for
  the call timeout + 60 s (an httpx2 read timeout of one POST ends the whole
  transport), so a slow call costs neither its sibling nor the session unless
  its POST hangs a full minute past its timeout. The close cancels a DELETE that is still hanging after the
  close's bound.
  In nooa-atom, forgetting a sign-in disconnects that URL in every view of
  the agent tree.
  Known limits:
  - HTTP: a server stuck for good loses its session after about the call
    timeout + 60 s (the read timeout), and the next call opens a new one.
    stdio: each later call waits its full timeout; the session is kept.
  - SSE: the SDK sends a session's POSTs one at a time. A legacy server that
    holds one POST's HTTP answer makes later calls on that session wait until
    it answers (they then succeed) or about 300 s pass (the SDK's SSE read
    timeout: they then fail with their outcome unknown, and the next call opens
    a new session), whichever comes first.
  - The OAuth provider's lock serializes JSON replies.
  - When the event stream's GET fails, the server's own messages are lost.
  - A call sent on a session that had died unnoticed (a killed stdio server)
    fails with its outcome unknown, though it never reached the server.
  - At interpreter exit no session is closed: a stdio server ends on stdin
    EOF, and an HTTP session gets no DELETE (the server expires it).
- Skills can own channels (#664). `Skill.register_channel(name, *, producer=None,
  description=None)` registers an inbox on the attached `InteractiveAgent`, and
  `Skill.register_producer(channel, producer, *, label="")` adds a coroutine, an
  async generator, or a named outside source (a string) that feeds it and
  returns its `JobHandle`. Items arrive in `notification[name]`. Detaching the
  skill removes its channels and stops their producers.
  - The model sees a fixed guide for each skill channel: its description and
    `see print(doc(self.<skill>))` for handling, under the channel in the
    `queues` block while items are unread, and in the first cell of an Atom
    turn that delivers them. Handling instructions belong in the skill's
    docstring; a generic hints mechanism is expected to replace this guide.
  - Prefill plugins now receive `call.agent`.

- `BashSession.close()` now kills the processes that a cancelled timeout
  escalation still owed a SIGKILL, also with `keep_background_on_close`.
  Before, only the next command killed them, so closing the session left
  them running. Earlier background jobs are still kept.
- Gym: the NOOA side of a thin NeMo Gym integration. `python -m
  nooa_bench.gym_worker in.json out.json` runs one Gym episode with any NOOA
  agent inside the task sandbox and writes the episode summary; a Gym agent
  server only starts it and reads the result.
  - Agents: `nooa_bench.gym:ShellAgent` (one shell tool and a tool-call loop),
    `nooa_bench.gym:BenchAgentHarness` (BenchAgent; the result's `value` is the
    exact output a task asked for) and `nooa_atom.gym:AtomHarness` (Atom under
    its benchmark policy).
  - Breaking: the environment's tools are named neutrally. The skill that
    `nooa_bench.gym.bind_gym_tools` puts on an agent is now `agent.task_tools`
    (class `TaskTools`), not `agent.gym` (class `GymTools`). A prompt or agent
    code that calls `self.gym.<tool>` must call `self.task_tools.<tool>`; pass
    `attr="gym"` to keep the old attribute.
  - The environment's tools reach the agent as a skill (`self.task_tools`) and,
    for a tool-calling loop, as function tools. `AtomHarness` takes
    `task_tools_presentation` (`prefix`, `index`, `skill` or `deferred`) to
    choose how the model learns about them.
  - MCP servers that Gym grants a rollout (payload `mcp_servers`) are connected
    by name: `agent.<server>`, and `mcp__<server>__<tool>` for a tool-calling
    loop. A server name that is not a usable attribute name, or that collides,
    is refused.
  - The policy's request settings (payload `sampling`: `temperature`, `top_p`,
    `max_output_tokens`, `reasoning`) are sent on every model call, summary
    calls included; an unknown field is refused. Summary (compaction) calls do
    not spend `max_policy_calls`.
  - A task's images (payload `task_media`) are passed to the agent's entry
    point as `attachments` and shown to the model with the task: Atom takes
    them as one session message with the task text, BenchAgent as its
    `supplied_context` argument, `ShellAgent` in its first message. An agent
    whose entry point has no `attachments` parameter is refused for a task
    with images.
  - Atom's skill search (`self.skills.search`) also matches a skill's
    description.
  - A worker stopped at its time budget writes the episode it has so far with
    stop reason `timeout_exceeded`, so Gym can grade the sandbox state.
- `nooa-acp`: a Python card's `Out[n]` value is bounded as a whole, as in
  `nooa-atom`, so a large list or dict no longer produces a multi-megabyte
  tool-call update (#685).
- Snapshot restore's skipped-state report now includes non-restorable static
  context blocks under `context:<key>`, alongside skipped attributes under their
  names. Both still warn and allow the remaining state to restore.
- A provider refusal (`content_filter`, a raw `refusal` finish reason, an
  OpenAI chat `message.refusal`, or a Responses `refusal` content block) now
  raises `nooa.errors.ProviderRefusalError`, a `GenerationError` subclass,
  saying the history has to change before the session can continue, instead
  of the generic "The model returned an incomplete response." `LLMResponse`
  keeps the provider's raw stop reason in `provider_finish_reason` and has a
  `refused` property; `finish_reason` is still `"error"`. A raw `refusal`
  finish reason used to be read as `"stop"`. A refused reply keeps the
  refusal text as its content and is not parsed against `output_model`, so
  `PredictStrategy` raises `ProviderRefusalError` at once instead of retrying
  the refusal as a validation error.
- Behaviour change (v0.0.13, #558): in-process CodeAct task parameter names
  cannot be rebound or deleted in cells (including augmented assignments,
  loop/import targets and explicit `global` writes in helpers). Use the
  pre-loaded value directly or store results under a new name. In-place mutation
  of parameter objects and helper-local shadowing are allowed; PurePython arguments remain
  ordinary, reassignable Python names. The guard now reports an actionable
  task-parameter error, and both CodeAct variants explain the in-process rule
  up front. The sandbox worker does not enforce this parameter-name guard
  (#684).
- Atom: a picture can be sent to a session with a message. A `nooa.media`
  object (`Image`, and the other media types) is now a session item: it can be
  admitted on any channel, is recorded with its type and data, and is loaded
  back as the same class.
  - `await session.prompt(text, media=[image])` admits the message on
    `user_messages` as one item, the tuple `(text, image)`: one record, one
    receipt and one withdrawal for the whole message. A picture sent without
    text is the `Image` itself. `session.send_message(...)` does the same and
    returns the receipt.
  - The first cell of an Atom agent's turn shows the pictures next to the
    text. Atom's turn methods use their own input inspection
    (`nooa_atom.agent.prefill.NotificationPrefill`), which looks only at
    `notification["user_messages"]`. A turn without pictures gets the same
    first cell as before, and core NOOA is not changed. A session that hosts
    another agent class gets the tuple and shows its pictures itself.
  - Over ACP, nooa-atom advertises `promptCapabilities.image` and sends a
    prompt's text and image blocks as one such tuple. A prompt may be a
    picture alone. A steer stays text only.
  - Previews, transcripts and updates show a medium as `[image image/png]`
    after the message's text, never its data. A medium over 20 MB is refused before anything is admitted.
  - A model that takes no images gets NOOA's note in place of the picture.
- Breaking: context views decide what the model sees. A `ContextView` yields
  the `Block`s, events and `CacheBoundary` of one request; a method or call
  selects one with `context_view=`, otherwise the strategy's default
  (`CodeActView`, `PredictView`, `DecisionContextView`) applies. See
  `docs/context.md`.
  - Views own their blocks (system prompt, `self`, events API, state, strategy
    instructions). `self.context` only adds blocks: a `None` value suppresses
    user, skill and decorator/scoped blocks, never a view's own; `None` on a
    view's own block warns.
    `remove_protected()`, `set_static_protected()`, `set_dynamic_protected()`,
    `ProtectedBlockError` and `DynamicNotResolvedError` are removed.
  - View options are constructor arguments, such as `CodeActView(state=False)`;
    anything else, including a custom system prompt, is a custom view.
    `Agent._resolve_system_prompt()` and `_events_api_prompt()` are removed.
  - `EventQuery`, agent `event_query=`, `ScopedContext(events=...)` and manager
    query overrides are removed: event selection is view code
    (`history()`), and `self.events.query()` remains for inspection.
  - Caching is explicit: a view places at most one `CacheBoundary`, and without
    one NOOA adds no `cache_control` marker. `CachedBlockFormatter` is removed
    and `cache_control_injection_points` raises `ValueError`.
  - The renderer no longer evicts: `render_context()` takes no context limit,
    and `BlockMetadata.truncated` is renamed `evicted` (the view marks it).
  - A new bare decorator or scoped value is rendered in the volatile suffix;
    use `Context(..., prefix=True)` to place it in the cached prefix.
  - `Skill.context_block` is `(key, Context(...))`, evaluated with `self`
    bound to the skill; the `(key, "expression")` form raises `TypeError`.
  - A skill that a `SkillRegistry` registers or loads stays hidden, from
    `doc(self)` and from context, until it is activated.
  - Errors that escape a view's `assemble()` raise `ContextAssemblyError`
    and are not retried. `RequestRecovery.before_request()` is replaced by
    `before_send()`, called after the messages are built.
- Events carry a typed `call_id` (it was `metadata["call_id"]`), and a
  `Summary` requires `source_call_ids`. Stored sessions are not migrated:
  older events keep their call id only in `metadata`, and older summaries
  load with empty `source_call_ids`, so views that filter by call leave them out.
- Media (#597): more ways one attachment could fail every later request are
  fixed. More provider refusals count as media rejections (image size and
  dimension limits, a 413 about the attachment, Anthropic's `media_type`
  error, "Could not process image" also as HTTP 500, OpenAI's
  `input_audio.format` error, "unsupported MIME type", PDF page limits and
  invalid, corrupt or password-protected PDFs, and a remote image URL that
  cannot be downloaded, `litellm.ImageFetchError`). Wording that sounds
  transient (timeouts, connection resets, "unavailable", "overloaded",
  "temporarily", "try again later") never counts, and a 5xx counts for a
  PDF only when it says "PDF". The endpoint retry layer and the media
  recovery share one predicate; a media-worded 5xx is not retried only when
  the request really sent that kind of media. Plain 5xx, 429, timeouts and
  network errors are unchanged. Recovery no longer drops every attachment
  of a kind on its second try: it tries the newest attachment, then bisects
  to find the bad one(s), also across kinds (a bad image and a bad PDF). It
  keeps exclusions only when the final request succeeds, tries them only
  inside its own requests (a concurrent call on the same client is not
  affected), never sends the same request twice, and sends at most
  `min(12, 4 * max_retries)` requests, each without endpoint retries. When
  no rule matches, a non-transient 400/415/422 on a request with media that
  is not about tools, parameters, the model or a schema is re-sent once
  unchanged; only if it fails again does one probe go out without media,
  and if the probe fails too the original error is raised and nothing
  changes. `Image.from_url` no longer sends an invented `image/jpeg` type
  (it guesses from the URL or sends none), and a remote SVG, BMP, TIFF or
  HEIC URL gets the same note as an inline one. On OpenAI-style audio routes
  (OpenAI, Azure, OpenAI-compatible chat) audio formats are sent as
  `mp3`/`wav` (`audio/mpeg`, `audio/x-wav`) and other formats get a note;
  other routes such as Gemini receive the audio unchanged. `Audio.from_url`
  clips (a URL is not base64 audio) are replaced by a note on every route.
  Images of unknown type are recognised from their first bytes; the note
  for one that is still unknown says it is an image. Images inside
  Anthropic `tool_result` blocks are filtered and recoverable, an unsendable
  image in replayed native assistant content falls back to the portable
  replay, and the image-limit recovery counts only images that are sent.
  `show()` says at once when an attachment cannot be sent. New harness
  counters: `media.unsendable_replaced`, `media.recovery_probes` (one per
  recovery request); `media.rejected_retry` now counts only exclusions that
  were kept. Counters are totals, not the length of their bounded sample
  lists. A retried recovery request waits the `RetryConfig` backoff and
  calls `on_retry`; a reply with `finish_reason="error"` never counts as a
  successful recovery request; when the budget runs out after a recovery
  request succeeded, that reply is returned and nothing is excluded.
- API change: `Image.from_url(url)` without `media_type` now leaves
  `media_type` as `""` when the URL is not a `data:` URL and has no known
  image file extension (it used to claim `image/jpeg`). Code that reads
  `.media_type` must accept `""`. `nooa.decisions` accepts an image without
  a type only for an `http://` or `https://` URL.
- nooa-atom's `BenchmarkPolicyGuard` is an `InstrumentationHooks`: every hook it
  does not use is the protocol's no-op, so composing it with other hooks no
  longer logs "Hook before_generation failed" (and the like) on each call.
- `nooa_atom.gym.AtomHarness` takes `mcp_servers={name: {"url", "headers",
  "transport", "required"}}`: MCP servers NeMo Gym grants a rollout. The
  harness approves them for that session only (in memory, nothing written to
  the user's approval store, token file or settings), connects and activates
  them before the first prompt, so the model sees `self.<name>` and child
  sessions inherit them. A required server that does not connect fails the
  solve with `MCPGrantError` (under the benchmark guard: as the cause of the
  `BenchmarkPolicyViolation`); an optional one logs a warning. Granted servers
  connect with their headers only, without OAuth.
- `AtomHarness` trusts its workspace while it runs (`trust_workspace=True` by
  default, also under a benchmark policy, whose receipt records it and the
  granted server names under `inputs`; the home folder and
  filesystem roots are never trusted): the benchmark chose the folder, so the skills and settings it put
  there load as in a trusted folder. The trust is in memory, scoped to the
  rollout's context (its agents are built and its session loops run with it;
  a concurrent session in the same process does not see it), through the new
  `nooa.workspace_trust.host_trusted(folder)` context manager and
  `adopt_host_trust`; nothing is written to the user's settings. A grant whose
  name the workspace already configures is refused, and granted servers never
  fall back to a cached OAuth token on a 401.
- nooa-atom's `/mcp approve NAME` approves in one step: it shows the
  server's review and asks the person Approve/Cancel. Yes approves exactly
  the reviewed configuration (a config changed meanwhile is refused with
  the usual mismatch message) and connects, like `/mcp approve NAME CODE`,
  which still works. Over ACP the question is a `session/request_permission`
  (Approve = `allow_once`, Cancel = `reject_once`) with the review as the
  tool call's content; a client that fails the request gets today's review
  with the `/mcp approve NAME CODE` line. A command's question reaches hosts
  as `CommandResult.confirm` (`CommandConfirm`) and is answered with
  `Session.answer_command(id, yes)`; controls build it with `ControlConfirm`.
  The agent never sees it.

- A shell call (`ShellTools.run`, `BashSession.run`/`run_stream`) cancelled
  while its command runs, for example by a cell timeout, no longer breaks the
  shell. Before, every later command returned empty output, and the first one
  waited behind the abandoned command until its own timeout. Now the next call
  stops that command as a timeout does, unless it has finished, drops its
  output, and runs in the same bash: the directory, variables, functions and
  earlier background jobs are kept, also with `keep_background_on_close`.
  While such a command is pending, `BashSession.snapshot_cwd_env()` returns
  `None` at once.
- A background job that writes output without pause no longer stalls every
  later `BashSession` command: the read of a command's remaining output stops
  after 0.5 s per stream.
- A `BashSession` call cancelled while it reads a finished command's last
  output still records the background jobs that command started, so a later
  command's timeout no longer kills them.
- `BashSession`'s `[BASH_DEATH]` log and its shell-death telemetry give the
  last command's length instead of its text, which may carry credentials.
- nooa-atom's `repository_instructions` block cuts a long `AGENTS.md` with
  `render_output`'s line (`[... N bytes omitted; full output not kept] Read
  the file for the rest.`) instead of `[... truncated ...]`; the line is not
  counted against `AtomLimits.instructions_file_chars`, only the total.
- New config fields with today's values as defaults:
  `TruncationConfig.trace_code_preview_chars` (10,000: each string of a
  `code_execution` trace span's code preview) and nooa-atom's
  `AtomLimits.deadline_command_chars` (80: the command quoted in a cell
  deadline's note). Both are read with `nooa.config.effective(...)`.
- `TextStream.close(delete=True)` (and `SharedTextStream.close`) deletes the
  overflow file even when the text is cut, for a stream whose path no reader
  was given. nooa-atom's `Shell` uses it for a stream a background process
  still writes after a result that named no file, so no unnamed file takes a
  slot in the shared 20-file folder.
- **Breaking:** `TemplateStrategy` takes no `placeholder_chars` argument: a
  template inserts each placeholder whole (`expand_variables(...,
  placeholder_chars=None)`). An agent method's docstring is still expanded
  under `TruncationConfig.placeholder_chars` before the template runs; the
  built-in strategy templates bound what they insert (Predict's validation
  errors are cut to `event_format.max_string`).
- Method-level config overrides belong to the agent whose generated call set
  them. A child agent read or run inside that call uses its own config instead
  of inheriting the parent's `@strategy(truncation=...)` or `configs=[...]`
  overrides; `effective(ConfigType, child)` follows the same rule.

- `truncating_pformat(value, max_chars=N)` captures a non-string value within
  an `N`-char budget, so its memory and time follow the output, not the
  input (capture's own work; the time and memory of a value's custom
  `__repr__`, which this model-facing preview may call, and of a registered
  shape's accessors are not bounded, only what is kept of their result; see
  `docs/snapshot-model.md`): the result is a bounded snapshot preview (`list(len=100000,
  [:27]=[...], [-k:]=[...])`), cut again to `N` chars (head and tail around
  `[... N chars omitted; full output not kept]`) only if its rendering is
  still longer. Without `max_chars` it is `pformat`, unchanged.
- Trace span `input.value` / `output.value` are `nooa.snapshot` previews:
  `render_trace(capture(value))` JSON (a standalone value is at most 50,000
  chars, always `application/json`), with `nooa.{input,output}.preview.*` attributes saying
  what was cut. A call's `{"args", "kwargs"}` and a code execution's
  `{"stdout", "stderr", "returned_value"}` bound each field on its own (50,000
  chars and 2,000 nodes each, as each field had its own cap before), so a
  full stdout or a large positional argument leaves `stderr` and `kwargs`
  whole. Values are read without running their code, so an unknown type
  shows as `"<opaque: Type>"` instead of its repr. ACP and CLI activity cards
  cut output with `render_output`'s line instead of `<truncated-output>`.
- **Behaviour change:** a docstring placeholder `{expr}` (method docstrings,
  Task prompts, the class-docstring system prompt) with no conversion and no
  format spec inserts a non-string value in its bounded snapshot notation
  (`render_python`, under the agent's `prefill_format` limits, read without
  running the value's code) instead of `str(value)`. A string, number, `None`,
  bool, or small list, tuple or dict reads as before, but
  `{self.workdir}` with `Path("/w/r")` now gives `PosixPath('/w/r')` (was
  `/w/r`), a `Decimal("1.50")` gives `Decimal('1.50')` (was `1.50`), a
  `date(2026, 11, 30)` gives `datetime.date(2026, 11, 30)` (was `2026-11-30`),
  an exception gives `ValueError('bad')` (was `bad`), and a 40-item list is
  elided (`list(len=40, [:13]=[...], [-12:]=[...])`). To keep the `str()` text,
  write `{expr!s}` or `{str(expr)}` (`/w/r`, `1.50`, `2026-11-30`, `bad`);
  `{expr!r}` gives `repr()`, and a format spec (`{self.price:.1f}` gives `1.5`) is
  applied as before. Every placeholder's text is then cut to
  `TruncationConfig.placeholder_chars` (50,000; `None`: whole). See
  `nooa.placeholders`.
- `nooa.agentdoc.TruncatingStringIO` and `FileBackedTruncatingStringIO` (and
  their `nooa.runtime` re-exports) are removed: use `nooa.snapshot.TextStream`
  and `render_output`. `LineSplitter` and `bounded_lines` move from
  `nooa.agentdoc` to `nooa_atom.agent.lines`.

- The output the model reads goes through `nooa.snapshot` (limits unchanged;
  only the cut markers change, to `render_output`'s one line): `Shell`
  results (`[... N bytes omitted; full output: PATH]`), `ShellProgress`
  merges (`[... N bytes omitted; full output not kept]` instead of
  `[... progress omitted ...]`), cell stdout/stderr
  (a `nooa.snapshot.SharedTextStream` per stream: `[... N chars omitted; ...]`
  instead of the `<truncated-output>` envelope; Atom writes them to the
  session's folder), job output tails and the core bash tool. Prefill string
  cuts render through `render_python` (same text). Cell errors (and the
  sandbox's error messages), pyp's stderr and `truncating_pformat(max_chars=)`
  keep their head and tail around `[... N chars omitted; full output not
  kept]` instead of `<truncated-output>`; past the sandbox's transport ceiling an
  error keeps its head before that line instead of ending in `...<truncated>`.
  A job line longer than 8,000 characters (run progress, `tail`, the done
  update's tail) is its head, then `[... N chars omitted; full output not
  kept]` on its own line, instead of `[... N chars of this line omitted]`;
  a job's done-update tail is the last 20,000 characters of that line-framed
  output.
- Two `Shell` result changes besides the markers: (a) the first 256 KiB and
  last 768 KiB of a stream are kept in memory whatever `max_output` is, so
  with a small `max_output` (say 1,000) an output up to 1 MiB comes back
  whole, and a longer one keeps its head and tail (before, the head came from
  the `max_output`-byte file: a 900,000-byte output came back as 787,582
  bytes); (b) the cut is UTF-8-safe: the head ends on a code point boundary,
  so no replacement character appears there (the omitted count then includes
  the trimmed bytes: 151,425 instead of 151,424 bytes for 400,000 `漢`).
- Output files are bounded per agent and live in a new standalone package,
  `nooa.overflow` (`OverflowDir`, `OverflowWriter`; see `docs/overflow.md`): in
  an Atom session one `OverflowDir` (20 files of up to 64 MiB, newest kept)
  holds every output file of that agent: its `Shell`s' direct runs, the
  commands inside its launched jobs and its cell output, each file capped at
  its `Shell`'s `max_output`. Its files last until the session closes (closing
  a `Shell` or pruning a job no longer removes them); an evicted path raises
  `FileNotFoundError`. A `Shell` used outside an agent keeps one private
  folder for its direct runs and its launched commands, removed when the
  `Shell` closes (before, every command in a job had its own folder, so the
  20-file cap never bound). Files are never deleted by garbage collection: a
  `Shell` dropped unclosed keeps its files until interpreter exit.

- `import nooa` no longer redirects faulthandler: when the host already enabled
  it (e.g. to a log file), `install_debug_handler()` leaves it alone, so a
  crash dump still goes to the host's file.
- Text skills (`TextSkill(path=...)`) now have a `files: list[SkillFile]`
  manifest and a skill-local `ShellTools` that starts in the skill root. The
  `read_file()` / `run_script()` helpers are removed; use `skill.shell.read()` /
  `skill.shell.run()` instead. Unlike `read_file()`, the shell does not restrict
  paths to the skill directory, and it keeps its state between calls,
  including `cd`. Its `detach()` is now async and closes the shell, so a text
  skill you construct yourself needs `await skill.detach()`, and
  `SkillRegistry.register()` refuses an instance that is still attached to
  another agent.
- `ExecutionResult.model_dump(mode="json")` no longer raises: a result without
  a return value dumps `returned_value` as `None`, a return value JSON cannot
  encode (such as a user class instance) dumps as a bounded `pformat` string,
  as `PythonOutput.value` does, and `error` dumps as `"Type: message"`.
  Python-mode `model_dump()` is unchanged.
- A `BashSession` dropped without `close()` now reliably ends its bash when it
  is garbage collected or the interpreter exits, honouring
  `keep_background_on_close` (now also a settable property). One internal
  owner holds the process across restarts, so a cancelled `close()` no longer
  leaks it.
- The NeMo Relay middleware works with nemo-relay 0.9: the `nemo-relay` extra
  requires `>=0.9.3,<0.10` (was `>=0.6,<0.7`). Code cells run through Relay
  again (0.9 failed every one), with the model's `tool_call_id`.
- The NeMo Relay middleware hands Relay the model's response as an OpenAI chat
  completion, so Relay's events and OpenTelemetry `chat` spans carry the
  model's output, finish reason and token usage. Breaking for Relay
  guardrails and subscribers that read the LLM response JSON: the message is
  at `choices[0].message`, cached tokens at
  `usage.prompt_tokens_details.cached_tokens` and reasoning tokens at
  `usage.completion_tokens_details.reasoning_tokens`, and a zero `cost_usd`
  is left out.
- The NeMo Relay middleware ends a failed code cell's tool call as an error,
  so its OpenTelemetry `execute_tool` span has status `ERROR`, `error.type`
  `internal_error` and an `exception` event with the error's class. The
  status description holds only the error message. Failed cells used to end
  `OK` with no error. Breaking for Relay tool execution intercepts and the
  ATIF exporter. The failed call now raises, so an intercept that retries on
  errors runs the cell again. Relay records no result for the call, so a
  failed cell's stdout is no longer in the span, and the ATIF trajectory has
  no observation for it.
- **Behaviour change:** the live `<context>` (state, todo status, context usage,
  `set_dynamic` blocks) is now **appended to the history at least every 5 turns**
  (exactly every 5 when nothing is archived) instead of being regenerated on
  every request. `RenderConfig(live_context=...)` takes one of
  three policy classes: `AppendedLiveContext(every_n_turns=5)` (`kind: append`,
  default: right before a due request the default context view records the live context as
  a `LiveContextSnapshot` event, a prefaced `<context>` envelope that stays in
  the history, so requests are append-only and prefix-stable; a snapshot is due
  when no snapshot is visible or five or more responses follow the last one,
  and is skipped only when no live block changed), `DynamicLiveContext()` (`kind: dynamic`, the
  previous trailing message on every request) or `NoLiveContext()` (`kind:
  off`, static prefix and history only). The default context views apply the
  policy: `CodeActView(live_context=...)` sets it for one view, otherwise the
  agent's `RenderConfig(live_context=...)` applies, as a policy object, its
  dict form or a bare kind name, and
  `Agent(render_config=...)` also accepts the mapping form
  (`{"live_context": "off"}`); Atom reads the `render_config` key under `atom` in
  `settings.yaml` (overridden by `SessionOptions.render_config`, which
  `AtomHarness` forwards; Atom's `workspace_settings.set_live_context(...)` and
  the `/live-context` command save it and switch the running agent), and NeMo
  Gym sets
  `init_kwargs.render_config.live_context.kind=off`. In `off` and
  `append` the cache boundary follows the last event. The `dynamic_context` stamp on
  responses is unchanged (observability only). The live blocks are the blocks
  the view places outside the cached prefix.
- Dependency security update. Pydantic is now locked at 2.14.3 with
  pydantic-core 2.50.4, and the `pydantic` requirement starts at 2.14.2, the
  first release that fixes CVE-2026-133276, CVE-2026-133421 and
  CVE-2026-133424. This applies to the root project, nooa-memory, nooa-atom
  and the cybergym example.
- Text files are now read and written as UTF-8 regardless of the locale: the
  library, `nooa-cli`, `nooa-bench`, the eval pipeline, scripts and examples
  pass `encoding="utf-8"` to every text-mode `open()`, `Path.read_text()`,
  `Path.write_text()` and `tempfile` call (configs, settings, model registry,
  `.mcp.json`, OAuth token cache, traces, HTTP logs, viewer sources,
  ShellTools file reads and edits, repo search). Before, these used the locale
  default encoding, so on a non-UTF-8 locale (cp1252 on Windows, `LANG=C`
  before Python 3.15) writes of non-ASCII text raised and reads silently
  decoded UTF-8 wrongly. A file that an earlier version wrote in a legacy
  codec on such a machine is now decoded as UTF-8. Ruff rule `PLW1514`
  (unspecified-encoding) is on, so new text I/O must name its encoding.

- Workspace trust (#231). NOOA Atom (`nooa atom`) and the `nooa-acp` coding
  agent load no skills from a folder you have not trusted: nothing in its
  `.nooa/skills`, `.agents/skills`, `.cursor/skills`, `.claude/skills` and
  `.claude/commands` loads (code skills, `SKILL.md` text skills and their
  slash commands), skill directories and `active_skills` named by the folder's
  own `.nooa/settings.yaml` are ignored, and (Atom) the
  folder's `llm_config.yaml` is not used. `AGENTS.md` still loads, and skills
  the agent writes in the session still work. The agent sees nothing about
  trust; you get one message at session start ("This folder isn't trusted, so
  its skills are off. Type /trust to allow."). Your own skills
  (`~/.agents/skills`, `~/.claude/skills`, `~/.claude/commands`, absolute
  user-level `additional_skills_dirs`) load in every folder. Trust a folder
  with `/trust`, by answering the question Atom asks at the first prompt, or
  by listing it under `trusted_folders` in your user `settings.yaml` (or in a
  `NEMO_OO_SETTINGS` file, for CI); a trusted folder trusts its subfolders.
  The home folder and filesystem roots cannot be trusted with `/trust`.
  **Existing users must trust their folders once.** `nooa acp` and `nooa atom`
  load `secrets.yaml` themselves and skip its project layer when the launch
  directory is not trusted. New core API: `nooa.workspace_trust`
  (`is_trusted`, `trust`, `can_trust`, `is_inside`, `untrusted_notice`);
  `SkillWriting(load_existing=False)`; `SkillRegistry.discover_libs(names=...)`;
  `include_project` on `layered_paths`, `load_layered_yaml`,
  `llm_config_chain` and `load_secrets_into_env`. Plain agents and the
  registry used directly are not affected. See `docs/workspace-trust.md`.
- Leftovers of the native TUI (`nooa tui` / `nooa term`, removed earlier) are
  deleted, with no deprecation period:
  - `nooa.tools.web_publisher` (`WebPublisher`, `RichOutput`) and the
    `nemo.web` skill entry point are removed.
  - `nooa.runtime.debug_handler.get_activity` and `attach_activity_tracking`
    are removed.
  - `Channel.set_on_get()` and `Channel.pop_last()` are removed; pass
    `on_get=` when the channel is created (`QueueManager.queue(name, on_get=...)`).
  - The `tui:` section of `settings.yaml` is no longer read by any host. For
    NOOA Atom, move its keys to `atom:`: `tui.default_model`,
    `tui.mcp_servers`, `tui.active_skills`, `tui.additional_skills_dirs` and
    the other behaviour settings. For nooa-acp, only
    `additional_skills_dirs` has a `coding:` equivalent; configure MCP servers
    in the ACP client, and `default_model` and `active_skills` do not apply.
    Edit `settings.yaml` directly to move the keys.
  - `.nooa/config.toml` (`[tui].libs_dirs`) is no longer read; use
    `additional_skills_dirs` in `.nooa/settings.yaml`.
  - Sessions written by the old TUI are no longer listed or resumable:
    `TUISessionStart`, `TUISessionRename`, `TUIUserInput` and
    `TUIAgentMessage` rows are not read, stored `TuiSessionResumed` /
    `TuiSessionCleared` rows load as generic events, and the `TUIAgent` /
    `ExperimentalTUIAgent` agent specs no longer resolve.
  - `nooa config show` summarizes the `atom`, `coding` and `agent` sections
    (it named `tui` before).
- Dependency security update. LiteLLM is now locked at 1.100.5
  (CVE-2026-114612); the `litellm` requirement starts at 1.100.4 and excludes
  the unfixed 1.101-1.103 releases. LiteLLM now requires boto3. Chat
  Completions requests still leave out `prompt_cache_key`, as LiteLLM 1.97
  did: LiteLLM 1.100 would send it to OpenAI-compatible endpoints and reject it
  for Anthropic, Bedrock, and Gemini unless `drop_params` is set. List it in
  `allowed_openai_params` to send it. The session-affinity header is still
  sent. OpenTelemetry is locked at 1.45.2 (CVE-2026-126360), and the nooa-atom
  `benchmark` profile pins Soup Sieve 4.1 (CVE-2026-126190 to
  CVE-2026-126193), whose 4.0 release no longer matches inside `template`
  contents. The viewer frontend uses React 19.3.1. The `exclude-newer` cutoff
  moves to 2026-11-11 for the root project and the cybergym example, which is
  also locked at LiteLLM 1.100.5.
- `doc()` now documents compiled callables and classes (C extensions and
  Boost.Python, for example OpenUSD's `pxr`). Before, `doc(UsdGeom.Subset.CreateGeomSubset)`
  printed only `class function:` and `doc(UsdGeom.Subset)` showed no methods.
  A builtin function, method descriptor or `Boost.Python.function` now renders
  as `def name(signature):`, or `def name(...):` when `inspect.signature`
  fails. If it has no docstring either, a two-line comment says so and points
  to `doc()` of its class or module, `dir()`, and the signature a wrong-type
  call reports. The function is never called. A class lists the compiled
  methods it and its bases define, except bases from `builtins` (so a Python
  subclass of `dict` still lists only its own methods). The usual visibility
  rules (private names, `@hidden`) apply.
- `SandboxConfig.env_allowlist` keeps only the listed environment variables in
  the sandbox worker. The worker is a fork, so it inherited every variable of the
  parent, model API keys included, and a cell could print them. Removing them
  from `os.environ` alone is not enough: `/proc/self/environ` still shows the
  block the kernel copied in at `exec`, so the worker also zeroes that block,
  and fails to start if it is still readable afterwards. Only the environment
  is cleaned: a key the parent already holds in memory, such as an LLM client's,
  is still in the forked worker. Zeroing and checking the block is Linux-only;
  on other hosts (reachable with `require=False`) the worker only clears
  `os.environ`, so variables set directly through libc may remain readable.
  The parent's own environment is still at `/proc/<parent-pid>/environ`; with
  `filesystem=True` (the default) Landlock denies the worker that read, but with
  `filesystem=False` a cell can still read the parent's variables there.
  The default (`None`) keeps the current behaviour, inheriting everything.
- Security: restoring a stored snapshot can no longer run arbitrary code.
  Before, an envelope such as `{"__type__": "dataclass", "__class__":
  "subprocess.Popen", ...}` called the named class (or function) if the
  snapshot's own `type_allowlist` listed it, so a session store shipped in a
  cloned repository (`<workspace>/.nooa/sessions`) ran a command when the
  session was loaded. Now each envelope builds only its own kind (`pydantic`:
  a `BaseModel` subclass, `dataclass`: a dataclass, `dict_class`: an
  `@snapshotable` class), and an `@snapshotable` envelope cannot set dunder
  attributes. Restoring never imports a module: a class is looked up only in
  modules already in `sys.modules`, because any import (even a submodule of a
  loaded package, through a namespace package such as `opentelemetry` or a
  `pkgutil.extend_path` package) could run a file from the current directory.
  The stored allowlist can only narrow this. A
  refused attribute or static context block is skipped with a warning, as for
  any attribute that fails to restore. Compatibility: an attribute or context
  block whose class lives in a package the process has not imported at restore
  time (for example a model from a library a cell imported in the earlier
  process) is now dropped; import the package before restoring to keep it.
- An inline image in a format models do not accept (anything but PNG, JPEG,
  GIF or WebP, for example SVG from `show(Image.from_file("chart.svg"))`) is now
  replaced by a note before each request, instead of being sent. Every MIME
  hint of the image is checked (data URL, `format`, Anthropic `media_type`),
  also for top-level Responses `input_image` items; accepted aliases are sent
  in canonical form (`image/jpg` as `image/jpeg`). Before, the NVIDIA
  Inference Hub refused such an image with HTTP 500 and, because the image
  stays in history, every later turn of the session failed. A provider's HTTP
  500 that says "Unsupported image format: ..." now also counts as an explicit
  rejection: it is not retried unchanged, and the existing retry-with-a-note
  recovery handles it at once. That recovery no longer blames an image that
  was already replaced by a note.
- In-process cells have one execution path: `PurePythonStrategy` now runs its
  cells in the call's owned `ExecutionNamespace` like CodeAct
  (`enter_call_namespace`), and `ActorRuntime.execute_code` no longer copies
  session state into and out of every cell (locals wrapper, helper
  pre-compilation). PurePython gets a fresh namespace per call, as before:
  `Agent.execution_namespace_for` stays CodeAct-only. A direct `execute_code`
  call without a namespace runs in a fresh one (pass an `ExecutionNamespace`
  to keep what a cell binds). In-process, `ExecutionResult.captured_locals` is
  no longer filled (read the namespace's globals) and `wrapper_line_offset` is
  0. A cell always runs as an async body, so
  `execute_code(wrap_in_function=False)` now accepts a top-level `return`; the
  flag only adds the implicit return of a final expression. PurePython method
  arguments are ordinary names a cell can rebind or delete (seeded each call;
  `del arg` stays deleted in later cells); CodeAct keeps reserving them. A
  helper that outlives its cell (in a thread or executor, another call's cell,
  or with no cell running) keeps `print`, `pprint`, `show` and `self` instead
  of raising: output goes to the cell running in the caller's context, else to
  the process's stdout. Other runtime names (`return_result`, `_call`,
  CodeAct's arguments) raise there (an asyncio task created in a cell keeps
  its originating call's names), and once a call ends the namespace keeps only
  those four of its runtime names. Tracebacks shown to the model name
  in-process cells `Cell In[N], line L, in <module>` (no internal wrapper name
  or namespace id), for CodeAct too. The sandbox backend is unchanged: its
  worker keeps one owned namespace per session, seeded from `_session_locals`
  and never written back.
- `_session_locals` still seeds the call's namespace and is written back when
  the call ends, with these changes (rules: "session_locals seeding and
  write-back" in `src/nooa/runtime/README.md`):
  - Write-back merges instead of replacing the caller's dict: it takes only
    what the call changed (rebinds, new names, deletions of its seeds). Keys
    others added or changed while the call ran keep their current value, and
    a reused namespace's older names no longer reach later callers.
  - The call's arguments never reach `_session_locals`, and a caller key named
    like an argument keeps its value. Inside a PurePython call the argument
    beats a same-named seed (before, the seed won).
  - Changes are detected by object identity against the call's entry state,
    not by binding syntax: a rebound environment name (`asyncio = 5`) writes
    back, an unchanged re-import (`import json`) does not, and a rebound
    seeded dunder (`__version__`) writes back.

- `nooa.runtime.channels.StreamEnd` is removed: `QueueManager.spawn` no longer
  publishes a runtime event when a job finishes (the job's handle state and
  result say it ended).
- `nooa.storage.serialization.register_legacy_module_prefix` is removed, and
  nooa-atom no longer registers the `nooa_coder.*` prefixes: snapshot class
  paths recorded under another package's old name (for example `nooa_coder.*`
  in nooa-coder sessions) no longer restore; such attributes are skipped with
  a warning. Core's own `nemo_oo_agents.*` → `nooa.*` mapping stays. Agent
  specs and session item types recorded as `nooa_coder.*` still load.
- Skills in an older `<project>/.nooa/libs` directory are no longer loaded;
  only `.nooa/skills` is. When `.nooa/libs` exists the skills status shows
  "Skills in .nooa/libs are no longer loaded; move them to .nooa/skills."
  `older_skill_dirs()` and `SkillWriting(also_load=...)` are removed;
  `SkillRegistry.add_notice()` adds such a line to the status.
- Bundled config layers are removed: the `nooa.bundled_configs` and
  `nooa.bundled_settings` entry-point groups are no longer read
  (`nooa.llm_config.bundled_config_paths`, `nooa.layered_config.bundled_settings_paths`,
  `BUNDLED_SETTINGS_ENTRY_POINT_GROUP` and `entry_point_paths` are gone), and
  `nooa config eject`, which copied a bundled `llm_config.yaml`, is removed. The
  LLM config and settings layers are the user file, the project file and the
  `NEMO_OO_LLM_CONFIG` / `NEMO_OO_SETTINGS` files.
- `PersistentVars`, `AgentVars` and `TodoVars` are removed: `self.v` and
  `todo.v` are the owner's `vars`, a `SnapshotVars` (a dict, also usable as
  attributes).
- Core installs now exclude the individually verified LiteLLM releases affected
  by the optional-MCP import regression (1.106.0–1.106.7, 1.108.0–1.108.1, and
  affected prereleases). Future patch and security releases remain eligible;
  there is no upper version bound.
  The release gate now runs quickstarts 01–03 with real LLM calls against the
  built core wheel in a fresh environment with freshly resolved dependencies.
  A separate harness validates their results without editing the examples;
  failures and timeouts block draft creation.
- `nooa-bench` Gym worker: a local shell command that is cancelled (the
  worker's deadline) or times out now has its whole process group killed and
  reaped. Before, a cancelled command (and whatever it started) kept running
  after the worker stopped and could change the sandbox while Gym graded it.
- `SkillWriting` (`self.skill_writing`): `create()` refuses a skill whose name
  is already an attribute of the agent (`self.shell`, another skill) with
  "Not created: self.shell is already an attribute of the agent; choose
  another name for the skill". Before, a text skill was reported created but
  never loaded, and `reload()` then imported its SKILL.md-only directory as a
  module and replaced the real attribute. `reload()` no longer imports a
  directory without a pyproject.toml, never replaces an attribute that is not
  a skill, and reports a text skill that did not load. Skill names are
  validated wherever they become a path (`create`, `path`, `reload`,
  `run_tests`): a Python identifier (a text skill may also use `-`), so
  `"../x"`, `"a/b"` or `".."` raise `ValueError` instead of writing outside
  `.nooa/skills`.
- CodeAct cells run in an owned execution namespace for every agent (in-process
  backend): `Agent.execution_namespace_for(call)` now returns a fresh
  `ExecutionNamespace` per call by default (`default_execution_namespace`)
  instead of `None`, so there is one cell engine; override the hook to share
  a namespace across calls (Atom's `handle` does). Caller `_session_locals`
  seed the namespace as user globals and are written back when the call ends
  (only names the caller seeded or cells bound). A cell sees module globals as
  they were when its namespace was seeded, not re-read per cell. Redundant
  imports are stripped only when they could not run (`from strategy import
  ...`); `from typing import Literal` runs as written. Tracebacks name cells
  `Cell In[N] [ns:<id>:N]`. The sandbox backend keeps its worker namespace;
  `PurePythonStrategy` keeps its own session locals.
- Owned execution namespace (Atom): a cell helper run in a thread that does
  not inherit the cell's context (`loop.run_in_executor`, `threading.Thread`)
  can use `print`, `pprint`, `show` and `self` again; they resolve to the
  running cell's bindings and the output is captured for that cell. Before,
  they raised `RuntimeError: Runtime name 'print' has no originating call
  context`. Used after the cell has ended, they raise a `RuntimeError` that
  says the output would be lost, instead of losing it silently.
- `UnifiedLLM`: `_call_once`/`_acall_once` are abstract: every subclass
  implements them (one request each); `call`/`acall` wrap them with media
  recovery. A subclass written against the older contract, which overrides
  only `call`/`acall`, raises `TypeError: Can't instantiate abstract class`
  when built; implement `_call_once`/`_acall_once` (a subclass that overrides
  `call`/`acall` too must still implement them).
- `nooa-acp` is deprecated, replaced by `nooa-atom` (`nooa atom`), and this is
  its last release. It still works; the `nooa-acp` command (and `nooa acp`)
  now prints a deprecation warning to standard error that points to
  nooa-atom. Its README and package description say so. It is still built
  and published this once; the next release drops it.
- `nooa-bench` no longer depends on `nooa-atom`, so it installs from PyPI on
  its own. The `atom` benchmark agent moved to `nooa_atom.bench_agent`
  (`AtomBenchAgent`; was `nooa_bench.atom_agent`), and nooa-atom registers it
  in the new `nooa_bench.agents` entry-point group. nooa-bench loads agents
  through `nooa_bench.agents.load_agent` (built-in `bench`/`rlm`, then entry
  points), so `nemo-harbor --agent-type atom` and `nooa-bench run` need
  nooa-atom installed and otherwise stop with "No benchmark agent named
  'atom' is installed ... install nooa-atom". `nooa-bench run` gains
  `--agent` (default `atom`). `nooa_bench.bench_agent.TaskResult` is now
  `nooa.interactive.TaskResult` (the same class nooa-atom re-exports), and
  `AGENT_CLASSES` lists only the built-in agents.
- MCP (behaviour change): a tool call whose result carries `structuredContent`
  (most FastMCP tools with a typed return) now returns that structured value
  as a `dict`, not the text of its first content block. FastMCP's
  `{"result": <text>}` wrapper still comes back as the text, and an `isError`
  result raises `MCPToolError` with the server's message. Callers that parsed
  the old text (`json.loads(await self.srv.tool(...))`) or treated the result
  as a `str` must use the dict directly; `json.dumps(result)` gives the old
  JSON text.
- `send()` of a Todo (or any model embedding `SnapshotVars`) no longer fails
  with `PydanticSerializationError`: `SnapshotVars` has a pydantic schema.
  JSON mode carries plain JSON only: a var that is not JSON data (a model, a
  tuple) raises an error naming its key, so a Todo sent to another session must
  have plain-JSON vars. Validation never imports or constructs a class (a
  payload naming its own allowlist is refused); non-JSON vars still survive the
  session snapshot, whose allowlist comes from code.
  `TodoManager.status()` caps the active Todo's description at 600 characters,
  with a pointer to `self.todo.get(id).description`, so the Other Todos and
  Hint lines are no longer cut. `await ref.send(todo)` is an ordinary item:
  to change a child's task, send the new brief as text or a Todo; the child
  decides how to update its own Todo.
- `self.v["x"] = ...` now raises a `TypeError` that names the working form
  (`write self.v.x = ... instead`). It used to be Python's bare "'AgentVars'
  object does not support item assignment". Nothing is stored either way.
- Snapshot save and restore now detect cycles explicitly and cap nesting at 200
  levels (`MAX_SNAPSHOT_DEPTH`), whatever the caller's stack depth. Errors for
  cycles, too-deep values, unsupported types and non-string dict keys name the
  path to the offending value (e.g. `<root>['a'][0]`) and set
  `SerializationError.reason` / `DeserializationError.reason`. Restoring a
  too-deep blob raises `DeserializationError`, not `RecursionError`. An agent
  attribute that can't be saved or restored is skipped with a warning, on save
  and now also on restore; checkpoints saved before this change with an
  attribute nested more than 200 levels deep restore without that attribute.
  `SnapshotVars` (agent and todo vars) rejects values too deep to checkpoint at
  write time, and a stored var that later becomes unserializable (e.g. a list
  that now contains itself) is skipped at checkpoint with a warning instead of
  dropping every var.
- `nooa-memory`: an over-budget injected memory block is now packed record by
  record instead of being cut at `context_char_budget`. One long memory no
  longer crowds out the rest, `inject_open_todos="always"` survives a full
  block, a `[type#id]` marker is never cut, and the block no longer exceeds the
  budget. A block that fits is unchanged, and one just over budget loses only
  the overflow. A budget too small for a section header and one marker now
  injects nothing rather than a fragment.
- Registry entries' `base_url`, `timeout` and `custom_llm_provider` settings
  are now passed to the clients built from them. They were ignored before, so
  configs that set them may now send requests to a different endpoint or
  provider, or use a different timeout.
- Native Anthropic Messages and OpenAI Responses clients now raise `ValueError`
  locally, before any HTTP request, when a request carries an enabled audio or
  video attachment. These interfaces can only send images and PDFs; before, the
  attachment reached the provider. Chat routes are unchanged.
- A `context_window` now belongs to the route it was declared for. Clients
  built from a registry entry no longer reuse the entry's `context_window` when
  an override changes the route (model, endpoint, client type, provider, client
  object or credentials), and the registry logs one warning per alias naming
  the settings it dropped. A client built directly borrows a registry
  `context_window` only when an entry's route matches its own, including the
  resolved key when the client passes `api_key`; otherwise it falls back to
  LiteLLM model metadata.
- Windows: WSL 2 is the supported way to run nooa on Windows. Native Windows is
  unsupported: `import nooa` raises `UnsupportedPlatformError` (an
  `ImportError`) and the `nooa` command exits with one line pointing to WSL 2,
  unless `NOOA_SKIP_PLATFORM_CHECK=1` is set. With the override, the pure-Python
  core (agents, PredictStrategy, in-process CodeAct, in-memory storage) and
  `nooa connect` work and are tested in CI (the registry lock uses `filelock`
  there; POSIX keeps `fcntl`), redirected CLI output is written as UTF-8, and
  POSIX-only features (bash sessions and shell tools, the CodeAct sandbox,
  file-backed SQLite storage, `monitor()`) raise `PosixOnlyFeatureError` naming
  WSL 2. Previously `import nooa` failed on Windows with `fcntl`/`SIGUSR2`
  errors. CI adds a native-Windows smoke, a WSL quick check on every PR, and a
  nightly full suite under WSL.
- CodeAct and PurePython `max_retries` now count only consecutive LLM API
  errors; a successful LLM call resets the count. Other errors, such as
  invalid tool calls and failed result validation, still add up across the
  call. Previously a few scattered transient endpoint errors could end a long
  turn even though every retry succeeded.
- Published minimum versions now exclude the vulnerable releases of
  dependencies installed through nooa, so `pip install -U nooa` gets the fixes
  too: `anyio>=4.15.1` and `urllib3>=2.8.0` in core, and `mcp>=1.30,<2`,
  `PyJWT[crypto]>=2.15.1` and `cryptography>=50.0.2` in the `mcp` extra.
- Dependency security update: the locked versions of Pillow, PyJWT,
  cryptography, aiohttp, urllib3, AnyIO, filelock, multidict, Werkzeug,
  setuptools, certifi, OpenTelemetry, and mcp now include their published
  vulnerability fixes. The `exclude-newer` cutoff, documented as a 7-day window,
  had been frozen at 2026-08-18 and blocked these releases; it now stands at
  2026-10-21. LiteLLM and its OpenInference instrumentation stay at their
  current versions and mcp stays on 1.x (1.30+) until NOOA is adapted to their
  newer releases: with them, opaque provider reasoning state reaches exported
  OTLP spans and MCP tool-level errors are no longer raised.
- Prompt inspection (`print_prompt()` and `build_prompt_data()`) now applies
  method-level truncation overrides for CodeAct and PurePython, matching runtime
  prefill rendering. Both strategies now use the resolved runtime settings for
  live prefill, and emit `PrefillTruncationWarning` when formatting or stdout
  capture actually omits input, with advice for adjusting the relevant limits.
- `RetryConfig` is the only endpoint retry budget for `CompletionClient` on
  OpenAI-compatible routes. LiteLLM let the OpenAI SDK retry each attempt twice
  more, so `RetryConfig(max_retries=2)` sent 9 requests for a persistent server
  error instead of 3 (`max_retries + 1`; rate limits may also use
  `rate_limit_extra_retries`). NOOA now passes `max_retries=0` to the SDK, on a
  per-call copy of its client so concurrent calls cannot change each other's
  setting. Passing `max_retries` to the client explicitly still enables SDK
  retries.
- The bench `TaskResult` gains an optional `value` field: the exact output the
  task asks for, with no explanation. `_run_evaluation` returns a non-empty
  `value` as `answer`, and the runner writes it to `/app/answer.txt` verbatim.
  When `value` is empty, the answer file holds `how_to_verify`, as before.
- LLM provider calls are bounded by an overall per-attempt deadline
  (`HttpConfig.request_timeout`, default 600s). `read_timeout` only bounds the
  gap between received bytes, so a stalled stream that still trickled keepalive
  bytes was never timed out and the attempt awaited forever. On expiry the
  attempt is cancelled and a retryable `TimeoutError` is raised, so the retry
  layer recovers. Set `request_timeout=None` to disable.
- Headless benchmarks with the nooa-atom coding agent: `nooa-bench run --workspace DIR
  --model ALIAS "task"` runs one task unattended and prints the result as JSON (exit 0 when
  the agent finished), and `nemo-harbor --agent-type atom` runs Harbor tasks the same way.
  Each run is a stored session in the workspace. `nooa_atom.run_task` is the API.
- Shell commands (`ShellTools.run`, `BashSession.run`) that print more than
  30,000 characters on stdout or stderr keep the first and last 15,000, with the
  standard truncation notice (`TruncatingStringIO`). Before, only the first
  30,000 were kept, so the error at the end of a failing command was lost.
- `nooa connect` says which variable its key comes from ("Using the key in
  NVIDIA_INFERENCE_API_KEY."). When the server rejects the key while listing models,
  it asks for another and tries again instead of exiting; `--yes` runs still stop.
  `--provider` help and errors list every preset, including `hub`.
- `nooa connect` offers the NVIDIA Inference Hub (`inference-api.nvidia.com`,
  key in `NVIDIA_INFERENCE_API_KEY`) as a preset provider, after build.nvidia.com.
- `import nooa` no longer loads the strategies, the LLM client or LiteLLM
  (about 3.3 s down to 0.3 s here). The strategy names, `LLMResponse` and
  `llm_config_chain` load on first use; `from nooa import CodeActStrategy`
  and `from nooa import *` work as before.
- New package **nooa-atom** (NOOA Atom: interactive coding agent served over ACP); its changes are in packages/nooa-atom/CHANGELOG.md.
- Groundwork for the session tree design, in shared code:
  - A cancelled CodeAct cell is now recorded for the model: an appended
    `PythonOutput` with the new `ResultStatus.CANCELLED` carries the stdout
    and stderr produced before the cancel. The cell's `ToolCallEvent` is
    left as it was written. `execute_code` appends the partial
    `ExecutionResult` (new `cancelled` flag) to the re-raised
    `CancelledError`'s `execution_results` list, one entry per nested
    cell, innermost first. The ACP bridge still shows
    the cell as "Cancelled".
  - `Notification.description` renders in full (up to 20,000 characters)
    and `Notification.value` carries an optional object. Session hosts use
    it for steering text, with a `source` that says in plain words who sent
    the message.
  - `nooa.interactive` adds the `Done`, `NeedInput` and `Waiting` turn
    results and a `handle_batch()` turn method (`Done | Waiting`) for
    unattended turns. `handle()` returns one of the three types.
  - `RespondResult` and `RespondReason` are removed; `AtomAgent`, the ACP
    dispatcher and the ARC-AGI-3 example use the typed results. To migrate,
    return `Done` for `DONE`, `NeedInput` for `NEED_INPUT`, and `Waiting`
    for `WAIT` or `GET_USER_INPUT`.
  - The bench `TaskResult` gains an optional `report` field.
  - A queue channel publishes two runtime events through the agent's event
    manager: `ChannelItemConsumed` when `get()`, `drain()` or `race()` hands
    an item to a consumer, and `ChannelItemsDiscarded` when `flush()`,
    `clear()` or `remove_channel()` drops pending items. `remove()` and
    `pop_last()` withdraw an item and publish nothing.
    Subscribe with `event_manager.on(...)`; they are never recorded or shown
    to the model.
  - `nooa.strategies.codeact` names its two generation-limit messages,
    `OUTPUT_TOKENS_EXHAUSTED_MESSAGE` and `MAX_ITERATIONS_MESSAGE`, so hosts
    can map them without copying the wording.
  - `TodoManager.status()` shows at most the two newest done todos when no
    todo is active; the rest are counted.
  - A session lock file records `<pid> <hostname>` and is blanked on a
    clean close and after `delete_sqlite_database`, so another machine
    sharing the directory can tell the session is in use.
  - `Channel.remove(item)` withdraws one pending item by identity; it
    publishes neither event.
  - `EventBase.event_role` returns an event's provider role (its `_role`
    class variable). It is not called `role` so a subclass can still
    declare a field of that name.
  - `SQLiteStorageManager.save_snapshot_json(data)` stores an already
    serialised snapshot under the manager's own lock; with
    `check_same_thread=False` it may be called from a worker thread.
  - `SQLiteStorageManager` takes `must_exist=True` (a missing file raises
    `sqlite3.OperationalError` and nothing is created, not even the lock
    file) and `journal_mode="wal" | "delete"`
    (default `None` keeps the virtiofs detection).
  - `nooa.storage` exports `read_lock_owner`, which reads a session lock
    file's owner record.
  - `nooa.tools` exports `BashSession`, `StreamEvent` and `StreamDone`;
    `nooa.runtime.channels.ChannelReader` is the public name of the channel
    read facade; the private `_ChannelReader` name is removed.
  - `nooa.tracing.register_hooks_in_current_context()` installs the tracing
    hooks in a context that did not inherit them, for hosts that run agents
    in fresh asyncio or thread contexts.
- Tracing: a plain-HTTP `OTLP_ENDPOINT` for a viewer that serves HTTPS on
  that port no longer counts as reachable. The probe recognises the 400
  "HTTP request to an HTTPS server" reply, and `resolve_otlp_endpoint`
  (used by the default exporter set-up and the bench runner) retries the
  https twin and uses it, logging one warning that names both endpoints.
  Before, tracing turned on and every export was dropped.
- Connect no longer writes its session history into `llm_config.yaml`. Saved
  aliases now contain only the discovered runtime settings; the whole
  `provenance` block — probe requests and outcomes, token accounting,
  catalogue metadata, limits, warnings — stays in the connect session
  (visible via `--show-config` previews and `--stage` JSON) and never
  reaches the registry. Existing verbose configs remain loadable; the next
  save of an alias compacts it. A typical entry shrinks from ~550 lines to
  ~40.
- Remove `AnthropicProviderFormatter` and `ResponsesProviderFormatter` from
  `nooa.context_blocks`, and the runtime's client-type dispatch that swapped in
  the Responses one. Neither was on the live path: every client (including
  Anthropic via LiteLLM) already renders through `OpenAIProviderFormatter`, and
  `ResponsesClient` projects that public message list itself. The runtime now
  uses `RenderConfig.provider_formatter` as configured for every client, and
  Connect's setup probe no longer branches on `api_style` to pick a formatter.
- Fix a second round of code-review findings on the Connect work above:
  - Encrypted-reasoning detection could mislabel a response with a real
    visible summary as "withheld" whenever encrypted_content was also
    present alongside it (a normal OpenAI-style shape: a visible reasoning
    summary plus an opaque replay blob at the same time). Both the
    Responses-native and openai/azure Chat "reasoning_items" branches now
    require empty visible text before flagging withheld, matching the
    Anthropic `thinking` branch's existing rule.
  - `--stage catalogue` never used `fuzzy_match_models()` — the gateway-ID
    "did you mean" fallback only reached the interactive wizard, not this
    scripted/agent-facing JSON entry point. Exact/suffix matches that find
    nothing now also surface fuzzy suggestions under a `fuzzy_models` key;
    still never auto-selected, same as the wizard.
  - `--working-dir`'s existence check reported "does not exist" for a path
    that exists but is a file, whenever `~`-expansion was needed (a literal
    absolute path was already caught correctly by click's own check).
    Existence and directory-ness are now checked and reported separately.
  - `shadowing_source()` couldn't recognize a `--working-dir` save target as
    an effective registry layer, so it warned "still resolved from X" on
    every `--working-dir` save with a same-named alias defined elsewhere --
    even though that is `--working-dir`'s whole intended, correct use
    (`entries()`'s `extra_path` is always the highest-priority layer,
    matching what a later `nooa tui -w` read of the same directory would
    do). A plain `--output` path has no such guarantee and keeps the
    original, stricter behavior.
  - `--edit-model` combined with `--working-dir` could silently copy a
    different project's entry for the same alias name into the
    `--working-dir` target, because `entries()` only redirects to the
    target's own file when that file already exists -- otherwise the
    edited alias comes from the general (cwd/global) chain instead. Now
    prints a clear warning naming both files when this happens, instead of
    looking like an in-place edit of the target's own prior settings.
  - Ran `ruff format` on `test_connect_reply_budget.py`; the diff was
    previously unformatted.

- Fix a first round of code-review findings on the Connect work above:
  - Ran `ruff format` on `_connect_wizard.py`; the diff was previously unformatted.
  - `nooa connect`'s encrypted-reasoning detection now also recognizes the
    openai/azure Chat Completions shape (`part.native["reasoning_items"]`), a
    third wire dialect distinct from both the Anthropic `thinking_blocks`
    wrapper and the unwrapped Responses-style native — previously always read
    as "not encrypted" on that route.
  - `nooa connect --working-dir` combined with any `--stage` other than
    `save` used to crash with a confusing, generic usage error; it now
    raises a clear one explaining that only the full interactive run and
    `--stage save` write a registry file.
  - `nooa connect --working-dir ~` (a literal, unexpanded tilde) is no longer
    rejected as nonexistent; existence is now checked after expansion,
    not before.
  - `format_budget()` no longer mislabels a genuine, very large, explicit
    `--budget-tokens` value as "unlimited"; the threshold is now anchored to
    the actual sentinel with a fixed buffer for in-run spend, not a
    magnitude cutoff independent of it.
  - A level check whose response carried no `usage` object no longer
    silently vanishes from the end-of-run "Reasoning tokens · ..." summary
    when reasoning was genuinely observed; it now shows "reasoning observed"
    instead of being omitted. Levels where reasoning was never observed
    still stay out of the summary entirely, unchanged.
  - `_reasoning_tokens_summary()` (the summary line) now checks
    `reasoning_observed` the same way its sibling `_reasoning_tokens_label()`
    (the per-check row) already did, so the two can no longer disagree about
    whether a reasoning cost was actually measured for a level.
  - Removed the dead, misleading manual `status` computation in
    `CheckProgress.update()` that `check_status()` always overwrote anyway;
    kept only the `detail` text those branches actually control.
  - `docs/model-connect.md` no longer documents the old 131,072-token default
    `--budget-tokens` (now unlimited by default) or omits the "Model maximum"
    reply-budget choice.
  - De-duplicated the identical `normalized()` id-matching closure between
    `match_models()` and `fuzzy_match_models()` into one shared function.
  - Removed a redundant `except (binascii.Error, ValueError)` — `binascii.Error`
    is already a `ValueError` subclass — and its now-unused import.

- `nooa connect`'s session check's replay/repeat turns now change one rule of
  the puzzle instead of asking the model to "verify the recorded result."
  Verifying a known answer from memory is itself trivial enough that a model
  with adaptive/content-dependent reasoning effort could skip reasoning on
  it, even right after reasoning on the original puzzle in the same session
  (observed live for `gpt-6-astra` via its Azure route: turn 1 reasoned,
  turns 2-3 did not). Forcing a genuine re-solve fixed it — live-verified
  `reasoning_observed_by_turn: [True, True, True]` for both `gpt-6-astra`
  and Claude Opus 5, cache reuse unaffected.

- `nooa connect`'s session check now reuses the reasoning-level puzzle for its
  conversation task instead of trivial arithmetic. The old task was easy
  enough that a model with adaptive/content-dependent reasoning effort could
  legitimately skip reasoning on it even at a real reasoning level — a false
  "reasoning not retained" result indistinguishable from an actual replay
  bug (observed live for `gpt-6-astra`; live-verified fixed for Claude Opus
  5 and Qwen, both now showing reasoning on every turn). As with level
  checks, a wrong answer is not graded, only whether reasoning was observed.

- Fix `nooa connect` always reporting `reasoning_encrypted: false` on
  Responses-API routes (e.g. `gpt-6-astra`) even when the provider genuinely
  returned encrypted reasoning. Detection only recognized the Chat-style
  native shape (`part.native["thinking_blocks"]`); Responses routes store the
  raw output item directly on `.native` (`{"type": "reasoning",
  "encrypted_content": "..."}`), which was never checked. Both shapes are now
  detected.

- `nooa connect`'s session check now references trains by short hex id
  instead of zero-padded decimal record/item numbers. Live testing against
  Claude Opus 5 via Bedrock found the original wording's `finish_reason:
  "error"` on the replay turn was a real, provider-side content-filter
  false-positive (confirmed by replaying the identical request outside
  Connect: same request, ~50% pass rate) rather than a request-construction
  bug. Removing the digit-run-shaped ids roughly halved the observed failure
  rate (about 1 in 6-7 live runs) but did not eliminate it; a retry on
  `content_filter` would be needed to fully close this out.

- `nooa connect`'s reasoning-level rows now show a character count for real,
  visible reasoning text when litellm never attempted a token-count estimate
  for it (observed live for Qwen and DeepSeek routes; litellm's text-length
  estimate only exists for Anthropic/Bedrock). Never the text itself, only
  its length, matching the existing encrypted-blob byte-size treatment.

- A wrong answer on `nooa connect`'s reasoning-level puzzle no longer flags
  that check for attention. The puzzle exists to elicit reasoning, not to
  prove the model can solve it; only a missing reasoning signal (the thing
  the check actually verifies) still does.

- Fix reasoning-text-withheld detection missing the dialect actually observed
  live for Claude Sonnet 5/Opus 5 via Azure or Bedrock: a normal *signed*
  `thinking` block whose visible text is empty, not Anthropic's distinct
  `redacted_thinking` block type the original detection only checked for.
  Both are now detected and shown as "reasoning text withheld by the
  provider"; only the genuine `redacted_thinking` case (which carries an
  opaque data blob) reports a byte size, since a signature's length doesn't
  scale with how much was thought.

- `nooa connect`'s encrypted-reasoning-bundle message now includes the
  decoded byte size of Anthropic's `redacted_thinking` blob when available
  ("~N bytes of encrypted state"), a rough size signal since there is no way
  to convert an opaque encrypted payload into an actual token count.

- `nooa connect` no longer shows a misleading "0 reasoning tokens" for
  providers whose reasoning-token estimate is a text-length count of a
  deliberately-empty reasoning field (Claude Sonnet 5/Opus 5 via Azure or
  Bedrock). Detects Anthropic's `redacted_thinking` block specifically —
  real reasoning occurred; the provider withholds the text — and shows
  "encrypted reasoning bundle returned (N output tokens, not split out)".
  Any other case where reasoning was observed but not separately counted
  falls back to showing `output_tokens` (which does include the reasoning
  cost, just not broken out) instead of a bare, misleading 0. A real,
  positive reasoning-token count from the endpoint still displays as before.
- `nooa connect`'s "Ran out of reply tokens before finishing" message now
  adds "if you plan to use this reasoning level, increase the reply budget"
  for level checks specifically.

- `nooa connect` now says "Ran out of reply tokens before finishing" for a
  check whose reply was truncated by the reply cap (`finish_reason: length`),
  distinct from the generic "Reply incomplete" message still used for a
  provider error or content filter.
- Fix `nooa connect` reporting no reasoning observed for providers that
  return a reasoning part with a signature but deliberately empty text
  (Claude Sonnet 5/Opus 5 via Azure or Bedrock). The level-check probe was
  reading `response.reasoning`, which joins only non-empty parts, instead of
  checking for the part's presence the way session checks already do.
- `nooa connect`'s reasoning-level puzzle checks now end with a one-line
  "Reasoning tokens · max: N · high: N · low: N (wrong)" summary, so a
  cross-level comparison doesn't require scrolling back through the run.
- `nooa connect`'s catalogue lookup now offers a fuzzy "did you mean" picklist
  when no exact/suffix match is found — common for gateway-routed model IDs
  (`aws/anthropic/bedrock-claude-opus-5`) whose routing prefix the catalogue
  never records. Never auto-selects a guess; only offered interactively.
- `nooa connect`'s reasoning-level puzzle check now shows the actual
  reasoning token count alongside the correct/incorrect result, so a wrong
  answer can be told apart from reasoning effort having no real effect.
- `nooa connect`'s reply-budget dropdown now truncates `high`/`extended`
  presets against the model's actual declared max output, and adds an
  explicit "Model maximum" choice showing that number, so picking exactly
  the ceiling never requires `--custom`.
- `nooa connect`'s `--budget-tokens` for API checks now defaults to
  unlimited instead of a fixed 131,072-token cap; it's only capped when the
  flag is passed explicitly. Previously the default could cause "some
  checks will be skipped" even with no explicit budget set.
- Add `nooa connect --working-dir`/`-w`: save to a project's own registry
  (`<working-dir>/.nooa/llm_config.yaml`) instead of the user-global one —
  the same file `nooa tui -w <working-dir>` reads. Mutually exclusive with
  `--output`.
- Fix `nooa connect` claiming "Using saved key variable X for this endpoint"
  and then immediately prompting for that same key. The registry only
  remembers which variable *name* an endpoint used last time, not whether a
  value is currently set; the message now says so honestly when the value is
  missing, instead of contradicting the prompt that follows it.
- Add `nooa connect`: a model-setup wizard, staged JSON interface and reusable
  `nooa.unifiedllm.connect` library. Prompts remain in `nooa-cli`, without new
  core dependencies. Configured checks send the saved reply limit, including
  reasoning-level overrides; insufficient budget skips checks instead of lowering
  caps. Save-time validation rejects caps that leave no input room. New entries
  default to `transport: direct`, forward-compatible with the direct SDK runtime;
  older runtimes ignore it and explicit existing transport choices are preserved.
  Registry writes follow symlinks and retain mode/newlines. Diagnostic handoffs
  scrub active keys throughout reports, including model names and mapping keys.
- Add the dedicated `nooa-model-configuration` coding-agent skill and route
  Connect help and diagnostic handoffs to it. Agent authoring links to model
  setup instead of embedding registry and reasoning-configuration instructions.
- Connect prefers endpoint-reported limits to catalogue values, labels input-only
  context bounds, and lets staged/offline plans reuse discovery JSON. Cache checks
  consider both continuations without treating provider misses as setup failures.
  Add puzzle-result feedback and a user-selected 120-second routing retry within
  the original approved budget.
- `ShellTools.run_stream` and the coding activity wrapper now accept
  `command, *, stdin=None, timeout=30.0`, matching `run`. Streaming uses the
  same stdin handling; pass an existing positional timeout as `timeout=...`.
- Context status, percentages, automatic summarization and overflow recovery now
  reserve the selected UnifiedLLM client's effective reply cap, including
  reasoning levels and per-call overrides. Unknown caps use a labelled planning
  reserve. Automatic summaries trigger at 80% of the usable input window;
  explicit summary thresholds remain fixed across model switches. Responses
  requests translate reply-cap aliases to `max_output_tokens`, and cap overrides
  replace inherited aliases rather than sending conflicting limits.
  Context management rejects a configured reply cap at or above the known
  context window instead of repeatedly summarizing against a one-token budget.
- Restore legacy Todo notes and statuses through the stored-session deserializer,
  and retain completed worker results when a delegated Todo disappears.
  Cleanup handles child-task re-entry and continues after a callback is cancelled,
  without cancelling unrelated callers.
- Keep CodeAct call correlation IDs separate from task display tags, report live
  input types after reassignment, and correct V2 tool/delegation hints. Benchmark
  working-directory context is untraced; failed trajectory exports no longer
  reuse a previous task's metrics. No-ID trace attribution requires matching code
  before selecting a later LLM turn.
- `self.events.collapse()` accepts integer endpoints that identify existing events,
  including mixed string/integer ranges over prior summaries, without warnings.
  Invalid numeric endpoints leave history unchanged.
- Rename the benchmark `TaskResult.command_to_verify` field to `how_to_verify`
  ("How to Verify"): concrete verification steps and expected results, not
  necessarily a shell command. Result JSON and runner answers use the new field.
- Reject ambiguous `ShellTools.replace(match, old, new)` calls before file access,
  with guidance for full-region versus path-based substring replacement.
- Add `CodeActV2`, the single-`python_cell` strategy with in-cell `return_result`.
  The benchmark agents use it; `CodeActStrategy` remains the default.
  Its cacheable Python-cell context includes the execution namespace's typed
  stub without a second execution-context block. Names and runtime helpers use
  one Python-style block; internal delegation errors are not advertised there.
  Benchmark agents omit the automatic `python_cell_state` inventory block.
- Trace explorer viewer requests now send configured viewer authentication and
  honor proxy environment settings, including `NO_PROXY` for direct access.
  Authenticated HTTP requests warn that bearer tokens are unencrypted; existing
  HTTP viewer/exporter setups remain supported. Use HTTPS or a trusted local
  connection/tunnel. The warning includes neither the token nor the URL.
- `CurrentCall` is a mutable invocation record; strategies bind its task tag and
  live execution namespace with ordinary public-field assignment during setup.
- Breaking: remove `CodeActLiteStrategy` and its experimental exports. Use
  `CodeActStrategy` for the existing two-tool contract or `CodeActV2` for the
  single-tool contract. The evaluation CLI option is now `codeact_v2`.
- Preserve inline completion values in replay and archived events in benchmark
  trajectories; make Todo updates/restores atomic and delegation merge failures
  recoverable. Behavior reports use schema version 2; regenerate older reports
  from their trajectories before comparing results.
- Benchmark agents release resources through `aclose()` as well as `close()`.
  Supplied delegation context uses ordinary method-argument formatting, without
  a custom renderer or redaction policy. Todo metadata
  and comment read-back methods are now included in model-facing documentation.
  Cancellation during shutdown is propagated only after background cleanup drains.
- `CodeActStrategy` remains the default strategy, but its model-facing behavior
  changes: revised delegation guidance, validated inline completion values in
  PythonOutput (None on validation failure), no replay of synthetic inline-return
  tool pairs, and explicit error/retry feedback for non-object tool arguments.
- Todo snapshot upgrades preserve legacy tasks, but downgrading to the previous
  implementation silently loses descriptions, active-task selection and comment
  IDs. Back up sessions before downgrading. `TodoVars` is now an alias for
  `PersistentVars`; helper-name keys must use explicit `get`/`set` access, and
  private/helper attribute writes are rejected. `InteractiveAgent.v` retains its
  separate `AgentVars` implementation.
- Delegation merge conflicts raise `DelegationMergeError` carrying the completed
  result and worker state. Benchmark agents no longer pre-seed a planning Todo;
  they expose tools through `python_cell_tools`, retain concise `context_usage`
  status and compaction guidance, and recreate the shell for each evaluation's
  working directory.

- Responses clients now honor the cached renderer's stable-prefix boundary by default,
  without a cache setting in the model registry. Requests without a usable boundary
  retain provider-default caching; `cache_breakpoint=None` opts out of NOOA markers.

- Security: the sandbox parent no longer unpickles worker bytes. Brokered `self.*`
  arguments, `self.x = value` assignments, cell return values and `return_result`
  payloads now cross as msgpack; rich values are rebuilt only from a fixed set of
  value types, numpy arrays, and the agent's declared pydantic models / dataclasses
  / enums (validated on the way in). Anything else is a `CellSerializationError`
  instead of code running in the parent. Adds the `msgpack` dependency.
- Breaking: custom CodeAct error formatters must implement
  `format(error, code=None, *, line_offset=0, max_error=None, tail_chars=None)`.
  Reduced legacy signatures are no longer supported.
- Breaking: sandboxed user-code failures are exposed as `SandboxExecutionError`;
  inspect `original_type`, `original_error`, and `diagnostic` for worker-side details.
- Add composable, context-scoped instrumentation hooks and trace-session scopes so hosts can observe NOOA execution without replacing native tracing.
- Initial public release of NVIDIA Object-Oriented Agents (NOOA).
- Security: MCP server configurations no longer expand host environment variables
  from `${VAR}` placeholders. Trusted caller code must resolve secrets and pass
  their values explicitly.
- Fixed: generator agent methods (`def`/`async def` containing `yield`) are now
  traced correctly. Their span previously covered only the *creation* of the
  generator, so LLM calls made by the body were recorded as children of whichever
  method drained it. Body calls now nest under the generator, and calls the
  consumer makes between yields do not.
- Breaking: a generator method with the `...` generation marker (including
  `yield ...`) now raises `TypeError` at class-creation time. Generation
  strategies commit one final result and do not define a stream protocol.
  Deterministic generators remain supported without `@strategy`.
