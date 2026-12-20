# Shell services graded after agent completion

Shells normally own their process groups and remove background jobs on close.
A harness that grades services after agent completion can opt into an
invocation-scoped policy:

```python
from nooa.tools.shell_lifecycle import preserve_background_services

async with preserve_background_services() as shells:
    shells.adopt(agent.shell.session)  # If constructed before entering the scope.
    await agent.solve(task)
    await agent.aclose()
# Verify services here, then tear down their processes/sandbox.
```

Every BashSession created inside this async scope, including through a fresh
ShellTools instance, inherits preservation and is held until scope exit. This
also applies when a caller explicitly supplies `keep_background_on_close=False`:
the invocation owner chooses the lifecycle. Child asyncio tasks inherit the
scope; unrelated concurrent invocations do not. Threads/processes created
without context propagation do not inherit it. Code that starts in a fresh
`contextvars.Context` must be given the scope there: read
`shell_service_scope.get()` outside and `set()` it inside. Atom's Gym harness
(`nooa_atom.gym.AtomHarness`) does this where each agent is built and in each
session loop.
Under it, an unattended Atom turn that answers while a job still runs is told
to start a server in a Shell's background instead: closing the session
cancels jobs, which stops their commands.

Scope exit closes all owned Bash sessions through the existing preservation
path, including after an exception or cancellation. If a session close raises
an ordinary exception, the scope retries that session once. It releases only
sessions that closed successfully. If cleanup still fails, scope exit raises
the cleanup error, or logs it and adds a note to an existing invocation error
without replacing it. A caller holding the scope can retry `await shells.aclose()`;
otherwise the harness must tear down the remaining processes or sandbox.

On successful close, the shell exits and a
detached reader drains inherited stdout and stderr, including Atom's per-command
output pipes. Services do not have to redirect their output to stay alive.
Closing a busy Atom Shell directly stops the current command, including an `exec`
replacement, but spares earlier background jobs under preservation.
If a raw BashSession call is cancelled, ordinary close stops the outstanding foreground
and spares earlier background jobs. On Linux with readable `/proc`, ordinary close also
keeps a service that replaced bash with `exec`, even another bash running a service script.
Resetting the shell
(explicitly, after a timeout, or on an event-loop change) stops the outgoing
foreground instead; earlier background jobs are still spared. The services remain
owned by the external harness, which must clean them up after verification or
on an aborted episode. Scope exit does not itself kill services.

The finalizer respects the preservation flag and terminates only Bash rather
than its process group. Outside an opted-in scope, default cleanup and timeout
recovery retain their existing behavior. Creating new shells from an inherited
scope after it has closed raises an error instead of silently orphaning them.

Timeout and interrupt recovery snapshot command descendants, excluding earlier
service subtrees. Under preservation, each command records the descendants already
present before it is sent. This also protects disowned services and children they
start during the new command. Linux reads `/proc` without needing `ps`; other POSIX hosts
use psutil's native process creation times. Escalation retains the original
PID/start-time pairs even if TERM reparents a child. Each signal to a saved
PID is preceded by an identity check; an unreadable or changed identity is
skipped. A start-time check and signal are not atomic. Processes that escape
discovery still need external harness cleanup.

A pipe transfer acknowledges that a detached reader registered its file descriptors,
not that the service is listening or healthy. The BashSession keeps a duplicate command
FIFO reader until EOF or acknowledged transfer, so a failed transfer can be retried even
after the Atom Shell and its capture pumps are gone. Interrupting close stops the
foreground even if pipe transfer fails. If close cannot confirm transfer or termination,
it reports the outstanding cleanup; retry close before starting another shell.
To explicitly transfer an abandoned foreground, cancel and join its runner before
calling `BashSession.close(leave_foreground=True)`. A busy session refuses transfer
because its runner may still be recovering or restarting Bash.

A forced reset (including cleanup of a failed or cancelled start) ends the
shell before killing any retained foreground children, so the outgoing shell
cannot resume its command tail as a result of that cleanup.

Integrations that track terminal model errors can use
`nooa.agents.summarization.summary_fork_active()` to identify best-effort
summary calls. A caught summary failure must not mark the parent rollout fatal,
and a successful summary must not clear an unresolved parent model failure.
