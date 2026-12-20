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
Under it, an unattended Atom turn can finish and leave a job running by naming
it: `TaskResult(..., leave_running=["server"])`. The job must run a Shell
command (`self.jobs.launch(sh.run("cmd"), name="server")`). Its command is
then not stopped when the session closes, even if the command is a loop in
bash itself. The handoff waits for bash to open its command files; the agent
need not add a sleep after launch. Before returning a result naming a job,
Gym checks that the foreground was handed off and that detached readers took
its output pipes. A missing transfer fails the solve and names the job. This
checks the transfer at teardown, not whether the service stays up or is ready.
A job that is not named is refused as before, and the refusal names the field.
A name that is not a running job is refused too. Outside such a scope
`leave_running` is refused, because jobs stop when the session closes.
The permission belongs to that launch: cancelling it still stops the command,
and a new job using the same name does not inherit it.

Scope exit closes all owned Bash sessions through the existing preservation
path, including after an exception or cancellation. Except for an explicitly
retained foreground command, bash exits.
Detached readers drain inherited stdout and stderr, including Atom's per-command
output pipes. Services do not have to redirect their output to stay alive.
On Linux with readable `/proc`, normal close also keeps a service that replaced
bash with `exec`, even another bash running a service script. Resetting the shell
(explicitly, after a timeout, or on an event-loop change) stops the outgoing
foreground instead; earlier background jobs are still spared. The services remain
owned by the external harness, which must clean them up after verification or
on an aborted episode. Scope exit does not itself kill services.

The finalizer respects the preservation flag and terminates only Bash rather
than its process group. Outside an opted-in scope, default cleanup and timeout
recovery retain their existing behavior. Creating new shells from an inherited
scope after it has closed raises an error instead of silently orphaning them.

Timeout and interrupt recovery snapshot command descendants, excluding earlier
service subtrees. Linux reads `/proc` without needing `ps`; other POSIX hosts
use psutil's native process creation times. Escalation retains the original
PID/start-time pairs even if TERM reparents a child. Each signal to a saved
PID is preceded by an identity check; an unreadable or changed identity is
skipped. A start-time check and signal are not atomic. Processes that escape
discovery still need external harness cleanup.

A forced reset (including cleanup of a failed or cancelled start) ends the
shell before killing any retained foreground children, so the outgoing shell
cannot resume its command tail as a result of that cleanup.

Integrations that track terminal model errors can use
`nooa.agents.summarization.summary_fork_active()` to identify best-effort
summary calls. A caught summary failure must not mark the parent rollout fatal,
and a successful summary must not clear an unresolved parent model failure.
