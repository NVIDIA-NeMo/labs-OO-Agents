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
A rejected transfer stops that command as an interrupt does (also an `exec`
replacement of bash); background processes started earlier in the Shell stay up.
A job that is not named is refused as before, and the refusal names the field.
A name that is not a running job is refused too. Outside such a scope
`leave_running` is refused, because jobs stop when the session closes.
The permission belongs to that launch: cancelling it still stops the command,
and a new job using the same name does not inherit it. A worker's result is
provisional: its services transfer only when its own session closes. A kept
worker can take another request, cancel a selected job or replace its selection
with a new `TaskResult`. Gym verifies unrevoked child transfers before returning
success, including transfers from one-shot workers already closed.
A Shell's background processes (`await sh.run('cmd > cmd.log 2>&1 &')`) stay up
without being named.

Scope exit closes all owned Bash sessions through the existing preservation
path, including after an exception or cancellation. Cancellation during scope
exit waits for all owned cleanup; repeated cancellation does not interrupt it.
An existing invocation error takes precedence over cancellation during cleanup.
If a session close raises an ordinary exception, the scope retries that session
once. It releases only sessions that closed successfully. If cleanup still fails,
scope exit raises
the cleanup error, or logs it and adds a note to an existing invocation error
without replacing it. A caller holding the scope can retry `await shells.aclose()`;
otherwise the harness must tear down the remaining processes or sandbox.
Guarded Atom Gym episodes close the session registry first, then the shell scope,
before finalizing their policy receipt. A terminal scope cleanup failure records
`shell_scope_close_failed` and retains the harness-owned session directory for diagnosis.

On ordinary close of an idle preserved shell on its original loop, Bash gets
EOF and a bounded grace period to run its `EXIT` hook. If the hook stalls,
close stops its foreground using the same identity checks as for an interrupted
command. Busy foregrounds and forced resets do not receive this grace period.
Except for a retained foreground or exec service, Bash exits before the session
checks its stdout and stderr for remaining writers.
A service that redirected both streams needs no detached reader if no other
writer remains. Pipes that still have writers, including Atom's retained
per-command pipes, require an acknowledged reader.
An explicit foreground transfer requires that handoff *before* it releases
the running host. Services do not have to redirect their output to stay alive.
Closing a busy Atom Shell directly stops the current command, including an `exec`
replacement, but spares earlier background jobs under preservation.
After a raw BashSession call is cancelled and joined, ordinary preservation close
checks for a matching completion only on the event loop that owns the control
reader. It combines that record with any lines read before cancellation: jobs
from a confirmed completion are services, not foreground cleanup targets. On
another loop, or without a matching record, it uses the existing ownership
evidence to stop the outstanding foreground and spare earlier background jobs. On Linux with readable `/proc`, ordinary close also
keeps a service that replaced bash with `exec`, even another bash running a service script.
Resetting the shell
(explicitly, after a timeout, or on an event-loop change) stops the outgoing
foreground instead; earlier background jobs are still spared. The services remain
owned by the external harness, which must clean them up after verification or
on an aborted episode. Scope exit does not itself kill services.

The finalizer respects the preservation flag and terminates only Bash rather
than its process group. If a forced close or EOF grace is interrupted and the
session is dropped, the finalizer also stops the owned foreground, including an
exec replacement and identifiable children, without signalling earlier services.
Unlike checked close, a finalizer cannot wait for or confirm termination.
Outside an opted-in scope, default cleanup and timeout
recovery retain their existing behavior. Creating new shells from an inherited
scope after it has closed raises an error instead of silently orphaning them.

Timeout and interrupt recovery snapshot command descendants, excluding earlier
service subtrees. Under preservation, each command records the descendants already
present before it is sent. This also protects disowned services and children they
start during the new command. A group member whose identity cannot be read at that
snapshot is recorded as present before the command: an interrupt of the command
never signals it or its subtree, even if it is identifiable again by then. Linux reads `/proc` without needing `ps`; other POSIX hosts
use psutil's native process creation times. Escalation retains the original
PID/start-time pairs even if TERM reparents a child. Each signal to a saved
PID is preceded by an identity check; an unreadable or changed identity is
skipped. A start-time check and signal are not atomic. Processes that escape
discovery still need external harness cleanup.

A command is finished when Bash writes its record to the control pipe (fd 3).
Every process the command starts inherits that pipe, so a daemon keeps it open
after Bash is gone. The session therefore also checks, every 0.1 s, whether Bash
itself has exited: a command that ends Bash (`exit N`, errexit) returns at once
with status -1 (Atom reports Bash's own status and a note), not after its timeout.
A command that replaced Bash with `exec` keeps Bash's process and is not an exit.
When the control pipe reaches end of file, the session waits up to 1 s until Bash is
seen to have exited before the command returns: an exiting Bash closes its pipes
before the process table shows it as exited, and `bash_ended()` and
`left_running()` are read right after the command.

If Bash had already ended when the session closes or restarts it (its command made
it exit, or it was killed from outside), close signals nothing in its group, under
either policy. Bash exits by itself only after its foreground command returned,
so what it left is background work. Close logs a warning that names each process
left running (PID and command name) and succeeds; `BashSession.left_running()`
returns the same list, and Atom's result for the command says how many remain.
Processes that a timeout had already identified as the command's are still
stopped. One case leaves foreground work running: Bash killed from outside while
its foreground command runs. The harness must tear such a process down.

A Bash that is gone after the session itself signalled it did not end by itself.
A timed-out command with no child process (a builtin such as a loop or `wait`) is
stopped with SIGINT to Bash, which ends a Bash that is not interactive; Atom's
Shell interrupts with SIGUSR1, which ends a program that replaced Bash with `exec`
or a Bash whose command removed the trap. Close and restart then apply the session's
policy as if they had ended Bash: by default the earlier background jobs stop, under
preservation they stay. Code that signals a session's Bash must do it through
`BashSession.signal_shell()`, which records the signal and the group's members.
The record is dropped when the same Bash takes its next command.

When close itself ends a running Bash, it enumerates the original process group
again after Bash exits or TERM grace expires. Bash itself or a previously
observed member still in its private session must identify the group before
close can target newly seen members. Without such a witness, checked cleanup
reports the unverified survivors. A numeric group ID alone is never enough. A partial group scan does
not prevent default close from signalling a verified group or rechecking known
members individually. If it still cannot confirm termination, close reports
incomplete cleanup. Retained timeout targets remain with the process owner,
including its finalizer, until checked cleanup confirms their exit.

Under preservation, close also distinguishes ownership from permission to stop
a process. It records visible pre-command group members and service subtrees.
If there were no earlier services, a verified remaining group belongs to the
interrupted command. Otherwise close can stop checked foreground identities
and their descendants, and spare checked services and their descendants. A
survivor it cannot classify (for example, an orphan after its parent exits)
causes a cleanup error rather than a signal or a success report. If no witness
remains, retry may not help; the harness must provide independent teardown.
These checks assume ordinary POSIX jobs and a readable process table. They do
not contain detached processes or make a process-table snapshot atomic.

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
