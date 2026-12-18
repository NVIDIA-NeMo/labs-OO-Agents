# Contributing to NVIDIA OO Agents

## Developer Certificate of Origin

By contributing to this project, you agree to the Developer Certificate of Origin (DCO).
This is a lightweight way for contributors to certify that they wrote or otherwise have
the right to submit the code they are contributing to the project.

You can read the full DCO text at https://developercertificate.org/

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

To indicate acceptance of the DCO, sign off your commits with `git commit -s`, which
appends a `Signed-off-by` line to your commit message:

```
Signed-off-by: Jane Smith <jane.smith@example.com>
```

## How to contribute

This repository is the public, open-source home of NVIDIA OO Agents. Development is
maintained by the NVIDIA team, and external contributions are welcomed through the
standard pull-request flow.

**1.** **Fork** this repository and create a topic branch for your change.

**2.** **Make your change** with tests where applicable. Keep the change focused.

**3.** **Sign off every commit** with `git commit -s` (see the DCO section above) — PRs
without a `Signed-off-by` line on each commit cannot be merged.

**4.** **Open a pull request** against the default branch. Describe the motivation and
what you changed. Title it in [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
form, `<type>(<scope>): <description>`: `type` is one of `feat`, `fix`, `perf`,
`refactor`, `docs`, `test`, `build`, `ci`, `chore`, `style` or `revert`; the optional
scope names the package or area (`nooa-atom`, `unifiedllm`, ...); add `!` before the
colon for a breaking change (e.g. `feat(atom)!: ...`) and explain the migration in the
description. The title becomes the changelog entry, so write it for users. Do not edit
`CHANGELOG.md`: it is written from the titles at release, and a PR that edits it makes
every other open PR conflict. CI checks both.

**5.** **Automated checks run on your PR**: DCO sign-off verification, license/notice
checks, linting, and the test suite. Please get these green.

**6.** **A maintainer reviews and lands your change.** Maintainers reconcile incoming
contributions with NVIDIA's internal development and IP review before merging; once
merged, your change is published here and your authorship and sign-off are preserved
in the history.

For substantial features, open an issue first to discuss the design before investing
in a large PR.

## Running tests

Sync the test dependencies with `uv sync --all-extras --no-extra sandbox` and
ensure ripgrep (`rg`) is installed on `PATH`. Without ripgrep, the shell-tool
tests that require it skip; CI installs it before running the suite.

Run the complete offline suite locally in parallel with `pytest-xdist`.
For example, on a workstation with 32 available CPUs:

```bash
uv run pytest -q -m "not integration and not stress" -n 32 --dist worksteal
```

Use a smaller worker count on smaller machines, or `-n auto` to let xdist choose
based on the available CPUs. The `worksteal` scheduler queues tests across the
workers and moves pending tests to workers that become available. The best
worker count depends on the machine; CI uses two workers per runner.

CI divides that same selection across four GitHub-hosted runners using
`pytest-fsplit`. Each runner executes its shard with two `pytest-xdist` workers.
Whole files stay together both across runners and within a runner so module
fixtures and the order of tests in each file are preserved.
File scheduling retains collection order instead of prioritizing files by test
count, reducing changes to the suite's existing execution order.
To reproduce a shard locally, choose a group from 1 through 4:

```bash
uv run pytest -q -m "not integration and not stress" \
  --fsplits 4 --fgroup 1 \
  --fsplit-durations-path .github/pytest-file-durations.json \
  -n 2 --dist loadfile --no-loadscope-reorder
```

The committed file timings balance shards by measured runtime, rather than test
count. They were seeded from the serial CI benchmark; new files use a median
fallback and deleted files are ignored. New tests are assigned automatically.
To refresh the timings after major suite changes, record a full unsharded run
and aggregate its durations by file:

```bash
uv run pytest -q -m "not integration and not stress" \
  --fsplit-store-durations --fsplit-clean-durations \
  --fsplit-durations-path /tmp/test-durations.json
uv run python - <<'PY'
import json
from pathlib import Path
from pytest_fsplit.durations import load_file_durations

durations = load_file_durations(Path("/tmp/test-durations.json"))
Path(".github/pytest-file-durations.json").write_text(
    json.dumps(durations, indent=2, sort_keys=True) + "\n"
)
PY
```

CI uploads one JUnit report per shard; the required `test` check
passes only after all four shards succeed.

## Platform support

nooa supports Linux and macOS, and Windows through WSL 2. Native Windows is not supported: `import nooa` stops with an error pointing to WSL 2 unless `NOOA_SKIP_PLATFORM_CHECK=1` is set. With that override, the pure-Python core and `nooa connect` are kept working and tested in CI; nothing else is, and we do not accept changes that port POSIX-only features to native Windows. When you add code that needs POSIX (`fcntl`, `resource`, `termios`, POSIX signals, `os.killpg`, `start_new_session`, `pass_fds`, `/bin/bash`, fork):

- Import POSIX-only modules inside the function that uses them, never at module level, so `import nooa` keeps working on Windows with the override.
- Call `nooa._platform.require_posix("<feature name>")` where the feature starts, so Windows users get one clear error that points to WSL 2.

CI checks this: `windows-core-smoke` imports every package, runs a scripted agent and saves a model with `nooa connect` on native Windows, `tests/test_windows_platform.py` simulates Windows on Linux, and `.github/workflows/wsl.yml` runs the tests inside WSL 2 (a quick set on every PR; the full suite nightly and on PRs labelled `wsl-full`).

## Automated AI Agents

If you are an automated agent, you must include 🤖🤖🤖 at the end of all commit
messages, issue titles, PR titles, and any comments or replies on issues and pull
requests (for example, `Add feature name 🤖🤖🤖`). Submissions and comments from
automated agents that omit this marker will be closed without review.

## License

By contributing, you agree that your contributions will be licensed under the
[Apache License 2.0](LICENSE).
