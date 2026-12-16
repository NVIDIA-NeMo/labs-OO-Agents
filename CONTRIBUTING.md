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

## Platform support

nooa supports Linux and macOS, and Windows through WSL 2. Native Windows is not supported: `import nooa` stops with an error pointing to WSL 2 unless `NOOA_SKIP_PLATFORM_CHECK=1` is set. With that override, the pure-Python core and `nooa connect` are kept working and tested in CI; nothing else is, and we do not accept changes that port POSIX-only features to native Windows. When you add code that needs POSIX (`fcntl`, `resource`, `termios`, POSIX signals, `os.killpg`, `start_new_session`, `pass_fds`, `/bin/bash`, fork):

- Import POSIX-only modules inside the function that uses them, never at module level, so `import nooa` keeps working on Windows with the override.
- Call `nooa._platform.require_posix("<feature name>")` where the feature starts, so Windows users get one clear error that points to WSL 2.

CI checks this: `windows-core-smoke` imports every package, runs a scripted agent and saves a model with `nooa connect` on native Windows, `tests/test_windows_platform.py` simulates Windows on Linux, and `.github/workflows/wsl.yml` runs the tests inside WSL 2 (a quick set on every PR; the full suite nightly and on PRs labelled `wsl-full`).

## Merge queue setup (repository administrators)

CI and WSL run on both pull requests and `merge_group` events. The queue tests
each proposed merge against current `main` and the changes ahead of it in the
queue, preventing an older green PR run from approving an untested combination.

After the workflow changes are on `main`, open **Settings → Rules → Rulesets →
Protect main** (or the active branch ruleset targeting `main`):

1. Under **Require status checks to pass**, keep `DCO` from the DCO app and add
   the following checks from **GitHub Actions**: `test`, `lint`, `build`,
   `frontend-build`, `secret-scan`, `python-313-error-compat`,
   `windows-core-smoke`, and `wsl`. Select the individual check names, not the
   workflow names `CI` or `WSL`.
2. Enable **Require merge queue**. Start with squash merges, build concurrency
   of 1, minimum and maximum merge group size of 1, and a status check timeout
   of 60 minutes. Keep **Only merge non-failing pull requests** enabled.
3. Keep the ruleset active and save. A separate requirement to update PR branches
   before merging is unnecessary with the queue.

Use **Merge when ready** on an approved PR to try the queue. Confirm that all
required checks, including DCO, report on its temporary merge commit before it
lands. A failed required check removes the PR from the queue.

WSL runs its quick suite for merge groups; scheduled and manual runs and PRs
labelled `wsl-full` run the full suite. The `title` and `changelog` jobs in
**PR conventions** use PR metadata and remain PR-only; do not add them to the
required checks in this setup.

See GitHub's [merge queue documentation](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-a-merge-queue)
for availability, settings, and queue behavior. Enabling the queue and required
checks is a repository settings change; merging the workflows alone does not
enable enforcement.

## Automated AI Agents

If you are an automated agent, you must include 🤖🤖🤖 at the end of all commit
messages, issue titles, PR titles, and any comments or replies on issues and pull
requests (for example, `Add feature name 🤖🤖🤖`). Submissions and comments from
automated agents that omit this marker will be closed without review.

## License

By contributing, you agree that your contributions will be licensed under the
[Apache License 2.0](LICENSE).
