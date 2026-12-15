# Community contributions

This directory holds tools built on top of NOOA by its users: reports,
analyses, converters and other helpers that are useful to more than one
person but do not belong in the `nooa` package.

## What goes here, and what goes in `nooa`

NOOA's job is to expose the data: traces, events, and the public Python API
that reads them. Views derived from that data, such as aggregates, reports
or project-specific analyses, belong here.

Ask yourself: "will more than one person need this, for longer than a one-off
analysis?" If yes and it only reads data NOOA already exposes, contribute it
here. If it needs data that NOOA does not expose, open an issue for the
missing data first. That change goes to `src/nooa` in its own pull request.

## Layout

Each contribution is one directory with a snake_case name:

```text
community/
  token_usage/
    README.md        what it does, how to run it, who maintains it
    token_usage.py
    tests/
      test_token_usage.py
```

The `README.md` must name the maintainer (a GitHub handle) and show a command
that runs the tool, for example:

```bash
uv run python -m community.token_usage.token_usage traces/session.jsonl
```

## Rules

- **Public API only.** Import only public names from `nooa` (no name that
  starts with `_`). Private modules and functions change without notice.
- **No changes to `src/nooa` in the same pull request.** If your tool needs a
  change in NOOA, propose that change on its own.
- **No new dependencies.** The code must run in the repository environment
  (`uv sync --all-extras`).
- **Tests.** Put them in `community/<name>/tests/test_*.py` and import your
  code as `community.<name>...`. They must not call a live model.
- **Same checks as the rest of the repository**: SPDX license headers, `ruff`,
  DCO sign-off, and a Conventional Commits pull request title, for example
  `feat(community): add token usage report`.

## Status

- Community code is **not part of the `nooa` package**. It is not installed
  with `pip install nooa` and has no compatibility guarantee.
- CI runs the tests here in a separate `community` job, which does not block
  changes to NOOA. When a NOOA change breaks a contribution, its maintainer is
  asked to fix it. A contribution that stays broken may be removed.
- A contribution that many users rely on can be proposed for the `nooa`
  package later.

Run the tests locally with:

```bash
uv run python -m pytest community
```
