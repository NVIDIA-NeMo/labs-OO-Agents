# Changelog entries

Do not edit `CHANGELOG.md` in a pull request. Add your entries as a new file
in this folder instead, named after your branch: `changelog.d/<your-branch>.md`
(replace `/` with `-`, e.g. `changelog.d/fix-media-597.md`). Write the same
bullets you would have added under `## [Unreleased]`:

```markdown
- Media: an image the provider refuses no longer fails every later request (#597).
```

Entries for the `nooa-atom` package go in `packages/nooa-atom/changelog.d/`
instead; everything else goes here.

Why: every pull request used to add lines at the same spot at the top of
`CHANGELOG.md`, so each merge made every other open pull request conflict. A
new file never conflicts.

At release, `uv run python scripts/changelog_fragments.py collect` moves the
entries into the changelogs and deletes the files (see `RELEASING.md`). CI
fails a pull request that edits a `CHANGELOG.md` directly, except on a
`release/...` branch.
