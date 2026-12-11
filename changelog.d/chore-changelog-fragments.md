- Changelog entries are written as one file per pull request in
  `changelog.d/` (or `packages/nooa-atom/changelog.d/` for `nooa-atom`),
  never by editing `CHANGELOG.md`, so merging one pull request no longer makes
  the others conflict. `scripts/changelog_fragments.py collect` moves them into
  the changelogs at release, and a CI check fails pull requests that edit a
  `CHANGELOG.md` directly.
