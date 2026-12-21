# Releasing

`nooa`, `nooa-cli`, `nooa-acp`, `nooa-memory`, `nooa-bench`, and `nooa-atom` release together from one
commit. The version comes from the Git tag: on `v0.0.10` the distributions are
`0.0.10`; between tags they are development versions.

## Changelog before a release

Pull requests do not edit `CHANGELOG.md`; each one's Conventional Commits title
is its entry. Before a release, write the new section from the titles merged
since the last tag, on a `release/vX.Y.Z` branch (the only kind of branch
allowed to edit `CHANGELOG.md`):

```bash
git switch -c release/v0.0.14 origin/main
uv run python scripts/conventional_changelog.py notes --since v0.0.13
# paste the output under a new "## [0.0.14]" heading in CHANGELOG.md, edit as needed, commit
```

Open that as a pull request and merge it; release the resulting `main` commit.

## Normal release path

Releases are gated by a manually started pipeline on protected `main` in the
private `interactive-agents/nooa-dev` GitLab project. Supply both:

- `NOOA_RELEASE_TAG`: a new canonical `vX.Y.Z` version;
- `NOOA_RELEASE_SHA`: the full 40-character SHA of a commit currently reachable
  from public GitHub `main`.

The controller freezes that SHA. A later push to `main` does not change the
candidate under test. The job provides a `model_config.yaml` with an entry for
every gate model alias, clones this repository at the candidate, and calls
`scripts/make_release.py --ci --model-config <file>`. The public runner remains the implementation of
the gate; GitLab YAML only provisions and invokes it.

The strict gate performs:

1. Ruff lint and formatting, SPDX checks, unit tests.
2. Builds all six wheels and source distributions under a temporary local tag,
   verifies their versions, and smoke-tests imports and `nooa --version` in a
   clean environment. In a separate core-only environment, installs the built
   `nooa` wheel from outside the checkout with freshly resolved PyPI dependencies
   (no lockfile, workspace constraints, or optional extras), then runs quickstarts
   01–03 against the real LLM: basic generation, structured outputs, and Python
   tools. A separate release harness validates the examples' printed results:
   nonempty feedback text, a populated typed analysis, and the expected inventory
   outcome with a finite cost. The quickstart files run unchanged. A failed
   result check, example, dependency install, or timeout blocks the
   release. The examples load their model from the shipped
   `examples/quickstart/model_config.yaml` (the NVIDIA inference route) with the
   protected inference key; no internal model adapter is installed.
3. Runs the full capability suite for the candidate and previous release, fresh
   and back-to-back: four gate models, three runs, full data, no response cache.
4. Writes private results, traces, distributions, checksums, a JSON manifest,
   and sanitized public notes to the GitLab job artifacts.
5. After every hard gate passes, creates or safely updates one GitHub **draft**
   targeting the exact tested SHA.

Before any other step, the gate checks that every gate alias has an entry in
that file, so a missing alias fails before any paid call; each arm checks it
again with its own `nooa`. The candidate and baseline environments both run with
`NOOA_MODEL_CONFIG` set to the file, the last and highest-priority model config
file, so the gate's aliases come from it.

A previous release from before `nooa.llm` (it has `nooa.unifiedllm` and reads
`llm_config.yaml`) cannot read that file. For such a baseline the job also
passes `--baseline-model-config <file>`: the same gate aliases in the old
`llm_config.yaml` format (`model_name:`, `api_base:`, `api_key_env:`). The
baseline arm checks it with its own old registry before any paid run and runs
with `NEMO_OO_LLM_CONFIG` set to it instead of `NOOA_MODEL_CONFIG`; without it,
the gate stops before the first paid run. For a newer baseline the option is
not needed and not used. Strict CI never copies `.env`, discovers ambient
packages, or reuses capability results from another candidate. Each sample,
stalled run, and complete arm has a timeout; completed JSONL evidence remains
available when a later sample fails.

The stable-tier 60% floor, unusable/missing results, and an arm with more than
50% errors are hard failures. Collapses, new errors, removed tests, and drops
beyond the noise band are advisory: they are prominent in the draft but remain
a human judgment when hard gates pass.

## Human approval

The GitLab job can create only a draft. It has no command that publishes a
release or uploads to PyPI.

- **Accept:** inspect the draft and private GitLab evidence, then click GitHub's
  **Publish release** button.
- **Reject:** delete the draft with its tag, or leave it unpublished until a
  maintainer performs cleanup. A subsequent pipeline may reuse only a draft
  whose target is the identical frozen SHA; any different target fails closed.

Publishing is the single human approval. `.github/workflows/publish.yml` listens
for `release: published` and automatically rebuilds, smoke-tests, and uploads
all six packages to PyPI using Trusted Publishing. Despite their names, the
current `pypi-*` GitHub Environments have no configured reviewer protection, so
there is no second approval after **Publish release**.

## Evidence and recovery

GitLab retains the release evidence for 90 days. Start with `job-summary.md` and
`release-manifest.json`; the latter indexes exact commits, lock/config hashes,
toolchain identity, check outcomes, capability scope/results, distribution
checksums, and draft identity. Raw `.noo-eval.jsonl` files and traces are private
artifacts and must not be copied into the public draft.

`quickstart-smoke/` records the fresh environment's resolved package versions,
the example source hashes and outcomes, and per-command logs. The manifest's
`quickstart_smoke` entry is updated as each example completes, including failures.

Hard-gate failure or capability-infrastructure failure before draft creation
creates no draft. Fix the problem and start a new pipeline with the same tag
and SHA. A failure after `gh release create` or `gh release edit` may leave a
draft requiring reconciliation; rerun to update an exact matching draft without
duplication. If a draft has the wrong target or a release is already published,
the runner stops instead of mutating it.

Use the controller's one-model/one-run/one-sample rehearsal mode to exercise
setup and reporting cheaply; rehearsals can never create a draft. Before first
production use, run the complete gate once with draft creation disabled and
review all artifacts.

Before requesting review of coordinated release-process changes, the private
controller may run an unmerged rehearsal against a canonical GitHub
`refs/pull/<number>/head` ref and its exact SHA. That mode may relax only the
candidate's reachability from GitHub `main`; it remains reduced-scope, requires
the private controller to authenticate the pull ref, runs every deterministic,
containment, build, smoke, and evidence check, and can never create a draft.

## Publication rehearsal and artifact promotion

A manual run of `publish.yml` always targets TestPyPI and is the safe way to
rehearse its build, OIDC, and upload jobs without consuming a production PyPI
version. The production trigger remains `release: published`; do not publish a
throwaway GitHub release to test it because that event intentionally reaches
real PyPI.

The current first increment rebuilds after publication from the exact published
tag. The candidate artifacts and checksums are retained for review, but they are
not yet promoted. A follow-up should attach the checked artifacts to the draft
and make `publish.yml` download and verify those exact files while preserving
the existing PyPI OIDC identities.

## Emergency local fallback

If the private controller is unavailable, a trusted maintainer may run the
public script from a clean, current `main` checkout:

Export `NVIDIA_INFERENCE_API_KEY` or `NVIDIA_INTERNAL_API_KEY` first. The fresh-wheel
quickstarts make live calls even with `--skip-capability`, `--checks-only`, or
`--dry-run`; those options do not skip the quickstart gate. A `.env` file alone
does not satisfy this preflight check.

```bash
uv run python scripts/make_release.py v0.0.10
```

This is deliberately narrower than the old workflow: it may create a draft but
cannot publish it. It retains local compatibility for model aliases, prompts
before drafting advisory results, and still blocks the capability floor. Use it
only for recovery, record the evidence separately, and publish only through the
GitHub draft UI.

## Trusted Publishing setup

Each project needs a publisher configured for owner `NVIDIA-NeMo`, repository
`labs-OO-Agents`, workflow `publish.yml`, and its distinct environment:
`pypi-nooa`, `pypi-nooa-cli`, `pypi-nooa-acp`, `pypi-nooa-memory`,
`pypi-nooa-bench`, or `pypi-nooa-atom`. Repeat
with `testpypi-*` environments on TestPyPI.

Every `uses:` entry in `publish.yml` must remain compatible with the NVIDIA
organization's GitHub Actions allowlist.
