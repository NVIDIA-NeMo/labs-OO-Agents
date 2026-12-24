# Capability A/B testing

`scripts/capability_ab.py` compares any two git revisions across the capability
suite. Both revisions run fresh in isolated worktrees with the same credentials,
model endpoints, dependency extras, run count, and concurrency. The resulting
Markdown and JSON reports include aggregate, model, tier, error, case-collapse,
token, run-variance, and paired task-bootstrap statistics.

## Full comparison

```bash
set -a
source .env
set +a

uv run python scripts/capability_ab.py main HEAD \
  --models claude-haiku,gpt-5.4-mini,nemotron3-nano-30b,claude-opus-4-8 \
  --runs 3 \
  --parallel 40
```

Without `--models`, the runner uses `agent_models` from the candidate revision's
selected config. Run this developer script on POSIX (Linux, macOS, or WSL 2).
Use `--require-clean` in automation when review findings should produce a
non-zero exit code. Infrastructure-invalid arms always fail.

## Private model aliases

Configure private aliases through the framework's model-registry YAML. Both
worktrees inherit an explicit `NEMO_OO_LLM_CONFIG` path:

```bash
export NEMO_OO_LLM_CONFIG=/absolute/path/to/llm_config.yaml
```

Installing a package that contains model definitions does not automatically
load those definitions. The model-registry YAML is separate from the capability
suite's `--config` file. Use `--extra-package` for additional runtime dependencies
that both isolated environments need.

## Config semantics

A relative `--config` path is resolved separately inside each revision. This is
appropriate for release checks because changes to capability agents, data, and
scorers are part of the revision being reviewed.

An absolute `--config` path shares the same YAML file between arms and permits
private model definitions without committing them. It does not pin the entire
harness: the evaluator also searches beside the config for agent and scorer
modules, and data paths follow its config-relative/working-directory lookup.
Use a revision-relative config to keep those imports within each worktree.
Use absolute data paths to share fixtures. To isolate framework or prompt
changes, compare revisions with identical capability agents, scorers, and data.

```bash
uv run python scripts/capability_ab.py BASE_SHA HEAD \
  --config /absolute/path/to/six-model-config.yaml \
  --models model-a,model-b,model-c
```

## Reuse and arm order

Runs are fresh by default. `--reuse` reuses an arm only when its revision,
config content, models, repetitions, concurrency, filters, timeout, and cache
settings match its recorded signature. Reuse also requires matching prepared
dependency versions, extra-package artifact hashes, suite fixture contents, and
effective model-registry file contents. Credentials are never recorded. External source-directory extras
or unavailable provenance force a fresh run. Candidate-first order matches the
release workflow; use `--base-first` when desired and record the choice.
Each signature names its exact result file; cached results are validated again
before comparison. Reports identify reused arms.
Inputs are fingerprinted immediately before and after each evaluation; detected
changes reject the arm without caching its results.
Absolute shared configs always run fresh because adjacent Python modules can
change independently of the YAML. Shared config and fixture digests must agree
between arms before a comparison is published.

Select the same named experiment and output root to reuse an earlier run:

```bash
uv run python scripts/capability_ab.py BASE_SHA HEAD --experiment my-comparison --output-dir tmp/capability-ab
uv run python scripts/capability_ab.py BASE_SHA HEAD --experiment my-comparison --output-dir tmp/capability-ab --reuse
```

Without `--experiment`, each invocation selects a new timestamped directory.
Each comparison writes reports under its own `comparison-*` subdirectory;
`summary.json` is published last and identifies the completed report and arm results.
Concurrent writers to the same experiment are rejected before arm preparation.

The runner copies `--env-file` (by default the caller's `.env`, if present)
into each temporary worktree with mode `0600`. Worktrees and their copied
credentials are removed when the comparison exits.

Paired intervals give shared models equal weight within each shared task, then
resample tasks. They describe the paired estimate shown beside each interval;
all-sample rates can differ when cases or repetition counts change. Release
validation requires candidate stable-tier samples as well as the stable floor.

## Release integration

`scripts/make_release.py` uses the same result parser, comparison policy, and
report generator. It retains its release-specific execution path: strict CI
uses fresh locked environments, the same explicit model wheel in each arm,
alias checks, timeouts, and private evidence manifests. Advisory findings remain
separate from the stable-tier hard gate. The release script prepares a draft;
a human publishes it in GitHub.

The standalone runner compares source checkouts and supports exploratory local
dependencies and shared configs. It does not replace the strict release gate.
