# Pytest worker-count benchmark

## Research question

Which pytest-xdist worker count and scheduler reduce the CI test suite's wall
clock time while preserving its full selected test list and successful outcomes
on this workstation and on GitHub-hosted Ubuntu runners?

## Experiment design

Run the full existing `not integration and not stress` selection, leaving test
bodies, fixtures, retry policies and timeouts unchanged. Run configurations
sequentially on each host so they do not contend with one another. Compare
4, 8, 10 (exploratory), 16 and 32 workers locally with `worksteal`; repeat the
leading settings and compare 32 workers with the default `load` scheduler.
The previously measured serial run is the local baseline. Independently compare
0, 2, 4, 8, 10 and 16 workers twice each on hosted runners with `worksteal`.

The driver records whole-invocation wall time, Python/platform/CPU metadata,
source commit, exit status, complete pytest logs and JUnit XML. It hashes every
sorted JUnit test identity for comparison with the serial baseline. Failed or
incomplete runs remain in the results and do not qualify as successful speedups.
Worker restarts are disabled. Existing test-specific retry marks are unchanged;
no rerun summaries or worker crashes were found in these completed measurements.

## Key metrics

- Whole-invocation wall time, repeat variation and speedup over serial.
- Full test-identity parity, failures, errors and skips.
- Successful repetitions, with failed runs reported rather than discarded.
- Hosted CPU count/platform, reported separately from workstation results.

## How to run

```bash
uv sync --locked --all-extras --no-extra sandbox
uv run python experiments/pytest_parallelism/benchmark.py \
  --workers 0 4 8 16 32 --scheduler worksteal \
  --output /tmp/pytest-parallel-benchmark
```

Ensure `rg` is installed; CI installs it before testing. Use a fresh output
directory for each invocation. A successful serial run (`--workers 0`) establishes
the baseline for later configurations in that invocation. Alternatively pass
`--baseline-junit PATH`. `--repeats 2` repeats the sweep; `--scheduler load`
compares the default scheduler. Without a baseline, `--expected-tests` rejects
incomplete collections; compare the identity digests afterward as well.

Results are written to `summary.json`, with one log and XML per configuration.
JUnit skipped counts include expected failures. The aggregation command is:

```bash
uv run python experiments/pytest_parallelism/summarize.py \
  --input /tmp/pytest-parallel-benchmark --output /tmp/pytest-parallel-summary.md
```

The aggregator requires a successful serial baseline, the same source commit
and identical selected test identities across the input artifacts. It exits
nonzero when any configuration fails, while retaining its report.

## Results summary

Measurements completed on 2026-12-16. Every recorded configuration selected the
same **19,634 unique tests**, including the failed runs. The identity digest was
`88068137c8af7c8e43d6cb590b37975fde7599c52944cc24d80c02d94b99a5c4`.

**Recommendation for this workstation:** `-n 32 --dist worksteal`, with two
successful runs and a median **145.82s (2m26s)** versus **1,503.95s (25m04s)**
serial: **10.31× faster**. This is the best tested local setting.

**Recommendation for the measured hosted runners:** conservatively use
`-n 2 --dist worksteal`, with two successful runs and a median
**869.99s (14m30s)** versus **1,690.64s (28m11s)** serial: **1.94× faster**.
Every higher hosted worker count failed at least one repetition. Two repetitions
do not establish that a setting can never flake; they support this initial choice.
These measurements informed the subsequent CI implementation: four independent
GitHub-hosted shards with two workers per runner. The tables below measure a
single runner; they do not claim a measured four-runner speedup.

### Local workstation

AMD Ryzen 9 7950X, 32 logical CPUs, Python 3.12.13. Serial outcome: 19,602 passed,
28 skipped, 4 xfailed. Local parallel runs used the same selected tests.

| Workers | Scheduler | Individual wall times (s) | Median (s) | Successful / runs |
|---:|---|---|---:|---:|
| 0 | serial | 1503.95 | 1503.95 | 1/1 |
| 4 | worksteal | 424.43 | 424.43 | 1/1 |
| 8 | worksteal | 247.37 | 247.37 | 1/1 |
| 16 | worksteal | 175.00, 170.73 | 172.86 | 2/2 |
| 32 | load | 169.45, 167.22 | 168.33 | 0/2 |
| 32 | worksteal | 145.02, 146.62 | 145.82 | 2/2 |

The separate initial 10-worker exploratory run passed in **259.28s** of pytest
time, with identical test identities. It is excluded from the wall-time table
because the outer invocation was not timed. The serial baseline used a phase
reporting hook; parallel measurements used the driver's subprocess timer.

Local measurements span source commit `86584abd5facfad5624df844d19a90f6ba38c038`
and benchmark commit `def23c2e7317137d4fbe3d86ef188576e0e8996c`. The only committed
differences are the benchmark, its documentation, and the pytest-xdist development
dependency; framework and test sources are identical. Raw local measurements
are under `/tmp/w51-ci-investigation/parallel/` on the measurement host.

### GitHub-hosted Ubuntu

Four logical CPUs, Python 3.12.16, Ubuntu with Linux 7.0. A sampled resource
log reports AMD EPYC 9V74 and approximately 15 GiB RAM. All 12 matrix jobs checked out the same PR head,
`def23c2e7317137d4fbe3d86ef188576e0e8996c`, rather than a moving PR merge commit.
Successful hosted outcomes: 19,600 passed, 30 skipped, 4 xfailed.

| Workers | Scheduler | Individual wall times (s) | Median (s) | Successful / runs |
|---:|---|---|---:|---:|
| 0 | worksteal | 1757.06, 1624.22 | 1690.64 | 2/2 |
| 2 | worksteal | 874.90, 865.09 | 869.99 | 2/2 |
| 4 | worksteal | 557.39, 498.09 | 527.74 | 1/2 |
| 8 | worksteal | 421.62, 434.73 | 428.17 | 0/2 |
| 10 | worksteal | 439.16, 557.82 | 498.49 | 0/2 |
| 16 | worksteal | 671.88, 613.20 | 642.54 | 0/2 |

These timing columns include failed runs so their costs are visible; a fast
failure is not a successful speedup. The hosted 32-worker setting was not tested:
the matrix already establishes that larger tested counts encounter failures on
these four-core runners.

[Complete hosted run and raw artifacts](https://github.com/NVIDIA-NeMo/labs-OO-Agents/actions/runs/49819139478).
The workflow and aggregation conclude with failure because some experimental
settings failed; that is recorded evidence, not a successful validation of them.

### Failures exposed by parallel execution

- Hosted four-worker run: `test_timeout_under_errexit_reports_the_lost_shell`
  returned a timeout without its expected shell-death notice (one of two runs).
- Hosted eight- and ten-worker runs: the stdio MCP timeout test's server failed
  to initialize within its one-second request timeout. These runs also exposed
  router transport/socket resource warnings and, in one ten-worker run, MCP
  disconnect and shell-death assertions.
- Hosted sixteen-worker runs: MCP initialization and router startup-latency
  failures, a closest-region assertion, and (one repetition) a concurrent
  registry writer assertion.
- Local `load`, 32 workers: both runs failed
  `test_an_unsupported_format_500_is_not_retried_by_the_endpoint_retry_layer`.
  The retry classification was `(True, False)` instead of `(False, False)`.
  Both 32-worker `worksteal` runs passed.

These failures need targeted investigation into deadlines, cleanup and test
isolation before higher hosted counts are adopted. The experiment does not
establish a root cause for every assertion. No failing tests were skipped,
weakened, or given extra retries to obtain the successful configurations.
The gym retry test remained unchanged and still cost roughly 82 seconds.

## Hosted workflow

`.github/workflows/test-parallel-benchmark.yml` runs independently of the regular
CI test job. It is manually dispatched so ordinary PRs do not rerun the expensive
sweep, including the configurations that exposed failures. Each matrix job syncs locked
CI dependencies, installs ripgrep and uploads logs/JUnit/JSON even when pytest
fails. The aggregation job verifies the source commit and complete test list
against the contemporaneous serial baseline.

For a narrower sweep, dispatch the workflow on the benchmark branch with
`workers` and `repetitions` JSON arrays. Include worker count 0 for a hosted
serial baseline. Runner CPU and memory information is retained in job logs.
Collection, worker startup and pytest shutdown are included in driver wall time.
