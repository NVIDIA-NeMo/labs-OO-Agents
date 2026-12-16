# Pytest worker-count benchmark

## Research question

Which pytest-xdist worker count and scheduler reduce the CI test suite's wall
clock time while preserving collection and successful outcomes on this workstation
and on GitHub-hosted Ubuntu runners?

## Experiment design

Run the full existing `not integration and not stress` selection. Keep the retry
policies, timeouts, fixtures and test bodies unchanged. Run configurations
sequentially on each host so benchmark configurations do not contend with each
other. Compare 4, 8, 10 and 16 workers using `worksteal`, then compare the leading
configuration with the default `load` scheduler and repeat promising settings.
The previously measured serial run is the local baseline. Hosted measurements
must have their own serial baseline and use the same commit across the matrix.

The driver records wall time, Python/platform/CPU metadata, the source commit,
exit status, a complete pytest log and JUnit XML. It compares a digest of every
JUnit test identity against a supplied baseline. Failed or incomplete runs are
retained and do not qualify as faster successful configurations. Worker restarts
are disabled so crashes remain visible. Existing test-specific reruns remain
part of the suite; inspect their occurrence when assessing stability.

## Key metrics

- Whole-invocation wall time and speedup over serial.
- Full test-identity parity, failures, errors, skips and worker crashes.
- Variation across repeat runs; prefer a stable setting over a marginal best time.
- Hosted-runner CPU count and platform, reported separately from local results.

## How to run

```bash
uv sync --locked --all-extras --no-extra sandbox
uv run python experiments/pytest_parallelism/benchmark.py \
  --workers 4 8 10 16 --scheduler worksteal \
  --baseline-junit /tmp/w51-ci-investigation/local-junit.xml \
  --output /tmp/pytest-parallel-benchmark
```

Ensure `rg` is installed; CI installs it before testing. Use a fresh output
directory for each invocation. For a fresh serial baseline and parallel sweep,
include `--workers 0 4 8 10 16`. A serial run establishes the baseline for later
configurations in that invocation. `--repeats 2` repeats the sweep, and
`--scheduler load` benchmarks the default scheduler. Results are written to
`summary.json`, with one log and XML per configuration. Without a baseline, use
`--expected-tests` to reject incomplete collections and compare identity digests
between hosts afterward. JUnit counts include expected failures as skipped.

## Results summary

Serial local baseline at `86584abd5facfad5624df844d19a90f6ba38c038`, Python 3.12.13,
AMD Ryzen 9 7950X (32 logical CPUs): 19,634 selected tests, 19,602 passed,
28 skipped and 4 xfailed, **1,502.31 seconds** in pytest (1,503.95 seconds
including invocation). Parallel and hosted measurements are in progress.

First exploratory parallel run (same selected test identities, unchanged tests):

| Workers | Scheduler | Pytest time | Outcome | Speedup vs serial |
|---:|---|---:|---|---:|
| 0 | serial | 1,502.31 s | 19,602 passed, 28 skipped, 4 xfailed | 1.00× |
| 10 | worksteal | 259.28 s | 19,602 passed, 28 skipped, 4 xfailed | 5.79× |

The sorted JUnit identity digests match exactly. These are single-run local
measurements, not a hosted-runner recommendation. The slow gym retry test was
left unchanged and still took 82.06 seconds. Logs and XML for the exploratory
run are in `/tmp/w51-ci-investigation/parallel/` on the measurement host.

## Hosted-runner benchmark

`.github/workflows/test-parallel-benchmark.yml` runs this experiment independently
of the regular CI test job. Its PR trigger watches only the driver and workflow
files; README result updates do not launch another sweep. It tests 0, 2, 4, 8,
10 and 16 workers twice, on separate `ubuntu-latest` runners with Python 3.12.
Each job checks out the same PR head commit, syncs locked CI dependencies,
installs ripgrep, and uploads all logs, JUnit XML and JSON measurements even if
pytest fails. The aggregation job compares every test identity against the
serial baseline and requires a single source commit across all artifacts.

For a narrower repeat sweep, dispatch the workflow on the benchmark branch
with `workers` and `repetitions` JSON arrays. Keep worker count 0 in the matrix
so its artifacts include a contemporaneous hosted serial baseline. The workflow
records runner CPU and memory; compare hosted settings independently of this
32-logical-CPU workstation. Collection, worker startup and pytest shutdown are
included in the driver's wall-clock timings.
