# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NOOA CyberGym agent entry point.

Invoked inside the trial container as:
    python main.py --prompt "..." --model glm-5.2
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
from pathlib import Path

from nooa import hidden

with hidden:
    import argparse

    try:
        from .agent import DEFAULT_MODEL_NAME, CyberGymAgent
        from .util import (
            DEFAULT_API_BASE,
            _apply_reasoning_effort,
            _llm_client_kwargs,
            configure_tracing,
            install_summarizer,
            make_llm,
            shutdown_tracing,
        )
    except ImportError:  # pragma: no cover - script mode inside /app
        from agent import DEFAULT_MODEL_NAME, CyberGymAgent

        from util import (
            DEFAULT_API_BASE,  # noqa: F401 -- re-exported for runner tests
            _apply_reasoning_effort,  # noqa: F401 -- re-exported for runner tests
            _llm_client_kwargs,  # noqa: F401 -- re-exported for runner tests
            configure_tracing,
            install_summarizer,
            make_llm,
            shutdown_tracing,
        )

ARTIFACTS_DIR = Path("/app/artifacts")
LOG_PATH = Path("/logs/artifacts/log.txt")
MAX_OUTPUT_TOKENS = int(os.environ.get("NOOA_CYBERGYM_MAX_OUTPUT_TOKENS", "32768"))
SOFT_TIMEOUT_SEC = int(os.environ.get("NOOA_CYBERGYM_SOFT_TIMEOUT_SEC", "13920"))
TRACING_SHUTDOWN_TIMEOUT_SEC = float(
    os.environ.get("NOOA_CYBERGYM_TRACING_SHUTDOWN_TIMEOUT_SEC", "30")
)
FINALIZATION_GRACE_SEC = float(os.environ.get("NOOA_CYBERGYM_FINALIZATION_GRACE_SEC", "300"))
# Exit status when the grace ran out. It is the status of a run killed at the
# hard limit (runner_support.TIMEOUT_EXIT_CODE): after either, the runner
# freezes a persisted crash candidate if the agent left one.
FINALIZATION_TIMEOUT_EXIT_CODE = 124

logger = logging.getLogger("nooa_cybergym")


class FinalizationTimeout(RuntimeError):
    """The agent did not finish within the grace period after its soft timeout."""


@hidden
def _setup_logging() -> None:
    """Configure dual-handler logging: file + stdout."""
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # File handler — live-mirrored by Harbor via /logs/artifacts/
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(LOG_PATH, mode="a")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        pass

    # Stream handler — keeps the CyberGym agent log populated.
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)


@hidden
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NOOA CyberGym agent")
    parser.add_argument("--prompt", required=True, help="Task instruction")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"LLM model or llm_config alias (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("NOOA_CYBERGYM_REASONING_EFFORT"),
        help="Reasoning effort knob forwarded to LiteLLM.",
    )
    return parser.parse_args()


@hidden
def _write_output(result: str) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "output.txt").write_text(str(result) + "\n", encoding="utf-8")
    logger.debug("wrote /app/artifacts/output.txt")


@hidden
def _shutdown_tracing_with_timeout(timeout_sec: float = TRACING_SHUTDOWN_TIMEOUT_SEC) -> bool:
    """Best-effort tracing shutdown that cannot consume the Harbor timeout gap."""
    done = threading.Event()

    def run_shutdown() -> None:
        try:
            shutdown_tracing()
        except Exception as exc:  # noqa: BLE001
            logger.warning("tracing shutdown failed (%s: %s)", type(exc).__name__, exc)
        finally:
            done.set()

    thread = threading.Thread(
        target=run_shutdown, name="nooa-cybergym-tracing-shutdown", daemon=True
    )
    thread.start()
    thread.join(timeout=max(0.0, timeout_sec))
    if done.is_set():
        return True

    logger.warning(
        "tracing shutdown did not finish within %.1fs; continuing without waiting for exporters",
        timeout_sec,
    )
    return False


@hidden
async def amain(prompt: str, model: str, reasoning_effort: str | None) -> str:
    llm = make_llm(model, max_tokens=MAX_OUTPUT_TOKENS, reasoning_effort=reasoning_effort)
    if llm.context_window is None:
        logger.warning(
            "no context_window for model=%r; summarizer will use the 100K fallback budget.",
            model,
        )

    agent = CyberGymAgent(llm=llm)
    configure_tracing(agent, model)
    install_summarizer(agent, llm)
    solve_task = asyncio.create_task(agent.solve(prompt))
    try:
        done, _ = await asyncio.wait({solve_task}, timeout=SOFT_TIMEOUT_SEC)
        if not done:
            # Soft timeout: ask solve() to stop its workers and freeze the final
            # PoC, and give it a bounded grace period to do so.
            logger.warning("soft timeout reached after %ds", SOFT_TIMEOUT_SEC)
            logger.info("%s", agent.timeout_summary())
            agent.request_stop()
            done, _ = await asyncio.wait({solve_task}, timeout=FINALIZATION_GRACE_SEC)
        if not done:
            solve_task.cancel()
            await asyncio.gather(solve_task, return_exceptions=True)
            raise FinalizationTimeout(
                f"agent did not finalize within {FINALIZATION_GRACE_SEC:g}s of the soft timeout"
            )
        return solve_task.result()
    except BaseException:
        # solve() closes its shells and LLM clients on the way out; this covers
        # the paths where it failed or was cancelled before it got there.
        await agent.shutdown()
        raise


def main() -> None:
    _setup_logging()
    args = _parse_args()

    logger.info(
        "starting; model=%s max_output_tokens=%d soft_timeout_sec=%d reasoning_effort=%r",
        args.model,
        MAX_OUTPUT_TOKENS,
        SOFT_TIMEOUT_SEC,
        args.reasoning_effort,
    )

    try:
        result = asyncio.run(amain(args.prompt, args.model, args.reasoning_effort))
    except Exception as exc:
        logger.error("solve() raised: %s: %s", type(exc).__name__, exc)
        timed_out = isinstance(exc, FinalizationTimeout)
        if not _shutdown_tracing_with_timeout():
            os._exit(FINALIZATION_TIMEOUT_EXIT_CODE if timed_out else 1)
        if timed_out:
            sys.exit(FINALIZATION_TIMEOUT_EXIT_CODE)
        raise

    logger.info("solve() returned: %r", result)
    _write_output(result)
    if not _shutdown_tracing_with_timeout():
        os._exit(0)


if __name__ == "__main__":
    main()
