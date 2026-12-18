# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent of an evaluation config on one Harbor task, in the task's container:

    python -m nooa_officeqa.harbor.run <config> <instruction>

A config, such as configs/officeqa_agent.yaml, names the agent, how many questions run at a time,
and the model with its settings. The runner writes the answer with its rationale and the agent's
NOOA trace to /logs/agent, which Harbor copies back, and the final answer to /workspace/answer.txt,
where the task's verifier reads it. If one of the agent's requests got no response, the trial has
no verdict, as in our published runs: the runner then writes no answer for the verifier and exits
with an error, so that Harbor runs the trial again (configs/harbor.yaml).
"""

import asyncio
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

# Keep the standalone benchmark's pinned 0.0.12 environment usable too.
try:
    from nooa.llm import LLM, close_llm_connections, load_llm
except ImportError:
    from nooa.unifiedllm import UnifiedLLM as LLM
    from nooa.unifiedllm import get_llm_client

    load_llm = None
from nooa.tracing import enable_tracing, exporters
from nooa_officeqa.agent import (
    REQUEST_MISSES,
    Corpus,
    OfficeQAAgent,
    OfficeQAAgentWithRules,
    OfficeQAResult,
    SemanticIndex,
)

# The agents that a config can name: the generic prompt, and the generic prompt with the task-specific rules.
AGENTS = {"OfficeQAAgent": OfficeQAAgent, "OfficeQAAgentWithRules": OfficeQAAgentWithRules}

CORPUS = Path("/workspace/corpus")  # where jobs/harbor.yaml mounts the corpus and the index
INDEX = Path("/workspace/index")
ANSWER = Path("/workspace/answer.txt")
LOGS = Path("/logs/agent")


@dataclass(frozen=True)
class Config:
    """Agent class, concurrency, and LLM client settings for a Harbor evaluation."""

    agent: str  # "OfficeQAAgent" or "OfficeQAAgentWithRules"
    concurrency: int
    model: str  # a LiteLLM model name, such as openai/gpt-6.1-sol
    api_base: str
    max_tokens: int  # per model reply
    reasoning_effort: str | None = None
    client_type: Literal["responses", "completion"] = "responses"


def load_config(path: Path) -> Config:
    """Load a YAML or JSON config, substituting ${NAME} from the environment."""
    text = os.path.expandvars(path.read_text(encoding="utf-8"))
    if unset := re.findall(r"\$\{(\w+)\}", text):
        raise ValueError(f"{path} needs environment variables that are not set: {', '.join(unset)}")
    return Config(**yaml.safe_load(text))


def llm_client(config: Config) -> LLM:
    """Build an explicit LiteLLM entry from the evaluation's existing settings."""
    responses = config.client_type == "responses"
    if load_llm is None:
        extra: dict[str, Any] = {"max_output_tokens" if responses else "max_tokens": config.max_tokens}
        if config.reasoning_effort:
            extra["reasoning" if responses else "reasoning_effort"] = (
                {"effort": config.reasoning_effort} if responses else config.reasoning_effort
            )
        return get_llm_client(config.model, client_type=config.client_type, api_base=config.api_base, **extra)
    entry: dict[str, Any] = {
        "adapter": "litellm-responses" if responses else "litellm-chat",
        "model": config.model,
        "api_base": config.api_base,
        "api_key_env": "OPENAI_API_KEY",
        "capabilities": {"tools": True},
        "max_output_tokens": config.max_tokens,
    }
    if config.reasoning_effort:
        entry["reasoning_level"] = config.reasoning_effort
        entry["capabilities"]["reasoning_levels"] = [config.reasoning_effort]
    return load_llm("officeqa", config={"officeqa": entry})


class Misses(logging.Handler):
    """Counts the requests without a response that REQUEST_MISSES logs."""

    count = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1


async def answer(config: Config, instruction: str) -> OfficeQAResult:
    corpus = Corpus(CORPUS)
    llm = llm_client(config)
    try:
        agent = AGENTS[config.agent](llm=llm, corpus=corpus, index=SemanticIndex(INDEX, corpus))
        return await agent.answer(instruction)
    finally:
        if load_llm is None:
            await llm.aclose()
        else:
            await close_llm_connections()


def main() -> None:
    config_file, instruction = sys.argv[1:]
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    misses = Misses()
    REQUEST_MISSES.addHandler(misses)
    enable_tracing([exporters.journal_file(str(LOGS / "traces"))])
    result = asyncio.run(answer(load_config(Path(config_file)), instruction))
    (LOGS / "answer.json").write_text(result.model_dump_json(indent=1), encoding="utf-8")
    if misses.count:
        raise SystemExit(f"{misses.count} of the agent's requests got no response")
    ANSWER.write_text(result.final_answer.strip(), encoding="utf-8")


if __name__ == "__main__":
    main()
