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

import yaml

from nooa.llm import LLM, close_llm_connections
from nooa.tracing import enable_tracing, exporters
from nooa_officeqa.agent import (
    REQUEST_MISSES,
    Corpus,
    OfficeQAAgent,
    OfficeQAAgentWithRules,
    OfficeQAResult,
    SemanticIndex,
)
from nooa_officeqa.llm import Adapter, load_model

# The agents that a config can name: the generic prompt, and the generic prompt with the task-specific rules.
AGENTS = {"OfficeQAAgent": OfficeQAAgent, "OfficeQAAgentWithRules": OfficeQAAgentWithRules}

CORPUS = Path("/workspace/corpus")  # where jobs/harbor.yaml mounts the corpus and the index
INDEX = Path("/workspace/index")
ANSWER = Path("/workspace/answer.txt")
LOGS = Path("/logs/agent")


@dataclass(frozen=True)
class Config:
    """Agent class, concurrency, and model settings for a Harbor evaluation."""

    agent: str  # "OfficeQAAgent" or "OfficeQAAgentWithRules"
    concurrency: int
    model: str  # the endpoint's model id, such as gpt-6.1-sol
    base_url: str  # the endpoint's API base URL
    max_output_tokens: int  # per model reply
    reasoning_level: str | None = None
    context_window: int | None = None  # the endpoint's limit in tokens; needed to archive history
    adapter: Adapter = "openai-responses"  # or openai-chat for Chat Completions


def load_config(path: Path) -> Config:
    """Load a YAML or JSON config, substituting ${NAME} from the environment."""
    text = os.path.expandvars(path.read_text(encoding="utf-8"))
    if unset := re.findall(r"\$\{(\w+)\}", text):
        raise ValueError(f"{path} needs environment variables that are not set: {', '.join(unset)}")
    return Config(**yaml.safe_load(text))


def llm_client(config: Config) -> LLM:
    """Load the model. The adapter reads the API key from OPENAI_API_KEY rather than from settings, so
    model-generated code cannot inspect the key on the model object."""
    return load_model(
        config.model,
        config.base_url,
        adapter=config.adapter,
        max_output_tokens=config.max_output_tokens,
        context_window=config.context_window,
        reasoning_level=config.reasoning_level,
    )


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
