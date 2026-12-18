# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real adapter and persistent Atom checks using an explicit model-config file.

Run with ``uv run python experiments/llm_adapter_integration/live_checks.py``.
Needs NOOA_MODEL_CONFIG and the credential variables its entries reference.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.interactive import Done
from nooa.llm import (
    Input,
    LLMRequest,
    RetrySettings,
    Tool,
    ToolCall,
    ToolResult,
    close_llm_connections,
    load_llm,
)
from nooa.media import Image
from nooa.strategies import PredictStrategy


class Answer(BaseModel):
    code: str


class Extractor(Agent):
    @strategy(PredictStrategy())
    async def extract(self, text: str) -> Answer:
        """Return the code in the supplied text."""
        ...


class Lookup(BaseModel):
    name: str


async def adapter_checks(alias):
    model = load_llm(alias, retry=RetrySettings(max_retries=0))
    turns = [Input(parts=["Call lookup with name beta. Then return only its code."])]
    tool = Tool(name="lookup", description="Look up the secret code.", parameters_model=Lookup)
    called = False
    for _ in range(4):
        response = await model.acall(LLMRequest(turns=turns, tools=[tool]))
        turns.append(response.output)
        calls = [p for p in response.output.parts if isinstance(p, ToolCall)]
        if not calls:
            assert called and "MANGO-42" in str(response.output.parts)
            break
        called = True
        assert all(c.name == "lookup" and json.loads(c.arguments)["name"] == "beta" for c in calls)
        turns.append(
            Input(parts=[ToolResult(tool_call_id=c.id, content="MANGO-42") for c in calls])
        )
    else:
        raise AssertionError("tool loop did not finish")
    agent = Extractor(llm=model)
    try:
        assert (await agent.extract("The code is MANGO-42.")).code == "MANGO-42"
    finally:
        await agent.aclose()
    print(alias, "PASS text/tool-history/structured", flush=True)


async def atom_checks(output):
    from nooa_atom import SessionOptions, SessionStore, open_tree
    from nooa_atom.agent.factory import create_session_agent, default_llm_factory
    from nooa_atom.session.loader import ATOM_AGENT
    from nooa_atom.session.registry import SessionRegistry
    from nooa_atom.session.store import sessions_root

    workspace = output / "live-atom-workspace"
    workspace.mkdir(exist_ok=True)
    factory = default_llm_factory()
    options = SessionOptions(workspace=workspace, agent_spec=ATOM_AGENT, model="openai-chat")
    image = Image.from_file(Path(__file__).resolve().parents[2] / "examples/assets/test_image.png")
    async with open_tree(options, llm_factory=factory) as tree:
        first = await tree.root.prompt(
            f"Remember the code MANGO-42. Inspect the image, then create {workspace / 'proof.py'} "
            "that prints exactly MANGO-42. Use the filesystem and shell tools to perform this "
            "task now, run the file with python3, and return Done after verifying its output.",
            media=[image],
        )
        assert isinstance(first, Done), first
        assert (
            subprocess.check_output(["python3", str(workspace / "proof.py")], text=True).strip()
            == "MANGO-42"
        )
        session_id = tree.root.id
        for alias in (
            ("nvidia-text", "anthropic", "gemini")
            if os.getenv("NOOA_INTEGRATION_GOOGLE")
            else ("nvidia-text", "anthropic")
        ):
            await tree.root.set_model(alias)
            outcome = await tree.root.prompt(
                "From our conversation, what is the code? Verify proof.py still prints it using "
                "python3, and tell me the code. Finish when done."
            )
            assert isinstance(outcome, Done), outcome
            assert "MANGO-42" in "\n".join((outcome.message or "", outcome.explanation)), outcome
            assert tree.root.info.model == alias
            print("Atom switch", alias, "PASS", flush=True)
    registry = SessionRegistry(
        SessionStore(sessions_root(workspace)),
        agent_factory=create_session_agent,
        llm_factory=factory,
    )
    try:
        session = await registry.load(session_id)
        assert session.info.model == (
            "gemini" if os.getenv("NOOA_INTEGRATION_GOOGLE") else "anthropic"
        )
        outcome = await session.prompt(
            "What code did we remember before restart? State it and finish."
        )
        assert isinstance(outcome, Done), outcome
        assert "MANGO-42" in "\n".join((outcome.message or "", outcome.explanation)), outcome
        await session.set_model("openai-chat")
        outcome = await session.prompt(
            "Inspect our original image again, recall the code, and finish."
        )
        assert isinstance(outcome, Done), outcome
        print("Atom restart and switch-back PASS", flush=True)
        (output / "live-atom-session.json").write_text(
            json.dumps(
                {
                    "workspace": str(workspace),
                    "session_id": session_id,
                    "model": session.info.model,
                    "usage": session.info.usage.model_dump(mode="json"),
                },
                indent=2,
            )
        )
    finally:
        await registry.close_all()


async def main():
    from dotenv import load_dotenv

    load_dotenv(os.environ["NOOA_INTEGRATION_ENV_FILE"], override=False)
    output = Path(os.environ.get("NOOA_INTEGRATION_OUTPUT", "/tmp/nooa-integration-evidence"))
    failures = []
    aliases = [
        "openai-chat",
        "openai-responses",
        "anthropic",
        "litellm-chat",
        "litellm-responses",
        "nvidia-text",
    ]
    if os.getenv("NOOA_INTEGRATION_GOOGLE"):
        aliases.append("gemini")
    for alias in aliases:
        try:
            await adapter_checks(alias)
        except Exception as exc:
            failures.append({"case": alias, "type": type(exc).__name__, "error": str(exc)})
            print(alias, "FAIL", type(exc).__name__, str(exc), flush=True)
    try:
        await atom_checks(output)
    except Exception as exc:
        failures.append({"case": "atom", "type": type(exc).__name__, "error": str(exc)})
        print("Atom FAIL", type(exc).__name__, str(exc), flush=True)
    finally:
        await close_llm_connections()
    (output / "live-failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    asyncio.run(main())
