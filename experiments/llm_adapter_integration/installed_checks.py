# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the installed preset aliases through the normal Atom model loader."""

import asyncio
import json
import os
import subprocess
from pathlib import Path

from nooa_atom import SessionOptions, SessionStore, open_tree
from nooa_atom.agent.factory import create_session_agent, default_llm_factory
from nooa_atom.session.loader import ATOM_AGENT
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.store import sessions_root

from nooa.interactive import Done
from nooa.llm import Input, LLMRequest, close_llm_connections, load_llm
from nooa.media import Image
from nooa.secrets import load_secrets_into_env

ALIASES = ("gpt-6.2-sol", "nemotron-super-3.5", "sonnet-5.5")


async def main():
    os.environ.setdefault("NEMO_OO_USER_DIR", "/home/agent/.config/nooa-atom")
    load_secrets_into_env()
    for alias in ALIASES:
        model = load_llm(alias)
        response = await model.acall(
            LLMRequest(turns=[Input(parts=["Reply with exactly PRESET-813."])])
        )
        assert "PRESET-813" in str(response.output.parts), response
        print("INSTALLED_PRESET_PASS", alias, model.model, flush=True)
    workspace = Path.cwd() / "preset-atom-live"
    workspace.mkdir(exist_ok=True)
    factory = default_llm_factory()
    async with open_tree(
        SessionOptions(workspace=workspace, agent_spec=ATOM_AGENT, model=ALIASES[0]),
        llm_factory=factory,
    ) as tree:
        result = await tree.root.prompt(
            "Remember the code PRESET-813. Inspect this image briefly. Create proof.py that prints exactly PRESET-813. Run it with python3 to verify, then finish.",
            media=[Image.from_file(Path.cwd() / "test_image.png")],
        )
        assert isinstance(result, Done), result
        assert (
            subprocess.check_output(["python3", str(workspace / "proof.py")], text=True).strip()
            == "PRESET-813"
        )
        session_id = tree.root.id
        for alias in ALIASES[1:]:
            await tree.root.set_model(alias)
            result = await tree.root.prompt(
                "What code did I ask you to remember? Run proof.py with python3 to verify it, state the code, then finish."
            )
            assert isinstance(result, Done), result
            assert "PRESET-813" in "\n".join((result.message or "", result.explanation)), result
            print("INSTALLED_PRESET_ATOM_SWITCH_PASS", alias, flush=True)
    registry = SessionRegistry(
        SessionStore(sessions_root(workspace)),
        agent_factory=create_session_agent,
        llm_factory=factory,
    )
    try:
        session = await registry.load(session_id)
        assert session.info.model == ALIASES[-1]
        await session.set_model(ALIASES[0])
        result = await session.prompt(
            "Inspect our original image again and state the code remembered before restart, then finish."
        )
        assert isinstance(result, Done), result
        assert "PRESET-813" in "\n".join((result.message or "", result.explanation)), result
        print("INSTALLED_PRESET_ATOM_RESUME_PASS", session_id, flush=True)
        Path("sandbox-preset-results.json").write_text(
            json.dumps(
                {
                    "session_id": session_id,
                    "aliases": list(ALIASES),
                    "usage": session.info.usage.model_dump(mode="json"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    finally:
        await registry.close_all()
        await close_llm_connections()


if __name__ == "__main__":
    asyncio.run(main())
