# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runtime does not use the old LLM stack (``nooa.unifiedllm``).

Two guards, until the old stack is removed (TODO(remove-unifiedllm)):

- at run time: in a fresh process, ``import nooa``, one agent call and one
  Atom headless turn, both on ``nooa.llm.testing.fake_llm``, import neither
  ``nooa.unifiedllm`` nor LiteLLM;
- in the source: no module under ``src/`` or ``packages/*/src`` imports
  ``nooa.unifiedllm`` outside ``ALLOWED`` (the old stack itself, tests, and
  the parts that move off it later).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

OLD_STACK = "nooa.unifiedllm"

# Paths (relative to the repository, "/"-separated; a trailing "/" is a
# directory, a trailing "*" a prefix) that may still import the old stack.
ALLOWED = {
    # The old stack itself.
    "src/nooa/unifiedllm/": "the old stack",
    # TODO(remove-unifiedllm): the bridge that runs an old client behind the LLM call path,
    # and the old-stack names the runtime looks up only once they are loaded.
    "src/nooa/runtime/_legacy_llm.py": "bridge for old clients",
    # TODO(remove-unifiedllm): the Decisions client moves to nooa.llm.
    "src/nooa/decisions/": "Decisions client",
    # TODO(remove-unifiedllm): the deprecated ACP package.
    "packages/nooa-acp/src/": "deprecated nooa-acp package",
    # TODO(remove-unifiedllm): Connect writes and checks the old model config.
    "packages/nooa-cli/src/nooa_cli/commands/connect.py": "Connect",
    "packages/nooa-cli/src/nooa_cli/commands/_connect_*": "Connect",
    # TODO(remove-unifiedllm): the gym policy client wraps the old Responses client.
    "packages/nooa-bench/src/nooa_bench/gym.py": "bench gym",
    # TODO(remove-unifiedllm): the gym worker's model_call settings are the old client's
    # HttpConfig and RetryConfig.
    "packages/nooa-bench/src/nooa_bench/gym_worker.py": "bench gym worker",
    # TODO(remove-unifiedllm): the trace viewer's playground re-run calls LiteLLM with the
    # old registry's API key lookup; it moves to load_llm_from_entry.
    "src/nooa/viewer/trace_routes.py": "viewer playground re-run",
    # TODO(remove-unifiedllm): resolved_config()/get_model_config() read the old registry
    # into the old ModelConfig shape; they move to read_llm_config.
    "src/nooa/config/resolved.py": "typed view of the old model config",
}


def _allowed(rel: str) -> bool:
    for pattern in ALLOWED:
        if pattern.endswith("/") and rel.startswith(pattern):
            return True
        if pattern.endswith("*") and rel.startswith(pattern[:-1]):
            return True
        if rel == pattern:
            return True
    return False


def _source_files() -> list[Path]:
    roots = [ROOT / "src", *sorted((ROOT / "packages").glob("*/src"))]
    files = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            parts = path.relative_to(root).parts
            if "tests" in parts or path.name.startswith("test_") or path.name == "conftest.py":
                continue
            files.append(path)
    return files


def _package_of(path: Path) -> list[str]:
    """The dotted package that ``path`` is in (``src/nooa/a/b.py`` -> ``nooa.a``)."""
    rel = path.relative_to(ROOT).parts
    return list(rel[rel.index("src") + 1 : -1])


def _imported_modules(source: str, package: list[str]) -> list[tuple[int, str]]:
    """``(line, module)`` for each import in ``source``, relative ones resolved in ``package``."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                module = ".".join([*base, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            found.append((node.lineno, module))
            # ``from nooa import unifiedllm`` imports the package too.
            found.extend((node.lineno, f"{module}.{alias.name}") for alias in node.names)
    return found


def _is_old_stack(module: str) -> bool:
    return module == OLD_STACK or module.startswith(OLD_STACK + ".")


def test_only_allowed_paths_import_the_old_stack() -> None:
    offenders = []
    for path in _source_files():
        rel = path.relative_to(ROOT).as_posix()
        if _allowed(rel):
            continue
        source = path.read_text(encoding="utf-8")
        for line, module in _imported_modules(source, _package_of(path)):
            if _is_old_stack(module):
                offenders.append(f"{rel}:{line}: {module}")
    assert not offenders, (
        "These modules import the old LLM stack; use nooa.llm instead "
        "(or, for an old client's names, nooa.runtime._legacy_llm):\n" + "\n".join(offenders)
    )


def test_every_allowed_path_exists() -> None:
    """A stale entry would silently allow a new file of that name."""
    for pattern in ALLOWED:
        if pattern.endswith("*"):
            assert list((ROOT / pattern).parent.glob(Path(pattern).name)), pattern
        else:
            assert (ROOT / pattern.rstrip("/")).exists(), pattern


def test_the_scan_sees_relative_and_absolute_imports() -> None:
    def old(source: str) -> set[str]:
        return {
            name
            for _, name in _imported_modules(source, ["nooa", "runtime"])
            if _is_old_stack(name)
        }

    assert old("from ..unifiedllm import X") == {"nooa.unifiedllm", "nooa.unifiedllm.X"}
    assert old("import nooa.unifiedllm.errors") == {"nooa.unifiedllm.errors"}
    assert old("from nooa import unifiedllm") == {"nooa.unifiedllm"}
    assert old("def f():\n    from nooa.unifiedllm.admission import E") >= {
        "nooa.unifiedllm.admission"
    }
    assert old("from . import llm_errors\nfrom ..llm import LLM") == set()


_RUN = textwrap.dedent(
    """
    import asyncio, json, os, sys
    from pathlib import Path

    def old(prefixes=("nooa.unifiedllm", "litellm")):
        return sorted(
            name for name in sys.modules
            if any(name == p or name.startswith(p + ".") for p in prefixes)
        )

    import nooa
    from nooa import Agent, strategy
    from nooa.llm import Output, ToolCall
    from nooa.llm.testing import fake_llm
    from nooa.strategies import PredictStrategy

    seen = {"import": old()}

    class Greeter(Agent):
        @strategy(PredictStrategy())
        async def greet(self, name: str) -> str:
            \"\"\"Greet {name}.\"\"\"
            ...

    async def agent_call():
        agent = Greeter(llm=fake_llm(json.dumps({"value": "hello Ann"})))
        return await agent.greet("Ann")

    answer = asyncio.run(agent_call())
    seen["agent"] = old()

    from nooa_atom import SessionOptions, open_tree

    code = "return_result(Done(explanation='ok'))"

    async def atom_turn(workspace):
        call = ToolCall(id="c1", name="python_cell", arguments=json.dumps({"code": code}))
        options = SessionOptions(
            workspace=workspace,
            agent_spec="nooa_atom.agent:AtomAgent",
            llm=fake_llm(Output(parts=(call,)), strict=False),
            sessions_dir=workspace / "sessions",
        )
        async with open_tree(options) as tree:
            outcome = await asyncio.wait_for(tree.root.prompt("hello"), 60)
        return outcome.explanation

    explanation = asyncio.run(atom_turn(Path(os.environ["PROBE_WORKSPACE"])))
    seen["atom"] = old()
    print(json.dumps({"answer": answer, "explanation": explanation, "seen": seen}))
    """
)


def test_a_fake_agent_call_and_an_atom_turn_load_no_old_stack(tmp_path: Path) -> None:
    pytest.importorskip("nooa_atom")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    env = {
        **os.environ,
        "PROBE_WORKSPACE": str(workspace),
        "NEMO_OO_USER_DIR": str(tmp_path / "user"),
        "NOOA_SESSIONS_DIR": str(tmp_path / "sessions"),
        # A trace viewer listening on the default port would turn tracing on,
        # and tracing instruments LiteLLM; point it at a closed port instead.
        "OTLP_ENDPOINT": "http://127.0.0.1:9/v1/traces",
        "OTLP_PROBE_TIMEOUT": "0.5",
    }
    proc = subprocess.run(
        [sys.executable, "-c", _RUN],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["answer"] == "hello Ann"
    assert result["explanation"] == "ok"
    # Neither the old stack nor LiteLLM (which only the old stack and the
    # LiteLLM adapters load) is imported on these paths.
    assert result["seen"] == {"import": [], "agent": [], "atom": []}
