# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The old LLM stack (``nooa.unifiedllm``) is gone and stays gone.

- the package does not exist and cannot be imported;
- no Python file in the repository (``src/``, ``packages/``, ``tests/``,
  ``examples/``, ``util/``, ``scripts/``, the root ``conftest.py``) and no
  notebook imports it, and no removal TODO marker for it is left (an
  example pinned to a released NOOA runs against that release and is not
  scanned);
- at run time: in a fresh process, ``import nooa``, one agent call and one
  Atom headless turn, both on ``nooa.llm.testing.fake_llm``, import neither
  ``nooa.unifiedllm`` nor LiteLLM.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

OLD_STACK = "nooa.unifiedllm"

_SCANNED = ("src", "packages", "tests", "examples", "util", "scripts")
_SKIPPED_DIRS = {".venv", "node_modules", "__pycache__", ".git", "build", "dist"}
# Examples that pin a released NOOA (their pyproject.toml) and run against that
# release; they move to nooa.llm when their pin does.
_PINNED_EXAMPLES = (Path("examples/officeqa_v2"), Path("examples/cybergym"))


def _repo_files(suffix: str) -> list[Path]:
    files = [ROOT / "conftest.py"] if suffix == ".py" else []
    for top in _SCANNED:
        for path in sorted((ROOT / top).rglob(f"*{suffix}")):
            rel = path.relative_to(ROOT)
            if _SKIPPED_DIRS.isdisjoint(rel.parts) and not any(
                rel.is_relative_to(pinned) for pinned in _PINNED_EXAMPLES
            ):
                files.append(path)
    return files


def _package_of(path: Path) -> list[str]:
    """The dotted package that ``path`` is in (``src/nooa/a/b.py`` -> ``nooa.a``).

    Outside a ``src`` directory (examples) it is the directory path, which is
    enough to resolve relative imports within the example.
    """
    rel = path.relative_to(ROOT).parts
    start = rel.index("src") + 1 if "src" in rel else 0
    return list(rel[start:-1])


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


def _old_stack_spec_origin() -> str:
    """Where ``nooa.unifiedllm`` would be imported from, in a fresh process.

    ``"None"``: nothing to import, or only a leftover directory without source.
    """
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib.util; spec = importlib.util.find_spec('nooa.unifiedllm'); "
            "print(spec and spec.origin)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_the_old_stack_does_not_exist() -> None:
    # A checkout can keep a stale ``__pycache__`` directory after the package
    # is deleted; that is not the package. What counts is source: no tracked
    # file, no Python file, and nothing that imports as a module.
    old_dir = ROOT / "src" / "nooa" / "unifiedllm"
    if (ROOT / ".git").exists():
        tracked = subprocess.run(
            ["git", "ls-files", "--", "src/nooa/unifiedllm"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert tracked.stdout.strip() == ""
    assert not list(old_dir.rglob("*.py"))
    assert _old_stack_spec_origin() == "None"
    spec = importlib.util.find_spec("nooa.unifiedllm")
    assert spec is None or spec.origin is None


def test_no_file_imports_the_old_stack() -> None:
    offenders = []
    for path in _repo_files(".py"):
        rel = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        for line, module in _imported_modules(source, _package_of(path)):
            if _is_old_stack(module):
                offenders.append(f"{rel}:{line}: {module}")
    assert not offenders, (
        "These files import the removed LLM stack; use nooa.llm instead:\n" + "\n".join(offenders)
    )


_NOTEBOOK_IMPORT = re.compile(
    r"(?:from|import)\s+nooa\.unifiedllm\b|from\s+nooa\s+import\s+unifiedllm\b"
)


def test_no_notebook_imports_the_old_stack() -> None:
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in _repo_files(".ipynb")
        if _NOTEBOOK_IMPORT.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, offenders


def test_no_removal_marker_is_left() -> None:
    marker = "TODO(" + "remove-unifiedllm)"  # split so this file does not match itself
    offenders = []
    for path in _repo_files(".py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if marker in line:
                offenders.append(f"{path.relative_to(ROOT).as_posix()}:{number}")
    assert not offenders, offenders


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
