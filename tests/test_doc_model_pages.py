# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model setup pages and skills teach what works.

Their entries load, their code runs, their commands parse.

For each page:

- every ``yaml`` block with ``models:`` loads, alias by alias, with
  ``load_llm`` or ``load_decision_model`` (by the adapter's kind), and so
  does every commented preference line once it is uncommented;
- every ``python`` block compiles and its ``from nooa... import`` names
  exist; on the setup pages, blocks that use ``nooa.llm`` and don't
  ``await`` run against the page's entries, offline;
- every ``nooa connect`` command line parses and passes the command's option
  checks (the stage or guided setup itself is not run).

Nothing contacts a model endpoint: HTTP sends fail the test.
"""

from __future__ import annotations

import ast
import importlib
import re
import shlex
from pathlib import Path

import httpx
import pytest
import yaml
from click.testing import CliRunner

from nooa.llm import load_decision_model, load_llm
from nooa.llm.loader import parse_config_text
from nooa.llm.registry import adapter_settings_schema, adapter_spec

ROOT = Path(__file__).parents[1]
PAGES = [
    "docs/model-configuration.md",
    "docs/model-connect.md",
    "docs/media.md",
    "docs/reasoning-levels.md",
    "docs/local-models.md",
    "README.md",
    "docs/tour.md",
    "docs/concepts/decisions.md",
    "docs/concepts/llm-admission-control.md",
    "skills/nooa-connect/SKILL.md",
    "skills/nooa-model-configuration/SKILL.md",
]
_READ_ONLY = ("docs/tour.md", "docs/concepts/")
RUN_PYTHON = {
    *(page for page in PAGES if page.startswith("docs/") and not page.startswith(_READ_ONLY)),
    "skills/nooa-model-configuration/SKILL.md",
}
"""Pages whose ``nooa.llm`` blocks run; on the others they are compiled and import-checked only."""
_FENCE = re.compile(r"^```(\w+)\n(.*?)^```", re.S | re.M)
_PREFERENCE = re.compile(r"^(\s*)# (\w+: .*?)(\s+# .*)?$")


def _blocks(page: str, language: str) -> list[str]:
    text = (ROOT / page).read_text(encoding="utf-8")
    return [body for lang, body in _FENCE.findall(text) if lang == language]


def _models(block: str) -> dict:
    data = parse_config_text(block)
    assert isinstance(data, dict), "a yaml block must be a mapping"
    return data.get("models") or {}


def _key_variables(entry: dict) -> set[str]:
    variable = entry.get("api_key_env", "default")
    if variable == "default":
        variable = adapter_settings_schema(entry["adapter"])["properties"]["api_key_env"].get(
            "default"
        )
    return {variable} if variable else set()


def _load(alias: str, entry: dict, path: Path) -> None:
    if adapter_spec(entry["adapter"]).kind == "decision":
        load_decision_model(alias, config=path)
    else:
        load_llm(alias, config=path)


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """No HTTP, no user or project model files; the cwd is a scratch directory."""

    def forbidden(*args, **kwargs):
        raise AssertionError("a documentation example sent an HTTP request")

    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "project"))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _all_entries(page: str) -> dict:
    entries: dict = {}
    for block in _blocks(page, "yaml"):
        entries.update(_models(block))
    return entries


@pytest.mark.parametrize("page", PAGES)
def test_every_entry_and_preference_loads(page, offline, monkeypatch):
    blocks = [block for block in _blocks(page, "yaml") if _models(block)]
    assert blocks or page not in RUN_PYTHON, f"{page} shows no model entry"
    for number, block in enumerate(blocks):
        models = _models(block)
        for entry in models.values():
            if entry:
                for variable in _key_variables(entry):
                    monkeypatch.setenv(variable, "unused")
        variants = [block]
        lines = block.splitlines()
        for index, row in enumerate(lines):
            match = _PREFERENCE.match(row)
            if match and not match.group(2).startswith("Optional"):
                variants.append(
                    "\n".join(
                        [*lines[:index], match.group(1) + match.group(2), *lines[index + 1 :]]
                    )
                )
        for variant_number, variant in enumerate(variants):
            path = offline / f"block{number}-{variant_number}.yaml"
            path.write_text(variant, encoding="utf-8")
            for alias, entry in _models(variant).items():
                if entry:
                    try:
                        _load(alias, entry, path)
                    except Exception as exc:
                        raise AssertionError(f"{page}, block {number}:\n{variant}") from exc


def _check_imports(tree: ast.AST, page: str) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("nooa"):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{page}: {node.module} has no {alias.name}"


@pytest.mark.parametrize("page", PAGES)
def test_python_blocks(page, offline, monkeypatch):
    entries = _all_entries(page)
    config = offline / "model_config.yaml"
    config.write_text(yaml.safe_dump({"models": entries}), encoding="utf-8")
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(config))
    for entry in entries.values():
        if entry:
            for variable in _key_variables(entry):
                monkeypatch.setenv(variable, "unused")
    for code in _blocks(page, "python"):
        tree = ast.parse(code)
        _check_imports(tree, page)
        if "await " in code or page not in RUN_PYTHON or "nooa.llm" not in code:
            compile(code, page, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            continue
        exec(compile(tree, page, "exec"), {"__name__": "doc_example"})


def _command_lines(page: str) -> list[str]:
    commands = []
    for block in _blocks(page, "sh"):
        for row in block.replace("\\\n", " ").splitlines():
            row = row.strip()
            if "nooa connect" in row and not row.startswith("#"):
                commands.append(row.split(">", 1)[0])
    return commands


@pytest.mark.parametrize("page", PAGES)
def test_connect_command_lines_parse(page, offline, monkeypatch):
    from nooa_cli.commands import _connect_stages, _connect_wizard
    from nooa_cli.commands.connect import command

    ran = []
    monkeypatch.setattr(_connect_stages, "run_stage", lambda stage, opts: ran.append(stage) or 0)
    monkeypatch.setattr(_connect_wizard, "run_wizard", lambda opts: ran.append("guided"))
    lines = _command_lines(page)
    for line in lines:
        words = shlex.split(line)
        args = words[words.index("connect") + 1 :]
        if "--input" in args:
            (offline / args[args.index("--input") + 1]).write_text("{}", encoding="utf-8")
        result = CliRunner().invoke(command, args, catch_exceptions=False)
        assert result.exit_code == 0, f"{page}: {line}\n{result.output}"
    assert len(ran) == len([line for line in lines if "--help" not in line])


EXAMPLES = ["examples/reasoning_levels/model_config.yaml"]


@pytest.mark.parametrize("example", EXAMPLES)
def test_example_entries_load_at_every_level(example, offline, monkeypatch):
    path = ROOT / example
    models = _models(path.read_text(encoding="utf-8"))
    assert models, f"{example} has no entries"
    for alias, entry in models.items():
        for variable in _key_variables(entry):
            monkeypatch.setenv(variable, "unused")
        levels = entry.get("capabilities", {}).get("reasoning_levels") or [None]
        for level in levels:
            load_llm(alias, config=path, reasoning_level=level)
