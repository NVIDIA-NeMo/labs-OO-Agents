# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the model config file that ships with the quickstart examples."""

import asyncio
import importlib
import socket
import sys
from pathlib import Path

import pytest
import yaml

from nooa.llm import ConfigError, Input, LLMRequest, close_llm_connections, load_llm
from nooa.llm.loader import read_llm_config

SHIPPED = Path(__file__).resolve().parents[1] / "examples" / "quickstart" / "model_config.yaml"
ENTRIES = read_llm_config(SHIPPED)


@pytest.fixture(autouse=True)
def _close_connections():
    """Loading caches HTTP connections process-wide; other tests start without them."""
    yield
    asyncio.run(close_llm_connections())


@pytest.fixture
def offline(monkeypatch):
    """Fail any attempt to open a network connection."""

    def refuse(*args, **kwargs):
        raise AssertionError("loading a model must not contact the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    """No user or project model config: only what a test names is read."""
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "project"))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)


def test_shipped_file_has_the_quickstart_entry():
    raw = yaml.safe_load(SHIPPED.read_text(encoding="utf-8"))
    assert set(raw) == {"models"}
    entry = ENTRIES["quickstart"]
    assert entry["adapter"] == "openai-chat"
    assert entry["api_key_env"] == "NVIDIA_INFERENCE_API_KEY"
    # The CodeAct examples need tools.
    assert entry["capabilities"]["tools"] is True


@pytest.mark.parametrize("alias", sorted(ENTRIES))
def test_every_shipped_entry_loads_offline(alias, monkeypatch, offline):
    monkeypatch.setenv(ENTRIES[alias]["api_key_env"], "fake-key")
    llm = load_llm(alias, config=SHIPPED)
    assert llm.model == ENTRIES[alias]["model"]


def _import_quickstart(monkeypatch):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delitem(sys.modules, "nooa.util.quickstart", raising=False)
    try:
        return importlib.import_module("nooa.util.quickstart")
    finally:
        # Later imports get a fresh module instead of the one built here.
        sys.modules.pop("nooa.util.quickstart", None)


def test_quickstart_loads_the_shipped_file(monkeypatch, isolated_config, offline):
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(SHIPPED))
    monkeypatch.setenv("NVIDIA_INFERENCE_API_KEY", "fake-key")
    quickstart = _import_quickstart(monkeypatch)
    assert quickstart.llm.model == ENTRIES["quickstart"]["model"]


def test_quickstart_without_the_entry_says_how_to_set_it_up(monkeypatch, isolated_config):
    with pytest.raises(
        ConfigError, match="NOOA_MODEL_CONFIG=examples/quickstart/model_config.yaml"
    ):
        _import_quickstart(monkeypatch)


def test_quickstart_without_the_key_names_it(monkeypatch, isolated_config, offline):
    """The model loads without its key; the first request names the missing variable."""
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(SHIPPED))
    monkeypatch.delenv("NVIDIA_INFERENCE_API_KEY", raising=False)
    quickstart = _import_quickstart(monkeypatch)
    with pytest.raises(ConfigError, match="NVIDIA_INFERENCE_API_KEY"):
        quickstart.llm.call(LLMRequest(turns=[Input(parts=["hi"])]))
