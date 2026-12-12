# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline contracts for the runnable multimodal quickstart (no provider calls)."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from nooa.llm import ConfigError
from nooa.llm.testing import fake_llm
from nooa.llm.types import Input, Output, ToolCall
from nooa.media import Image


@pytest.fixture
def example(monkeypatch):
    # Even a fake Agent otherwise probes the local tracing endpoint.
    monkeypatch.setattr("nooa.agent._try_auto_enable_tracing", lambda: None)
    path = Path(__file__).resolve().parents[1] / "examples/quickstart/13_multimodal.py"
    spec = importlib.util.spec_from_file_location("quickstart_multimodal_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    load = Mock(side_effect=AssertionError("model loaded during import"))
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_llm", load)
    monkeypatch.setattr(module, "close_llm_connections", AsyncMock())
    return module


def _images(request) -> list[Image]:
    return [
        part
        for turn in request.turns
        if isinstance(turn, Input)
        for part in turn.parts
        if isinstance(part, Image)
    ]


async def test_both_strategies_receive_asset_images_and_close(example, monkeypatch, capsys):
    data = {"colors": ["black"], "text_content": ["Hello"], "description": "Text image"}
    llm = fake_llm(
        Output(
            parts=(
                ToolCall(
                    id="done",
                    name="return_result",
                    arguments=json.dumps({"result": "Colored shapes"}),
                ),
            )
        ),
        json.dumps(data),
    )
    closed = []

    def track_constructor(cls):
        def construct(**kwargs):
            agent = cls(**kwargs)

            async def on_close():
                closed.append(type(agent).__name__)

            agent.event_manager.on_close(on_close)
            return agent

        return construct

    monkeypatch.setattr(example, "ImageDescriber", track_constructor(example.ImageDescriber))
    monkeypatch.setattr(example, "ImageAnalyzer", track_constructor(example.ImageAnalyzer))
    await example.run_example(llm)
    assert closed == ["ImageDescriber", "ImageAnalyzer"]
    assert len(llm.requests) == 2
    for request, filename in zip(llm.requests, ["test_image.png", "test_text.png"], strict=True):
        images = _images(request)
        assert len(images) == 1
        assert images[0].data_url == Image.from_file(example.ASSETS / filename).data_url
    assert llm.requests[0].tools
    assert llm.requests[1].output_type is not None
    output = capsys.readouterr().out
    assert "Colored shapes" in output
    assert '"text_content": [' in output
    assert "Hello" in output


async def test_model_without_images_fails_at_load(example, tmp_path, monkeypatch):
    from nooa.llm import load_llm

    config = tmp_path / "model_config.yaml"
    config.write_text(
        "models:\n  vision:\n    adapter: openai-chat\n    model: m\n"
        "    base_url: http://localhost:1/v1\n    api_key_env: null\n"
    )
    monkeypatch.setattr(example, "load_llm", load_llm)
    monkeypatch.setattr(
        example, "ImageDescriber", Mock(side_effect=AssertionError("agent created"))
    )
    with pytest.raises(ConfigError, match="images"):
        await example.main(config=config)
    example.close_llm_connections.assert_not_awaited()


@pytest.mark.parametrize("failed_path", ["describe", "analyze"])
async def test_errors_propagate_and_all_created_resources_close(example, monkeypatch, failed_path):
    error = RuntimeError("provider does not support images")
    describer = Mock()
    describer.describe = AsyncMock(return_value="Shapes")
    describer.aclose = AsyncMock()
    analyzer = Mock()
    analyzer.analyze = AsyncMock(
        return_value=example.ImageAnalysis(colors=[], text_content=[], description="Text")
    )
    analyzer.aclose = AsyncMock()
    getattr(describer if failed_path == "describe" else analyzer, failed_path).side_effect = error
    monkeypatch.setattr(example, "ImageDescriber", Mock(return_value=describer))
    monkeypatch.setattr(example, "ImageAnalyzer", Mock(return_value=analyzer))
    monkeypatch.setattr(example, "load_llm", Mock(return_value=fake_llm()))
    with pytest.raises(RuntimeError) as raised:
        await example.main()
    assert raised.value is error
    describer.aclose.assert_awaited_once()
    if failed_path == "analyze":
        analyzer.aclose.assert_awaited_once()
    else:
        example.ImageAnalyzer.assert_not_called()
    example.close_llm_connections.assert_awaited_once()


@pytest.mark.parametrize("explicit_config", [False, True])
async def test_config_is_passed_and_images_required(
    example, monkeypatch, tmp_path, explicit_config
):
    config = tmp_path / "models.yaml"
    config.write_text("models: {}\n")
    llm = fake_llm()
    run = AsyncMock()
    monkeypatch.setattr(example, "load_llm", Mock(return_value=llm))
    monkeypatch.setattr(example, "run_example", run)
    await example.main("custom-vision", config if explicit_config else None)
    example.load_llm.assert_called_once_with(
        "custom-vision",
        config=config if explicit_config else None,
        require=example.Need.IMAGES,
    )
    run.assert_awaited_once_with(llm)
    example.close_llm_connections.assert_awaited_once()


async def test_missing_explicit_config_fails_before_loading(example, tmp_path):
    with pytest.raises(FileNotFoundError, match="Config file does not exist"):
        await example.main(config=tmp_path / "absent.yaml")
    example.load_llm.assert_not_called()
