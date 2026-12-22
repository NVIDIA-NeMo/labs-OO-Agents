# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quickstart 13: Images with CodeAct and structured Predict analysis.

Setup: run ``uv run nooa connect`` and save a vision-capable model as
``vision``. Connect checks image inputs and writes them into the entry's
``capabilities.media_input``; the example needs an image type there.

Usage:
  uv run python examples/quickstart/13_multimodal.py
  uv run python examples/quickstart/13_multimodal.py --model vision --config FILE

Without --config, the alias is read from the standard model config files;
with it, from FILE only. Importing this module neither loads a model nor runs it.
"""

import argparse
import asyncio
from pathlib import Path

from pydantic import BaseModel

from nooa import Agent, hidden, strategy
from nooa.llm import LLM, Need, close_llm_connections, load_llm
from nooa.media import Image
from nooa.strategies import PredictStrategy

ASSETS = Path(__file__).resolve().parent.parent / "assets"


class ImageDescriber(Agent):
    """Describe images using the default CodeAct strategy."""

    async def describe(self, image: Image) -> str:
        """Describe what you see in this image. Be concise (1-2 sentences)."""
        ...


class ImageAnalysis(BaseModel):
    """Structured analysis of an image."""

    colors: list[str]
    text_content: list[str]
    description: str


class ImageAnalyzer(Agent):
    """Analyze images with structured output and no tool loop."""

    @strategy(PredictStrategy())
    async def analyze(self, image: Image) -> ImageAnalysis:
        """Extract all colors, any text content, and a brief description of the image."""
        ...


@hidden
async def run_example(llm: LLM) -> None:
    """Run both image paths with ``llm``."""
    print(f"Model: {llm.model}\n")
    # CodeAct's default prefill calls show(image), attaching the image to the LLM turn.
    describer = ImageDescriber(llm=llm)
    try:
        description = await describer.describe(Image.from_file(ASSETS / "test_image.png"))
        print(f"=== CodeAct: describe ===\n{description}\n")
    finally:
        await describer.aclose()

    # Predict attaches the Image argument directly to its task content blocks.
    analyzer = ImageAnalyzer(llm=llm)
    try:
        analysis = await analyzer.analyze(Image.from_file(ASSETS / "test_text.png"))
        print("=== PredictStrategy: analyze ===")
        print(analysis.model_dump_json(indent=2))
    finally:
        await analyzer.aclose()


@hidden
async def main(model: str = "vision", config: Path | None = None) -> None:
    if config is not None and not config.is_file():
        raise FileNotFoundError(f"Config file does not exist: {config}")
    # A model without image inputs fails here, before any request.
    llm = load_llm(model, config=config, require=Need.IMAGES)
    try:
        await run_example(llm)
    finally:
        await close_llm_connections()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="vision", help="Saved alias (default: vision)")
    parser.add_argument("--config", type=Path, help="Read the alias from only this YAML file")
    args = parser.parse_args()
    asyncio.run(main(args.model, args.config))
