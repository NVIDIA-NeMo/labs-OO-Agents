# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate every converted installer alias against real adapter config schemas, offline."""

import argparse
import asyncio
import os
import runpy
from pathlib import Path
from unittest.mock import patch

import yaml

from nooa.llm import close_llm_connections, load_llm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installer", type=Path)
    root = parser.parse_args().installer
    convert = runpy.run_path(str(root / "scripts/model_config_compat.py"))["adapter_entry"]
    preset = yaml.safe_load((root / "config/llm_config.yaml").read_text())["models"]
    entries = {alias: convert(entry) for alias, entry in preset.items()}
    keys = {entry["api_key_env"]: "fake-offline-validation-key" for entry in entries.values()}
    try:
        with patch.dict(os.environ, keys):
            for alias in entries:
                model = load_llm(alias, config=entries)
                assert model.max_output_tokens == preset[alias]["max_tokens"]
                print("VALIDATED_PRESET", alias, flush=True)
    finally:
        asyncio.run(close_llm_connections())


if __name__ == "__main__":
    main()
