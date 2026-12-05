# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test setup for ``tests/llm``.

LiteLLM fetches its model price table from the network when it is imported,
unless ``LITELLM_LOCAL_MODEL_COST_MAP`` is set; then it reads its packaged
copy. This conftest is loaded before the test modules import LiteLLM, so the
tests make no request and their cost figures don't depend on the network.
"""

from __future__ import annotations

import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
