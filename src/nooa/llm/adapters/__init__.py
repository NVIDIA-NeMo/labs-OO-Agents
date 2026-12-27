# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapters of the ``nooa.llm`` interface: one module per API.

Each module holds one adapter class and its config schema. The loader picks
the module from an entry's ``adapter:`` key; nothing imports them here.
"""
