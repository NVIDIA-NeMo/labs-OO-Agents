# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: F403,F405
"""Quickstart 05: Progressive disclosure — LLM uses doc() to explore unknown types.

uv run python examples/quickstart/05_progressive_disclosure.py
"""

from typing import Any

from nooa.util.quickstart import *

_WAREHOUSE = {
    "ART-001": Artwork("Starry Night Print", "Van Gogh Studio", appraised_value=15000.0),
    "STK-001": StockHolding("NVDA", shares=100, price_per_share=875.50),
    "JWL-001": Jewelry("Diamond Ring", carats=2.5, rate_per_carat=8000.0),
    "COL-001": Collectible("Vintage Baseball Card", base_value=5000.0, condition="excellent"),
    "ART-002": Artwork("Modern Abstract", "Local Artist", appraised_value=2500.0),
    "STK-002": StockHolding("AAPL", shares=50, price_per_share=185.25),
}


class WarehouseAppraiser(Agent, llm=llm):
    """Agent that appraises items without knowing their types ahead of time."""

    def get_item(self, item_id: str) -> Any:
        """Retrieve an item from the warehouse by ID."""
        return _WAREHOUSE.get(item_id)

    async def appraise_item(self, item_id: str) -> float:
        """Retrieve the item with self.get_item(item_id), inspect its API with doc(item),
        and execute its public valuation method to get the monetary value.
        Return that method's numeric result, including any adjustments it applies.
        Reading a base price or inventing a valuation does not complete the task.
        """
        ...


@autorun
async def main():
    appraiser = WarehouseAppraiser()
    test_items = ["ART-001", "STK-001", "JWL-001", "COL-001"]

    for item_id in test_items:
        value = await appraiser.appraise_item(item_id)
        item = appraiser.get_item(item_id)
        item_type = type(item).__name__
        print(f"  {item_id} ({item_type}): ${value:,.2f}")
