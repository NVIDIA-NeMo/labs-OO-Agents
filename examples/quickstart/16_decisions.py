# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quickstart 16: Decision models — calibrated classification without a chat LLM.

OPENROUTER_API_KEY=... uv run python examples/quickstart/16_decisions.py

Set DECISION_ENDPOINT to use a System One-compatible decisions API, such as a
gateway that adds credentials itself, and DECISION_MODEL to use a different model.
An unset or empty DECISION_ENDPOINT uses the default OpenRouter endpoint.
Set DECISION_ADAPTER=openai-decisions for a gateway using the OpenAI decisions schema.
DECISION_API_KEY_ENV names its credential variable (default OPENROUTER_API_KEY).
"""

import asyncio
import os
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel

from nooa import (
    Agent,
    ChoiceDecision,
    Criteria,
    DecideStrategy,
    Instructions,
    Threshold,
    strategy,
)
from nooa.llm import close_llm_connections, load_decision_model


class Department(StrEnum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"


# Criteria tell the decision model what each department means. Declare them
# once and reuse them for plain and detailed results.
DEPARTMENT_CRITERIA = Criteria(
    by_value={
        Department.BILLING: "Payments, invoices, and refunds.",
        Department.TECHNICAL: "Bugs, outages, and integrations.",
        Department.ACCOUNT: "Sign-in, profile, and access changes.",
    }
)
DepartmentChoice = Annotated[Department, DEPARTMENT_CRITERIA]
DepartmentDecision = Annotated[ChoiceDecision[Department], DEPARTMENT_CRITERIA]


class Triage(BaseModel):
    department: Annotated[DepartmentChoice, Instructions("Select the team that owns the request.")]
    urgent: Annotated[
        bool,
        Instructions("Decide whether the request needs immediate action."),
        Criteria(
            by_value={
                True: "Customers are blocked or harmed right now.",
                False: "The request can wait for normal business hours.",
            }
        ),
    ]


# A decision-only agent: every generated method uses DecideStrategy, so no chat
# LLM is configured. Pass llm=... as well to mix in chat generation methods.
class SupportRouter(Agent):
    @strategy(DecideStrategy())
    async def department(self, message: str) -> DepartmentChoice:
        """Choose the team that should handle the message."""
        ...

    # ChoiceDecision keeps the evidence. With a Threshold, .value is None when
    # the selected department's probability is below 0.8; .selected is kept.
    @strategy(DecideStrategy())
    async def confident_department(
        self, message: str
    ) -> Annotated[DepartmentDecision, Threshold(0.8)]:
        """Choose the team that should handle the message."""
        ...

    # One request answers both questions.
    @strategy(DecideStrategy())
    async def triage(self, message: str) -> Triage:
        """Use only the supplied message."""
        ...


MESSAGES = [
    "I was charged twice for my March invoice.",
    "The API has returned 500 errors for every request since 9am.",
    "Since the update I'm being billed for seats I removed and my teammates lost access.",
]


def decision_model_entry() -> dict:
    """The model config entry for the decisions endpoint, from the environment.

    A saved alias in ``model_config.yaml`` (``load_decision_model("jev")``) works
    the same; this example builds the entry in code so it runs without a config
    file.
    """
    adapter = os.getenv("DECISION_ADAPTER", "systemone-decisions")
    if adapter not in {"systemone-decisions", "openai-decisions"}:
        raise ValueError("DECISION_ADAPTER must be systemone-decisions or openai-decisions")
    entry = {
        "adapter": adapter,
        "model": os.getenv("DECISION_MODEL", "typesafe/jev-1.13"),
        "endpoint": os.getenv("DECISION_ENDPOINT") or "https://openrouter.ai/api/alpha/decisions",
    }
    if adapter == "openai-decisions":
        entry["base_url"] = entry.pop("endpoint").removesuffix("/decisions")
    # Without a key no Authorization header is sent, e.g. for a gateway that
    # adds credentials itself.
    key_env = os.getenv("DECISION_API_KEY_ENV", "OPENROUTER_API_KEY")
    if os.getenv(key_env):
        entry["api_key_env"] = key_env
    return entry


async def main() -> None:
    """Print department choices, confidence, and urgency for the sample messages.

    Use OpenRouter by default or a configured System One-compatible endpoint.
    Exit with setup guidance if neither a nonempty endpoint nor an OpenRouter
    API key is provided, and close the HTTP connections after use.
    """
    if not (os.getenv("OPENROUTER_API_KEY") or os.getenv("DECISION_ENDPOINT")):
        raise SystemExit(
            "This example needs a decisions endpoint. Run it as:\n"
            "  OPENROUTER_API_KEY=... uv run python examples/quickstart/16_decisions.py\n"
            "or set DECISION_ENDPOINT (and DECISION_MODEL) for another "
            "System One-compatible decisions API."
        )
    decision_model = load_decision_model("jev", config={"jev": decision_model_entry()})
    try:
        router = SupportRouter(decision_model=decision_model)
        for message in MESSAGES:
            print(f"\n{message}")
            print(f"  department: {await router.department(message)}")

            decision = await router.confident_department(message)
            # The threshold compares the selected option's probability, not
            # .confidence, which is the service's separate overall estimate.
            selected_probability = decision.probabilities[decision.selected]
            outcome = decision.value or "manual review"
            print(
                f"  selected: {decision.selected} (p={selected_probability:.2f}, "
                f"confidence={decision.confidence:.2f}) -> {outcome}"
            )

            triage = await router.triage(message)
            print(f"  triage: {triage.department}, urgent={triage.urgent}")
    finally:
        # Loaded models share cached HTTP connections; close them at exit.
        await close_llm_connections()


if __name__ == "__main__":
    asyncio.run(main())

# Example output from typesafe/jev-1.13 (probabilities vary by model version):
#
# I was charged twice for my March invoice.
#   department: billing
#   selected: billing (p=1.00, confidence=1.00) -> billing
#   triage: billing, urgent=False
#
# The API has returned 500 errors for every request since 9am.
#   department: technical
#   selected: technical (p=1.00, confidence=1.00) -> technical
#   triage: technical, urgent=True
#
# Since the update I'm being billed for seats I removed and my teammates lost access.
#   department: billing
#   selected: billing (p=0.45, confidence=0.18) -> manual review
#   triage: billing, urgent=True
