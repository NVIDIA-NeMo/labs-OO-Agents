# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nooa-bench's own configurable limits: :class:`BenchLimits`.

Core limits are ``nooa.config.TruncationConfig`` fields; these are nooa-bench's.
Read the instance in force with ``nooa.config.effective(BenchLimits)`` when the
limit is applied. Set it like any config model, naming only the fields to
change::

    agent = BenchAgent(llm=llm, configs=[BenchLimits(directory_label_chars=400)])
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["BenchLimits"]


class BenchLimits(BaseModel):
    """Char budgets of text nooa-bench puts in front of the model."""

    model_config = ConfigDict(frozen=True)

    directory_label_chars: Annotated[
        int,
        Field(
            ge=1,
            description=(
                "Most characters shown of a directory name in BenchAgent's prompt: the "
                "fixed line that says where the shell starts and the live "
                "working_directory block. A longer name keeps its first characters and "
                "ends with a notice of how much was left out."
            ),
        ),
    ] = 160
