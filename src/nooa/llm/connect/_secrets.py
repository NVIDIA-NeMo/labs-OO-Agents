# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which values Connect hides: the secrets an entry's settings point at.

The rule comes from the settings' names, so it holds for every adapter
without naming any. A setting whose name ends in ``_env`` names an
environment variable that holds a secret (``api_key_env``,
``access_token_env``...): the variable's value is hidden. A setting whose
name ends in ``headers`` holds HTTP headers: the value of each header whose
name says it carries a credential (``Authorization``, ``Cookie``, or a
name with ``key``, ``token``, ``secret``, ``auth``, ``password`` or
``signature`` in it) is hidden, and so is the credential after a scheme
such as ``Bearer``. Values shorter than four characters are left, as they
would match ordinary text.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

__all__ = ["secret_values"]

_MIN_LENGTH = 4
_CREDENTIAL_HEADER = re.compile(r"authorization|cookie|key|token|secret|auth|password|signature")


def secret_values(value: Any, *, environ: Mapping[str, str] | None = None) -> list[str]:
    """The secrets settings ``value`` points at, longest first (see the module rule).

    ``value`` is a settings mapping, or JSON-like data holding settings at
    any depth (a report, an entry). ``environ`` defaults to ``os.environ``.
    """
    env = os.environ if environ is None else environ
    found: set[str] = set()

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            for name, inner in item.items():
                if isinstance(name, str) and name.endswith("_env") and isinstance(inner, str):
                    found.add(env.get(inner) or "")
                elif (
                    isinstance(name, str)
                    and name.endswith("headers")
                    and isinstance(inner, Mapping)
                ):
                    for header, text in inner.items():
                        if isinstance(text, str) and _CREDENTIAL_HEADER.search(str(header).lower()):
                            found.add(text)
                            scheme, _, credential = text.partition(" ")
                            if credential and scheme.isalpha():
                                found.add(credential.strip())
                visit(inner)
        elif isinstance(item, (list, tuple)):
            for inner in item:
                visit(inner)

    visit(value)
    return sorted((s for s in found if len(s) >= _MIN_LENGTH), key=len, reverse=True)
