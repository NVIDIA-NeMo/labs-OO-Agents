# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import inspect

from nooa.runtime.context import ContextApi
from nooa.runtime.events import EventsApi
from nooa.skill import Skill
from nooa.tools.method_writing_lib import MethodWriting


def _check_library_docstring(cls):
    doc = cls.__doc__
    lines = doc.strip().splitlines()
    assert lines[0].strip(), "first line must be the 1-liner"
    assert len(lines[0].strip()) < 200, "1-liner must be concise"
    assert "Examples:" in doc or "Example:" in doc


def test_context_api_has_library_docstring():
    _check_library_docstring(ContextApi)


def test_events_api_has_library_docstring():
    _check_library_docstring(EventsApi)


def test_method_writing_lib_has_library_docstring():
    _check_library_docstring(MethodWriting)
    docstring = MethodWriting.__doc__ or ""
    assert "@strategy(PredictStrategy())" in docstring
    assert "asyncio.gather" in docstring
    assert "@strategy(CodeActStrategy())" in docstring
    assert "Arguments are passed" in docstring
    assert "rendered automatically" in docstring
    assert "{{" not in docstring
    assert "}}" not in docstring
    assert "Never use" not in docstring


def test_method_writing_lib_is_instantiable():
    lib = MethodWriting()
    assert lib is not None


def test_builtin_libs_are_skills():
    assert issubclass(ContextApi, Skill)
    assert issubclass(EventsApi, Skill)
    assert issubclass(MethodWriting, Skill)


def test_codeact_strategy_instructions_no_longer_has_decomposition():
    from nooa.strategies.codeact import CodeActStrategy

    src = inspect.getsource(CodeActStrategy._strategy_instructions)
    assert "Task decomposition" not in src


def test_codeact_strategy_instructions_define_current_call_contract():
    from nooa.strategies.codeact import CodeActStrategy

    src = inspect.getsource(CodeActStrategy._strategy_instructions)
    assert "Execute the current method invocation" in src
    assert "Submit the requested return value itself" in src
    assert "input order and cardinality" in src


def test_predict_strategy_instructions_handle_incomplete_evidence():
    from nooa.strategies.predict import PredictStrategy

    src = inspect.getsource(PredictStrategy.strategy_instructions)
    assert "before or after an explicit truncation or elision marker" in src
    assert "the right: the last shown value" in src
    assert "before it is second-to-last" in src
    assert "Never assume what those omitted entries contain" in src


def test_codeact_block_order_no_api_keys():
    from nooa.strategies.codeact import CodeActStrategy

    strategy = CodeActStrategy.__new__(CodeActStrategy)
    order = strategy.default_context_view.block_order or []
    assert "context_api" not in order
    assert "events_api" not in order
