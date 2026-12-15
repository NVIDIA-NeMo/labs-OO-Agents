# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pformat(s, unquote_strings=True)`` inserts an untruncated string as its text.

Review of #580: multi-line strings went through the triple-quoted literal, whose
escapes (a doubled backslash, ``\\r``, ``\\x00``, an escaped closing quote) then
reached context blocks. ``pformat(s)`` without the option stays a valid literal.
"""

import ast

import pytest

from nooa.agentdoc import pformat

BS = "\\"
Q3 = "'" * 3
DQ3 = '"' * 3

MULTILINE = [
    pytest.param("re: " + BS + "d+" + BS + "s\nline2", id="regex"),
    pytest.param("C:" + BS + "dir\nnext", id="windows-path"),
    pytest.param("a\r\nb\r\n", id="crlf"),
    pytest.param("x\ny'", id="trailing-single-quote"),
    pytest.param('x\ny"', id="trailing-double-quote"),
    pytest.param("n\x00\x1b[0m\nz", id="non-printable"),
    pytest.param("t\n" + Q3, id="triple-single-quotes"),
    pytest.param("a\nb" + DQ3 + Q3, id="both-triple-quotes"),
    pytest.param("tab\tx\n\u00e9\u2713", id="tab-unicode"),
    pytest.param("ends with backslash\n" + BS, id="trailing-backslash"),
]


@pytest.mark.parametrize("text", MULTILINE)
def test_multiline_string_is_inserted_verbatim(text):
    assert pformat(text, unquote_strings=True) == text


@pytest.mark.parametrize("text", MULTILINE)
def test_multiline_string_without_the_option_stays_a_valid_literal(text):
    assert ast.literal_eval(pformat(text)) == text


@pytest.mark.parametrize(
    "text", ['it\'s "quoted"', BS + "d 'a' \"b\""], ids=["both-quotes", "both-quotes-backslash"]
)
def test_one_line_string_with_both_quote_kinds_is_verbatim(text):
    assert pformat(text, unquote_strings=True) == text
    assert ast.literal_eval(pformat(text)) == text


def test_one_line_strings_keep_their_unquoted_repr():
    # Unchanged from main: a one-line string is its repr without the outer quotes.
    assert pformat("Hello world", unquote_strings=True) == "Hello world"
    assert pformat("it's", unquote_strings=True) == "it's"
    assert pformat(Q3, unquote_strings=True) == Q3


def test_truncated_multiline_string_keeps_the_marker():
    text = ("line " + BS + "d\n") * 200
    result = pformat(text, unquote_strings=True, max_string=100)
    assert result.startswith("str(len=")
    assert result == pformat(text, max_string=100)
