# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""replace() keeps the line endings of a file: bytes outside the edit never change."""

import random

import pytest

from nooa.tools.shell_tools import ShellTools


@pytest.fixture
async def shell(tmp_path):
    tool = ShellTools(cwd=str(tmp_path))
    yield tool
    await tool.close()


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("form", ["match", "path"])
async def test_replace_keeps_the_line_endings_of_the_file(shell, tmp_path, ending, form):
    path = tmp_path / "f.py"
    path.write_bytes(ending.join(["x", "def old():", "y", ""]).encode())

    if form == "match":
        result = await shell.replace(await shell.read("f.py", (2, 2)), "def new():\n    pass")
        assert result.new_text == "def new():\n    pass\n"  # comparable with Match.text
    else:
        await shell.replace("f.py", "def old():\ny", "def new():\n    pass\ny")

    assert path.read_bytes() == ending.join(["x", "def new():", "    pass", "y", ""]).encode()


@pytest.mark.parametrize("form", ["match", "path"])
async def test_new_text_that_already_has_crlf_is_not_doubled(shell, tmp_path, form):
    path = tmp_path / "f.txt"
    path.write_bytes(b"a\r\nb\r\n")

    if form == "match":
        await shell.replace(await shell.read("f.txt", (2, 2)), "c\r\nd\r\n")
    else:
        await shell.replace("f.txt", "b", "c\r\nd")

    assert path.read_bytes() == b"a\r\nc\r\nd\r\n"


async def test_new_text_is_written_as_given_in_an_lf_file(shell, tmp_path):
    path = tmp_path / "f.txt"
    path.write_bytes(b"a\nb\n")

    await shell.replace("f.txt", "b", "c\r\nd\re")

    assert path.read_bytes() == b"a\nc\r\nd\re\n"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # The replaced text has a line ending: the new text uses that one.
        (1, b"X\nY\nb\r\nc\r\nd\re"),
        (2, b"a\nX\r\nY\r\nc\r\nd\re"),
        (4, b"a\nb\r\nc\r\nX\rY\re"),
        # It has none (last line): the new text uses the file's most common one.
        (5, b"a\nb\r\nc\r\nd\rX\r\nY"),
    ],
)
async def test_mixed_line_endings(shell, tmp_path, line, expected):
    path = tmp_path / "f.txt"
    path.write_bytes(b"a\nb\r\nc\r\nd\re")

    await shell.replace(await shell.read("f.txt", (line, line)), "X\nY")

    assert path.read_bytes() == expected


async def test_deleting_from_a_crlf_file_keeps_the_rest(shell, tmp_path):
    path = tmp_path / "f.txt"
    path.write_bytes(b"a\r\nb\r\nc\r\n")

    await shell.replace(await shell.read("f.txt", (1, 1)), "")
    await shell.replace("f.txt", "b\n", "")

    assert path.read_bytes() == b"c\r\n"


async def test_bytes_outside_the_edit_never_change(shell, tmp_path):
    """Random mixes of line breaks, edited at every line and at a unique marker."""
    rng = random.Random(877)
    path = tmp_path / "f.txt"
    for _ in range(150):
        head, tail = (
            "".join(rng.choices(["a", "é", "\n", "\r\n", "\r", "\f", "\u2028"], k=rng.randrange(8)))
            for _ in range(2)
        )
        raw = f"{head}<old>{tail}"
        path.write_bytes(raw.encode())
        await shell.replace("f.txt", "<old>", "<new>")
        assert path.read_bytes() == f"{head}<new>{tail}".encode()

        path.write_bytes(raw.encode())
        for number in range(1, (await shell.read("f.txt")).end + 1):
            anchor = await shell.read("f.txt", (number, number))
            if anchor.text.endswith(("\f", "\u2028")):
                continue  # replace() ends a region with a newline; these lines have none
            await shell.replace(anchor, anchor.text)
            assert path.read_bytes() == raw.encode()
