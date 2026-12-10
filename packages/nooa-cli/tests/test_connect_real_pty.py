# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real PTY keyboard smoke test of the guided setup: F1 help, save and Ctrl-C, no sockets."""

import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

CHILD = """
import os
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
import dotenv
dotenv.load_dotenv = lambda *a, **k: False
import socket
attempts = []
def blocked(self, address):
    attempts.append(address)
    raise AssertionError("Unexpected socket connection")
socket.socket.connect = blocked
socket.socket.connect_ex = blocked
import nooa.tracing
nooa.tracing._probe_failed = True
nooa.tracing._probe = lambda *a, **k: "down"
from nooa_cli.commands.connect import command
try:
    command.main()
finally:
    print("SOCKET_ATTEMPTS=" + str(len(attempts)), flush=True)
"""


def compact(raw):
    screen = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw.decode(errors="replace"))
    return "".join(re.sub(r"[│┌┐└┘─┬┴├┤┼]", "", screen).split())


@pytest.mark.skipif(sys.platform != "linux", reason="Linux PTY smoke test")
@pytest.mark.parametrize("columns,no_color", [(40, True), (80, False)])
@pytest.mark.parametrize("cancel", [False, True])
def test_real_pty_offline_save_help_and_cancel(tmp_path, columns, no_color, cancel):
    import fcntl
    import pty
    import struct
    import termios

    target = tmp_path / "model_config.yaml"
    child = tmp_path / "pty_connect.py"
    child.write_text(CHILD)
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, columns, 0, 0))
    env = dict(
        os.environ,
        TERM="xterm-256color",
        NEMO_OO_USER_DIR=str(tmp_path / "user"),
        NEMO_OO_PROJECT_DIR=str(tmp_path / "project"),
    )
    if no_color:
        env["NO_COLOR"] = ""
    else:
        env.pop("NO_COLOR", None)
    root = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = os.pathsep.join(
        str(path) for path in (root / "src", root, root / "packages/nooa-cli/src")
    )
    process = subprocess.Popen(
        [
            sys.executable,
            str(child),
            "model",
            "--as",
            "local",
            "--endpoint",
            "https://server.test/v1",
            "--adapter",
            "openai-chat",
            "--api-key-env",
            "",
            "--no-metadata",
            "--context-window",
            "32768",
            "--probe",
            "none",
            "--output",
            str(target),
        ],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        start_new_session=True,
    )
    os.close(slave)
    output = bytearray()
    phase = 0
    deadline = time.monotonic() + 120
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], max(0, deadline - time.monotonic()))
            if not ready:
                break
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            output.extend(chunk)
            if b"\x1b[6n" in chunk:
                os.write(master, b"\x1b[1;1R")
            screen = compact(output)
            if phase == 0 and "Replyceiling" in screen:
                os.write(master, b"\x03" if cancel else b"\x1bOP")
                phase = 1
            elif not cancel and phase == 1 and "Skipchecks" in screen:
                os.write(master, b"\x1bOP\r")
                phase = 2
            elif not cancel and phase == 2 and "Writemodelentryto" in screen:
                os.write(master, b"y\r")
                phase = 3
        process.wait(timeout=60)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=60)
        os.close(master)
    transcript = output.decode(errors="replace")
    screen = compact(output)
    assert process.returncode == (1 if cancel else 0), transcript
    assert "SOCKET_ATTEMPTS=0" in transcript
    assert target.exists() is not cancel
    assert screen.index("1/5·Connection") < screen.index("4/5·Settingsandchecks")
    if cancel:
        assert "Cancelled.Nothingwassaved." in screen
        return
    assert phase == 3, transcript
    assert screen.index("Preview") < screen.index("Writemodelentryto")
    assert "#Optionalpreferences(defaultsshown):" in screen
    entry = yaml.safe_load(target.read_text())["models"]["local"]
    assert entry["adapter"] == "openai-chat"
    assert entry["capabilities"] == {"context_window": 32768}
