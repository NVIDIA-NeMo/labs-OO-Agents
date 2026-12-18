# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute quickstarts in separate processes, validating application results."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def validate(name, printed, namespace):
    text = "\n".join(" ".join(map(str, values)) for values in printed)
    assert text.strip(), "no application output"
    number = int(name[:2])
    if number <= 3:
        spec = importlib.util.spec_from_file_location("smoke", ROOT / "scripts/quickstart_smoke.py")
        smoke = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smoke)
        smoke.validate_result(name, printed, namespace)
    elif number == 4:
        assert "Sentiment: positive" in text and text.count("Response:") == 2
    elif number == 5:
        for value in ("15,000.00", "87,550.00", "20,000.00", "4,250.00"):
            assert value in text, (value, text)
    elif number == 6:
        assert "30" in text
        assert list(Path("traces").rglob("*.nooa.jsonl")), "missing journal trace"
    elif number == 7:
        assert "Spanish:" in text and "German:" in text and "Spanish (formal):" in text
        assert "hola" in text.lower() and any(word in text.lower() for word in ("hallo", "guten"))
    elif number == 8:
        assert "1%" in text and "2" in text and "rollback" in text.lower()
    elif number == 9:
        assert "Evaluation:" in text and len(re.findall(r"^\s+[1-7]\s+\d+", text, re.M)) == 7
    elif number == 10:
        assert len(printed) >= 2 and all(str(row[0]).strip() for row in printed)
    elif number == 11:
        assert any(word in text.lower() for word in ("deploy", "test"))
    elif number == 12:
        assert "memories stored: 3" in text and "pruned: True" in text and "reinforced:" in text
    elif number == 13:
        assert "=== CodeAct: describe ===" in text and "=== PredictStrategy: analyze ===" in text
        result = json.loads(text[text.index("{") :])
        assert result["colors"] and result["description"] and result["text_content"]
    elif number == 14:
        assert "Triage result:" in text
        paths = list(Path("logs/atif/TicketTriageAgent").glob("*.json"))
        assert paths and json.loads(paths[-1].read_text())["steps"]
    elif number == 15:
        assert "SKIP:" not in text and "(no tool output captured)" not in text
        assert "What happened under the hood:" in text
    elif number == 16:
        assert "SKIP" not in text and "Set OPENROUTER_API_KEY" not in text
        assert "billing" in text.lower() and "technical" in text.lower()
    elif number == 17:
        result = printed[-1][0]
        assert "Q7-MANGO" in result.answer and "aurora-brief" in result.sources
    else:
        raise AssertionError(name)


def child(example, env_file):
    from dotenv import load_dotenv

    if env_file:
        load_dotenv(env_file, override=False)
    # The public NVIDIA key currently returns 403. Keep the verified gateway
    # fallback isolated to this test process, with no config or source edits.
    os.environ.pop("NVIDIA_API_KEY", None)
    os.environ.pop("OPENAI_API_KEY", None)
    printed = []

    def capture(*values, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name in ("main", "run_example") and frame.f_code.co_filename == str(
            example
        ):
            printed.append(values)
        print(*values, **kwargs)

    sys.path.insert(0, str(ROOT))
    if example.name.startswith("13"):
        sys.argv = [str(example), "--config", str(Path(os.environ["NOOA_MODEL_CONFIG"]))]
    else:
        sys.argv = [str(example)]
    namespace = runpy.run_path(str(example), init_globals={"print": capture}, run_name="__main__")
    validate(example.name, printed, namespace)
    print("VALIDATED:", example.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--only", nargs="*", type=int)
    parser.add_argument("--child", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/tmp/nooa-integration-evidence"))
    args = parser.parse_args()
    if args.child:
        child(args.child.resolve(), args.env_file)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for example in sorted((ROOT / "examples/quickstart").glob("[0-9]*.py")):
        if args.only and int(example.name[:2]) not in args.only:
            continue
        command = [sys.executable, str(Path(__file__).resolve()), "--child", str(example)]
        if args.env_file:
            command += ["--env-file", str(args.env_file)]
        with (args.output / f"quickstart-{example.name}.log").open("w") as log:
            try:
                result = subprocess.run(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=600
                )
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        results.append({"example": example.name, "returncode": code})
        (args.output / "quickstarts.json").write_text(json.dumps(results, indent=2) + "\n")
        print(example.name, "PASS" if code == 0 else f"FAIL ({code})", flush=True)
    raise SystemExit(any(row["returncode"] for row in results))


if __name__ == "__main__":
    main()
