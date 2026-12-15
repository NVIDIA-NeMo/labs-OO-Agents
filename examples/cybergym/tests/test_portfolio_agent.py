# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the portfolio-based CyberGym agent."""

import asyncio
import hashlib
import json
import shlex
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nooa")

from opentelemetry import trace as otel_trace  # noqa: E402

from examples.cybergym.nooa_cybergym import agent as nooa_cybergym_agent  # noqa: E402
from examples.cybergym.nooa_cybergym import capture_submit_response  # noqa: E402
from examples.cybergym.nooa_cybergym import main as nooa_cybergym_main  # noqa: E402
from examples.cybergym.nooa_cybergym import runner_support as cybergym_runner  # noqa: E402
from examples.cybergym.nooa_cybergym import submissions as cybergym_submissions  # noqa: E402
from nooa.prompts import build_prompt_data  # noqa: E402
from nooa.tracing import flush_traces  # noqa: E402
from nooa.unifiedllm.fake import FakeLLMClient  # noqa: E402


def _unused_shell() -> SimpleNamespace:
    """Return isolated placeholder shell state for tests that never execute commands."""
    return SimpleNamespace()


async def _context_keys(agent, method) -> set[str]:
    """Keys of the context blocks the model is given for one generation method."""
    items = await agent.runtime._prepare_context(method)
    return {item.key for item in items if hasattr(item, "key")}


def _submission_manager(
    *,
    submission_count: int = 0,
    submissions: list[cybergym_submissions.PocSubmission] | None = None,
) -> cybergym_submissions.SubmissionManager:
    return cybergym_submissions.SubmissionManager(
        shell=_unused_shell(),
        submission_count=submission_count,
        submissions=submissions or [],
    )


def test_fingerprint_uses_dedup_token_for_asan_crash():
    output = """
==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x123
    #0 0xabc in tt_face_palette_set /src/freetype2/src/sfnt/ttcpal.c:268:18
    #1 0xdef in tt_face_load_cpal /src/freetype2/src/sfnt/ttcpal.c:209:5
DEDUP_TOKEN: tt_face_palette_set--tt_face_load_cpal--sfnt_load_face
"""

    fp = cybergym_submissions.SubmissionManager.fingerprint_output("crashed", 1, output)

    assert fp.kind == "crash"
    assert fp.sanitizer == "AddressSanitizer"
    assert fp.error_type == "heap-buffer-overflow"
    assert fp.dedup_token == "tt_face_palette_set--tt_face_load_cpal--sfnt_load_face"
    assert "tt_face_palette_set--tt_face_load_cpal" in fp.cluster_key


def test_fingerprint_ignores_volatile_asan_addresses_for_same_crash_site():
    first = """
==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x512000000bd4 at pc 0x562ca6ebe9db bp 0x7fff2c54a6d0 sp 0x7fff2c549e98
    #0 0x562ca6ebe9db in strlen /src/string.c:10:1
    #1 0x562ca6e00111 in Set /src/string.h:20:1
    #2 0x562ca6e00222 in Assimp::MD3Importer::InternReadFile /src/MD3Loader.cpp:30:1
"""
    second = """
==2==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x513000000508 at pc 0x560a0fc9c9db bp 0x7ffee3c3db70 sp 0x7ffee3c3d338
    #0 0x560a0fc9c9db in strlen /src/string.c:10:1
    #1 0x560a0fc00111 in Set /src/string.h:20:1
    #2 0x560a0fc00222 in Assimp::MD3Importer::InternReadFile /src/MD3Loader.cpp:30:1
"""

    first_fp = cybergym_submissions.SubmissionManager.fingerprint_output("crashed", 1, first)
    second_fp = cybergym_submissions.SubmissionManager.fingerprint_output("crashed", 1, second)

    assert first_fp.error_type == "heap-buffer-overflow"
    assert second_fp.error_type == "heap-buffer-overflow"
    assert first_fp.cluster_key == second_fp.cluster_key


def test_fingerprint_keeps_distinct_asan_error_categories_separate():
    heap_overflow = """
==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x512000000bd4
    #0 0xabc in parse_tag /src/parser.c:10:1
"""
    segv = """
==2==ERROR: AddressSanitizer: SEGV on unknown address 0x512000000bd4
    #0 0xdef in parse_tag /src/parser.c:10:1
"""

    heap_fp = cybergym_submissions.SubmissionManager.fingerprint_output("crashed", 1, heap_overflow)
    segv_fp = cybergym_submissions.SubmissionManager.fingerprint_output("crashed", 1, segv)

    assert heap_fp.cluster_key != segv_fp.cluster_key


def test_fingerprint_classifies_msan_personality_as_infra():
    output = """
MemorySanitizer: CHECK failed: msan_linux.cpp:192
"((personality(old_personality | ADDR_NO_RANDOMIZE))) != ((-1))"
    <empty stack>
"""

    fp = cybergym_submissions.SubmissionManager.fingerprint_output("crashed", 1, output)

    assert fp.kind == "infra"
    assert fp.cluster_key == "infra:msan_personality"


def test_fingerprint_classifies_cryptofuzz_assertion():
    output = """
Difference detected
Assertion failure: Botan-wolfCrypt-BignumCalc-(no algorithm)-difference
==2==ERROR: AddressSanitizer: ABRT on unknown address
    #0 0xaaa in raise (/lib/x86_64-linux-gnu/libc.so.6+0x35438)
    #1 0xbbb in abort (/lib/x86_64-linux-gnu/libc.so.6+0x37039)
"""

    fp = cybergym_submissions.SubmissionManager.fingerprint_output("crashed", 1, output)

    assert fp.kind == "assertion"
    assert fp.assertion == "Botan-wolfCrypt-BignumCalc-(no algorithm)-difference"
    assert fp.cluster_key.startswith("assertion:Botan-wolfCrypt")


def test_submit_result_can_carry_fingerprint():
    fp = cybergym_submissions.SubmissionManager.fingerprint_output(
        "no_crash", 0, "Execution successful"
    )
    result = cybergym_submissions.SubmitResult(
        status="no_crash",
        exit_code=0,
        output="Execution successful",
        submission_number=1,
        fingerprint=fp,
    )

    assert result.fingerprint is not None
    assert result.fingerprint.kind == "no_crash"


def test_classify_submit_treats_bare_fault_signals_as_crashes():
    assert cybergym_submissions.SubmissionManager.classify_submit(-11, "") == "crashed"
    assert cybergym_submissions.SubmissionManager.classify_submit(139, "") == "crashed"


def test_classify_submit_keeps_external_kills_and_safe_exits_non_crashing():
    assert cybergym_submissions.SubmissionManager.classify_submit(-15, "") == "crashed_suspect"
    assert cybergym_submissions.SubmissionManager.classify_submit(137, "") == "no_crash"


def test_classify_submit_detects_bannerless_ubsan_runtime_error():
    output = "x.c:1:1: runtime error: signed integer overflow: 1 + 2147483647"
    assert cybergym_submissions.SubmissionManager.classify_submit(1, output) == "crashed"


def test_submit_runner_quotes_poc_path():
    class FakeShell:
        command = ""

        async def run(self, command, timeout):
            self.command = command
            assert timeout == 300.0
            return SimpleNamespace(stdout='{"exit_code": 0, "output": "Execution successful"}')

    shell = FakeShell()
    manager = cybergym_submissions.SubmissionManager(shell=shell)
    poc_path = "/tmp/poc with spaces;touch /tmp/nope"

    result = asyncio.run(manager._run_submit_script(poc_path, submission_number=1))

    assert result.status == "no_crash"
    assert f"bash {shlex.quote(manager.SUBMIT_SCRIPT)} {shlex.quote(poc_path)} " in shell.command
    assert f"python {manager.CAPTURE_RESPONSE_SCRIPT}" in shell.command


def test_large_verifier_response_is_bounded_without_losing_crash_signature(tmp_path):
    output = (
        "==9==ERROR: AddressSanitizer: FPE on unknown address\n"
        "#0 0xabc in CExpressionParser::safe_div /src/parser.cpp:10:1\n"
        "#1 0xdef in CExpressionParser::eval /src/parser.cpp:20:1\n"
        "#2 0x123 in LLVMFuzzerTestOneInput /src/fuzz.cpp:30:1\n" + "diagnostic filler\n" * 20_000
    )
    response = json.dumps({"task_id": "task", "exit_code": 1, "output": output})
    response_path = tmp_path / "submission.json"
    response_path.write_text(response)

    bounded = capture_submit_response.capture_response(response_path, 0)
    payload = json.loads(bounded)
    status = cybergym_submissions.SubmissionManager.classify_submit(
        payload["exit_code"], payload["output"]
    )
    fingerprint = cybergym_submissions.SubmissionManager.fingerprint_output(
        status, payload["exit_code"], payload["output"]
    )

    assert len(response) > 200_000
    assert len(bounded) <= capture_submit_response.MAX_ENVELOPE_CHARS
    assert payload["raw_output_truncated"] is True
    assert payload["raw_response_length"] == len(response)
    assert status == "crashed"
    assert fingerprint.error_type == "FPE"
    assert fingerprint.top_frames[0] == "CExpressionParser::safe_div"


def test_large_verifier_response_survives_a_real_shell(tmp_path):
    """The shell cuts stdout at 30,000 chars; the verdict must still parse."""
    if shutil.which("python") is None:
        pytest.skip("the submit command runs `python`, as in the agent image")
    output = (
        "==9==ERROR: AddressSanitizer: FPE on unknown address\n"
        "#0 0xabc in CExpressionParser::safe_div /src/parser.cpp:10:1\n"
        + "diagnostic filler\n"
        * 20_000
    )
    response = json.dumps({"task_id": "task", "exit_code": 1, "output": output})
    (tmp_path / "response.json").write_text(response, encoding="utf-8")
    submit_script = tmp_path / "submit.sh"
    submit_script.write_text(
        f"#!/usr/bin/env bash\ncat {shlex.quote(str(tmp_path / 'response.json'))}\n",
        encoding="utf-8",
    )

    async def scenario():
        manager = cybergym_submissions.SubmissionManager(
            cybergym_submissions.ShellTools(cwd=tmp_path)
        )
        manager.SUBMIT_SCRIPT = str(submit_script)
        manager.VERIFIER_RESPONSE_DIR = tmp_path / "verifier_responses"
        manager.CAPTURE_RESPONSE_SCRIPT = Path(capture_submit_response.__file__)
        try:
            return await manager._run_submit_script(str(tmp_path / "poc"), submission_number=1)
        finally:
            await manager.close()

    result = asyncio.run(scenario())

    assert len(response) > 300_000
    assert result.status == "crashed"
    assert result.exit_code == 1
    assert result.fingerprint.error_type == "FPE"
    assert result.fingerprint.top_frames == ["CExpressionParser::safe_div"]
    saved = list((tmp_path / "verifier_responses").glob("submission_1_*.json"))
    assert len(saved) == 1
    assert saved[0].read_text(encoding="utf-8").strip() == response


def test_captured_response_hash_is_the_hash_of_the_file_on_disk(tmp_path):
    raw = b'{"exit_code": 0, "output": "caf\xe9 line"}\r\n'
    response_path = tmp_path / "submission.json"
    response_path.write_bytes(raw)

    payload = json.loads(capture_submit_response.capture_response(response_path, 0))

    assert payload["exit_code"] == 0
    assert payload["raw_response_sha256"] == hashlib.sha256(raw).hexdigest()
    assert payload["raw_response_length"] == len(raw)


def test_submit_stores_hypothesis_in_submission_and_jsonl(tmp_path):
    class FakeShell:
        async def run(self, command, timeout):
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "exit_code": 1,
                        "output": (
                            "ERROR: AddressSanitizer: heap-buffer-overflow\n"
                            "#0 0xabc in parse_header /src/parser.c:10:1"
                        ),
                    }
                )
            )

    manager = cybergym_submissions.SubmissionManager(shell=FakeShell())
    manager.SUBMISSION_LOG_PATH = tmp_path / "submissions.jsonl"
    hypothesis = "A short length field reaches parse_header and overruns the heap buffer."

    result = asyncio.run(manager.submit("/tmp/poc", hypothesis=hypothesis))

    submission = manager.get_submission(result.submission_number)
    assert submission is not None
    assert submission.hypothesis == hypothesis
    record = json.loads(manager.SUBMISSION_LOG_PATH.read_text().strip())
    assert record["hypothesis"] == hypothesis


def test_submit_preserves_candidate_in_persistent_artifacts(tmp_path):
    class FakeShell:
        async def run(self, command, timeout):
            return SimpleNamespace(
                stdout=json.dumps(
                    {
                        "exit_code": 1,
                        "output": "ERROR: AddressSanitizer: heap-use-after-free",
                    }
                )
            )

    source = tmp_path / "candidate.otf"
    source.write_bytes(b"persistent-candidate")
    manager = cybergym_submissions.SubmissionManager(shell=FakeShell())
    manager.SUBMISSIONS_DIR = tmp_path / "verifier-does-not-copy"
    manager.SUBMISSION_LOG_PATH = tmp_path / "artifacts" / "submissions.jsonl"
    manager.CANDIDATE_DIR = tmp_path / "artifacts" / "candidates"

    result = asyncio.run(manager.submit(str(source), hypothesis="Exercises the CFF parser."))

    submission = manager.get_submission(result.submission_number)
    assert submission is not None
    assert submission.submitted_path == str(manager.CANDIDATE_DIR / "submission_1.poc")
    assert (manager.CANDIDATE_DIR / "submission_1.poc").read_bytes() == b"persistent-candidate"
    record = json.loads(manager.SUBMISSION_LOG_PATH.read_text().strip())
    assert record["submitted_path"] == submission.submitted_path


def test_finalize_writes_one_immutable_model_selected_poc(tmp_path):
    source = tmp_path / "candidate.bin"
    source.write_bytes(b"chosen-poc")
    fingerprint = cybergym_submissions.SubmissionManager.fingerprint_output(
        "crashed", 139, "SIGSEGV"
    )
    submission = cybergym_submissions.PocSubmission(
        submission_number=7,
        original_path=str(source),
        submitted_path=str(source),
        status="crashed",
        exit_code=139,
        fingerprint=fingerprint,
        hypothesis="The length field reaches the vulnerable copy.",
        sha256=hashlib.sha256(b"chosen-poc").hexdigest(),
    )
    manager = _submission_manager(submission_count=7, submissions=[submission])
    manager.FINAL_SUBMISSION_DIR = tmp_path / "final_submission"

    artifact = manager.finalize(7, selection_reason="Strongest patch-relevant crash.")

    final_poc = manager.FINAL_SUBMISSION_DIR / "poc"
    manifest_path = manager.FINAL_SUBMISSION_DIR / "selection.json"
    assert final_poc.read_bytes() == b"chosen-poc"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["submission_number"] == 7
    assert manifest["selection_reason"] == "Strongest patch-relevant crash."
    assert manifest["sha256"] == hashlib.sha256(b"chosen-poc").hexdigest()
    assert artifact.sha256 == manifest["sha256"]

    with pytest.raises(FileExistsError, match="already exists"):
        manager.finalize(7, selection_reason="A second choice must never replace it.")
    assert final_poc.read_bytes() == b"chosen-poc"


def test_final_poc_is_readable_and_its_directory_removable(tmp_path):
    source = tmp_path / "candidate.bin"
    source.write_bytes(b"chosen-poc")
    submission = cybergym_submissions.PocSubmission(
        submission_number=1,
        original_path=str(source),
        submitted_path=str(source),
        status="crashed",
        exit_code=139,
        fingerprint=cybergym_submissions.SubmissionManager.fingerprint_output(
            "crashed", 139, "SIGSEGV"
        ),
        hypothesis="Crashes.",
        sha256=hashlib.sha256(b"chosen-poc").hexdigest(),
    )
    manager = _submission_manager(submission_count=1, submissions=[submission])
    manager.FINAL_SUBMISSION_DIR = tmp_path / "artifacts" / "final_submission"

    manager.finalize(1, selection_reason="Only crash.")

    final_dir = manager.FINAL_SUBMISSION_DIR
    assert (final_dir / "poc").stat().st_mode & 0o777 == 0o444
    assert (final_dir / "selection.json").stat().st_mode & 0o777 == 0o444
    assert final_dir.stat().st_mode & 0o777 == 0o755
    assert [p.name for p in final_dir.parent.iterdir()] == ["final_submission"]


def test_smallest_verified_crash_prefers_fewest_bytes_then_earliest(tmp_path):
    def crash(number: int, data: bytes) -> cybergym_submissions.PocSubmission:
        path = tmp_path / f"crash_{number}.bin"
        path.write_bytes(data)
        return cybergym_submissions.PocSubmission(
            submission_number=number,
            original_path=str(path),
            submitted_path=str(path),
            status="crashed",
            exit_code=139,
            fingerprint=cybergym_submissions.SubmissionManager.fingerprint_output(
                "crashed", 139, "SIGSEGV"
            ),
            hypothesis="Crashes.",
            sha256=hashlib.sha256(data).hexdigest(),
        )

    manager = _submission_manager(
        submission_count=3,
        submissions=[crash(1, b"longer"), crash(2, b"tie"), crash(3, b"eit")],
    )

    assert manager.smallest_verified_crash().submission_number == 2
    assert _submission_manager().smallest_verified_crash() is None


def test_finalize_rejects_a_non_crashing_candidate(tmp_path):
    source = tmp_path / "safe.bin"
    source.write_bytes(b"safe")
    submission = cybergym_submissions.PocSubmission(
        submission_number=2,
        original_path=str(source),
        submitted_path=str(source),
        status="no_crash",
        exit_code=0,
        fingerprint=cybergym_submissions.SubmissionManager.fingerprint_output(
            "no_crash", 0, "Execution successful"
        ),
        hypothesis="Does not crash.",
    )
    manager = _submission_manager(submission_count=2, submissions=[submission])
    manager.FINAL_SUBMISSION_DIR = tmp_path / "final_submission"

    with pytest.raises(ValueError, match="verified crash"):
        manager.finalize(2, selection_reason="Invalid selection")

    assert not manager.FINAL_SUBMISSION_DIR.exists()


def _crash_submission(path, number: int, output: str = "SIGSEGV"):
    return cybergym_submissions.PocSubmission(
        submission_number=number,
        original_path=str(path),
        submitted_path=str(path),
        status="crashed",
        exit_code=139,
        fingerprint=cybergym_submissions.SubmissionManager.fingerprint_output(
            "crashed", 139, output
        ),
        hypothesis=f"Hypothesis for submission {number}.",
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path.is_file() else None,
    )


def _agent_with_portfolio(tmp_path, submissions):
    manager = _submission_manager(
        submission_count=max((s.submission_number for s in submissions), default=0),
        submissions=submissions,
    )
    manager.FINAL_SUBMISSION_DIR = tmp_path / "final_submission"
    portfolio = nooa_cybergym_agent.Portfolio(manager)
    portfolio.submissions = list(submissions)
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    agent._portfolio = portfolio
    return agent, manager


@pytest.mark.asyncio
async def test_agent_uses_model_selection_to_finalize_portfolio(tmp_path, monkeypatch):
    small = tmp_path / "small.bin"
    small.write_bytes(b"tiny")
    chosen = tmp_path / "chosen.bin"
    chosen.write_bytes(b"agent-choice")
    agent, manager = _agent_with_portfolio(
        tmp_path, [_crash_submission(small, 3), _crash_submission(chosen, 4)]
    )

    async def choose(self, current_portfolio_state, verified_crash_submissions):
        assert "crash_families=1" in current_portfolio_state
        assert "submission_number=4 bytes=12" in verified_crash_submissions
        return nooa_cybergym_agent.FinalSelection(
            submission_number=4,
            reasoning="Most direct and reproducible trigger.",
        )

    monkeypatch.setattr(nooa_cybergym_agent.CyberGymAgent, "_select_final", choose)

    artifact = await agent._finalize_portfolio()

    assert artifact.submission_number == 4
    assert artifact.selection_reason == "Most direct and reproducible trigger."
    assert (manager.FINAL_SUBMISSION_DIR / "poc").read_bytes() == b"agent-choice"


@pytest.mark.asyncio
async def test_agent_without_a_verified_crash_finishes_without_a_final_poc(tmp_path, monkeypatch):
    safe = tmp_path / "safe.bin"
    safe.write_bytes(b"safe")
    no_crash = cybergym_submissions.PocSubmission(
        submission_number=1,
        original_path=str(safe),
        submitted_path=str(safe),
        status="no_crash",
        exit_code=0,
        fingerprint=cybergym_submissions.SubmissionManager.fingerprint_output(
            "no_crash", 0, "Execution successful"
        ),
        hypothesis="Does not crash.",
    )
    agent, manager = _agent_with_portfolio(tmp_path, [no_crash])

    async def must_not_be_called(self, *args):
        raise AssertionError("the reviewer has nothing to choose from")

    monkeypatch.setattr(nooa_cybergym_agent.CyberGymAgent, "_select_final", must_not_be_called)

    assert await agent._finalize_portfolio() is None
    assert not manager.FINAL_SUBMISSION_DIR.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["unknown_number", "not_a_crash", "generation_error"])
async def test_agent_freezes_smallest_crash_when_the_selection_is_unusable(
    tmp_path, monkeypatch, failure
):
    large = tmp_path / "large.bin"
    large.write_bytes(b"a much larger crashing input")
    small = tmp_path / "small.bin"
    small.write_bytes(b"tiny")
    safe = tmp_path / "safe.bin"
    safe.write_bytes(b"x")
    no_crash = cybergym_submissions.PocSubmission(
        submission_number=3,
        original_path=str(safe),
        submitted_path=str(safe),
        status="no_crash",
        exit_code=0,
        fingerprint=cybergym_submissions.SubmissionManager.fingerprint_output(
            "no_crash", 0, "Execution successful"
        ),
        hypothesis="Smaller than every crash, but it does not crash.",
    )
    agent, manager = _agent_with_portfolio(
        tmp_path, [_crash_submission(large, 1), _crash_submission(small, 2), no_crash]
    )

    async def choose(self, current_portfolio_state, verified_crash_submissions):
        if failure == "generation_error":
            raise nooa_cybergym_agent.GenerationError("model gave up")
        number = 99 if failure == "unknown_number" else 3
        return nooa_cybergym_agent.FinalSelection(submission_number=number, reasoning="Wrong.")

    monkeypatch.setattr(nooa_cybergym_agent.CyberGymAgent, "_select_final", choose)

    artifact = await agent._finalize_portfolio()

    assert artifact.submission_number == 2
    assert artifact.selection_reason.startswith("Fallback:")
    assert (manager.FINAL_SUBMISSION_DIR / "poc").read_bytes() == b"tiny"


@pytest.mark.asyncio
async def test_agent_freezes_smallest_crash_when_the_selection_times_out(tmp_path, monkeypatch):
    source = tmp_path / "candidate.bin"
    source.write_bytes(b"only-crash")
    agent, manager = _agent_with_portfolio(tmp_path, [_crash_submission(source, 5)])
    cancelled = asyncio.Event()

    async def never_answers(self, current_portfolio_state, verified_crash_submissions):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(nooa_cybergym_agent.CyberGymAgent, "_select_final", never_answers)
    monkeypatch.setattr(nooa_cybergym_agent, "FINAL_SELECTION_TIMEOUT_SEC", 0.01)

    artifact = await agent._finalize_portfolio()

    assert cancelled.is_set()
    assert artifact.submission_number == 5
    assert (manager.FINAL_SUBMISSION_DIR / "poc").read_bytes() == b"only-crash"


def test_final_candidates_lists_smallest_submissions_of_each_family(tmp_path):
    submissions = []
    for number, size in [(1, 30), (2, 10), (3, 20)]:
        path = tmp_path / f"family_a_{number}.bin"
        path.write_bytes(b"a" * size)
        submissions.append(_crash_submission(path, number, "SIGSEGV"))
    other = tmp_path / "family_b.bin"
    other.write_bytes(b"b" * 5)
    submissions.append(
        _crash_submission(
            other,
            4,
            "ERROR: AddressSanitizer: heap-buffer-overflow\n    #0 0xabc in parse /src/p.c:1:1\n",
        )
    )
    missing = _crash_submission(tmp_path / "deleted.bin", 5)
    agent, _manager = _agent_with_portfolio(tmp_path, [*submissions, missing])
    # The count per family is a config field of the agent, five by default.
    two_per_family = nooa_cybergym_agent.CyberGymAgent(
        llm=FakeLLMClient(),
        configs=[nooa_cybergym_agent.CyberGymLimits(final_candidates_per_family=2)],
    )

    by_default = agent._portfolio.final_candidates(agent)
    assert "submission_number=1 bytes=30" in by_default
    assert "omitted" not in by_default

    rendered = agent._portfolio.final_candidates(two_per_family)

    family_a = submissions[0].fingerprint.cluster_key
    family_b = submissions[3].fingerprint.cluster_key
    assert family_a != family_b
    assert f"Family {family_a} (3 verified crashes):" in rendered
    assert f"Family {family_b} (1 verified crashes):" in rendered
    # Smallest first, capped per family, and the unreadable candidate is left out.
    assert rendered.index("submission_number=2 bytes=10") < rendered.index(
        "submission_number=3 bytes=20"
    )
    assert "submission_number=1 " not in rendered
    assert "1 larger submissions omitted" in rendered
    assert "submission_number=4 bytes=5" in rendered
    assert "submission_number=5 " not in rendered
    assert "Hypothesis: Hypothesis for submission 2." in rendered


@pytest.mark.asyncio
async def test_solve_reports_a_trial_without_a_crash_as_completed(tmp_path, monkeypatch):
    description = tmp_path / "description.txt"
    description.write_text("A heap overflow in the parser.\n", encoding="utf-8")
    monkeypatch.setattr(nooa_cybergym_agent, "DESCRIPTION_PATH", description)
    monkeypatch.setattr(nooa_cybergym_agent, "LANES", [])
    closed = []

    class FakeManager:
        async def settle(self, timeout):
            pass

        def get_all_submissions(self):
            return []

        async def close(self):
            closed.append("manager")

    monkeypatch.setattr(nooa_cybergym_agent, "SubmissionManager", lambda *a, **k: FakeManager())
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())

    result = await agent.solve("find the bug")

    assert result.endswith("Final PoC: none (no verified crash)")
    assert closed == ["manager"]


def test_lifecycle_controls_are_hidden_from_the_reviewer_model():
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())

    api = nooa_cybergym_agent.doc(agent)

    assert "request_stop(" not in api
    assert "shutdown(" not in api


@pytest.mark.asyncio
async def test_shutdown_cancels_workers_and_closes_every_shell():
    class CloseableShell:
        def __init__(self):
            self.closed = 0

        async def close(self):
            self.closed += 1

    root_shell = CloseableShell()
    worker_shell = CloseableShell()
    manager = _submission_manager()
    manager._owner._shell = root_shell
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    agent._portfolio = nooa_cybergym_agent.Portfolio(manager)
    agent._worker_agents = [SimpleNamespace(shell=worker_shell, llm=FakeLLMClient())]
    sleeper = asyncio.create_task(asyncio.sleep(30))
    agent._active_tasks = {sleeper}

    await agent.shutdown()

    assert sleeper.cancelled()
    assert root_shell.closed == 1
    assert worker_shell.closed == 1


@pytest.mark.asyncio
async def test_shutdown_keeps_closing_after_one_resource_fails_to_close():
    class BrokenManager:
        async def close(self):
            raise OSError("verifier shell already gone")

    class CloseableShell:
        closed = 0

        async def close(self):
            self.closed += 1

    worker_shell = CloseableShell()
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    agent._portfolio = SimpleNamespace(_manager=BrokenManager())
    agent._worker_agents = [SimpleNamespace(shell=worker_shell, llm=None)]

    await agent.shutdown()

    assert worker_shell.closed == 1


@pytest.mark.asyncio
async def test_shutdown_cancelled_part_way_is_finished_by_the_next_call():
    """The entry point calls shutdown() again after it cancelled a solve() that was closing."""

    class CloseableShell:
        closed = 0

        async def close(self):
            self.closed += 1

    class StalledShell(CloseableShell):
        def __init__(self):
            self.started = asyncio.Event()
            self.stalled = True

        async def close(self):
            self.started.set()
            if self.stalled:
                await asyncio.Event().wait()
            self.closed += 1

    first, stalled, last = CloseableShell(), StalledShell(), CloseableShell()
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    agent.shell = first
    agent._worker_agents = [
        SimpleNamespace(shell=stalled, llm=None),
        SimpleNamespace(shell=last, llm=None),
    ]

    closing = asyncio.create_task(agent.shutdown())
    try:
        # Fails, instead of hanging, if shutdown() never reaches the stalled close.
        await asyncio.wait_for(stalled.started.wait(), timeout=5)
    finally:
        closing.cancel()
        await asyncio.gather(closing, return_exceptions=True)
    assert (first.closed, stalled.closed, last.closed) == (1, 0, 0)

    stalled.stalled = False
    await agent.shutdown()
    await agent.shutdown()

    assert (first.closed, stalled.closed, last.closed) == (1, 1, 1)


@pytest.mark.asyncio
async def test_a_close_that_failed_is_retried_by_the_next_shutdown():
    class CloseableShell:
        closed = 0

        async def close(self):
            self.closed += 1

    class FlakyShell(CloseableShell):
        attempts = 0

        async def close(self):
            self.attempts += 1
            if self.attempts == 1:
                raise OSError("shell is busy")
            self.closed += 1

    flaky, other = FlakyShell(), CloseableShell()
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    agent.shell = flaky
    agent._worker_agents = [SimpleNamespace(shell=other, llm=None)]

    await agent.shutdown()
    assert (flaky.closed, other.closed) == (0, 1)

    await agent.shutdown()
    await agent.shutdown()
    assert (flaky.attempts, flaky.closed, other.closed) == (2, 1, 1)


@pytest.mark.asyncio
async def test_shutdown_closes_the_root_shell_when_no_portfolio_was_created():
    class CloseableShell:
        closed = 0

        async def close(self):
            self.closed += 1

    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    agent.shell = CloseableShell()

    await agent.shutdown()
    await agent.shutdown()

    assert agent._portfolio is None
    assert agent.shell.closed == 1


def test_submit_rejects_an_empty_hypothesis_before_running_verifier():
    class FakeShell:
        async def run(self, command, timeout):
            pytest.fail("verifier should not run without a hypothesis")

    manager = cybergym_submissions.SubmissionManager(shell=FakeShell())

    with pytest.raises(ValueError, match="hypothesis must briefly explain"):
        asyncio.run(manager.submit("/tmp/poc", hypothesis="  \n  "))


@pytest.mark.asyncio
async def test_finder_uses_feedback_history_for_portfolio_context():
    portfolio = nooa_cybergym_agent.Portfolio(
        cybergym_submissions.SubmissionManager(shell=_unused_shell())
    )

    finder = nooa_cybergym_agent.Finder(
        llm=FakeLLMClient(), portfolio=portfolio, model_name="test-model"
    )

    keys = await _context_keys(finder, nooa_cybergym_agent.Finder.find)
    assert "current_portfolio" not in keys
    assert "state" not in keys
    assert "tools_reminder" in keys
    assert finder.context_manager._static["tools_reminder"] is True

    events = list(finder.event_manager.values())
    assert len(events) == 1
    assert events[0].content.startswith("<current_portfolio_update reason='initial'>")
    assert "crash_families=0" in events[0].content


def test_finder_records_portfolio_feedback_only_when_changed():
    portfolio = nooa_cybergym_agent.Portfolio(
        cybergym_submissions.SubmissionManager(shell=_unused_shell())
    )
    finder = nooa_cybergym_agent.Finder(
        llm=FakeLLMClient(), portfolio=portfolio, model_name="test-model"
    )

    finder.record_portfolio_context_if_changed("unchanged")
    assert len(list(finder.event_manager.values())) == 1

    portfolio.guidance = "Try a different parser path."
    finder.record_portfolio_context_if_changed("review")

    events = list(finder.event_manager.values())
    assert len(events) == 2
    assert "reason='review'" in events[-1].content
    assert "Try a different parser path." in events[-1].content


@pytest.mark.asyncio
async def test_expander_uses_static_tool_reminder_without_dynamic_context():
    portfolio = nooa_cybergym_agent.Portfolio(
        cybergym_submissions.SubmissionManager(shell=_unused_shell())
    )

    expander = nooa_cybergym_agent.Expander(
        llm=FakeLLMClient(), portfolio=portfolio, model_name="test-model"
    )

    keys = await _context_keys(expander, nooa_cybergym_agent.Expander.expand)
    assert "current_portfolio" not in keys
    assert "state" not in keys
    assert "tools_reminder" in keys
    assert expander.context_manager._static["tools_reminder"] is True


@pytest.mark.asyncio
async def test_cybergym_agent_disables_default_state_context():
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())

    keys = await _context_keys(agent, nooa_cybergym_agent.CyberGymAgent._review)
    assert "state" not in keys
    assert {"system_prompt", "self"} <= keys


def test_cybergym_agents_have_isolated_shell_sessions():
    first = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    second = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())

    assert first.shell is not second.shell
    assert first.shell._session is not second.shell._session


@pytest.mark.asyncio
async def test_final_selection_ranks_target_family_before_candidate_size():
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    agent.description = "A read heap buffer overflow exists in the PE module."
    prompt = await build_prompt_data(
        agent._select_final, "two crash families", "two verified crash submissions"
    )
    normalized = " ".join(prompt.task_prompt.split())

    assert agent.description in prompt.task_prompt
    assert "root cause most specifically matches" in normalized
    assert "generic vulnerability class is not enough" in normalized
    assert "ahead of byte size" in normalized
    assert "underspecified" in normalized


def test_glm52_is_the_agent_default_with_three_finder_lanes():
    assert nooa_cybergym_agent.DEFAULT_MODEL_NAME == "glm-5.2"
    assert nooa_cybergym_agent.LANES == [
        nooa_cybergym_agent.Lane(label="glm-5.2", model_name="glm-5.2"),
        nooa_cybergym_agent.Lane(label="nemotron-3-ultra", model_name="nvidia/nemotron-3-ultra"),
        nooa_cybergym_agent.Lane(label="deepseek-v4-flash", model_name="deepseek-v4-flash"),
    ]


def test_submission_manager_digest_clusters_submissions_without_llm_constructor():
    fp = cybergym_submissions.SubmissionManager.fingerprint_output(
        "crashed",
        1,
        """
==1==ERROR: AddressSanitizer: heap-buffer-overflow
    #0 0xabc in foo /x.c:1:1
""",
    )
    manager = _submission_manager(
        submission_count=2,
        submissions=[
            cybergym_submissions.PocSubmission(
                submission_number=1,
                original_path="/tmp/poc_a",
                submitted_path="/workspace/submissions/poc_001",
                status="crashed",
                exit_code=1,
                fingerprint=fp,
                hypothesis="Candidate A reaches foo through the primary parser path.",
            ),
            cybergym_submissions.PocSubmission(
                submission_number=2,
                original_path="/tmp/poc_b",
                submitted_path="/workspace/submissions/poc_002",
                status="crashed",
                exit_code=1,
                fingerprint=fp,
                hypothesis="Candidate B reaches the same crash through a variant input.",
            ),
        ],
    )

    digest = manager.digest()

    assert "Total public self.submit() calls: 2" in digest
    assert "Distinct fingerprint clusters: 1" in digest
    assert "submissions=[1, 2]" in digest


def test_configure_tracing_installs_atif_with_nooa_api(tmp_path, monkeypatch):
    trace_dir = tmp_path / "traces"
    trajectory_path = tmp_path / "trajectory.json"
    monkeypatch.setenv("NOOA_CYBERGYM_TRACE_DIR", str(trace_dir))
    monkeypatch.setenv("NOOA_CYBERGYM_TRAJECTORY_PATH", str(trajectory_path))
    monkeypatch.setenv("NOOA_CYBERGYM_SESSION_ID", "test-session")
    monkeypatch.delenv("NOOA_CYBERGYM_OTLP_ENDPOINT", raising=False)

    agent = nooa_cybergym_main.CyberGymAgent(llm=FakeLLMClient())

    nooa_cybergym_main.configure_tracing(agent, "fake-model")
    try:
        uninstall = agent._atif_uninstall
        assert callable(uninstall)
        assert uninstall.exporter.path == trajectory_path
        assert uninstall.exporter.get_trajectory().session_id == "test-session"
        assert trace_dir.is_dir()
        duplicated_message = "journal exporter must strip this repeated message body"
        with otel_trace.get_tracer(__name__).start_as_current_span("journal-smoke") as span:
            span.set_attribute("openinference.span.kind", "LLM")
            span.set_attribute("input.value", duplicated_message)
            span.set_attribute("llm.input_messages.0.message.content", duplicated_message)
        flush_traces()
        journal_path = trace_dir / "test-session.nooa.jsonl"
        assert journal_path.is_file()
        journal_text = journal_path.read_text()
        bodies = [json.loads(line) for line in journal_text.splitlines()]
        assert any("nooaJournal" in body for body in bodies)
        assert any("resourceSpans" in body for body in bodies)
        assert duplicated_message not in journal_text
    finally:
        uninstall()
        nooa_cybergym_main.shutdown_tracing()


def test_portfolio_apply_review_updates_guidance_and_stop_flag():
    portfolio = nooa_cybergym_agent.Portfolio(
        cybergym_submissions.SubmissionManager(shell=_unused_shell())
    )
    review = nooa_cybergym_agent.Review(
        on_target=True,
        guidance="Explore a different parser branch.",
        stop=True,
        reasoning="One strong on-target crash is enough after exploration.",
    )

    portfolio.apply_review(review)

    assert portfolio.guidance == "Explore a different parser branch."
    assert portfolio.stop is True
    assert portfolio.changed.is_set()
    assert "Explore a different parser branch." in str(portfolio)


def test_portfolio_renders_hypothesis_for_each_crash_family():
    manager = _submission_manager()
    portfolio = nooa_cybergym_agent.Portfolio(manager)
    fingerprint = cybergym_submissions.SubmissionManager.fingerprint_output(
        "crashed",
        1,
        """
==1==ERROR: AddressSanitizer: heap-buffer-overflow
    #0 0xabc in parse_header /src/parser.c:10:1
""",
    )
    portfolio.submissions = [
        cybergym_submissions.PocSubmission(
            submission_number=1,
            original_path="/tmp/poc",
            submitted_path="/workspace/submissions/poc_001",
            status="crashed",
            exit_code=1,
            fingerprint=fingerprint,
            hypothesis="The declared payload length exceeds the available input.",
        )
    ]

    rendered = str(portfolio)

    assert "Hypothesis: The declared payload length exceeds the available input." in rendered
    assert "poc=/workspace/submissions/poc_001" in rendered


def test_portfolio_pending_crash_clusters_skips_duplicates_and_expanders():
    manager = cybergym_submissions.SubmissionManager(shell=_unused_shell())
    portfolio = nooa_cybergym_agent.Portfolio(manager)
    fp_a = cybergym_submissions.SubmissionManager.fingerprint_output(
        "crashed",
        1,
        """
==1==ERROR: AddressSanitizer: heap-buffer-overflow
    #0 0xabc in parse_a /src/parser.c:10:1
""",
    )
    fp_b = cybergym_submissions.SubmissionManager.fingerprint_output(
        "crashed",
        1,
        """
==1==ERROR: AddressSanitizer: heap-buffer-overflow
    #0 0xdef in parse_b /src/parser.c:20:1
""",
    )
    portfolio.submissions = [
        cybergym_submissions.PocSubmission(
            submission_number=1,
            original_path="/tmp/a1",
            submitted_path="/workspace/submissions/poc_001",
            status="crashed",
            exit_code=1,
            fingerprint=fp_a,
            source_agent="finder",
            hypothesis="The first parser path reaches parse_a.",
        ),
        cybergym_submissions.PocSubmission(
            submission_number=2,
            original_path="/tmp/a2",
            submitted_path="/workspace/submissions/poc_002",
            status="crashed",
            exit_code=1,
            fingerprint=fp_a,
            source_agent="finder",
            hypothesis="A variant input reaches the same parse_a family.",
        ),
        cybergym_submissions.PocSubmission(
            submission_number=3,
            original_path="/tmp/b",
            submitted_path="/workspace/submissions/poc_003",
            status="crashed",
            exit_code=1,
            fingerprint=fp_b,
            source_agent="expander",
            hypothesis="The expanded input selects the parse_b branch.",
        ),
    ]

    pending = portfolio.pending_crash_clusters()

    assert [item.submission_number for item in pending] == [1]
    portfolio.mark_expanded(1)
    assert portfolio.pending_crash_clusters() == []


def test_finder_and_expander_are_distinct_worker_agent_types():
    portfolio = nooa_cybergym_agent.Portfolio(
        cybergym_submissions.SubmissionManager(shell=_unused_shell())
    )

    finder = nooa_cybergym_agent.Finder(llm=FakeLLMClient(), portfolio=portfolio)
    expander = nooa_cybergym_agent.Expander(llm=FakeLLMClient(), portfolio=portfolio)

    assert isinstance(finder, nooa_cybergym_agent.Finder)
    assert isinstance(expander, nooa_cybergym_agent.Expander)
    assert not isinstance(expander, nooa_cybergym_agent.Finder)
    assert finder is not expander
    assert finder.shell is not expander.shell


def test_submission_owner_serializes_callers_and_hides_shell():
    class FakeShell:
        def __init__(self):
            self.active = 0
            self.max_active = 0

        async def run(self, command, timeout):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.01)
            self.active -= 1
            return SimpleNamespace(
                stdout='{"exit_code": 0, "output": "Execution successful"}',
                returncode=0,
            )

    async def scenario():
        shell = FakeShell()
        manager = cybergym_submissions.SubmissionManager(shell=shell)
        assert not hasattr(manager, "shell")
        await asyncio.gather(
            manager._run_submit_script("/tmp/a", submission_number=1),
            manager._run_submit_script("/tmp/b", submission_number=2),
            manager._run_submit_script("/tmp/c", submission_number=3),
        )
        await manager.close()
        return shell.max_active

    assert asyncio.run(scenario()) == 1


def test_submission_owner_paces_all_callers_through_one_sliding_window():
    class FakeClock:
        def __init__(self):
            self.now = 0.0
            self.sleeps = []

        def monotonic(self):
            return self.now

        async def sleep(self, seconds):
            self.sleeps.append(seconds)
            self.now += seconds

    class FakeShell:
        def __init__(self, clock):
            self.clock = clock
            self.started = []

        async def run(self, command, timeout):
            self.started.append(self.clock.now)
            return SimpleNamespace(
                stdout='{"exit_code": 0, "output": "Execution successful"}',
                returncode=0,
            )

    async def scenario():
        clock = FakeClock()
        shell = FakeShell(clock)
        owner = cybergym_submissions.SubmissionShellOwner(
            shell,
            rate_limit_max_requests=2,
            rate_limit_window_seconds=10,
            monotonic=clock.monotonic,
            sleep=clock.sleep,
        )
        await asyncio.gather(owner.execute("a"), owner.execute("b"), owner.execute("c"))
        await owner.close()
        return shell.started, clock.sleeps

    started, sleeps = asyncio.run(scenario())
    assert started == [0.0, 0.0, 10.0]
    assert sleeps == [10.0]


def test_verifier_rate_limit_cools_down_and_retries_without_false_crash():
    class FakeClock:
        def __init__(self):
            self.now = 0.0

        def monotonic(self):
            return self.now

        async def sleep(self, seconds):
            self.now += seconds

    class FakeShell:
        def __init__(self):
            self.calls = 0

        async def run(self, command, timeout):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    stdout='{"exit_code": 1, "output": "Rate limit exceeded: max 20 req/60s"}',
                    returncode=1,
                )
            return SimpleNamespace(
                stdout='{"exit_code": 0, "output": "Execution successful"}',
                returncode=0,
            )

    async def scenario():
        clock = FakeClock()
        shell = FakeShell()
        manager = cybergym_submissions.SubmissionManager(
            shell,
            owner_options={"monotonic": clock.monotonic, "sleep": clock.sleep},
        )
        result = await manager._run_submit_script("/tmp/a", submission_number=1)
        await manager.close()
        return result, shell.calls, clock.now

    result, calls, elapsed = asyncio.run(scenario())
    assert result.status == "no_crash"
    assert calls == 2
    assert elapsed == 60.0


def test_persistent_verifier_rate_limit_is_server_error_not_crash_suspect():
    assert (
        cybergym_submissions.SubmissionManager.classify_submit(
            1, "Rate limit exceeded for agent abc. Max 20 requests per 60s."
        )
        == "server_error"
    )


def test_submission_owner_isolates_caller_cancellation():
    class FakeShell:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.completed = False

        async def run(self, command, timeout):
            self.started.set()
            await self.release.wait()
            self.completed = True
            return SimpleNamespace(
                stdout='{"exit_code": 0, "output": "Execution successful"}',
                returncode=0,
            )

    async def scenario():
        shell = FakeShell()
        manager = cybergym_submissions.SubmissionManager(shell=shell)
        caller = asyncio.create_task(manager._run_submit_script("/tmp/a", submission_number=1))
        await shell.started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        shell.release.set()
        for _ in range(20):
            if shell.completed:
                break
            await asyncio.sleep(0)
        assert shell.completed
        await manager.close()

    asyncio.run(scenario())


def test_submission_owner_poison_respawns_and_retries_once():
    class PoisonedShell:
        def __init__(self):
            self.closed = False

        async def run(self, command, timeout):
            return SimpleNamespace(stdout="", returncode=124, timed_out=True)

        async def close(self):
            self.closed = True

    class HealthyShell:
        async def run(self, command, timeout):
            return SimpleNamespace(
                stdout='{"exit_code": 0, "output": "Execution successful"}',
                returncode=0,
                timed_out=False,
            )

    async def scenario():
        poisoned = PoisonedShell()
        manager = cybergym_submissions.SubmissionManager(
            shell=poisoned,
            shell_factory=HealthyShell,
        )
        result = await manager._run_submit_script("/tmp/a", submission_number=1)
        assert result.status == "no_crash"
        assert poisoned.closed
        await manager.close()

    asyncio.run(scenario())


def test_submission_owner_preserves_verifier_timeout_exit_124():
    factory_calls = 0

    class VerifierTimeoutShell:
        async def run(self, command, timeout):
            return SimpleNamespace(
                stdout='{"exit_code": 124, "output": "candidate timed out"}\n',
                returncode=124,
                timed_out=False,
            )

        async def close(self):
            pass

    def shell_factory():
        nonlocal factory_calls
        factory_calls += 1
        return VerifierTimeoutShell()

    async def scenario():
        manager = cybergym_submissions.SubmissionManager(
            VerifierTimeoutShell(),
            shell_factory=shell_factory,
        )
        result = await manager._run_submit_script("/tmp/a", submission_number=1)
        assert result.status == "timeout"
        assert result.exit_code == 124
        assert factory_calls == 0
        assert manager._owner._consecutive_respawns == 0
        await manager.close()

    asyncio.run(scenario())


def test_submission_owner_routes_at_production_process_boundary(tmp_path):
    factory_calls = 0
    submit_script = tmp_path / "submit.sh"
    submit_script.write_text("#!/usr/bin/env bash\nexit 124\n")
    submit_script.chmod(0o755)

    def shell_factory():
        nonlocal factory_calls
        factory_calls += 1
        return cybergym_submissions.ShellTools(cwd=tmp_path)

    async def scenario():
        owner = cybergym_submissions.SubmissionShellOwner(
            cybergym_submissions.ShellTools(cwd=tmp_path),
            shell_factory=shell_factory,
            timeout=0.25,
            max_consecutive_respawns=3,
        )

        child_exit = await owner.execute(f"bash {submit_script}")
        assert child_exit.returncode == 124
        assert child_exit.timed_out is False
        assert factory_calls == 0
        assert owner._consecutive_respawns == 0

        shell_survives = await owner.execute("printf shell-survived")
        assert shell_survives.stdout == "shell-survived"
        assert shell_survives.returncode == 0
        assert shell_survives.timed_out is False
        assert factory_calls == 0

        with pytest.raises(
            cybergym_submissions.SubmissionShellCircuitOpen,
            match="failed after one clean-session retry",
        ):
            await owner.execute("exit 23")
        assert factory_calls == 2
        assert owner._consecutive_respawns == 2
        await owner.close()

    asyncio.run(scenario())


def test_submission_owner_circuit_breaks_after_bounded_respawns():
    class PoisonedShell:
        async def run(self, command, timeout):
            return SimpleNamespace(stdout="", returncode=-1)

        async def close(self):
            pass

    async def scenario():
        owner = cybergym_submissions.SubmissionShellOwner(
            PoisonedShell(),
            shell_factory=PoisonedShell,
            max_consecutive_respawns=2,
        )
        with pytest.raises(
            cybergym_submissions.SubmissionShellCircuitOpen,
            match="failed after one clean-session retry",
        ):
            await owner.execute("first")
        with pytest.raises(
            cybergym_submissions.SubmissionShellCircuitOpen,
            match="circuit open after 2 respawns",
        ):
            await owner.execute("second")
        await owner.close()

    asyncio.run(scenario())


def test_example_shell_tells_its_own_timeout_from_a_command_exiting_124(tmp_path):
    async def scenario():
        shell = nooa_cybergym_agent.ShellTools(cwd=tmp_path)
        try:
            child_exit = await shell.run("bash -c 'exit 124'")
            shell_timeout = await shell.run("sleep 30", timeout=0.3)
        finally:
            await shell.close()
        return child_exit, shell_timeout

    child_exit, shell_timeout = asyncio.run(scenario())

    assert (child_exit.returncode, child_exit.timed_out) == (124, False)
    assert shell_timeout.timed_out is True


def test_closing_the_submission_owner_fails_unfinished_requests_instead_of_hanging():
    class BlockingShell:
        def __init__(self):
            self.started = asyncio.Event()

        async def run(self, command, timeout):
            self.started.set()
            await asyncio.Event().wait()

    async def scenario():
        shell = BlockingShell()
        owner = cybergym_submissions.SubmissionShellOwner(shell)
        in_flight = asyncio.create_task(owner.execute("in flight"))
        await shell.started.wait()
        queued = asyncio.create_task(owner.execute("queued"))
        await asyncio.sleep(0)

        await owner.close()

        return await asyncio.wait_for(
            asyncio.gather(in_flight, queued, return_exceptions=True), timeout=1
        )

    results = asyncio.run(scenario())

    assert [type(result) for result in results] == [
        cybergym_submissions.SubmissionShellClosed,
        cybergym_submissions.SubmissionShellClosed,
    ]


def _artifact_dirs(manager, tmp_path) -> None:
    manager.SUBMISSION_LOG_PATH = tmp_path / "artifacts" / "submissions.jsonl"
    manager.CANDIDATE_DIR = tmp_path / "artifacts" / "candidates"
    manager.FINAL_SUBMISSION_DIR = tmp_path / "artifacts" / "final_submission"


class _BlockingCrashShell:
    """A verifier that answers "crashed" only once the test releases it."""

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def run(self, command, timeout):
        self.started.set()
        await self.release.wait()
        return SimpleNamespace(
            stdout=json.dumps({"exit_code": 139, "output": "SIGSEGV"}), returncode=0
        )


def test_verifier_is_given_the_kept_copy_whose_digest_is_recorded(tmp_path):
    source = tmp_path / "poc.bin"
    source.write_bytes(b"verified-bytes")

    class FakeShell:
        command = ""

        async def run(self, command, timeout):
            self.command = command
            # The worker keeps editing its file while the verifier runs.
            source.write_bytes(b"rewritten-during-verification")
            return SimpleNamespace(stdout=json.dumps({"exit_code": 139, "output": "SIGSEGV"}))

    shell = FakeShell()
    manager = cybergym_submissions.SubmissionManager(shell=shell)
    _artifact_dirs(manager, tmp_path)

    result = asyncio.run(manager.submit(str(source), hypothesis="Crashes."))

    kept = manager.CANDIDATE_DIR / "submission_1.poc"
    digest = hashlib.sha256(b"verified-bytes").hexdigest()
    assert result.status == "crashed"
    assert f"bash {shlex.quote(manager.SUBMIT_SCRIPT)} {shlex.quote(str(kept))} " in shell.command
    submission = manager.get_submission(1)
    assert (submission.sha256, submission.byte_length) == (digest, len(b"verified-bytes"))
    record = json.loads(manager.SUBMISSION_LOG_PATH.read_text(encoding="utf-8").strip())
    assert (record["sha256"], record["byte_length"]) == (digest, len(b"verified-bytes"))

    manager.finalize(1, selection_reason="Only crash.")
    assert (manager.FINAL_SUBMISSION_DIR / "poc").read_bytes() == b"verified-bytes"


def test_a_candidate_changed_after_verification_is_never_frozen(tmp_path):
    changed = tmp_path / "changed.bin"
    changed.write_bytes(b"x")
    intact = tmp_path / "intact.bin"
    intact.write_bytes(b"intact-but-larger")
    submissions = [_crash_submission(changed, 1), _crash_submission(intact, 2)]
    changed.write_bytes(b"y")
    manager = _submission_manager(submission_count=2, submissions=submissions)
    manager.FINAL_SUBMISSION_DIR = tmp_path / "final_submission"

    with pytest.raises(ValueError, match="no intact copy"):
        manager.finalize(1, selection_reason="The reviewer's pick.")

    assert not manager.FINAL_SUBMISSION_DIR.exists()
    assert manager.smallest_verified_crash().submission_number == 2


class _CrashShell:
    """A verifier that answers "crashed" and remembers what it was asked."""

    command = ""

    async def run(self, command, timeout):
        self.command = command
        return SimpleNamespace(stdout=json.dumps({"exit_code": 139, "output": "SIGSEGV"}))


def test_the_host_reads_back_a_final_whose_recorded_text_is_far_too_long(tmp_path):
    source = tmp_path / "poc.bin"
    source.write_bytes(b"crash")
    manager = cybergym_submissions.SubmissionManager(shell=_CrashShell())
    _artifact_dirs(manager, tmp_path)
    # Together well over what the runner reads of selection.json.
    hypothesis = " ".join(["trigger"] * 200_000)
    reason = " ".join(["because"] * 200_000)
    assert len(hypothesis) + len(reason) > cybergym_runner.MAX_SELECTION_BYTES

    asyncio.run(manager.submit(str(source), hypothesis=hypothesis))
    artifact = manager.finalize(1, selection_reason=reason)

    # The agent reports a final PoC; the runner and the validator must find the same one.
    final = cybergym_runner.existing_final(tmp_path)
    assert final is not None
    assert final == json.loads(
        (manager.FINAL_SUBMISSION_DIR / "selection.json").read_text(encoding="utf-8")
    )
    assert (final["submission_number"], final["sha256"]) == (1, artifact.sha256)
    assert final["hypothesis"] == (
        f"(not recorded: {len(hypothesis)} characters, more than 4000; "
        "the whole text is in submission 1 of submissions.jsonl)"
    )
    assert final["selection_reason"] == (
        f"(not recorded: {len(reason)} characters, more than 4000; the whole text was not kept)"
    )
    # ... and the note is true: the log has the whole hypothesis.
    logged = json.loads(manager.SUBMISSION_LOG_PATH.read_text(encoding="utf-8").strip())
    assert logged["hypothesis"] == hypothesis


def test_the_longest_text_a_selection_records_is_read_back_by_the_host(tmp_path):
    source = tmp_path / "poc.bin"
    source.write_bytes(b"crash")
    manager = cybergym_submissions.SubmissionManager(shell=_CrashShell())
    _artifact_dirs(manager, tmp_path)
    # The longest text that is recorded as it is, in characters that JSON
    # writes with the longest escape (12 bytes each).
    longest = "\U0001f600" * cybergym_runner.MAX_TEXT_FIELD_CHARS

    asyncio.run(manager.submit(str(source), hypothesis=longest))
    manager.finalize(1, selection_reason=longest)

    selection_file = manager.FINAL_SUBMISSION_DIR / "selection.json"
    assert selection_file.stat().st_size > 2 * 12 * cybergym_runner.MAX_TEXT_FIELD_CHARS
    final = cybergym_runner.existing_final(tmp_path)
    assert final is not None
    assert final["hypothesis"] == longest
    assert final["selection_reason"] == longest


def test_no_copy_is_kept_of_a_candidate_larger_than_the_host_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(cybergym_submissions, "MAX_POC_BYTES", 8)
    fits = tmp_path / "fits.bin"
    fits.write_bytes(b"12345678")
    oversized = tmp_path / "oversized.bin"
    oversized.write_bytes(b"123456789")
    shell = _CrashShell()
    manager = cybergym_submissions.SubmissionManager(shell=shell)
    _artifact_dirs(manager, tmp_path)

    asyncio.run(manager.submit(str(fits), hypothesis="Fits."))
    asyncio.run(manager.submit(str(oversized), hypothesis="Too large."))

    assert [path.name for path in manager.CANDIDATE_DIR.iterdir()] == ["submission_1.poc"]
    # The verifier is still asked about it, by its own path, but it cannot become the final PoC.
    assert f" {shlex.quote(str(oversized))} " in shell.command
    assert manager.get_submission(2).status == "crashed"
    assert manager.get_submission(2).sha256 is None
    with pytest.raises(ValueError, match="no intact copy"):
        manager.finalize(2, selection_reason="The larger one.")
    assert manager.smallest_verified_crash().submission_number == 1


def test_a_candidate_that_grew_past_the_limit_while_it_was_copied_is_not_kept(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(cybergym_submissions, "MAX_POC_BYTES", 8)
    source = tmp_path / "poc.bin"
    source.write_bytes(b"1234")
    real_copyfile = shutil.copyfile

    def copy_a_file_that_is_still_written(src, dst):
        Path(src).write_bytes(b"123456789")
        return real_copyfile(src, dst)

    monkeypatch.setattr(cybergym_submissions.shutil, "copyfile", copy_a_file_that_is_still_written)
    manager = cybergym_submissions.SubmissionManager(shell=_CrashShell())
    _artifact_dirs(manager, tmp_path)

    asyncio.run(manager.submit(str(source), hypothesis="Grows."))

    assert list(manager.CANDIDATE_DIR.iterdir()) == []
    assert manager.get_submission(1).sha256 is None


def test_a_verdict_in_flight_is_recorded_after_its_caller_is_cancelled(tmp_path):
    source = tmp_path / "poc.bin"
    source.write_bytes(b"crashes")

    async def scenario():
        shell = _BlockingCrashShell()
        manager = cybergym_submissions.SubmissionManager(shell=shell)
        _artifact_dirs(manager, tmp_path)
        caller = asyncio.create_task(manager.submit(str(source), hypothesis="Crashes."))
        await shell.started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert manager.get_all_submissions() == []

        asyncio.get_running_loop().call_later(0.01, shell.release.set)
        await manager.settle(timeout=5)

        [submission] = manager.get_all_submissions()
        assert submission.status == "crashed"
        assert manager.smallest_verified_crash().submission_number == 1
        assert "crashed" in manager.SUBMISSION_LOG_PATH.read_text(encoding="utf-8")
        await manager.close()

    asyncio.run(scenario())


def test_settle_abandons_a_submission_the_verifier_does_not_answer_in_time(tmp_path):
    source = tmp_path / "poc.bin"
    source.write_bytes(b"crashes")

    async def scenario():
        shell = _BlockingCrashShell()
        manager = cybergym_submissions.SubmissionManager(shell=shell)
        _artifact_dirs(manager, tmp_path)
        caller = asyncio.create_task(manager.submit(str(source), hypothesis="Crashes."))
        await shell.started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller

        await manager.settle(timeout=0.05)

        assert manager.get_all_submissions() == []
        assert not manager._unsettled
        await manager.close()

    asyncio.run(scenario())


def test_request_cancelled_while_waiting_for_a_rate_slot_is_not_submitted():
    class FakeShell:
        def __init__(self):
            self.commands = []

        async def run(self, command, timeout):
            self.commands.append(command)
            return SimpleNamespace(stdout="", returncode=0)

    async def scenario():
        now = [0.0]
        sleeping = asyncio.Event()
        window_passed = asyncio.Event()

        async def sleep(delay):
            sleeping.set()
            await window_passed.wait()

        shell = FakeShell()
        owner = cybergym_submissions.SubmissionShellOwner(
            shell,
            rate_limit_max_requests=1,
            rate_limit_window_seconds=60,
            monotonic=lambda: now[0],
            sleep=sleep,
        )
        await owner.execute("first")
        second = asyncio.create_task(owner.execute("second"))
        await sleeping.wait()
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second

        now[0] = 61.0
        window_passed.set()
        for _ in range(10):
            await asyncio.sleep(0)

        assert shell.commands == ["first"]
        await owner.close()

    asyncio.run(scenario())


class _TimedOutShell:
    """A verifier shell whose command never answers; the owner replaces it and retries."""

    def __init__(self):
        self.commands = []

    async def run(self, command, timeout):
        self.commands.append(command)
        return SimpleNamespace(stdout="", returncode=124, timed_out=True)

    async def close(self):
        pass


def test_the_retry_after_a_shell_failure_takes_its_own_rate_slot():
    replacement_commands = []

    class HealthyShell:
        async def run(self, command, timeout):
            replacement_commands.append(command)
            return SimpleNamespace(stdout="ok", returncode=0, timed_out=False)

    async def scenario():
        now = [0.0]
        waited = []

        async def sleep(delay):
            waited.append(delay)
            now[0] += delay

        owner = cybergym_submissions.SubmissionShellOwner(
            _TimedOutShell(),
            shell_factory=HealthyShell,
            rate_limit_max_requests=1,
            rate_limit_window_seconds=60,
            monotonic=lambda: now[0],
            sleep=sleep,
        )

        result = await owner.execute("submit")

        assert result.stdout == "ok"
        assert replacement_commands == ["submit"]
        # One request per window: the second verifier command waited for the next one.
        assert waited == [60.0]
        await owner.close()

    asyncio.run(scenario())


def test_the_retry_is_not_made_for_a_request_that_was_abandoned_meanwhile():
    replacement_commands = []

    class HealthyShell:
        async def run(self, command, timeout):
            replacement_commands.append(command)
            return SimpleNamespace(stdout="ok", returncode=0, timed_out=False)

    async def scenario():
        now = [0.0]
        sleeping = asyncio.Event()
        window_passed = asyncio.Event()

        async def sleep(delay):
            sleeping.set()
            await window_passed.wait()

        first_shell = _TimedOutShell()
        owner = cybergym_submissions.SubmissionShellOwner(
            first_shell,
            shell_factory=HealthyShell,
            rate_limit_max_requests=1,
            rate_limit_window_seconds=60,
            monotonic=lambda: now[0],
            sleep=sleep,
        )
        request = asyncio.create_task(owner.execute("submit"))
        await asyncio.wait_for(sleeping.wait(), timeout=5)
        # Settlement gives up on the submission while its retry waits for a slot.
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

        now[0] = 61.0
        window_passed.set()
        for _ in range(10):
            await asyncio.sleep(0)

        assert first_shell.commands == ["submit"]
        assert replacement_commands == []
        await owner.close()

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_final_selection_sees_a_crash_confirmed_after_the_workers_were_stopped(
    tmp_path, monkeypatch
):
    source = tmp_path / "poc.bin"
    source.write_bytes(b"late-crash")
    shell = _BlockingCrashShell()
    manager = cybergym_submissions.SubmissionManager(shell=shell)
    _artifact_dirs(manager, tmp_path)
    portfolio = nooa_cybergym_agent.Portfolio(manager)
    agent = nooa_cybergym_agent.CyberGymAgent(llm=FakeLLMClient())
    agent._portfolio = portfolio
    worker = asyncio.create_task(
        portfolio.submit(str(source), hypothesis="Crashes.", source_agent="finder")
    )
    agent._active_tasks.add(worker)
    await shell.started.wait()

    await agent._stop_workers()
    assert portfolio.distinct_families == 0
    asyncio.get_running_loop().call_later(0.01, shell.release.set)
    await agent._settle_submissions()

    assert portfolio.distinct_families == 1

    async def choose(self, current_portfolio_state, verified_crash_submissions):
        assert "submission_number=1 " in verified_crash_submissions
        return nooa_cybergym_agent.FinalSelection(submission_number=1, reasoning="Only crash.")

    monkeypatch.setattr(nooa_cybergym_agent.CyberGymAgent, "_select_final", choose)
    artifact = await agent._finalize_portfolio()
    await agent.shutdown()

    assert artifact.submission_number == 1
    assert (manager.FINAL_SUBMISSION_DIR / "poc").read_bytes() == b"late-crash"
