# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""--sandbox drop: the agent's uid must not belong to an existing host account.

Under ``--sandbox drop`` the agent runs as a per-run uid derived from a hash of
the run name. On a host whose directory service has accounts in that range, the
derived id could be a real person's uid, so model-written code could read and
write that person's files. ``uid_sandbox.derive_uid`` now skips every id that is
a host uid or gid; an explicit ``--agent-uid`` is kept but warned about.

The host's name service is replaced by fakes, so these tests need no root and
give the same result on every machine.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXAMPLE_DIR))

import run_multi  # noqa: E402
import run_solver  # noqa: E402
import uid_sandbox  # noqa: E402

BASE = 40000
COUNT = 20000
RUN = "20261213_120000_ls20_memory"


def _hash_start(run_name: str, base: int = BASE, count: int = COUNT) -> int:
    """The id the run name hashes to (the only id the old code ever used)."""
    return base + int(hashlib.sha1(run_name.encode()).hexdigest(), 16) % count


@pytest.fixture
def host(monkeypatch):
    """A fake name service: put ids in ``users`` / ``groups`` to make them taken."""
    grp = pytest.importorskip("grp")  # POSIX-only modules: import at the point of use
    pwd = pytest.importorskip("pwd")
    users: set[int] = set()
    groups: set[int] = set()

    def getpwuid(uid):
        if uid not in users:
            raise KeyError(f"getpwuid(): uid not found: {uid}")
        return SimpleNamespace(pw_name=f"person{uid}")

    def getgrgid(gid):
        if gid not in groups:
            raise KeyError(f"getgrgid(): gid not found: {gid}")
        return SimpleNamespace(gr_name=f"team{gid}")

    monkeypatch.setattr(pwd, "getpwuid", getpwuid)
    monkeypatch.setattr(grp, "getgrgid", getgrgid)
    return SimpleNamespace(users=users, groups=groups)


def test_free_id_is_the_hashed_id(host):
    assert uid_sandbox.derive_uid(RUN, BASE, COUNT) == _hash_start(RUN)


def test_taken_uid_moves_to_next_id(host):
    start = _hash_start(RUN)
    host.users.add(start)
    assert uid_sandbox.derive_uid(RUN, BASE, COUNT) == start + 1


def test_taken_gid_alone_also_moves(host):
    # The agent runs with gid == uid, so an id that is only a group is taken too.
    start = _hash_start(RUN)
    host.groups.add(start)
    assert uid_sandbox.derive_uid(RUN, BASE, COUNT) == start + 1


def test_taken_run_of_ids_moves_past_all_of_them(host):
    start = _hash_start(RUN)
    host.users.update(range(start, start + 50))
    host.groups.add(start + 50)
    assert uid_sandbox.derive_uid(RUN, BASE, COUNT) == start + 51


def test_search_wraps_round_to_the_start_of_the_range(host):
    base, count = 100, 8
    top = base + count - 1
    # A run name that hashes to the top id of the range.
    name = next(f"run{i}" for i in range(1000) if _hash_start(f"run{i}", base, count) == top)
    host.users.add(top)
    assert uid_sandbox.derive_uid(name, base, count) == base


def test_choice_is_deterministic(host):
    host.users.update(range(BASE, BASE + COUNT, 2))  # every second id taken
    first = uid_sandbox.derive_uid(RUN, BASE, COUNT)
    assert first == uid_sandbox.derive_uid(RUN, BASE, COUNT)
    assert first not in host.users


def test_exhausted_range_raises_and_names_agent_uid(host):
    base, count = 500, 16
    host.users.update(range(base, base + count, 2))
    host.groups.update(range(base + 1, base + count, 2))
    with pytest.raises(uid_sandbox.NoFreeUidError) as info:
        uid_sandbox.derive_uid(RUN, base, count)
    message = str(info.value)
    assert "--agent-uid" in message
    assert "500..515" in message


def test_id_owner_names_user_and_group(host):
    host.users.add(41000)
    host.groups.add(41000)
    assert uid_sandbox.id_owner(41000) == "user 'person41000', group 'team41000'"
    assert uid_sandbox.id_owner(41001) is None


def test_id_lookup_is_posix_only(monkeypatch):
    import nooa._platform

    monkeypatch.setattr(nooa._platform, "is_native_windows", lambda: True)
    with pytest.raises(nooa._platform.PosixOnlyFeatureError, match="--sandbox drop"):
        uid_sandbox.id_owner(41000)
    with pytest.raises(nooa._platform.PosixOnlyFeatureError, match="--sandbox drop"):
        uid_sandbox.derive_uid(RUN, BASE, COUNT)


# --------------------------------------------------------------------------- #
# run_solver: derived vs explicit --agent-uid
# --------------------------------------------------------------------------- #
def _args(**over) -> argparse.Namespace:
    values = {"agent_uid": 0, "agent_uid_base": BASE, "agent_uid_count": COUNT}
    values.update(over)
    return argparse.Namespace(**values)


def test_run_solver_derives_a_free_uid(host):
    start = _hash_start(RUN)
    host.users.add(start)
    assert run_solver._agent_uid(_args(), RUN) == start + 1


def test_run_solver_uses_the_configured_range(host):
    uid = run_solver._agent_uid(_args(agent_uid_base=70000, agent_uid_count=100), RUN)
    assert 70000 <= uid < 70100


def test_run_solver_explicit_taken_uid_warns_and_is_kept(host, capsys):
    host.users.add(41234)
    assert run_solver._agent_uid(_args(agent_uid=41234), RUN) == 41234
    err = capsys.readouterr().err
    assert err.count("warning") == 1
    assert "41234" in err and "person41234" in err


def test_run_solver_explicit_free_uid_is_silent(host, capsys):
    assert run_solver._agent_uid(_args(agent_uid=41234), RUN) == 41234
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--agent-uid-base", "0"], "must be at least 1"),
        (["--agent-uid-count", "0"], "must be at least 1"),
        (["--agent-uid-base", "4294967290", "--agent-uid-count", "10"], "at most 4294967294"),
    ],
)
def test_run_solver_rejects_a_bad_range(monkeypatch, capsys, flags, message):
    argv = ["run_solver.py", "--game", "ls20", "--variant", "memory", *flags]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as info:
        run_solver.parse_args()
    assert info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("uid", ["-1", "-2", "4294967295", "4294967296"])
def test_run_solver_rejects_an_explicit_uid_out_of_bounds(monkeypatch, capsys, uid):
    argv = ["run_solver.py", "--game", "ls20", "--variant", "memory", "--agent-uid", uid]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as info:
        run_solver.parse_args()
    assert info.value.code == 2
    assert (
        "--agent-uid must be 0 (derive a uid) or between 1 and 4294967294"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("uid", [0, 1, 41234, 4294967294])
def test_run_solver_accepts_an_explicit_uid_in_bounds(monkeypatch, uid):
    argv = ["run_solver.py", "--game", "ls20", "--variant", "memory", "--agent-uid", str(uid)]
    monkeypatch.setattr(sys, "argv", argv)
    assert run_solver.parse_args().agent_uid == uid


def test_run_solver_range_defaults_match_the_old_range(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_solver.py", "--game", "ls20", "--variant", "memory"])
    args = run_solver.parse_args()
    assert (args.agent_uid_base, args.agent_uid_count) == (BASE, COUNT)


def test_run_solver_full_range_stops_before_making_run_files(host, monkeypatch, capsys, tmp_path):
    host.users.add(70000)
    results, tmp = tmp_path / "results", tmp_path / "tmp"
    tmp.mkdir()
    argv = ["run_solver.py", "--game", "ls20", "--variant", "memory"]
    argv += ["--results-root", str(results), "--agent-uid-base", "70000", "--agent-uid-count", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(run_solver, "_set_parent_death_signal", lambda: None)
    monkeypatch.setattr(run_solver, "_load_dotenv", lambda: None)
    monkeypatch.setattr(run_solver.tempfile, "gettempdir", lambda: str(tmp))
    monkeypatch.setattr(uid_sandbox, "available", lambda: (True, "test"))

    def no_child(*_args, **_kwargs):
        raise AssertionError("no process may start")

    monkeypatch.setattr(run_solver.subprocess, "Popen", no_child)

    assert run_solver.main() == 3
    assert "no free agent uid in 70000..70000" in capsys.readouterr().err
    assert not results.exists()
    assert list(tmp.iterdir()) == []


# --------------------------------------------------------------------------- #
# run_multi: the range reaches every game
# --------------------------------------------------------------------------- #
def _cfg(tmp_path: Path, yaml_text: str) -> dict:
    path = tmp_path / "fleet.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    cli = argparse.Namespace(games=None, variants=None, seeded=False, no_tui=False)
    return run_multi.load_config(str(path), cli)


def test_run_multi_defaults_keep_the_old_range(tmp_path):
    cfg = _cfg(tmp_path, "games: [ls20]\n")
    assert (cfg["agent_uid_base"], cfg["agent_uid_count"]) == (BASE, COUNT)


def test_run_multi_forwards_the_range_to_each_game(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, "games: [ls20]\nagent_uid_base: 70000\nagent_uid_count: 500\n")
    monkeypatch.setattr(run_multi, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(run_multi.time, "sleep", lambda _seconds: None)
    started: list[list[str]] = []

    class FakeProc:
        def __init__(self, cmd, **_kwargs):
            started.append(cmd)

        def wait(self):
            return 0

    runner = run_multi.MultiRunner(cfg)
    monkeypatch.setattr(run_multi.subprocess, "Popen", FakeProc)
    runner._run_one("ls20", "memory", run_multi.threading.Semaphore(1))

    (cmd,) = started
    assert cmd[cmd.index("--agent-uid-base") + 1] == "70000"
    assert cmd[cmd.index("--agent-uid-count") + 1] == "500"
