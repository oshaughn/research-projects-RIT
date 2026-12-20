"""Tests for the backend-agnostic PersistentResidentEngine protocol."""
from __future__ import annotations

import glob
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import pytest  # noqa: F401
except ImportError:
    pytest = None

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
RIFT_RUN = os.path.join(CODE, "bin", "rift-run")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import fake_engine  # noqa: E402
from RIFT.ledger import backends, controller, inproc, spool  # noqa: E402
from RIFT.ledger import resident as resident_mod  # noqa: E402

SCHEMA_KEYS = {
    "v", "s", "i", "lease_row", "status", "lnL", "sigma", "effsamp",
    "ntotal", "key_seed", "point", "t_pre", "t_int", "t_like",
}


def _env(extra=None):
    env = dict(os.environ)
    pp = [CODE]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    if extra:
        env.update(extra)
    return env


def _base_cmd(run_dir, extra=()):
    box = fake_engine.BOX
    return [
        sys.executable, "-B", RIFT_RUN,
        "--run-dir", str(run_dir),
        "--resident-backend", "fake",
        "--mc-range", json.dumps(box["mc_range"]),
        "--eta-range", json.dumps(box["eta_range"]),
        "--chi-max", str(box["chi_max"]),
        "--set", "seed=7",
        "--set", "learn_per_stream=250",
        "--set", "frozen_per_stream=250",
        "--set", "target_n_eff=500",
    ] + list(extra)


def _run_bounded(*args, **kwargs):
    kwargs.setdefault("timeout", 240)
    return subprocess.run(*args, **kwargs)


def _lease_worker_pids(run_dir):
    pids = {}
    for path in sorted(glob.glob(os.path.join(str(run_dir), "logs", "lease-*.log"))):
        text = open(path, encoding="utf-8", errors="replace").read()
        m = re.search(r"\[ledger resident\] pid=(\d+)", text)
        if m:
            pids[os.path.basename(path)] = int(m.group(1))
    return pids


def _assert_certified_known_answer(run_dir):
    cert = json.load(open(os.path.join(str(run_dir), "certificate.json"), encoding="utf-8"))
    est = cert["estimate"]
    assert cert["certified"] and cert["open_indices"] == 0
    assert abs(est["lnZ"]) < 4 * est["lnZ_err"]
    mc = est["params"]["mc"]
    assert abs(mc["mean"] - fake_engine.MU[0]) < 4 * mc["se_mean"]
    v = _run_bounded(
        [sys.executable, "-B", RIFT_RUN, "verify", "--run-dir", str(run_dir)],
        env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert v.returncode == 0, v.stdout + v.stderr


def _pid_state(pid):
    """One-letter process state ('R', 'S', 'Z', ...), or None if there is no such process."""
    try:
        with open("/proc/%d/stat" % pid, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        return text[text.rindex(")") + 2:].split()[0]      # comm may hold spaces or ')'
    except (OSError, ValueError, IndexError):
        pass
    if os.path.isdir("/proc/self"):                          # Linux, and the pid is gone
        return None
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return out[:1] or None


def _pid_alive(pid):
    """True if `pid` runs.  A zombie counts as dead: the signal-0 probe succeeds for one, and
    in a container without an init process a killed grandchild stays a zombie for good."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return _pid_state(pid) not in (None, "Z")


def _pid_forensics(pid):
    """What is known about `pid`: its /proc stat fields (state, ppid, pgrp, session) and
    command line on Linux, else the ps line."""
    try:
        with open("/proc/%d/stat" % pid, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        f = text[text.rindex(")") + 2:].split()
        with open("/proc/%d/cmdline" % pid, "rb") as fh:
            args = fh.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        return "pid %d state=%s ppid=%s pgrp=%s session=%s args=%r" % (pid, f[0], f[1], f[2], f[3], args[:300])
    except (OSError, ValueError, IndexError):
        out = subprocess.run(["ps", "-o", "pid=,ppid=,pgid=,stat=,args=", "-p", str(pid)],
                             capture_output=True, text=True).stdout.strip()
        return out or "pid %d: no such process" % pid


def _survivors(pids, timeout=5.0):
    """PIDs still running (by _pid_alive) after polling up to `timeout` seconds.  A killed
    process the caller did not wait for (a grandchild: the worker under a /bin/sh that does
    not exec its command) is still exiting when the supervisor returns; a survivor of
    SIGKILL is not dead after seconds."""
    deadline = time.monotonic() + timeout
    live = [p for p in pids if _pid_alive(p)]
    while live and time.monotonic() < deadline:
        time.sleep(0.02)
        live = [p for p in live if _pid_alive(p)]
    return live


def test_pid_alive_treats_zombie_as_dead():
    """Protects: the liveness oracle of the escalation and orphan-reaping tests calls a killed
    process dead even while it is an unreaped zombie (a container with no init reaps none).
    Oracle: a child killed by SIGKILL and not yet waited on is a zombie, which the signal-0
    probe alone reports alive; after wait() it is gone."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert _pid_alive(child.pid)
        os.kill(child.pid, signal.SIGKILL)
        deadline = time.monotonic() + 10.0
        while _pid_state(child.pid) != "Z" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _pid_state(child.pid) == "Z", "killed, unwaited child should be a zombie"
        os.kill(child.pid, 0)                     # the signal-0 probe still succeeds
        assert not _pid_alive(child.pid)
    finally:
        child.kill()
        child.wait()
    assert not _pid_alive(child.pid)


def test_multi_lease_pid_reuse_inproc(tmp_path):
    """(1a) Same persistent worker PID executes >=3 leases in inproc, certifies, and passes verify + replay."""
    run_dir = tmp_path / "inproc_reuse"
    out = _run_bounded(_base_cmd(run_dir), env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert out.returncode == 0, out.stdout + out.stderr

    eng = json.load(open(run_dir / "engine.json", encoding="utf-8"))
    assert eng["mode"] == "resident"
    assert eng["backend"] == "fake"
    assert eng["sky_proposal"] == "network-2d"
    assert eng["protocol_version"] == 1
    assert "--oneshot" in eng["command"]
    assert "--ipc-r" in eng["resident_command"]

    leases = [json.loads(x) for x in open(run_dir / "ctl" / "leases.jsonl", encoding="utf-8")]
    assert len(leases) >= 3
    pids = _lease_worker_pids(run_dir)
    assert len(pids) == len(leases) >= 3
    assert len(set(pids.values())) == 1, f"expected single reused PID, got {pids}"
    worker_logs = glob.glob(str(run_dir / "logs" / "worker-[0-9]*.log"))
    assert len(worker_logs) == 1

    # Verify all 14 schema fields on written shard rows
    shard_files = sorted(glob.glob(str(run_dir / "ledger" / "shard-*.jsonl")))
    assert shard_files
    sample_row = json.loads(open(shard_files[0], encoding="utf-8").readline())
    assert SCHEMA_KEYS <= set(sample_row)

    _assert_certified_known_answer(run_dir)

    rep = _run_bounded(
        [sys.executable, "-B", RIFT_RUN, "replay", "--run-dir", str(run_dir), "--replay-keys", "8"],
        env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert rep.returncode == 0, rep.stdout + rep.stderr
    assert json.loads(rep.stdout)["identical"] == 8


def test_multi_lease_pid_reuse_spool(tmp_path):
    """(1b) Same persistent worker PID executes >=3 leases in spool, certifies, and passes verify."""
    run_dir = tmp_path / "spool_reuse"
    cmd = _base_cmd(run_dir, [
        "--transport", "spool", "--fleet", "4", "--min-lease-rows", "64", "--poll", "0.05", "--engines", "1",
    ])
    out = _run_bounded(cmd, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert out.returncode == 0, out.stdout + out.stderr

    leases = [json.loads(x) for x in open(run_dir / "ctl" / "leases.jsonl", encoding="utf-8")]
    assert len(leases) >= 6
    pids = _lease_worker_pids(run_dir)
    assert len(pids) == len(leases) >= 6
    assert len(set(pids.values())) == 1, f"expected single reused PID in spool, got {pids}"
    assert controller.Run(str(run_dir)).ledger()[1]["repeats"] == 0
    _assert_certified_known_answer(run_dir)


def test_c_level_fd_chatter_does_not_corrupt_ipc(tmp_path):
    """(2) C-level os.write(1/2) chatter lands in logs/<base>.log and worker-<pid>.log, never corrupting IPC."""
    run_dir = tmp_path / "chatter"
    cmd = _base_cmd(run_dir, [
        "--set", "learn_per_stream=20", "--set", "max_learn_versions=1",
    ])
    out = _run_bounded(
        cmd, env=_env({"LEDGER_FAKE_FD_CHATTER": "1"}),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert out.returncode == 4, out.stdout + out.stderr  # stops at max_learn_versions=1

    run = controller.Run(str(run_dir))
    pl = run.plan(1)
    rows, stat = run.ledger()
    assert stat["rows"] == int(pl["ok"].sum()) == 80

    lease_log = (run_dir / "logs" / "lease-v01-n0000.log").read_text(encoding="utf-8")
    assert "[fake-c-stdout] prepare_lease" in lease_log
    assert "[fake-c-stderr] integrate 1/" in lease_log

    worker_logs = glob.glob(str(run_dir / "logs" / "worker-[0-9]*.log"))
    assert len(worker_logs) == 1
    wtext = open(worker_logs[0], encoding="utf-8").read()
    assert "[fake-c-stdout] initialize" in wtext
    assert "[fake-c-stderr] initialize" in wtext


def test_order_invariance_and_oneshot_replay_bit_identical(tmp_path):
    """(3) Evaluating [A,B] vs [B,A] in one persistent worker vs --oneshot gives bit-identical rows."""
    run_dir = tmp_path / "order"
    init_cmd = _base_cmd(run_dir, [
        "--set", "learn_per_stream=5", "--set", "max_learn_versions=1", "--budget", "1",
    ])
    assert _run_bounded(init_cmd, env=_env()).returncode == 3

    run = controller.Run(str(run_dir))
    pl = run.plan(1)
    ok_idx = np.flatnonzero(pl["ok"])[:6]
    assert len(ok_idx) == 6
    keys_ab = [[int(pl["stream"][j]), int(pl["index"][j])] for j in ok_idx]
    grid_ab = pl["grid"][ok_idx]
    keys_ba = list(reversed(keys_ab))
    grid_ba = grid_ab[::-1]
    keys_one = [keys_ab[5], keys_ab[0], keys_ab[3]]
    grid_one = np.array([grid_ab[5], grid_ab[0], grid_ab[3]])

    work = tmp_path / "leases_tmp"
    work.mkdir()
    for tag, ks, gr in (("ab", keys_ab, grid_ab), ("ba", keys_ba, grid_ba), ("one", keys_one, grid_one)):
        (work / f"{tag}.dat").write_text(run.lease_text(gr), encoding="utf-8")
        (work / f"{tag}.json").write_text(json.dumps(dict(
            version=1, seed=run.cfg["seed"], n_max_samples=run.cfg["n_max_samples"], keys=ks,
        )), encoding="utf-8")

    eng = json.load(open(run_dir / "engine.json", encoding="utf-8"))
    w = inproc._spawn_resident(eng["resident_command"], 0, str(run_dir), cwd=eng["cwd"])
    try:
        deadline = time.monotonic() + 10.0
        while not w.ready and time.monotonic() < deadline:
            w.drain()
            if w.pop_op("ready") is not None:
                break
            time.sleep(0.01)
        assert w.ready

        for tag in ("ab", "ba"):
            assert w.send(dict(
                op="run_lease",
                base=f"order-{tag}",
                lease=str(work / f"{tag}.dat"),
                keys=str(work / f"{tag}.json"),
                shard=str(work / f"shard-{tag}.jsonl"),
                log=str(run_dir / "logs" / f"order-{tag}.log"),
                n=len(keys_ab),
            ))
            deadline = time.monotonic() + 10.0
            msg = None
            while time.monotonic() < deadline:
                w.drain()
                msg = w.pop_op("lease_done", f"order-{tag}")
                if msg is not None:
                    break
                time.sleep(0.01)
            assert msg is not None and msg["status"] == 0 and msg["rows"] == 6 and not msg["preempted"]

        w.send({"op": "shutdown"})
        assert w.proc.wait(timeout=10.0) == 0
    finally:
        w.close_fds()

    one_cmd = [
        sys.executable, "-B", "-m", "RIFT.ledger.resident",
        "--oneshot", "--run-dir", str(run_dir), "--backend", "fake",
        "--lease", str(work / "one.dat"), "--keys", str(work / "one.json"),
        "--shard", str(work / "shard-one.jsonl"), "--log", str(run_dir / "logs" / "order-one.log"),
        "--n", "3",
    ]
    assert _run_bounded(one_cmd, env=_env()).returncode == 0

    def load_map(shard_path):
        return {
            (r["v"], r["s"], r["i"]): r
            for r in (json.loads(x) for x in open(shard_path, encoding="utf-8") if x.strip())
        }

    m_ab = load_map(work / "shard-ab.jsonl")
    m_ba = load_map(work / "shard-ba.jsonl")
    m_one = load_map(work / "shard-one.jsonl")
    fields = ("status", "lnL", "sigma", "effsamp", "ntotal", "key_seed", "point")
    for k in m_ab:
        for f in fields:
            assert m_ab[k][f] == m_ba[k][f], f"order mismatch on {k}.{f}"
    for k in m_one:
        for f in fields:
            assert m_ab[k][f] == m_one[k][f], f"oneshot mismatch on {k}.{f}"


def test_budget_expiry_and_clean_resume_zero_duplicates(tmp_path):
    """(4) Budget expiry exits EXIT_BUDGET (3) cleanly between keys, and resume finishes with zero repeats."""
    run_dir = tmp_path / "budget_resume"
    init_cmd = _base_cmd(run_dir, ["--budget", "1"])
    assert _run_bounded(init_cmd, env=_env()).returncode == 3

    eng = json.load(open(run_dir / "engine.json", encoding="utf-8"))
    old_sleep = os.environ.get("LEDGER_FAKE_SLEEP")
    os.environ["LEDGER_FAKE_SLEEP"] = "0.02"
    try:
        rc = inproc.run(
            str(run_dir), eng["command"], cwd=eng["cwd"], engines=1,
            budget=3.0, min_left=0.05, resident_command=eng["resident_command"],
            resident_cancel_grace=2.0,
        )
    finally:
        if old_sleep is None:
            os.environ.pop("LEDGER_FAKE_SLEEP", None)
        else:
            os.environ["LEDGER_FAKE_SLEEP"] = old_sleep
    assert rc == inproc.EXIT_BUDGET

    # Partial shard exists, .inflight cleared, no duplicate keys, killed=True
    run = controller.Run(str(run_dir))
    rows_partial, stat_partial = run.ledger()
    assert 0 < stat_partial["rows"] < 1000
    assert stat_partial["repeats"] == 0
    assert not glob.glob(str(run_dir / "ledger" / "*.inflight"))
    recs = [json.loads(x) for x in open(run_dir / "ctl" / "leases.jsonl", encoding="utf-8")]
    assert recs[-1]["killed"] is True

    # Resume to completion without sleep
    res = _run_bounded(_base_cmd(run_dir), env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert controller.Run(str(run_dir)).ledger()[1]["repeats"] == 0
    _assert_certified_known_answer(run_dir)


def test_hung_worker_on_cancel_escalates_to_sigkill(tmp_path):
    """(5) Protects: a resident worker that ignores cancel is SIGKILLed after
    resident_cancel_grace, in inproc and in spool.  Oracle: rc EXIT_BUDGET within 7 s, the
    lease record says killed with -SIGKILL, and every worker PID named in a lease log is dead
    by _pid_alive within 5 s of the supervisor's return.  _pid_alive counts an unreaped
    zombie as dead (spool workers are grandchildren of the pilot; with no init process
    nothing reaps them).  The 5 s poll is needed because the supervisor waits on the
    process it spawned, the /bin/sh of the command; where sh forks the worker instead of
    exec'ing it, the worker is a grandchild still exiting when the supervisor returns.  A
    worker that survives SIGKILL is still alive after 5 s and fails with its /proc record."""
    run_dir = tmp_path / "cancel_kill"
    assert _run_bounded(_base_cmd(run_dir, ["--budget", "1"]), env=_env()).returncode == 3
    eng = json.load(open(run_dir / "engine.json", encoding="utf-8"))

    saved = {k: os.environ.get(k) for k in ("LEDGER_FAKE_SLEEP", "LEDGER_FAKE_HANG_ON_CANCEL")}
    os.environ["LEDGER_FAKE_SLEEP"] = "0.05"
    os.environ["LEDGER_FAKE_HANG_ON_CANCEL"] = "1"
    t0 = time.monotonic()
    try:
        rc = inproc.run(
            str(run_dir), eng["command"], cwd=eng["cwd"], engines=1,
            budget=3.0, min_left=0.05, resident_command=eng["resident_command"],
            resident_cancel_grace=0.35,
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    elapsed = time.monotonic() - t0
    assert rc == inproc.EXIT_BUDGET
    assert elapsed < 7.0, f"cancel escalation took too long: {elapsed:.2f}s"

    recs = [json.loads(x) for x in open(run_dir / "ctl" / "leases.jsonl", encoding="utf-8")]
    assert recs[-1]["killed"] is True
    assert recs[-1]["status"] == -signal.SIGKILL

    pids = _lease_worker_pids(run_dir)
    assert pids
    live = _survivors(sorted(set(pids.values())))
    assert not live, "lease worker(s) alive 5 s after SIGKILL: %s" % "; ".join(_pid_forensics(p) for p in live)

    # Also verify spool SIGTERM escalation
    spool_dir = tmp_path / "spool_cancel_kill"
    assert _run_bounded(_base_cmd(spool_dir, ["--budget", "1"]), env=_env()).returncode == 3
    s_eng = json.load(open(spool_dir / "engine.json", encoding="utf-8"))
    pilot = subprocess.Popen(
        _base_cmd(spool_dir, [
            "--transport", "spool", "--poll", "0.05", "--resident-cancel-grace", "0.3",
        ]),
        env=_env({"LEDGER_FAKE_SLEEP": "0.05", "LEDGER_FAKE_HANG_ON_CANCEL": "1"}),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        if glob.glob(str(spool_dir / "logs" / "lease-*.log")):
            break
        time.sleep(0.05)
    time.sleep(0.15)
    pilot.send_signal(signal.SIGTERM)
    assert pilot.wait(timeout=15) == 3
    s_pids = _lease_worker_pids(spool_dir)
    assert s_pids, "no spool lease log names its worker: the kill check below would pass on nothing"
    live = _survivors(sorted(set(s_pids.values())))
    assert not live, "spool lease worker(s) alive 5 s after SIGKILL: %s" % "; ".join(_pid_forensics(p) for p in live)
    s_recs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(str(spool_dir / "spool" / "done" / "*.json")))]
    assert s_recs and s_recs[-1]["killed"] is True
    assert s_recs[-1]["status"] in (-signal.SIGKILL, 128 + signal.SIGKILL)


def test_engine_idle_kills_hung_worker_defers_inflight_zero_strike_respawns(tmp_path):
    """(6) engine_idle kills hung worker, defers .inflight key, charges zero strikes, and respawns slot."""
    run_dir = tmp_path / "idle_hang"
    init_cmd = _base_cmd(run_dir, [
        "--set", "learn_per_stream=5", "--set", "max_learn_versions=1", "--budget", "1",
    ])
    assert _run_bounded(init_cmd, env=_env()).returncode == 3

    run = controller.Run(str(run_dir))
    pl = run.plan(1)
    first_ok = int(np.flatnonzero(pl["ok"])[0])
    s0, i0 = int(pl["stream"][first_ok]), int(pl["index"][first_ok])
    hang_key = f"1/{s0}/{i0}"
    once_file = str(tmp_path / "hang_once")

    out = _run_bounded(
        _base_cmd(run_dir, ["--set", "learn_per_stream=5", "--set", "max_learn_versions=1", "--engine-idle", "2.5"]),
        env=_env({"LEDGER_FAKE_HANG": hang_key, "LEDGER_FAKE_ONCE_FILE": once_file}),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert out.returncode == 4, out.stdout + out.stderr  # stopped at max_learn_versions=1

    leases = [json.loads(x) for x in open(run_dir / "ctl" / "leases.jsonl", encoding="utf-8")]
    assert len(leases) >= 2
    assert leases[0].get("hung") is True
    assert leases[0]["killed"] is False
    assert leases[0]["rows"] == 0
    assert leases[0]["in_flight"] == [1, s0, i0]

    second_lease = leases[1]["lease"]
    second_keys = json.load(open(run_dir / "leases" / f"{second_lease}.json", encoding="utf-8"))["keys"]
    assert second_keys[-1] == [s0, i0], f"deferred key not moved last: {second_keys}"

    state = json.load(open(run_dir / "ctl" / "supervisor_state.json", encoding="utf-8"))
    assert state["strikes"] == {}
    worker_logs = glob.glob(str(run_dir / "logs" / "worker-[0-9]*.log"))
    assert len(worker_logs) >= 2, "slot should have respawned with a new worker PID"

    rows, _ = run.ledger()
    assert len(rows) == 20 and all(r["status"] == "OK" for r in rows.values())


def test_cancel_during_a_row_leaves_its_key_without_a_row(tmp_path):
    """Protects: a cancel that arrives while a row runs leaves that key with no row, whether the
    backend gives up on the row or finishes it, so a later lease runs it.  A FAILED row would be
    final for the key; a row after a peer closed the lease would repeat one.  Oracle: the
    lease's key order."""
    for answer in ("FAILED", "OK"):
        _cancel_during_a_row(tmp_path / answer, answer)


def _cancel_during_a_row(tmp_path, answer):
    import threading
    from RIFT.ledger import resident

    tmp_path.mkdir()
    lease, keys = tmp_path / "lease-x.dat", tmp_path / "lease-x.json"
    lease.write_text("# header\n" + "".join("0 0 %d 30 0 0 0 0 0 0\n" % (30 + k) for k in range(3)))
    keys.write_text(json.dumps({"keys": [[0, 0], [0, 1], [0, 2]], "version": 1, "seed": 7, "n_max_samples": 16}))
    cancel = threading.Event()

    class Backend:
        def prepare_lease(self, meta):
            pass

        def integrate_point(self, point_row, key, key_seed, n_max_samples):
            if key[2] == 1:                       # the cancel lands while this row starts
                cancel.set()
                if answer == "FAILED":
                    return {"status": "FAILED", "error": "cancelled", "point": point_row}
            return {"status": "OK", "lnL": 1.0, "sigma": 0.1, "effsamp": 10.0, "ntotal": 16, "point": point_row}

        def on_cancel(self):
            pass

    shard = tmp_path / "shard-x.jsonl"
    n, preempted = resident.execute_lease(Backend(), str(lease), str(keys), str(shard), cancel_event=cancel)
    rows = [json.loads(x) for x in open(shard, encoding="utf-8") if x.strip()]
    assert (n, preempted) == (1, True)
    assert [(r["s"], r["i"], r["status"]) for r in rows] == [(0, 0, "OK")]
    assert not os.path.exists(str(shard) + ".inflight")


def test_crash_on_key_strikes_and_barren_limit(tmp_path):
    """(7) Crash on one key charges _strike (>=2 -> FAILED); persistent 0-row crash hits BARREN_LIMIT -> 6."""
    # Part A: single key crash after writing >= 1 row
    run_a = tmp_path / "crash_one"
    init_a = _base_cmd(run_a, ["--set", "learn_per_stream=5", "--set", "max_learn_versions=1", "--budget", "1"])
    assert _run_bounded(init_a, env=_env()).returncode == 3

    run = controller.Run(str(run_a))
    pl = run.plan(1)
    bad_idx = int(np.flatnonzero(pl["ok"])[3])
    bad_s, bad_i = int(pl["stream"][bad_idx]), int(pl["index"][bad_idx])
    crash_key = f"1/{bad_s}/{bad_i}"

    cmd_a = _base_cmd(run_a, ["--set", "learn_per_stream=5", "--set", "max_learn_versions=1"])
    res_a = _run_bounded(
        cmd_a, env=_env({"LEDGER_FAKE_CRASH_KEY": crash_key}),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert res_a.returncode == 4, res_a.stdout + res_a.stderr

    # Protects: a worker that dies in mid-lease loses none of the rows it finished, though its
    # shard is synced only every SYNC_ROWS rows (resident.py).  Oracle: the lease's key order.
    # The first launch died on the crash key, so its shard holds exactly the keys before it.
    recs_a = [json.loads(x) for x in open(run_a / "ctl" / "leases.jsonl", encoding="utf-8")]
    first = next(r for r in recs_a if r.get("in_flight") == [1, bad_s, bad_i])
    lease_keys = [tuple(k) for k in json.load(open(run_a / "leases" / (first["lease"] + ".json"), encoding="utf-8"))["keys"]]
    before = lease_keys[:lease_keys.index((bad_s, bad_i))]
    assert before, "the crash key must not be the lease's first"
    shard_keys = [(json.loads(x)["s"], json.loads(x)["i"]) for x in open(first["shard"], encoding="utf-8") if x.strip()]
    assert shard_keys[:len(before)] == before
    assert first["rows"] == len(before)

    rows_a, _ = run.ledger()
    assert len(rows_a) == 20
    assert rows_a[(1, bad_s, bad_i)]["status"] == "FAILED"
    assert sum(r["status"] == "OK" for r in rows_a.values()) == 19
    state_a = json.load(open(run_a / "ctl" / "supervisor_state.json", encoding="utf-8"))
    assert state_a["strikes"][crash_key] == 2

    # Part B: persistent 0-row crash hits BARREN_LIMIT -> EXIT_ENGINE (6)
    run_b = tmp_path / "crash_barren"
    cmd_b = _base_cmd(run_b, ["--set", "learn_per_stream=5", "--set", "max_learn_versions=1"])
    res_b = _run_bounded(
        cmd_b, env=_env({"LEDGER_FAKE_CRASH_KEY": "all"}),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert res_b.returncode == 6, res_b.stdout + res_b.stderr
    assert controller.Run(str(run_b)).ledger()[0] == {}
    leases_b = [json.loads(x) for x in open(run_b / "ctl" / "leases.jsonl", encoding="utf-8")]
    assert len(leases_b) == inproc.BARREN_LIMIT
    state_b = json.load(open(run_b / "ctl" / "supervisor_state.json", encoding="utf-8"))
    assert state_b["strikes"] == {}

    # Part C. Protects: under spool, a barren pilot takes no more leases; beside a live pilot it
    # waits and exits with the run's status, so its DAG node does not fail a run another pilot
    # carries; alone it exits 6.  Oracle: analytic (the run ends 4, no freeze by version 1).
    run_c = tmp_path / "spool_barren"
    cmd_c = _base_cmd(run_c, ["--set", "learn_per_stream=5", "--set", "max_learn_versions=1", "--transport", "spool",
                              "--fleet", "2", "--min-lease-rows", "5", "--poll", "0.05"])
    good = subprocess.Popen(cmd_c, env=_env({"LEDGER_FAKE_SLEEP": "0.5"}), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    t_end = time.time() + 120
    while not glob.glob(str(run_c / "spool" / "pilots" / "*.json")) and time.time() < t_end:
        time.sleep(0.1)                                   # the bad pilot starts beside a live one
    bad = subprocess.Popen(cmd_c, env=_env({"LEDGER_FAKE_CRASH_KEY": "all"}), stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    assert (bad.wait(timeout=240), good.wait(timeout=240)) == (4, 4)
    assert len(controller.Run(str(run_c)).ledger()[0]) == 20
    run_d = tmp_path / "spool_barren_alone"
    cmd_d = _base_cmd(run_d, ["--set", "learn_per_stream=5", "--set", "max_learn_versions=1", "--transport", "spool",
                              "--poll", "0.05"])
    assert _run_bounded(cmd_d, env=_env({"LEDGER_FAKE_CRASH_KEY": "all"})).returncode == 6


def test_redline_off_noloop_returns_exit_5(tmp_path):
    """(8) OFF_NOLOOP line in lease log returns EXIT_REDLINE (5) and keeps run FAILED."""
    run_dir = tmp_path / "redline"
    cmd = _base_cmd(run_dir, ["--set", "learn_per_stream=10", "--set", "max_learn_versions=1"])
    out = _run_bounded(
        cmd, env=_env({"LEDGER_FAKE_OFF_NOLOOP": "1"}),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert out.returncode == 5, out.stdout + out.stderr
    assert controller.Run(str(run_dir)).head()["state"] == "FAILED"
    # Remains stopped even after env var removed
    out2 = _run_bounded(cmd, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert out2.returncode == 5


def test_a_resident_pilot_stops_a_done_run_when_its_engine_left_the_noloop_path(tmp_path):
    """Protects: a resident pilot stands still while its engine, off the NoLoop path, runs on, and a
    peer closes the lease and finishes the run.  When the pilot goes on the run is FAILED and its exit
    status is 5; so is that of a pilot that starts on such a run.  Oracle: analytic."""
    run_dir = tmp_path / "late"
    cmd = _base_cmd(run_dir, ["--transport", "spool", "--poll", "0.05"])
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pilot = subprocess.Popen(cmd, env=_env({"LEDGER_FAKE_SLEEP": "0.2", "LEDGER_FAKE_OFF_NOLOOP": "1"}), **quiet)
    try:
        logs, t_end = str(run_dir / "logs" / "lease-*.log"), time.time() + 60
        while not any(inproc._off_noloop(f) for f in glob.glob(logs)) and time.time() < t_end:
            time.sleep(0.05)
        pilot.send_signal(signal.SIGSTOP)
        (claimed,) = glob.glob(str(run_dir / "spool" / "claimed" / "*.json"))
        base, ticket = os.path.basename(claimed).split(".")[0], json.load(open(claimed))
        rec = dict(inproc.lease_record(ticket, base, str(run_dir / "no-such.log"), None, True, 1.0), pilot="peer", stale=True)
        assert rec["off_noloop"] == 0
        assert spool.create_exclusive(str(run_dir / "spool" / "done" / (base + ".json")), json.dumps(rec))
        run = controller.Run(str(run_dir))
        run.set_head(**dict(run.head(), state="DONE"))
        pilot.send_signal(signal.SIGCONT)
        assert pilot.wait(timeout=60) == 5 and controller.off_noloop(run.head())
    finally:
        pilot.kill()
    run.set_head(**dict(run.head(), state="DONE"))
    assert _run_bounded(cmd, env=_env(), **quiet).returncode == 5 and controller.off_noloop(run.head())


def test_spool_peer_revocation_cancels_and_escalates(tmp_path):
    """(9) Protects: a spool peer's done/<base> record cancels the resident lease, and a worker
    that ignores the cancel is SIGKILLed.  Oracle: the peer's record survives, the pilot exits
    3 on SIGTERM, and the hung worker's PID is dead by _pid_alive within 5 s (a zombie counts
    as dead: the worker is the leash's child and is reaped only by an init process)."""
    # Part A: graceful peer revocation
    run_a = tmp_path / "revoke_graceful"
    assert _run_bounded(_base_cmd(run_a, ["--budget", "1"]), env=_env()).returncode == 3
    pilot_a = subprocess.Popen(
        _base_cmd(run_a, ["--transport", "spool", "--poll", "0.05", "--resident-cancel-grace", "2.0"]),
        env=_env({"LEDGER_FAKE_SLEEP": "0.05"}),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    claimed_base = None
    try:
        for _ in range(150):
            claimed = glob.glob(str(run_a / "spool" / "claimed" / "*.json"))
            if claimed and glob.glob(str(run_a / "logs" / "lease-*.log")):
                claimed_base = os.path.basename(claimed[0]).split(".")[0]
                break
            time.sleep(0.05)
        assert claimed_base is not None
        time.sleep(0.15)
        peer = spool.Spool(str(run_a), "peer", 90.0)
        ticket = json.load(open(glob.glob(str(run_a / "spool" / "claimed" / f"{claimed_base}.*.json"))[0]))
        peer_rec = dict(inproc.lease_record(ticket, claimed_base, str(run_a / "logs" / f"{claimed_base}.log"), None, True, 1.0), pilot="peer")
        assert spool.create_exclusive(peer.p("done", claimed_base + ".json"), json.dumps(peer_rec))
        # Wait for pilot to claim next lease or observe revocation cleanly
        time.sleep(0.6)
        assert json.load(open(peer.p("done", claimed_base + ".json")))["pilot"] == "peer"
    finally:
        pilot_a.send_signal(signal.SIGTERM)
        assert pilot_a.wait(timeout=15) == 3

    # Part B: peer revocation when worker hangs on cancel -> escalates to SIGKILL
    run_b = tmp_path / "revoke_kill"
    assert _run_bounded(_base_cmd(run_b, ["--budget", "1"]), env=_env()).returncode == 3
    pilot_b = subprocess.Popen(
        _base_cmd(run_b, ["--transport", "spool", "--poll", "0.05", "--resident-cancel-grace", "0.3"]),
        env=_env({"LEDGER_FAKE_SLEEP": "0.05", "LEDGER_FAKE_HANG_ON_CANCEL": "1"}),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    claimed_base_b = None
    try:
        for _ in range(150):
            claimed = glob.glob(str(run_b / "spool" / "claimed" / "*.json"))
            if claimed and _lease_worker_pids(run_b):
                claimed_base_b = os.path.basename(claimed[0]).split(".")[0]
                break
            time.sleep(0.05)
        assert claimed_base_b is not None
        worker_pid = list(_lease_worker_pids(run_b).values())[0]
        time.sleep(0.1)
        peer_b = spool.Spool(str(run_b), "peer", 90.0)
        ticket_b = json.load(open(glob.glob(str(run_b / "spool" / "claimed" / f"{claimed_base_b}.*.json"))[0]))
        peer_rec_b = dict(inproc.lease_record(ticket_b, claimed_base_b, str(run_b / "logs" / f"{claimed_base_b}.log"), None, True, 1.0), pilot="peer")
        assert spool.create_exclusive(peer_b.p("done", claimed_base_b + ".json"), json.dumps(peer_rec_b))
        for _ in range(100):
            if not _pid_alive(worker_pid):
                break
            time.sleep(0.05)
        assert not _pid_alive(worker_pid), "hung resident worker should have been SIGKILLed after grace"
    finally:
        pilot_b.send_signal(signal.SIGTERM)
        assert pilot_b.wait(timeout=15) == 3


def test_verify_rejects_silent_engine_backend_swap(tmp_path):
    """(10) Silent engine.json swap is rejected on resume/verify unless --accept-engine-change."""
    run_dir = tmp_path / "swap"
    assert _run_bounded(_base_cmd(run_dir, ["--budget", "1"]), env=_env()).returncode == 3

    eng_path = run_dir / "engine.json"
    orig = json.loads(eng_path.read_text(encoding="utf-8"))
    # Mid-run swap (same runnable backend, changed sky_proposal/backend metadata)
    swapped = dict(orig, sky_proposal="none", resident_command=orig["resident_command"] + " ")
    eng_path.write_text(json.dumps(swapped, indent=1, sort_keys=True), encoding="utf-8")

    refused = _run_bounded(_base_cmd(run_dir), env=_env(), stderr=subprocess.PIPE, text=True)
    assert refused.returncode != 0
    assert "--accept-engine-change" in refused.stderr

    accepted = _run_bounded(
        _base_cmd(run_dir, ["--accept-engine-change"]),
        env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr
    cert = json.load(open(run_dir / "certificate.json", encoding="utf-8"))
    assert len(cert["engine_history"]) == 2
    _assert_certified_known_answer(run_dir)

    # Post-certification silent backend swap -> verify() must reject
    eng_path.write_text(json.dumps(dict(swapped, backend="cupy-noloop-2dsky"), indent=1, sort_keys=True), encoding="utf-8")
    check = controller.verify(controller.Run(str(run_dir)))
    assert check["certificate"]["same_result"] is False
    assert "engine_sha256" in check["certificate"]["differs"]
    v = _run_bounded([sys.executable, "-B", RIFT_RUN, "verify", "--run-dir", str(run_dir)], env=_env(), stdout=subprocess.PIPE)
    assert v.returncode == 1


def test_default_rift_run_unchanged(tmp_path):
    """Default rift-run (omitted or --resident-backend none) writes legacy engine.json unchanged."""
    fake_cmd = f"{sys.executable} -B {os.path.join(HERE, 'fake_engine.py')} {{lease}} {{keys}} {{shard}}"
    box = fake_engine.BOX

    def run_legacy(sub, extra=()):
        rd = tmp_path / sub
        cmd = [
            sys.executable, "-B", RIFT_RUN, "--run-dir", str(rd),
            "--engine-command", fake_cmd,
            "--mc-range", json.dumps(box["mc_range"]),
            "--eta-range", json.dumps(box["eta_range"]),
            "--chi-max", str(box["chi_max"]),
            "--budget", "1",
        ] + list(extra)
        assert _run_bounded(cmd, env=_env()).returncode == 3
        return json.loads((rd / "engine.json").read_text(encoding="utf-8"))

    a = run_legacy("omit")
    b = run_legacy("none", ["--resident-backend", "none"])
    assert a == b
    assert set(a) == {"command", "cwd"}


def _rift_run_module():
    """bin/rift-run imported as a module, so its first start runs without starting engines."""
    import importlib.machinery
    import importlib.util

    loader = importlib.machinery.SourceFileLoader("rift_run_cli", RIFT_RUN)
    spec = importlib.util.spec_from_loader("rift_run_cli", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _parse_rift_run(cli, argv):
    old = sys.argv
    sys.argv = ["rift-run"] + [str(a) for a in argv]
    try:
        return cli.parse()
    finally:
        sys.argv = old


def test_resident_settings_recorded_at_first_start_and_read_from_the_record(tmp_path):
    """Protects: every setting that changes a GPU backend's sky proposal or rows is written to
    engine.json at the first start, defaults included, and the worker takes it from that record
    and not from its environment; a record without them, a later start asking for other values,
    and options that do not apply to the backend all fail closed.
    Oracle: the option values given (65536 draws, 2 stages) and the documented defaults
    (_sky_proposal.PILOT_DEFAULTS, cupy_tile 4096, no target sigma, target_min_draws 65536 and
    target_depth 20 and target_unreferenced "floor" with one, xla_gpu_autotune_level 0 or the level XLA_FLAGS sets); the run's config.json seed; a
    record made before the target settings existed reads as no target; SystemExit /
    RuntimeError / ValueError."""
    from RIFT.ledger import resident
    from RIFT.ledger.backends import engine_setting_keys, engine_settings
    from RIFT.ledger.backends._sky_proposal import pilot_settings, run_seed_from_meta
    from RIFT.ledger.backends.cupy_noloop import cupy_settings

    cli = _rift_run_module()
    ile = tmp_path / "args_ile.txt"
    ile.write_text("X --time-marginalization --vectorized --gpu --force-xpy --sampler-method AV "
                   "--event-time 1126259462.4 --interpolate-time sinc\n")
    grid = tmp_path / "grid.dat"
    grid.write_text("# RIFT_HYPERPIPELINE_V1\n# lnL sigma_lnL m1 m2 a1x a1y a1z a2x a2y a2z\n")
    box = fake_engine.BOX
    common = ["--ile-args-file", ile, "--grid-template", grid, "--mc-range", json.dumps(box["mc_range"]),
              "--eta-range", json.dumps(box["eta_range"]), "--chi-max", box["chi_max"], "--set", "seed=31"]

    run_dir = tmp_path / "cupy"
    opts = _parse_rift_run(cli, ["--run-dir", run_dir, "--resident-backend", "cupy-noloop-2dsky",
                                 "--resident-pilot-draws", "65536", "--resident-pilot-stages", "2"] + common)
    cli.first_start(opts)
    eng = json.loads((run_dir / "engine.json").read_text(encoding="utf-8"))
    want = {"pilot_draws": 65536, "pilot_points": 8, "pilot_stages": 2, "pilot_resample": 25000,
            "sky_components": 8, "cupy_tile": 4096, "sky_refit": "once", "target_sigma": None,
            "target_min_draws": None, "target_depth": None, "target_unreferenced": None,
            "extrinsic_draws": None, "time_quadrature": None}
    assert {k: eng.get(k) for k in want} == want
    assert sorted(want) == engine_setting_keys("cupy-noloop-2dsky")
    assert not any(k.startswith("dist_") or k.startswith("xla") for k in eng)

    # The worker reads the record; the variables an earlier tree read change nothing.
    old_env = {k: os.environ.get(k) for k in ("RIFT_RESIDENT_PILOT_SAMPLES", "RIFT_RESIDENT_CUPY_TILE")}
    os.environ.update(RIFT_RESIDENT_PILOT_SAMPLES="999424", RIFT_RESIDENT_CUPY_TILE="17")
    try:
        _args, meta = resident._load_meta_and_args(str(run_dir), [], "cupy-noloop-2dsky", "network-2d")
    finally:
        for k, v in old_env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    assert dict(pilot_settings(meta), **cupy_settings(meta)) == want
    assert run_seed_from_meta(meta) == 31

    # A later start asking for another value, and a record lacking a setting, fail closed.
    cli.check_resident_settings(_parse_rift_run(cli, ["--run-dir", run_dir, "--resident-pilot-draws", "65536"]), eng)
    try:
        cli.check_resident_settings(_parse_rift_run(cli, ["--run-dir", run_dir, "--resident-pilot-draws", "262144"]), eng)
    except SystemExit as exc:
        assert "--resident-pilot-draws" in str(exc)
    else:
        raise AssertionError("a later start changed pilot_draws")
    # A record made before the target settings existed reads as no target.
    (run_dir / "engine.json").write_text(json.dumps({k: v for k, v in eng.items() if not k.startswith("target_")}))
    _args, meta = resident._load_meta_and_args(str(run_dir), [], "cupy-noloop-2dsky", "network-2d")
    assert dict(pilot_settings(meta), **cupy_settings(meta)) == want
    # A target sigma records its draw floor; a floor without a target is refused.
    tgt_dir = tmp_path / "cupy_target"
    cli.first_start(_parse_rift_run(cli, ["--run-dir", tgt_dir, "--resident-backend", "cupy-noloop-2dsky",
                                          "--resident-target-sigma", "0.1"] + common))
    eng_t = json.loads((tgt_dir / "engine.json").read_text(encoding="utf-8"))
    assert ((eng_t["target_sigma"], eng_t["target_min_draws"], eng_t["target_depth"], eng_t["target_unreferenced"])
            == (0.1, 65536, 20.0, "floor"))
    # A depth-rule run recorded before target_unreferenced existed (tsig2) keeps the plain target.
    (tgt_dir / "engine.json").write_text(json.dumps({k: v for k, v in eng_t.items() if k != "target_unreferenced"}))
    _args, meta_t = resident._load_meta_and_args(str(tgt_dir), [], "cupy-noloop-2dsky", "network-2d")
    assert cupy_settings(meta_t)["target_depth"] == 20.0 and cupy_settings(meta_t)["target_unreferenced"] is None
    # A target run recorded before the depth rule existed (tsig1) reads as no depth rule.
    (tgt_dir / "engine.json").write_text(json.dumps({k: v for k, v in eng_t.items()
                                                     if k not in ("target_depth", "target_unreferenced")}))
    _args, meta_t = resident._load_meta_and_args(str(tgt_dir), [], "cupy-noloop-2dsky", "network-2d")
    assert cupy_settings(meta_t)["target_depth"] is None and cupy_settings(meta_t)["target_sigma"] == 0.1
    # Extrinsic draws are recorded; a record made before the setting existed reads as none.
    ext_dir = tmp_path / "cupy_extr"
    cli.first_start(_parse_rift_run(cli, ["--run-dir", ext_dir, "--resident-backend", "cupy-noloop-2dsky",
                                          "--resident-extrinsic-draws", "4"] + common))
    eng_x = json.loads((ext_dir / "engine.json").read_text(encoding="utf-8"))
    assert eng_x["extrinsic_draws"] == 4 and eng_x["target_sigma"] is None and eng_x["cupy_tile"] == 4096
    (ext_dir / "engine.json").write_text(json.dumps({k: v for k, v in eng_x.items() if k != "extrinsic_draws"}))
    _args, meta_x = resident._load_meta_and_args(str(ext_dir), [], "cupy-noloop-2dsky", "network-2d")
    assert cupy_settings(meta_x)["extrinsic_draws"] is None
    # The time quadrature is recorded; a record made before the setting existed reads as the default.
    tq_dir = tmp_path / "cupy_tq"
    cli.first_start(_parse_rift_run(cli, ["--run-dir", tq_dir, "--resident-backend", "cupy-noloop-2dsky",
                                          "--resident-time-quadrature", "bandlimited"] + common))
    assert json.loads((tq_dir / "engine.json").read_text(encoding="utf-8"))["time_quadrature"] == "bandlimited"
    assert cupy_settings({})["time_quadrature"] is None
    for bad in ({"target_min_draws": 4096}, {"target_sigma": 0.0}, {"target_sigma": 0.1, "target_min_draws": 0},
                {"target_depth": 20.0}, {"target_sigma": 0.1, "target_depth": -1.0},
                {"target_unreferenced": "floor"}, {"target_sigma": 0.1, "target_unreferenced": "cap"},
                {"extrinsic_draws": 0}, {"extrinsic_draws": 65}, {"extrinsic_draws": 1.5}, {"extrinsic_draws": True},
                {"time_quadrature": "gauss"}):
        try:
            engine_settings("cupy-noloop-2dsky", bad)
        except ValueError as exc:
            assert "fail-closed" in str(exc)
        else:
            raise AssertionError(f"engine_settings accepted {bad}")
    (run_dir / "engine.json").write_text(json.dumps({k: v for k, v in eng.items() if k != "pilot_stages"}))
    try:
        resident._load_meta_and_args(str(run_dir), [], "cupy-noloop-2dsky", "network-2d")
    except RuntimeError as exc:
        assert "pilot_stages" in str(exc) and "fail-closed" in str(exc)
    else:
        raise AssertionError("a worker started on a record without its settings")

    # Every registered backend is one that rift-run can start (oracle: its --resident-backend choices).
    for name in backends.list_backends():
        assert _parse_rift_run(cli, ["--run-dir", tmp_path / "x", "--resident-backend", name]).resident_backend == name

    # An ILE option that no backend applies is refused before the run directory is made.
    bad_ile = tmp_path / "args_ile_freqresponse.txt"
    bad_ile.write_text(ile.read_text().strip() + " --freqresponse\n")
    try:
        cli.first_start(_parse_rift_run(cli, ["--run-dir", tmp_path / "bad", "--resident-backend", "cupy-noloop-2dsky",
                                              "--ile-args-file", bad_ile] + common[2:]))
    except SystemExit as exc:
        assert "--freqresponse" in str(exc)
    else:
        raise AssertionError("a resident run started with an ILE option no backend applies")
    assert not (tmp_path / "bad").exists()

    # Options that do not apply to the backend.
    for sub, extra in (("a", ["--resident-backend", "cupy-noloop-2dsky", "--resident-dist-grid", "uniform"]),
                       ("b", ["--resident-backend", "fake", "--resident-pilot-draws", "65536"]),
                       ("c", ["--resident-backend", "none", "--resident-pilot-stages", "2"])):
        try:
            cli.first_start(_parse_rift_run(cli, ["--run-dir", tmp_path / sub] + extra + common))
        except SystemExit:
            pass
        else:
            raise AssertionError(f"first start accepted {extra}")
        assert not (tmp_path / sub / "config.json").exists()


def test_orphan_resident_worker_reaped_on_restart(tmp_path):
    """Protects: a resident worker orphaned by a SIGKILLed supervisor is killed through
    ctl/engines.json on restart.  Oracle: the worker group leader is alive after the supervisor
    dies and dead by _pid_alive after the restart (it was reparented, so the restarted
    supervisor cannot reap it; without an init process it stays a zombie)."""
    run_dir = tmp_path / "orphan"
    cmd = _base_cmd(run_dir, ["--set", "learn_per_stream=40", "--set", "max_learn_versions=1"])
    proc = subprocess.Popen(
        cmd, env=_env({"LEDGER_FAKE_SLEEP": "0.05"}),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    eng_file = run_dir / "ctl" / "engines.json"
    pgid = None
    for _ in range(150):
        if eng_file.exists():
            try:
                recs = json.loads(eng_file.read_text(encoding="utf-8"))
                if recs and recs[0].get("resident") and recs[0].get("run_dir") == str(run_dir):
                    pgid = recs[0]["pgid"]
                    break
            except ValueError:
                pass
        time.sleep(0.05)
    assert pgid is not None
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=10)
    assert _pid_alive(pgid), "resident worker should still be alive right after supervisor SIGKILL"

    res = _run_bounded(cmd, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 4, res.stdout + res.stderr  # max_learn_versions=1
    assert not _pid_alive(pgid), "orphaned resident worker should have been reaped by _reap_orphans"
    assert controller.Run(str(run_dir)).ledger()[1]["repeats"] == 0


ROW_FIELDS = ("status", "lnL", "sigma", "effsamp", "ntotal", "key_seed", "point")


def _wait_for_rows(run_dir, procs, min_rows, mine=lambda shard: True):
    """The shard of a lease in flight that holds `min_rows` rows, as a node is lost in
    mid-lease.  Fails if a process in `procs` ends first."""
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        for p in procs:
            assert p.poll() is None, "rc %s before the node was lost:\n%s" % (p.returncode, open(p.args_log).read()[-2000:])
        for flight in glob.glob(os.path.join(str(run_dir), "ledger", "*.inflight")):
            shard = flight[:-len(".inflight")]
            if os.path.exists(shard) and mine(shard) and open(shard).read().count("\n") >= min_rows:
                return shard
        time.sleep(0.02)
    raise AssertionError("no lease reached %d rows" % min_rows)


def _lose_the_node(pgids, shard):
    """Kill the process groups of one node at once, then leave its shard as a lost node does:
    the rows up to a sync point, a torn half of the next row, and 512 NUL bytes (a size the
    filesystem kept without the data).  The in-flight file stays."""
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
    assert not _survivors(pgids)
    lines = open(shard).read().split("\n")
    keep = resident_mod.SYNC_ROWS
    with open(shard, "w") as f:
        f.write("\n".join(lines[:keep]) + "\n" + lines[keep][: len(lines[keep]) // 2] + "\0" * 512)
    assert os.path.exists(shard + ".inflight")


def _start(cmd, log, sleep):
    with open(log, "w") as out:
        p = subprocess.Popen(cmd, env=_env({"LEDGER_FAKE_SLEEP": sleep}), stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True)
    p.args_log = log
    return p


def _assert_same_rows_and_estimate(clean, lost, partial_lines):
    rows_a, _ = controller.Run(str(clean)).ledger()
    rows_b, stat = controller.Run(str(lost)).ledger()
    assert stat["partial_lines"] == partial_lines and stat["repeats"] == 0
    assert set(rows_a) == set(rows_b)
    for k in rows_a:
        for f in ROW_FIELDS:
            assert rows_a[k][f] == rows_b[k][f], "row %s differs in %s" % (k, f)
    a, b = (json.load(open(os.path.join(str(d), "certificate.json"))) for d in (clean, lost))
    assert a["proposals"] == b["proposals"] and a["estimate"] == b["estimate"]


def test_a_node_lost_twice_in_mid_lease_changes_no_row_and_no_estimate(tmp_path):
    """Protects: a node lost in mid-lease (supervisor and resident worker killed at once,
    rows after the last sync gone, a torn row and NUL bytes at the end of the shard) changes
    no row, no proposal and no estimate once the run is restarted on another node, and the
    restart records each lost lease with its key in flight, its host and no strike.  Oracle:
    metamorphic, against the uninterrupted run with the same seed."""
    clean = tmp_path / "clean"
    assert _run_bounded(_base_cmd(clean), env=_env()).returncode == 0
    lost = tmp_path / "lost"
    torn = []
    for n in range(2):
        sup = _start(_base_cmd(lost), str(tmp_path / ("supervisor-%d.log" % n)), "0.01")
        shard = _wait_for_rows(lost, [sup], resident_mod.SYNC_ROWS + 8)
        recs = json.load(open(lost / "ctl" / "engines.json"))
        _lose_the_node([sup.pid] + [r["pgid"] for r in recs], shard)
        sup.wait(timeout=10)
        controller.write_atomic(str(lost / "ctl" / "engines.json"),           # the restart is on another node
                                json.dumps([dict(r, host="lost-node") for r in recs]))
        torn.append(shard)
    assert torn[0] != torn[1]
    res = _run_bounded(_base_cmd(lost), env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    _assert_certified_known_answer(lost)
    _assert_same_rows_and_estimate(clean, lost, partial_lines=2)
    assert not glob.glob(str(lost / "ledger" / "*.inflight"))
    recs = [json.loads(x) for x in open(lost / "ctl" / "leases.jsonl")]
    gone = [r for r in recs if r.get("lost")]
    assert sorted(r["shard"] for r in gone) == sorted(torn)
    assert all(r.get("stale") and r["killed"] and r["in_flight"] is not None for r in gone)
    state = json.load(open(lost / "ctl" / "supervisor_state.json"))
    assert state["strikes"] == {}
    assert sorted(state["lost_on"]) == sorted("%d/%d/%d" % tuple(r["in_flight"]) for r in gone)
    assert all(h == ["lost-node"] for h in state["lost_on"].values())


def test_a_spool_node_lost_in_mid_lease_costs_no_point(tmp_path):
    """Protects: under the spool transport, a node lost in mid-lease (its pilot and resident
    worker killed at once, its shard torn) is found by its stale card; the other pilot closes
    its lease with no strike, runs the missing keys, and gives the rows, proposals and estimate
    of the uninterrupted run.  Oracle: metamorphic, against the one-process run with the same seed."""
    clean = tmp_path / "clean"
    assert _run_bounded(_base_cmd(clean), env=_env()).returncode == 0
    run = tmp_path / "spool"
    cmd = _base_cmd(run, ["--transport", "spool", "--fleet", "2", "--poll", "0.1", "--stale-after", "2"])
    victim = _start(cmd, str(tmp_path / "victim.log"), "0.02")
    other = _start(cmd, str(tmp_path / "other.log"), "0")

    def victims(shard):
        base = "lease-" + os.path.basename(shard)[len("shard-"):-len(".jsonl")]
        return bool(glob.glob(str(run / "spool" / "claimed" / ("%s.*-%d-*.json" % (base, victim.pid)))))

    shard = _wait_for_rows(run, [victim, other], resident_mod.SYNC_ROWS + 8, victims)
    base = "lease-" + os.path.basename(shard)[len("shard-"):-len(".jsonl")]
    worker = _lease_worker_pids(run)[base + ".log"]
    _lose_the_node([victim.pid, os.getpgid(worker)], shard)
    assert not _survivors([worker])
    victim.wait(timeout=10)
    assert other.wait(timeout=240) == 0, open(other.args_log).read()[-2000:]
    _assert_certified_known_answer(run)
    _assert_same_rows_and_estimate(clean, run, partial_lines=1)
    rec = json.load(open(run / "spool" / "done" / (base + ".json")))
    assert rec["stale"] and rec["killed"] and rec["in_flight"] is not None
    assert json.load(open(run / "ctl" / "supervisor_state.json"))["strikes"] == {}


def main():
    tests = [
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("test_") and callable(obj)
    ]
    passed, failed = 0, 0
    for name, fn in tests:
        sig = inspect.signature(fn)
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f"rift_res_{name}_") as td:
            try:
                if "tmp_path" in sig.parameters:
                    fn(Path(td))
                else:
                    fn()
                passed += 1
                print(f"[PASS] {name} ({time.monotonic() - t0:.2f}s)", flush=True)
            except Exception as exc:
                failed += 1
                import traceback
                print(f"[FAIL] {name} ({time.monotonic() - t0:.2f}s): {exc}", flush=True)
                traceback.print_exc()
    print(f"\nSummary: {passed} passed, {failed} failed (total {passed + failed})", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
