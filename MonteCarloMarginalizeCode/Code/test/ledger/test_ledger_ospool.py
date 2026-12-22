"""Ledger runs under the OSPool transport (RIFT/ledger/ospool.py): a station beside the run
directory and pilots that reach it only through a link.  On the laptop the link is
ospool.DirLink, a stand-in for chirp that can fail a put halfway; each pilot keeps its own
replica directory.  A new file because the transport is new; the shared helpers are in
ledger_common.py and test_resident_engine.py.

The engine is the fake resident backend: ln L = ln N(A; MU, COV) - ln p(A) plus a seeded
error, so a key's row does not depend on the process or host that writes it, and two runs
with one seed give the same certificate.
"""
import glob
import json
import os
import signal
import subprocess
import sys
import tarfile
import time

import numpy as np
import pytest

from ledger_common import CODE, RIFT_RUN
from RIFT.ledger import controller, inproc, ospool, spool

BOX = ["--mc-range", "[21.4, 42.0]", "--eta-range", "[0.0454, 0.25]", "--chi-max", "0.99"]
SIZES = ["--set", "seed=7", "--set", "learn_per_stream=250", "--set", "frozen_per_stream=250",
         "--set", "target_n_eff=500"]


def _env(extra=None):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([CODE, os.environ.get("PYTHONPATH", "")]), OMP_NUM_THREADS="1")
    env.update(extra or {})
    return env


_PROCS = []


@pytest.fixture(autouse=True)
def _no_process_outlives_its_test():
    """A failed test leaves no station or pilot running (each pilot's engines are leashed to it)."""
    yield
    while _PROCS:
        p = _PROCS.pop()
        if p.poll() is None:
            p.kill()
            p.wait()


def _start(cmd, env):
    p = subprocess.Popen(cmd, env=_env(env), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _PROCS.append(p)
    return p


def _station(ap, extra=(), sizes=SIZES, env=None):
    cmd = [sys.executable, "-B", RIFT_RUN, "--run-dir", str(ap), "--resident-backend", "fake"] + BOX + list(sizes) + [
        "--transport", "ospool", "--poll", "0.05", "--stale-after", "4"] + list(extra)
    return _start(cmd, env)


def _pilot(ap, work, extra=(), env=None):
    cmd = [sys.executable, "-B", RIFT_RUN, "ospool-pilot", "--run-dir", str(work), "--link-dir", str(ap),
           "--poll", "0.05", "--uplink-every", "0.3"] + list(extra)
    return _start(cmd, env)


def _events(ap, kind=None):
    path = os.path.join(str(ap), "ctl", "ospool.jsonl")
    ev = [json.loads(x) for x in open(path)] if os.path.exists(path) else []
    return [e for e in ev if kind is None or e["event"] == kind]


def _records(ap):
    d = os.path.join(str(ap), "spool", "done")
    return [json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d))]


@pytest.fixture(scope="module")
def inproc_run(tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("ospool") / "inproc"
    cmd = [sys.executable, "-B", RIFT_RUN, "--run-dir", str(run_dir), "--resident-backend", "fake"] + BOX + SIZES
    assert subprocess.run(cmd, env=_env(), timeout=300).returncode == 0
    return run_dir


def _same_certificate(a_dir, b_dir):
    a, b = (json.load(open(os.path.join(str(d), "certificate.json"))) for d in (a_dir, b_dir))
    assert a["proposals"] == b["proposals"] and a["estimate"] == b["estimate"]
    return b


def test_pilots_behind_a_failing_link_give_the_one_process_certificate(inproc_run, tmp_path):
    """Protects: rows and records that cross the link reach the run directory exactly once
    though a fifth of puts fail halfway and a fifth of fetches fail: every lease has one
    record, from its pilot, no lease is closed as lost, no key is written twice, and the
    certificate is the one-process run's, bit for bit.  Oracle: metamorphic, against the
    one-process run with the same seed."""
    ap = tmp_path / "ap"
    st = _station(ap, ["--fleet", "2", "--station-for", "240"])
    pilots = [_pilot(ap, tmp_path / ("w%d" % k), ["--link-faults", "seed=%d,put=0.2,fetch=0.2" % k]) for k in (1, 2)]
    assert [p.wait(timeout=300) for p in pilots] == [0, 0]
    assert st.wait(timeout=60) == 0
    cert = _same_certificate(inproc_run, ap)
    assert cert["ledger"]["repeats"] == 0
    recs = _records(ap)
    leases = glob.glob(os.path.join(str(ap), "leases", "lease-*.json"))
    assert len(recs) == len(leases) == cert["ledger"]["shards"]
    assert not any(r.get("stale") or r["killed"] or r["missing"] for r in recs)
    assert len(set(r["pilot"] for r in recs)) == 2
    assert not _events(ap, "refused")
    inbox = os.path.join(str(ap), "ospool", "inbox")
    for name in os.listdir(inbox):                     # only puts that failed halfway are left, never read
        data = open(os.path.join(inbox, name), "rb").read()
        assert ospool.sha256_bytes(data)[:16] != ospool.PACKET_RE.match(name).group("sha")
    assert controller.verify_status(controller.verify(controller.Run(str(ap)))) == 0


def test_a_lost_pilot_costs_its_point_nothing_and_a_new_pilot_finishes(inproc_run, tmp_path):
    """Protects: a pilot killed with no word (SIGKILL, its engine with it) is found by its card
    on the station's clock; its lease is closed as stopped with the key its engine was on, which
    goes last in the next lease with no strike, the lost host named; a pilot started later
    finishes the run with the one-process certificate.  Oracle: metamorphic, against the
    one-process run with the same seed; the key from the in-flight file the pilot sent."""
    ap = tmp_path / "ap"
    st = _station(ap, ["--fleet", "1", "--station-for", "240"])
    victim = _pilot(ap, tmp_path / "w1", env=dict(LEDGER_FAKE_SLEEP="0.05"))
    held = None
    for _ in range(600):
        time.sleep(0.1)
        held = [e for e in _events(ap, "assign")]
        flight = glob.glob(os.path.join(str(ap), "ledger", "*.inflight"))
        if held and flight:
            break
    else:
        pytest.fail("the pilot never sent an in-flight key: events %r" % _events(ap)[:10])
    time.sleep(0.5)
    victim.send_signal(signal.SIGKILL)
    victim.wait()
    lease = held[0]["lease"]
    later = _pilot(ap, tmp_path / "w2")
    assert later.wait(timeout=300) == 0
    assert st.wait(timeout=60) == 0
    cert = _same_certificate(inproc_run, ap)
    assert cert["failed_rows"] == 0
    stale = [r for r in _records(ap) if r.get("stale")]
    assert [r["lease"] for r in stale] == [lease] and stale[0]["killed"] and stale[0]["in_flight"] is not None
    state = json.load(open(os.path.join(str(ap), "ctl", "supervisor_state.json")))
    assert state["strikes"] == {} and state["defer"] == [stale[0]["in_flight"]]
    assert list(state["lost_on"].values()) == [[stale[0]["host"]]]


def test_a_run_resumes_when_its_station_and_pilots_end_on_their_budgets(inproc_run, tmp_path):
    """Protects: a station started again (cron) takes up the pilots the last one served, and
    pilots started again take up the run: no packet of a live pilot is refused, no lease of a
    live pilot is closed as lost, and the run ends with the one-process certificate.  A lease
    handed out as its pilot's budget ended is closed after --stale-after, with no rows.
    The last pilot has no budget: one that expires as the run ends exits 3, not 0, and is right to.
    Oracle: metamorphic, against the one-process run with the same seed."""
    ap = tmp_path / "ap"
    statuses, budgets = [], [["--budget", "10"], ["--budget", "10"], []]
    pilots = [_pilot(ap, tmp_path / "w0", budgets[0], env=dict(LEDGER_FAKE_SLEEP="0.004"))]
    t_end = time.time() + 300
    while time.time() < t_end:
        st = _station(ap, ["--fleet", "1", "--station-for", "9"])
        statuses.append(st.wait(timeout=60))
        if statuses[-1] != 3:
            break
        if pilots[-1].poll() is not None and len(pilots) < len(budgets):   # budget spent: start another, as condor would
            k = len(pilots)
            pilots.append(_pilot(ap, tmp_path / ("w%d" % k), budgets[k], env=dict(LEDGER_FAKE_SLEEP="0.004")))
    assert statuses[-1] == 0 and len(statuses) > len(pilots), statuses   # a station that came back to a live pilot
    assert [p.wait(timeout=60) for p in pilots] == [3, 3, 0]
    _same_certificate(inproc_run, ap)
    assert not _events(ap, "refused")
    recs = _records(ap)
    left = {e["pilot"]: e["t"] for e in _events(ap, "pilot exit")}
    for r in (r for r in recs if r.get("stale")):      # never picked up: the pilot had said it left
        closed = os.path.getmtime(os.path.join(str(ap), "spool", "done", r["lease"] + ".json"))
        assert r["rows"] == 0 and r["in_flight"] is None and left[r["pilot"]] < closed, (r, left, closed)
    assert any(r["killed"] and r["rows"] for r in recs)          # a lease a pilot stopped on its budget


def test_a_point_that_kills_the_engine_twice_is_failed_in_the_run_directory(tmp_path):
    """Protects: a pilot's record names the shard by the station's path, so the second death
    on one key writes its FAILED line into the run directory, the key is not leased a third
    time, and the run ends.  Oracle: the fake engine dies on the key it is told to."""
    small = ["--set", "seed=7", "--set", "learn_per_stream=5", "--set", "max_learn_versions=1"]
    ap = tmp_path / "ap"
    assert _station(ap, ["--fleet", "1", "--station-for", "0.5"], sizes=small).wait(timeout=60) == 3
    pl = controller.Run(str(ap)).plan(1)
    j = int(np.flatnonzero(pl["ok"])[3])
    key = "1/%d/%d" % (int(pl["stream"][j]), int(pl["index"][j]))
    st = _station(ap, ["--fleet", "1", "--station-for", "60"], sizes=small)
    pilots = [_pilot(ap, tmp_path / "w1", env=dict(LEDGER_FAKE_CRASH_KEY=key))]
    t_end = time.time() + 60
    while st.poll() is None and time.time() < t_end:   # a pilot whose engine died three times leaves (6): start another
        time.sleep(0.2)
        if pilots[-1].poll() is not None and pilots[-1].returncode == 6:
            pilots.append(_pilot(ap, tmp_path / ("w%d" % len(pilots)), env=dict(LEDGER_FAKE_CRASH_KEY=key)))
    assert st.wait(timeout=60) == 4                     # one learning version: no freeze, as in the one-process test
    rows = controller.Run(str(ap)).ledger()[0]
    assert rows[tuple(int(x) for x in key.split("/"))]["status"] == "FAILED"
    assert sum(r["status"] == "OK" for r in rows.values()) == 19
    state = json.load(open(os.path.join(str(ap), "ctl", "supervisor_state.json")))
    assert state["strikes"] == {key: 2}
    for p in pilots:
        p.wait(timeout=60)


def test_a_final_stage_over_the_link_keeps_the_extrinsic_draws(inproc_run, tmp_path):
    """Protects: the extrinsic draws a pilot's engine writes beside its shard reach the run
    directory, so a final stage whose pilots are OSPool jobs certifies with its extrinsic table.
    Oracle: metamorphic, against the one-process final stage of the same run: same estimate, and
    the table equal byte for byte."""
    here, ap = tmp_path / "here", tmp_path / "ap"
    for d in (here, ap):
        controller.make_final(str(inproc_run), str(d), 1500, {}, {})
    draws = dict(LEDGER_FAKE_EXTRINSIC="3")
    cmd = [sys.executable, "-B", RIFT_RUN, "--run-dir", str(here), "--resident-backend", "fake"]
    assert subprocess.run(cmd, env=_env(draws), timeout=300).returncode == 0
    st = _station(ap, ["--fleet", "2", "--station-for", "120"], sizes=())
    pilots = [_pilot(ap, tmp_path / ("w%d" % k), env=draws) for k in (1, 2)]
    assert st.wait(timeout=150) == 0
    assert [p.wait(timeout=60) for p in pilots] == [0, 0]
    cert = _same_certificate(here, ap)
    info = cert["products"]["extrinsic"]
    assert cert["certified"] and not (info["missing"] or info["lnL_mismatch"] or info["failed"]), info
    a, b = (open(os.path.join(str(d), "extrinsic_posterior_samples.dat")).read() for d in (here, ap))
    assert a == b and a.count("\n") > 1000
    assert not _events(ap, "refused")


@pytest.mark.parametrize("state", ["RUNNING", "DONE"])
def test_a_pilot_off_the_noloop_path_stops_the_run_after_its_lease_was_closed(tmp_path, state):
    """Protects: a pilot whose engine left the NoLoop path stops the run at the station (status 5)
    also when the station had closed its lease with a record that does not say so, and when the run
    was DONE.  Oracle: analytic."""
    ap = tmp_path / "ap"
    st = _station(ap, ["--fleet", "1", "--station-for", "40", "--stale-after", "60"])
    pilot = _pilot(ap, tmp_path / "w1", env=dict(LEDGER_FAKE_OFF_NOLOOP="1", LEDGER_FAKE_SLEEP="0.2"))
    t_end = time.time() + 60
    logs = os.path.join(str(tmp_path), "w1", "run", "logs", "*.log")
    while not any(inproc._off_noloop(f) for f in glob.glob(logs)) and time.time() < t_end:
        time.sleep(0.05)
    base = _events(ap, "assign")[0]["lease"]
    st.send_signal(signal.SIGSTOP)
    rec = dict(lease=base, shard="", rows=0, missing=1, status=None, killed=True, wall=1.0, off_noloop=0,
               in_flight=None, stale=True, pilot="p", host="h")
    assert spool.create_exclusive(os.path.join(str(ap), "spool", "done", base + ".json"), json.dumps(rec))
    run = controller.Run(str(ap))
    run.set_head(**dict(run.head(), state=state))
    st.send_signal(signal.SIGCONT)
    assert pilot.wait(timeout=60) == 5
    assert st.wait(timeout=60) == 5 and controller.off_noloop(run.head())


def test_one_lease_is_out_until_the_sky_proposal_is_in_the_run_directory(tmp_path):
    """Protects: while a run whose engine fits a sky proposal has none, the station gives out
    one lease, so no two workers fit two proposals that `verify` would refuse; once the
    proposal is in, every free pilot gets a lease.  Oracle: the count of leases out."""
    ap = tmp_path / "ap"
    assert _station(ap, ["--fleet", "3", "--station-for", "0.5"]).wait(timeout=60) == 3
    eng_path = os.path.join(str(ap), "engine.json")
    eng = json.load(open(eng_path))
    eng.update(backend="cupy-noloop-2dsky", sky_proposal="network-2d")
    controller.write_atomic(eng_path, json.dumps(eng))
    st = ospool.Station(str(ap), fleet=3, stale_after=60.0, min_lease_rows=8)
    for name in ("pa", "pb", "pc"):
        controller.write_atomic(st.sp.p("pilots", name + ".json"), json.dumps(dict(slots=1, leases=[], beat=1)))
    st.step()
    st.step()
    assert sum(len(st.holding(p)) for p in ("pa", "pb", "pc")) == 1
    controller.write_atomic(os.path.join(str(ap), "artifacts", "sky_proposal.json"), "{}")
    st.step()
    assert [len(st.holding(p)) for p in ("pa", "pb", "pc")] == [1, 1, 1]


def test_an_event_bundle_carries_the_files_the_engine_reads(tmp_path):
    """Protects: the bundle holds every file the ILE arguments name at its relative path, and
    the frames of the cache, which after unpacking names frames with the bytes the access
    point had.  An absolute path is refused.  Oracle: the bytes of the source files."""
    src = tmp_path / "src"
    (src / "frames").mkdir(parents=True)
    frame = os.urandom(4096)
    (tmp_path / "H-H1_GWOSC-1126259446-32.gwf").write_bytes(frame)
    (src / "local.cache").write_text("H H1_GWOSC 1126259446 32 file://localhost%s\n" % (tmp_path / "H-H1_GWOSC-1126259446-32.gwf"))
    (src / "H1-psd.xml.gz").write_bytes(b"psd bytes")
    engine = dict(cwd=str(src), ile_args=["X", "--cache", "local.cache", "--psd-file", "H1=H1-psd.xml.gz",
                                          "--time-marginalization", "--vectorized", "--gpu", "--force-xpy"])
    tarball = ospool.build_event_bundle(engine, str(tmp_path / "out"))
    assert ospool.build_event_bundle(engine, str(tmp_path / "out")) == tarball       # named by its bytes
    ev = tmp_path / "event"
    ospool.unpack_event_bundle(tarball, str(ev))
    assert (ev / "H1-psd.xml.gz").read_bytes() == b"psd bytes"
    url = (ev / "local.cache").read_text().split()[-1]
    assert url.startswith("file://localhost" + str(ev)) and open(url[len("file://localhost"):], "rb").read() == frame
    with tarfile.open(tarball) as t:
        assert sorted(t.getnames()) == [".bundle.json", "H1-psd.xml.gz", "frames/H-H1_GWOSC-1126259446-32.gwf", "local.cache"]
    engine["ile_args"][2] = str(src / "local.cache")
    with pytest.raises(SystemExit):
        ospool.build_event_bundle(engine, str(tmp_path / "out2"))
