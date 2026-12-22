"""The in-process transport: one supervisor drives a ledger run on one host.

Loop: one controller tick; if it asks for rows, one engine process per lease, side by
side.  The supervisor returns when the run stops, when its time budget ends, or when an
engine log shows the likelihood left the NoLoop path.  Started again on the same
directory it resumes, because the directory holds the whole state.

After an engine exits, by what its shard and its in-flight file hold:
  killed by this supervisor        nothing is recorded; the next lease covers the missing rows
  every lease row has a line       nothing to do (the engine reports its own failed points)
  died on a key, engine known good a strike against that key; two strikes make it FAILED (L = 0)
  anything else with rows missing  the engine is not working: no row is marked

An engine whose shard, in-flight file and log all stand still for `engine_idle` seconds is
hung.  The supervisor kills it, and that end is judged as the engine's own death.

A launch is one round of engines, one per lease.  Three launches in a row in which no
engine finished its lease or earned a strike end the supervisor with exit status 6.

A point is marked failed only on evidence about that point.  The engine's own line is
evidence.  A death while a key was in flight is evidence only if the engine wrote a row
in the same launch, which shows that it works.  A key on which a launch died without
that is moved to the end of the next lease, so the launch after shows whether the engine
works on other points.  When only such keys are left, the controller puts a key that
already has a row first in the lease, so that launch can still show the engine works.
An engine that cannot start, has lost its GPU, or ends before its last point therefore
never turns points into zeros: a lost device earns the key in flight one strike at most.
An engine that writes no in-flight file gets no strikes.

A supervisor that was itself lost, with its node, left its leases in flight with no
record.  At the next start each shard that still has an in-flight file and no record is
recorded as lost and settled as the spool transport settles a lost pilot's lease: no
strike, and the key in flight goes last in its next lease.

Engine logs are read for lines off the NoLoop path after each lease, and all of them
again at every start, compressed ones included: a supervisor ended in mid-lease never
read its last logs.

`chaos` kills engines on purpose, for tests: `engine=N` engine processes on alternate
launches, each after a random delay between `lo` and `hi` seconds, or, with `rows=K`,
once its shard holds K lines.  Every kill is logged
in ctl/chaos.jsonl.
"""
import fcntl
import glob
import gzip
import json
import os
import select
import shlex
import signal
import socket
import subprocess
import sys
import time

import numpy as np

from . import controller

EXIT_DONE, EXIT_BUDGET, EXIT_FAILED, EXIT_REDLINE, EXIT_ENGINE = 0, 3, 4, 5, 6
BARREN_LIMIT = 3      # consecutive launches in which no engine finished its lease or earned a strike
# Lines that mean an engine was not on the NoLoop likelihood (RIFT AGENTS.md, REDLINE).
# `Override --gpu` is expected on a host without cupy once --force-xpy is given, which the engine requires.
OFF_NOLOOP = ("this is the old vectorized code path not the xpy path", "NOT APPLIED -- this configuration cannot honour")


def _log(run_dir, name, rec):
    os.makedirs(os.path.join(run_dir, "ctl"), exist_ok=True)
    with open(os.path.join(run_dir, "ctl", name), "a") as f:
        f.write(json.dumps(dict(rec, t=time.time())) + "\n")


def _shard_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                keys.add((r["s"], r["i"]))
            except ValueError:
                pass
    return keys


def _off_noloop(logf):
    try:
        with (gzip.open if logf.endswith(".gz") else open)(logf, "rt", errors="replace") as f:
            text = f.read()
    except (OSError, EOFError):
        return 0
    return sum(text.count(s) for s in OFF_NOLOOP)


def _stop_off_noloop(run_dir, off, fence=None):
    """Rows from an engine off the NoLoop path must not enter a fit or an estimate: end the run,
    also one that is DONE."""
    r = controller.Run(run_dir, fence)
    r.set_head(**dict(r.head() or {}, state="FAILED", reason=controller.OFF_REASON))
    print("ledger run: %d engine log lines show the likelihood off the NoLoop path; stopping" % off, flush=True)
    return EXIT_REDLINE


def lease_record(lease, base, logf, status, killed, wall, cleanup=None):
    """What one engine launch left, read where the engine ran: rows written, rows missing,
    the key in flight when it ended, and log lines off the NoLoop path.  Removes the
    in-flight file and, by the glob template `cleanup`, the engine's own output files."""
    have = _shard_keys(lease["shard"])
    keys = [tuple(k) for k in json.load(open(lease["keys"]))["keys"]]
    rec = dict(lease=base, shard=lease["shard"], rows=len(have), missing=sum(k not in have for k in keys), status=status,
               killed=bool(killed), wall=wall, off_noloop=_off_noloop(logf), in_flight=None)
    if cleanup:
        for f in glob.glob(cleanup.format(base=base)):
            try:
                os.remove(f)
            except OSError:
                pass
    flight = lease["shard"] + ".inflight"
    if os.path.exists(flight):
        try:
            key = tuple(json.load(open(flight))["key"])
            if (key[1], key[2]) not in have:          # else it ended after that key's line was written
                rec["in_flight"] = list(key)
        except (OSError, ValueError, KeyError, TypeError, IndexError):     # OSError: a live engine removed it meanwhile
            pass
        try:
            os.remove(flight)
        except OSError:
            pass
    return rec


def _strike(state, rec, key, reason):
    """One strike against `key`; the second writes its FAILED line."""
    name = "%d/%d/%d" % tuple(key)
    state["strikes"][name] = state["strikes"].get(name, 0) + 1
    rec["strike"] = name
    if state["strikes"][name] >= 2:
        with open(rec["shard"][:-6] + "-ctl.jsonl", "a") as f:
            f.write(json.dumps(dict(v=key[0], s=key[1], i=key[2], status="FAILED", lnL=None, reason=reason)) + "\n")
        rec["recorded_failed"] = 1


def engine_signs(shard, logf):
    """What a working engine changes: the sizes of its shard and of its log, and its in-flight
    file.  No file time is read."""
    out = []
    for f in (shard, logf):
        try:
            out.append(os.stat(f).st_size)
        except OSError:
            out.append(None)
    try:
        with open(shard + ".inflight") as f:
            out.append(f.read())
    except OSError:
        out.append(None)
    return tuple(out)


class Still:
    """For how long has this process watched each engine show no sign of work (engine_signs)?
    The time is this process's own clock.  Every watch starts again when the watcher itself
    did not look for `gap` seconds: it was stopped or busy, and its engines may have been
    stopped with it."""

    def __init__(self, gap, clock=time.monotonic):
        self.gap, self.clock, self.seen, self.last = gap, clock, {}, None

    def seconds(self, name, signs):
        now = self.clock()
        if self.last is not None and now - self.last > self.gap:
            self.seen.clear()
        self.last = now
        if name not in self.seen or self.seen[name][0] != signs:
            self.seen[name] = (signs, now)
        return now - self.seen[name][1]


def settle(state, rec):
    """Apply one launch's record to the supervisor state, by the rules in the module text.
    Returns "worked" (the lease was finished, or the launch earned a strike), "idle" (rows
    missing and no evidence against one point) or None (the launch was stopped by its
    supervisor, which is evidence of nothing, or its pilot was lost).  Two strikes write the
    key's FAILED line.

    A record marked `stale` is of a launch whose pilot was lost without a word (the spool
    transport).  The key in flight then goes last in its next lease, so the rows beside it do
    not wait for it, and the lost pilot's host is listed under the key in `lost_on`.  It earns
    no strike: a scheduler may end a job without a signal (a priority preemption at CIT on
    2026-12-01 did), and such an end says nothing about the point."""
    if rec.get("stale"):
        key = rec.get("in_flight")
        if key is None:
            return None
        if list(key) not in state.setdefault("defer", []):
            state["defer"].append(list(key))
        hosts = state.setdefault("lost_on", {}).setdefault("%d/%d/%d" % tuple(key), [])
        if rec.get("host") is not None and rec["host"] not in hosts:
            hosts.append(rec["host"])
        return None
    if rec["killed"]:
        return None
    if not rec["missing"]:
        return "worked"
    key = rec.get("in_flight")
    if key is not None and rec["rows"]:               # it wrote a row first, so this engine works
        _strike(state, rec, key, "the engine died twice on this point")
        return "worked"
    rec["not_working"] = True
    if key is not None and list(key) not in state.setdefault("defer", []):
        state["defer"].append(list(key))
    return "idle"


def _chaos_kills(run_dir):
    """Engine kills made on purpose so far.  ctl/chaos.jsonl is their one record, so a
    supervisor that is itself killed cannot lose count of them."""
    path = os.path.join(run_dir, "ctl", "chaos.jsonl")
    return sum('"engine"' in line for line in open(path)) if os.path.exists(path) else 0


def _reap_orphans(run_dir):
    """Kill engines a previous supervisor left running on this host, identified by the
    lease path (or run_dir for resident workers) in the command line of their process-group leader."""
    path = os.path.join(run_dir, "ctl", "engines.json")
    if not os.path.exists(path):
        return
    for rec in json.load(open(path)):
        if rec.get("host") != socket.gethostname():
            continue
        try:
            args = subprocess.run(["ps", "-p", str(rec["pgid"]), "-o", "args="], capture_output=True, text=True).stdout
        except OSError:
            continue
        if rec.get("resident"):
            rd = rec.get("run_dir", "")
            match = bool(rd) and "--run-dir" in args and (rd in args or shlex.quote(rd) in args)
        else:
            match = rec["lease"] in args
        if match:
            try:
                os.killpg(rec["pgid"], signal.SIGKILL)
            except OSError:
                pass
    os.remove(path)


def _record_lost_leases(run_dir):
    """Record each lease a lost supervisor left in flight: its shard still has an in-flight
    file and ctl/leases.jsonl has no record of it, as after a node was lost.  The record is
    marked `stale` and `lost` and is settled as the spool transport settles a lost pilot's
    lease (rule 14): no strike, and the key in flight goes last in its next lease.
    lease_record removes the in-flight file.  Call before _reap_orphans, which reads the
    host of each lease from ctl/engines.json and then removes it."""
    flights = sorted(glob.glob(os.path.join(run_dir, "ledger", "shard-*.jsonl.inflight")))
    if not flights:
        return
    log = os.path.join(run_dir, "ctl", "leases.jsonl")
    done = set(json.loads(x)["lease"] for x in open(log) if x.strip()) if os.path.exists(log) else set()
    hosts = {}
    try:
        for r in json.load(open(os.path.join(run_dir, "ctl", "engines.json"))):
            if r.get("lease"):
                hosts[os.path.basename(r["lease"])[:-4]] = r.get("host")
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    state_file = os.path.join(run_dir, "ctl", "supervisor_state.json")
    state = json.load(open(state_file)) if os.path.exists(state_file) else dict(launches=0, strikes={})
    for flight in flights:
        shard = flight[:-len(".inflight")]
        stem = os.path.basename(shard)[len("shard-"):-len(".jsonl")]
        base = "lease-" + stem
        lease = dict(lease=os.path.join(run_dir, "leases", base + ".dat"),
                     keys=os.path.join(run_dir, "leases", base + ".json"), shard=shard)
        if base in done or not os.path.exists(lease["keys"]):
            os.remove(flight)
            continue
        rec = lease_record(lease, base, os.path.join(run_dir, "logs", base + ".log"), None, True, 0.0)
        rec.update(stale=True, lost=True, host=hosts.get(base))
        settle(state, rec)
        _log(run_dir, "leases.jsonl", rec)
    controller.write_atomic(state_file, json.dumps(state))


class ResidentSlot:
    """Supervisor-side handle for one persistent resident worker process."""

    def __init__(self, slot, proc, to_w, from_r, boot_log):
        self.slot = slot
        self.proc = proc
        self.to_w = to_w
        self.from_r = from_r
        self.boot_log = boot_log
        self.worker_pid = proc.pid
        self.buf = b""
        self.msgs = []
        self.eof = False
        self.ready = False
        self.state = "starting"

    def idle_log(self, run_dir):
        return os.path.join(run_dir, "logs", "worker-%d.log" % self.worker_pid)

    def send(self, payload):
        if self.to_w is None:
            return False
        data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                written += os.write(self.to_w, view[written:])
            return True
        except OSError:
            return False

    def drain(self):
        if self.from_r is None or self.eof:
            return
        while True:
            try:
                chunk = os.read(self.from_r, 65536)
            except BlockingIOError:
                break
            except OSError:
                self.eof = True
                break
            if not chunk:
                self.eof = True
                break
            self.buf += chunk
            while b"\n" in self.buf:
                raw, self.buf = self.buf.split(b"\n", 1)
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    self.eof = True
                    return
                if msg.get("op") == "ready":
                    self.ready = True
                    if msg.get("pid"):
                        self.worker_pid = int(msg["pid"])
                self.msgs.append(msg)

    def pop_op(self, op, base=None):
        for idx, msg in enumerate(self.msgs):
            if msg.get("op") == op and (base is None or msg.get("base") == base):
                return self.msgs.pop(idx)
        return None

    def close_fds(self):
        for attr in ("to_w", "from_r"):
            fd = getattr(self, attr)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)

    def reap(self, grace=2.0):
        """Wait for a worker whose IPC ended.  One that is still running after `grace` seconds
        (a corrupt IPC line sets eof on a live worker) is killed, so the wait cannot hang."""
        try:
            self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        return self.proc.returncode

    def kill(self):
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            self.proc.wait(timeout=5.0)
        except (OSError, subprocess.SubprocessError):
            pass
        self.close_fds()
        self.state = "dead"
        return self.proc.returncode


def _spawn_resident(resident_command, slot, run_dir, cwd=None, gpus=None, leash_r=None, boot_tag="inproc"):
    to_r, to_w = os.pipe()
    from_r, from_w = os.pipe()
    os.set_blocking(from_r, False)
    cmd = resident_command.format(ipc_r=to_r, ipc_w=from_w, slot=slot)
    env = dict(os.environ)
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = str(gpus[slot % len(gpus)])
    boot_log = os.path.join(run_dir, "logs", "worker-boot-%s-%d.log" % (boot_tag, slot))
    os.makedirs(os.path.dirname(boot_log), exist_ok=True)
    boot_lf = open(boot_log, "ab")
    try:
        if leash_r is not None:
            from .spool import LEASH
            env["RIFT_LEASH_PASS_FDS"] = "%d,%d" % (to_r, from_w)
            proc = subprocess.Popen(
                [sys.executable, "-c", LEASH, str(leash_r), cmd],
                stdout=boot_lf, stderr=subprocess.STDOUT, start_new_session=True,
                cwd=cwd, env=env, pass_fds=(leash_r, to_r, from_w),
            )
        else:
            proc = subprocess.Popen(
                cmd, shell=True, stdout=boot_lf, stderr=subprocess.STDOUT,
                start_new_session=True, cwd=cwd, env=env, pass_fds=(to_r, from_w),
            )
    except Exception:
        for fd in (to_w, from_r):
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    finally:
        boot_lf.close()
        for fd in (to_r, from_w):
            try:
                os.close(fd)
            except OSError:
                pass
    return ResidentSlot(slot, proc, to_w, from_r, boot_log)


def _dispatch_resident_lease(w, lease, base, logf):
    ok = w.send(dict(
        op="run_lease",
        base=base,
        lease=lease["lease"],
        keys=lease["keys"],
        shard=lease["shard"],
        log=logf,
        n=lease["n"],
    ))
    if ok:
        w.state = "running"
    return ok


def _cancel_resident_jobs(items, grace, workers, ours=None):
    """Gracefully cancel [(job, worker)] pairs and escalate stragglers to SIGKILL."""
    pending = []
    for job, w in items:
        if job.get("done"):
            continue
        if w is None or w.state == "dead":
            job["done"] = True
            job["killed"] = True
            continue
        if w.state == "starting":
            if ours is not None:
                ours.add(w.proc.pid)
            job["rc"] = w.kill()
            workers.pop(w.slot, None)
            job["done"] = True
            job["killed"] = True
            job["sigkilled"] = True
            continue
        w.send({"op": "cancel", "base": job["base"]})
        pending.append((job, w))

    deadline = time.monotonic() + max(0.0, float(grace))
    while pending:
        fds = [w.from_r for _, w in pending if w.from_r is not None]
        left = max(0.0, deadline - time.monotonic())
        if fds and left > 0.0:
            try:
                select.select(fds, [], [], min(0.05, left))
            except InterruptedError:
                pass
        still_pending = []
        for job, w in pending:
            w.drain()
            msg = w.pop_op("lease_done", job["base"])
            if msg is not None:
                job["done"] = True
                job["rc"] = int(msg.get("status", 0))
                job["preempted"] = bool(msg.get("preempted", True))
                job["killed"] = True
                job["wall"] = time.time() - job["t0"]
                w.state = "idle"
                continue
            if w.eof or w.proc.poll() is not None:
                w.reap()
                job["done"] = True
                job["rc"] = w.proc.returncode
                job["killed"] = True
                job["wall"] = time.time() - job["t0"]
                w.close_fds()
                w.state = "dead"
                workers.pop(w.slot, None)
                continue
            if time.monotonic() < deadline:
                still_pending.append((job, w))
            else:
                if ours is not None:
                    ours.add(w.proc.pid)
                job["rc"] = w.kill()
                workers.pop(w.slot, None)
                job["done"] = True
                job["killed"] = True
                job["sigkilled"] = True
                job["wall"] = time.time() - job["t0"]
        pending = still_pending
        if pending and time.monotonic() >= deadline:
            for job, w in pending:
                if ours is not None:
                    ours.add(w.proc.pid)
                job["rc"] = w.kill()
                workers.pop(w.slot, None)
                job["done"] = True
                job["killed"] = True
                job["sigkilled"] = True
                job["wall"] = time.time() - job["t0"]
            break


def _shutdown_resident_workers(workers, grace=2.0):
    """Shut down all live resident workers cleanly, escalating to SIGKILL if needed."""
    live = [w for w in list(workers.values()) if w.state != "dead"]
    for w in live:
        w.send({"op": "shutdown"})
    deadline = time.monotonic() + min(max(0.0, float(grace)), 2.0)
    while live and time.monotonic() < deadline:
        rem = []
        for w in live:
            if w.proc.poll() is not None:
                w.proc.wait()
                w.close_fds()
                w.state = "dead"
            else:
                rem.append(w)
        live = rem
        if live:
            time.sleep(0.02)
    for w in live:
        w.kill()
    workers.clear()


def _write_resident_engines_json(run_dir, workers, active_leases=()):
    records = []
    for w in workers.values():
        if w.state != "dead" and w.proc.poll() is None:
            records.append(dict(
                host=socket.gethostname(),
                pgid=w.proc.pid,
                resident=True,
                run_dir=run_dir,
                lease=active_leases.get(w.slot),
            ))
    controller.write_atomic(os.path.join(run_dir, "ctl", "engines.json"), json.dumps(records))


def _run_resident(run_dir, resident_command, cwd=None, engines=1, gpus=None, budget=float("inf"), chaos="",
                  min_left=30.0, cleanup=None, engine_idle=3600.0, resident_cancel_grace=5.0):
    t_end = time.time() + budget
    spec = dict(engine=0, seed=0, lo=60.0, hi=400.0, rows=0)
    spec.update({k: float(v) for k, v in (kv.split("=") for kv in chaos.split(",") if kv)})
    state_file = os.path.join(run_dir, "ctl", "supervisor_state.json")
    state = json.load(open(state_file)) if os.path.exists(state_file) else dict(launches=0, strikes={})
    barren = 0
    rng = np.random.default_rng([int(spec["seed"]), state["launches"]])
    workers = {}
    ours = set()
    stopping = [False]
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)

    def on_term(signum, frame):
        stopping[0] = True
        try:
            os.write(wake_w, b"x")
        except OSError:
            pass

    old = signal.signal(signal.SIGTERM, on_term)
    try:
        while True:
            act = controller.tick(controller.Run(run_dir), engines, defer=state.get("defer", []))
            _log(run_dir, "ticks.jsonl", {k: v for k, v in act.items() if k != "leases"})
            if act["action"] in ("done", "failed"):
                _shutdown_resident_workers(workers, resident_cancel_grace)
                print("ledger run %s" % act["action"], flush=True)
                return EXIT_DONE if act["action"] == "done" else EXIT_FAILED
            if act["action"] == "again":
                continue
            left = t_end - time.time()
            if stopping[0] or left < min_left:
                _shutdown_resident_workers(workers, resident_cancel_grace)
                print("ledger run: budget spent; the run resumes on the next start", flush=True)
                return EXIT_BUDGET

            state["launches"] += 1
            kill_at, kill_rows = None, None
            if _chaos_kills(run_dir) < spec["engine"] and state["launches"] % 2 == 1:
                if spec["rows"]:
                    kill_rows = int(spec["rows"])
                else:
                    kill_at = float(rng.uniform(spec["lo"], spec["hi"]))

            t0 = time.time()
            jobs = []
            active_leases = {}
            worker_logs = set()
            for slot, lease in enumerate(act["leases"]):
                base = os.path.basename(lease["lease"])[:-4]
                logf = os.path.join(run_dir, "logs", base + ".log")
                active_leases[slot] = lease["lease"]
                w = workers.get(slot)
                if w is None or w.state == "dead" or w.proc.poll() is not None:
                    if w is not None:
                        w.close_fds()
                    w = _spawn_resident(resident_command, slot, run_dir, cwd=cwd, gpus=gpus, boot_tag="inproc")
                    workers[slot] = w
                worker_logs.add(w.boot_log)
                job = dict(
                    slot=slot, lease=lease, base=base, logf=logf, t0=t0,
                    done=False, rc=None, killed=False, sigkilled=False, preempted=False, wall=0.0,
                )
                if w.state == "idle":
                    if not _dispatch_resident_lease(w, lease, base, logf):
                        w.reap()
                        job["done"] = True
                        job["rc"] = w.proc.returncode
                        job["wall"] = time.time() - t0
                        w.close_fds()
                        w.state = "dead"
                        workers.pop(slot, None)
                jobs.append(job)

            _write_resident_engines_json(run_dir, workers, active_leases)
            why = None
            still, next_look, hung = Still(engine_idle / 2.0), 0.0, set()
            deadline = t0 + (min(left, kill_at) if kill_at is not None else left)

            while any(not j["done"] for j in jobs):
                fds = [wake_r] + [
                    workers[j["slot"]].from_r
                    for j in jobs
                    if not j["done"] and j["slot"] in workers and workers[j["slot"]].from_r is not None
                ]
                try:
                    select.select(fds, [], [], 0.05)
                except InterruptedError:
                    pass
                try:
                    os.read(wake_r, 64)
                except OSError:
                    pass

                for j in jobs:
                    if j["done"]:
                        continue
                    w = workers.get(j["slot"])
                    if w is None:
                        j["done"] = True
                        continue
                    w.drain()
                    if w.state == "starting":
                        if w.pop_op("ready") is not None:
                            worker_logs.add(w.idle_log(run_dir))
                            w.state = "idle"
                            if not _dispatch_resident_lease(w, j["lease"], j["base"], j["logf"]):
                                w.reap()
                                j["done"] = True
                                j["rc"] = w.proc.returncode
                                j["wall"] = time.time() - t0
                                w.close_fds()
                                w.state = "dead"
                                workers.pop(j["slot"], None)
                                continue
                    if w.state == "running":
                        msg = w.pop_op("lease_done", j["base"])
                        if msg is not None:
                            j["done"] = True
                            j["rc"] = int(msg.get("status", 0))
                            j["preempted"] = bool(msg.get("preempted", False))
                            j["wall"] = time.time() - j["t0"]
                            w.state = "idle"
                            continue
                    if w.eof or w.proc.poll() is not None:
                        w.reap()
                        j["done"] = True
                        j["rc"] = w.proc.returncode
                        j["wall"] = time.time() - j["t0"]
                        w.close_fds()
                        w.state = "dead"
                        workers.pop(j["slot"], None)

                if not any(not j["done"] for j in jobs):
                    break

                by_rows = (
                    kill_rows is not None and not jobs[0]["done"]
                    and len(_shard_keys(jobs[0]["lease"]["shard"])) >= kill_rows
                )
                if stopping[0] or by_rows or time.time() >= deadline:
                    why = "chaos" if (not stopping[0] and (by_rows or (kill_at is not None and kill_at < left))) else "budget"
                    if why == "chaos":
                        j0 = jobs[0]
                        w0 = workers.get(j0["slot"])
                        if w0 is not None and not j0["done"]:
                            ours.add(w0.proc.pid)
                            j0["rc"] = w0.kill()
                            workers.pop(j0["slot"], None)
                            j0["done"] = True
                            j0["killed"] = True
                            j0["sigkilled"] = True
                            j0["wall"] = time.time() - j0["t0"]
                        kill_at, kill_rows, deadline = None, None, t0 + left
                        have = _shard_keys(j0["lease"]["shard"])
                        miss = [k for k in (tuple(k) for k in json.load(open(j0["lease"]["keys"]))["keys"]) if k not in have]
                        _log(run_dir, "chaos.jsonl", dict(
                            kill="engine", lease=j0["base"], rows_kept=len(have),
                            in_flight=list(miss[0]) if miss else None,
                        ))
                        _write_resident_engines_json(run_dir, workers, active_leases)
                        continue
                    targets = [(j, workers.get(j["slot"])) for j in jobs if not j["done"]]
                    _cancel_resident_jobs(targets, resident_cancel_grace, workers, ours=ours)
                    break

                if engine_idle and time.time() >= next_look:
                    next_look = time.time() + min(2.0, engine_idle / 8.0)
                    for j in jobs:
                        if j["done"]:
                            continue
                        w = workers.get(j["slot"])
                        if w is not None and w.proc.poll() is None and still.seconds(j["base"], engine_signs(j["lease"]["shard"], j["logf"])) > engine_idle:
                            hung.add(j["base"])
                            j["rc"] = w.kill()
                            workers.pop(j["slot"], None)
                            j["done"] = True
                            j["wall"] = time.time() - j["t0"]

            off, worked, idle = 0, False, False
            for j in jobs:
                killed = j["sigkilled"] or j["preempted"] or j["killed"]
                rec = lease_record(j["lease"], j["base"], j["logf"], j["rc"], killed, j["wall"], cleanup)
                if j["base"] in hung:
                    rec["hung"] = True
                off += rec["off_noloop"]
                outcome = settle(state, rec)
                worked, idle = worked or outcome == "worked", idle or outcome == "idle"
                _log(run_dir, "leases.jsonl", rec)
            for w in workers.values():
                worker_logs.add(w.idle_log(run_dir))
                worker_logs.add(w.boot_log)
            off += sum(_off_noloop(p) for p in worker_logs)
            barren = 0 if worked else barren + idle
            controller.write_atomic(state_file, json.dumps(state))
            _write_resident_engines_json(run_dir, workers, {})
            if off:
                _shutdown_resident_workers(workers, resident_cancel_grace)
                return _stop_off_noloop(run_dir, off)
            if barren >= BARREN_LIMIT:
                _shutdown_resident_workers(workers, resident_cancel_grace)
                print("ledger run: in %d launches in a row no engine finished its lease or gave evidence "
                      "against one point; the engine is not working, see %s.  These launches marked no point "
                      "failed." % (barren, os.path.join(run_dir, "logs")), flush=True)
                return EXIT_ENGINE
            if why == "budget":
                _shutdown_resident_workers(workers, resident_cancel_grace)
                print("ledger run: budget spent; the run resumes on the next start", flush=True)
                return EXIT_BUDGET
    finally:
        for w in list(workers.values()):
            if w.state != "dead":
                w.kill()
        workers.clear()
        for fd in (wake_r, wake_w):
            try:
                os.close(fd)
            except OSError:
                pass
        if os.path.exists(os.path.join(run_dir, "ctl", "engines.json")):
            try:
                os.remove(os.path.join(run_dir, "ctl", "engines.json"))
            except OSError:
                pass
        signal.signal(signal.SIGTERM, old)


def run(run_dir, engine_command, cwd=None, engines=1, gpus=None, budget=float("inf"), chaos="", min_left=30.0,
        cleanup=None, engine_idle=3600.0, resident_command=None, resident_cancel_grace=5.0):
    """Drive the run.  engine_command is a shell template with {lease} {keys} {shard} {n} {log} {base}.
    cleanup is a glob template in {base}: files an engine leaves that are removed after its lease.
    An engine that shows no sign of work for engine_idle seconds is killed, and its end is
    judged as its own (0: never)."""
    os.makedirs(os.path.join(run_dir, "ctl"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    lock = open(os.path.join(run_dir, "ctl", "lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("ledger run: another supervisor holds %s" % lock.name)
    _record_lost_leases(run_dir)
    _reap_orphans(run_dir)
    off = sum(_off_noloop(f) for f in glob.glob(os.path.join(run_dir, "logs", "*.log*")))
    if off and os.path.exists(os.path.join(run_dir, "HEAD.json")):
        return _stop_off_noloop(run_dir, off)
    if resident_command is not None:
        return _run_resident(
            run_dir, resident_command, cwd=cwd, engines=engines, gpus=gpus, budget=budget, chaos=chaos,
            min_left=min_left, cleanup=cleanup, engine_idle=engine_idle,
            resident_cancel_grace=resident_cancel_grace,
        )
    t_end = time.time() + budget
    spec = dict(engine=0, seed=0, lo=60.0, hi=400.0, rows=0)
    spec.update({k: float(v) for k, v in (kv.split("=") for kv in chaos.split(",") if kv)})
    state_file = os.path.join(run_dir, "ctl", "supervisor_state.json")
    state = json.load(open(state_file)) if os.path.exists(state_file) else dict(launches=0, strikes={})
    barren = 0
    rng = np.random.default_rng([int(spec["seed"]), state["launches"]])
    live, ours = [], set()        # running engines; pids this supervisor killed

    def stop_engines(signum=None, frame=None):
        for eng in live:
            ours.add(eng.pid)
            try:
                os.killpg(eng.pid, signal.SIGKILL)
            except OSError:
                pass
        if signum is not None:
            raise SystemExit(EXIT_BUDGET)

    old = signal.signal(signal.SIGTERM, stop_engines)
    try:
        while True:
            act = controller.tick(controller.Run(run_dir), engines, defer=state.get("defer", []))
            _log(run_dir, "ticks.jsonl", {k: v for k, v in act.items() if k != "leases"})
            if act["action"] in ("done", "failed"):
                print("ledger run %s" % act["action"], flush=True)
                return EXIT_DONE if act["action"] == "done" else EXIT_FAILED
            if act["action"] == "again":
                continue
            left = t_end - time.time()
            if left < min_left:
                print("ledger run: budget spent; the run resumes on the next start", flush=True)
                return EXIT_BUDGET
            state["launches"] += 1
            kill_at, kill_rows = None, None
            if _chaos_kills(run_dir) < spec["engine"] and state["launches"] % 2 == 1:
                if spec["rows"]:
                    kill_rows = int(spec["rows"])
                else:
                    kill_at = float(rng.uniform(spec["lo"], spec["hi"]))
            t0 = time.time()
            jobs = []
            for slot, lease in enumerate(act["leases"]):
                base = os.path.basename(lease["lease"])[:-4]
                logf = os.path.join(run_dir, "logs", base + ".log")
                cmd = engine_command.format(lease=shlex.quote(lease["lease"]), keys=shlex.quote(lease["keys"]),
                                            shard=shlex.quote(lease["shard"]), n=lease["n"], log=shlex.quote(logf),
                                            base=base)
                env = dict(os.environ)
                if gpus:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpus[slot % len(gpus)])
                lf = open(logf, "ab")
                eng = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                                       cwd=cwd, env=env)
                live.append(eng)
                jobs.append((lease, base, logf, lf, eng))
            controller.write_atomic(os.path.join(run_dir, "ctl", "engines.json"), json.dumps(
                [dict(host=socket.gethostname(), pgid=eng.pid, lease=lease["lease"]) for lease, _, _, _, eng in jobs]))
            why = None
            still, next_look, hung = Still(engine_idle / 2.0), 0.0, set()
            deadline = t0 + (min(left, kill_at) if kill_at is not None else left)
            while any(eng.poll() is None for _, _, _, _, eng in jobs):
                by_rows = (kill_rows is not None and jobs[0][4].poll() is None
                           and len(_shard_keys(jobs[0][0]["shard"])) >= kill_rows)
                if by_rows or time.time() >= deadline:
                    why = "chaos" if by_rows or (kill_at is not None and kill_at < left) else "budget"
                    # a chaos kill takes one engine; the budget takes all
                    for _, _, _, _, eng in (jobs[:1] if why == "chaos" else jobs):
                        if eng.poll() is None:
                            ours.add(eng.pid)
                        try:
                            os.killpg(eng.pid, signal.SIGKILL)
                        except OSError:
                            pass
                    if why == "chaos":
                        kill_at, kill_rows, deadline = None, None, t0 + left
                        lease, base = jobs[0][0], jobs[0][1]
                        jobs[0][4].wait()
                        have = _shard_keys(lease["shard"])
                        miss = [k for k in (tuple(k) for k in json.load(open(lease["keys"]))["keys"]) if k not in have]
                        _log(run_dir, "chaos.jsonl", dict(kill="engine", lease=base, rows_kept=len(have),
                                                           in_flight=list(miss[0]) if miss else None))
                        continue
                    break
                if engine_idle and time.time() >= next_look:
                    next_look = time.time() + min(2.0, engine_idle / 8.0)
                    for lease, base, logf, _, eng in jobs:
                        if eng.poll() is None and still.seconds(base, engine_signs(lease["shard"], logf)) > engine_idle:
                            hung.add(base)                # its own failure: the pid is not added to `ours`
                            try:
                                os.killpg(eng.pid, signal.SIGKILL)
                            except OSError:
                                pass
                time.sleep(0.05)
            off, worked, idle = 0, False, False
            for slot, (lease, base, logf, lf, eng) in enumerate(jobs):
                eng.wait()
                lf.close()
                live.remove(eng)
                rec = lease_record(lease, base, logf, eng.returncode, eng.pid in ours, time.time() - t0, cleanup)
                if base in hung:
                    rec["hung"] = True
                off += rec["off_noloop"]
                outcome = settle(state, rec)
                worked, idle = worked or outcome == "worked", idle or outcome == "idle"
                _log(run_dir, "leases.jsonl", rec)
            barren = 0 if worked else barren + idle
            controller.write_atomic(state_file, json.dumps(state))
            if os.path.exists(os.path.join(run_dir, "ctl", "engines.json")):
                os.remove(os.path.join(run_dir, "ctl", "engines.json"))
            if off:
                return _stop_off_noloop(run_dir, off)
            if barren >= BARREN_LIMIT:
                print("ledger run: in %d launches in a row no engine finished its lease or gave evidence "
                      "against one point; the engine is not working, see %s.  These launches marked no point "
                      "failed." % (barren, os.path.join(run_dir, "logs")), flush=True)
                return EXIT_ENGINE
            if why == "budget":
                print("ledger run: budget spent; the run resumes on the next start", flush=True)
                return EXIT_BUDGET
    finally:
        stop_engines()
        signal.signal(signal.SIGTERM, old)
