"""The OSPool transport (M2): pilots on execute nodes that share no filesystem with the
access point.

The run directory lives on the access point (AP).  Two kinds of process work on it:

    station   on the AP, beside the run directory.  It is the only process that changes a
              name another process reads.  It ingests what pilots send, runs the spool
              transport's tick (spool.Spool.tick: settle records, close the leases of lost
              pilots, controller tick, write tickets), hands open tickets to pilots, and
              writes one downlink file per pilot.  It runs for a bounded time and is started
              again (cron and flock on ap41), so no process outlives the AP's CPU limit.
    pilot     one condor job with a GPU.  It keeps a replica of the run directory in its
              sandbox and runs the spool transport's pilot loop (spool.run, ticker=False) on
              that replica.  A relay thread moves files between the replica and the AP.

Files the transport adds to the run directory:

    ospool/inbox/<pilot>.<seq>.<sha16>.pkt   a packet from a pilot (gzip JSON).  Its name holds the
                                            sha256 of its bytes, so a packet still being written
                                            does not match its name and is not read.
    ospool/to/<pilot>.json                  the downlink of one pilot, replaced by rename
    ospool/bad/                             packets that never matched their name
    ctl/ospool_state.json                   what the station assigned to each pilot
    ctl/ospool.jsonl                        what the station did

A packet carries, cumulatively since the last packet the station acknowledged: the pilot's
card, the in-flight file of each lease it holds, every file under ledger/ whose name holds
the stem of one of its leases (rows, and any row-keyed sidecar), new artifacts (the sky
proposal), and the record and log of each lease that ended.  The station applies files
before records, so a record never arrives before its rows.

The downlink carries: the sequence number of the last packet applied, HEAD, the tickets
assigned to the pilot with their lease files, the leases of the pilot another process closed,
and a manifest (relative path: sha256) of the files a worker reads: engine.json,
config.json, plans/, artifacts/, and the shards of versions before HEAD's.  The pilot fetches
a file of the manifest only when its sha256 changed.

Rules kept from the spool transport (spool.py): a claim is one rename, made by the station
for the pilot; a pilot records and never judges; a lease is live while its pilot's card names
it under a counter that advances, on the station's clock; a record written after its lease was
closed is ignored; the first row of a key wins.

The sky proposal.  A resident engine with sky_proposal network-2d fits the proposal on the
first lease that finds none, and every row names the proposal it divided by.  Workers on two
GPU models can fit two proposals from the same points, and `verify` fails a version with two.
So while the AP has no proposal for the current version, the station has at most one lease out.
The worker that fits it writes it in its replica; the pilot sends it; the station creates it
by exclusive create; every later lease finds it in the manifest before it starts.

Chirp (condor_chirp, htchirp) moves the files.  It reaches the AP through the job's shadow,
needs no token, and writes under the job's initial directory, which is the run directory.
G6 (2026-11-13) confirmed put, fetch, attributes and the user log on four OSPool sites; this
module uses put and fetch only.
"""
import base64
import glob
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

from . import controller, spool
from .extrinsic import SIDECAR_PREFIX
from .inproc import EXIT_BUDGET, EXIT_DONE, EXIT_FAILED, EXIT_REDLINE, _log

PILOT_RE = re.compile(r"^[A-Za-z0-9_-]+$")
PACKET_RE = re.compile(r"^(?P<pilot>[A-Za-z0-9_-]+)\.(?P<seq>\d{8})\.(?P<sha>[0-9a-f]{16})\.pkt$")
BAD_AFTER = 600.0          # seconds a packet may stay unmatched by its name before it is moved to bad/
LOG_CAP = 4 << 20          # bytes of one log a packet carries (its tail)
REDLINE = ("--time-marginalization", "--vectorized", "--gpu", "--force-xpy")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_bytes_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.tmp.%s.%d" % (path, socket.gethostname(), os.getpid())
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def shard_version(name):
    """Version of a file named shard-vNN-..., or None."""
    m = re.match(r"^shard-v(\d+)-", name)
    return int(m.group(1)) if m else None


def stem_of(base):
    """lease-v01-n0003 -> v01-n0003, the part a lease's files share."""
    return base[len("lease-"):] if base.startswith("lease-") else base


def owns(stem, name):
    """Is `name` a file of the lease with this stem under ledger/: its shard, its extrinsic
    draws (extrinsic.sidecar_path), or a row-keyed sidecar named after either (shard-<stem>.<anything>,
    shard-<stem>-..., shard-<stem>_...)?  Neither its in-flight file nor the strike file the
    station writes beside it."""
    for head in ("shard-" + stem, SIDECAR_PREFIX + stem):
        if name.startswith(head) and name[len(head):][:1] in (".", "-", "_"):
            return not name.endswith((".inflight", "-ctl.jsonl")) and ".tmp." not in name
    return False


def needs_sky_fit(engine, head):
    """The artifact a worker of this run fits when it finds none, relative to the run
    directory; None when the engine fits none (fake backend, sky_proposal none, a proposal
    given in engine.json)."""
    if engine.get("mode") != "resident" or not str(engine.get("backend", "")).startswith(("cupy", "jax")):
        return None
    if engine.get("sky_proposal", "network-2d") != "network-2d":
        return None
    if engine.get("sky_proposal_file") or engine.get("sky_proposal_dict") is not None:
        return None
    if engine.get("sky_refit", "once") == "version" and str(engine.get("backend")).startswith("cupy"):
        return "artifacts/sky_proposal.v%02d.json" % int((head or {}).get("version", 1))
    return "artifacts/sky_proposal.json"


# ---- links: how a pilot reaches the AP ---------------------------------------------------------------

class LinkError(OSError):
    pass


class DirLink:
    """A stand-in for chirp on one host: paths are relative to `root`, the run directory.  A put
    writes in place, as chirp's does, so a reader can see a part of it.  `faults`, for tests,
    is "seed=S,put=P,fetch=Q": that fraction of puts fails after writing half the file, and of
    fetches fails before reading."""

    def __init__(self, root, faults=None):
        import random
        self.root = root
        spec = dict(kv.split("=", 1) for kv in (faults or "").split(",") if kv)
        self.rate = dict(put=float(spec.get("put", 0)), fetch=float(spec.get("fetch", 0)))
        self.rng = random.Random(int(spec.get("seed", 0)))

    def _fails(self, op):
        return self.rate[op] > 0 and self.rng.random() < self.rate[op]

    def put(self, local, rel):
        dst = os.path.join(self.root, rel)
        data = open(local, "rb").read()
        if self._fails("put"):
            with open(dst, "wb") as out:
                out.write(data[:len(data) // 2])
            raise LinkError("put %s: injected failure" % rel)
        with open(dst, "wb") as out:
            out.write(data)

    def fetch(self, rel, local):
        """True if the file was there and was copied to `local`."""
        if self._fails("fetch"):
            raise LinkError("fetch %s: injected failure" % rel)
        try:
            with open(os.path.join(self.root, rel), "rb") as src:
                data = src.read()
        except FileNotFoundError:
            return False
        with open(local, "wb") as out:
            out.write(data)
        return True


class ChirpLink:
    """Chirp through the job's shadow.  Uses the htchirp library if it imports, else the
    condor_chirp binary.  The htchirp command line exits 0 on failure (G6), so neither path
    trusts an exit status alone: a fetch is judged by the file it leaves, a put by the size the
    library reports."""

    def __init__(self, workdir="."):
        cfg = os.environ.get("_CONDOR_CHIRP_CONFIG")
        here = os.path.join(workdir, ".chirp.config")
        if cfg and os.path.exists(cfg) and not os.path.exists(here):
            try:
                os.symlink(os.path.abspath(cfg), here)        # htchirp looks in the working directory (G6)
            except OSError:
                pass
        self.workdir = workdir
        try:
            import htchirp
            self.htchirp = htchirp
        except ImportError:
            self.htchirp = None
        self.binary = shutil.which("condor_chirp")
        for c in ("/usr/libexec/condor/condor_chirp", "/usr/lib/condor/libexec/condor_chirp"):
            if self.binary is None and os.access(c, os.X_OK):
                self.binary = c
        if self.htchirp is None and self.binary is None:
            raise SystemExit("ledger ospool: neither htchirp nor condor_chirp is available in this job")
        self._client = None

    def _c(self):
        if self._client is None:
            # htchirp looks for .chirp.config in $_CONDOR_SCRATCH_DIR, which some glideins leave
            # elsewhere (G6): read the file the job names and pass what it holds.
            kw = {}
            for path in (os.environ.get("_CONDOR_CHIRP_CONFIG"), os.path.join(self.workdir, ".chirp.config")):
                if path and os.path.exists(path):
                    host, port, cookie = open(path).read().split()[:3]
                    kw = dict(host=host, port=int(port), cookie=cookie)
                    break
            self._client = self.htchirp.HTChirp(**kw)
            self._client.connect()
        return self._client

    def _drop(self):
        try:
            if self._client is not None:
                self._client.disconnect()
        except Exception:
            pass
        self._client = None

    def put(self, local, rel):
        size = os.path.getsize(local)
        if self.htchirp is not None:
            try:
                got = self._c().put(local, rel, mode=0o644)
            except Exception as err:
                self._drop()
                raise LinkError("chirp put %s: %r" % (rel, err))
            if got is not None and int(got) != size:
                raise LinkError("chirp put %s: wrote %s of %d bytes" % (rel, got, size))
            return
        out = subprocess.run([self.binary, "put", "-mode", "644", local, rel], capture_output=True, text=True,
                             cwd=self.workdir)
        if out.returncode != 0 or out.stderr.strip():
            raise LinkError("condor_chirp put %s: %s" % (rel, (out.stderr or out.stdout).strip()))

    def fetch(self, rel, local):
        if os.path.exists(local):
            os.remove(local)
        if self.htchirp is not None:
            try:
                self._c().fetch(rel, local)
            except self.htchirp.HTChirp.DoesntExist:
                return False
            except Exception as err:
                self._drop()
                raise LinkError("chirp fetch %s: %r" % (rel, err))
            return os.path.exists(local)
        out = subprocess.run([self.binary, "fetch", rel, local], capture_output=True, text=True, cwd=self.workdir)
        if os.path.exists(local) and out.returncode == 0:
            return True
        text = (out.stderr + out.stdout).lower()
        if "no such file" in text or "doesn't exist" in text or "no object" in text or "does not exist" in text:
            return False
        raise LinkError("condor_chirp fetch %s: %s" % (rel, (out.stderr or out.stdout).strip()))


# ---- the station, on the AP ---------------------------------------------------------------------------

class Station:
    def __init__(self, run_dir, fleet=1, stale_after=600.0, min_lease_rows=32, me=None):
        self.run_dir, self.fleet, self.min_lease_rows = run_dir, int(fleet), int(min_lease_rows)
        self.me = me or "station-%s" % spool.pilot_id()
        self.sp = spool.Spool(run_dir, self.me, stale_after)
        for d in ("inbox", "to", "bad"):
            os.makedirs(self.p(d), exist_ok=True)
        self.state_file = os.path.join(run_dir, "ctl", "ospool_state.json")
        self.state = spool.read_json(self.state_file) or dict(pilots={})
        self.shas = {}               # relative path -> (size, mtime_ns, sha256): the AP's files are local to this process
        self.sent = {}               # pilot -> sha256 of the downlink last written
        self.engine = json.load(open(os.path.join(run_dir, "engine.json")))
        if self.engine.get("sky_proposal_file"):
            raise SystemExit("ledger ospool: engine.json names a sky proposal file by a path on this host, which "
                             "a pilot cannot read; give the proposal through the run's artifacts instead")

    def p(self, *parts):
        return os.path.join(self.run_dir, "ospool", *parts)

    def log(self, what, **fields):
        _log(self.run_dir, "ospool.jsonl", dict(fields, event=what, station=self.me))

    def save(self):
        controller.write_atomic(self.state_file, json.dumps(self.state, sort_keys=True))

    def pilot(self, name):
        return self.state["pilots"].setdefault(name, dict(applied=0, assigned={}, exited=None))

    # -- uplink

    def ingest(self):
        """Apply every packet whose bytes match its name, in sequence order per pilot.  Returns the
        number applied."""
        n = 0
        now = time.time()
        for name in sorted(os.listdir(self.p("inbox"))):
            m = PACKET_RE.match(name)
            path = self.p("inbox", name)
            if m is None:
                continue
            pl = self.pilot(m.group("pilot"))
            seq = int(m.group("seq"))
            data = _read(path)
            if data is None:
                continue
            if sha256_bytes(data)[:16] != m.group("sha"):
                try:
                    if now - os.stat(path).st_mtime > BAD_AFTER:     # a pilot lost in the middle of a put
                        os.replace(path, self.p("bad", name))
                except OSError:
                    pass
                continue
            if seq > pl["applied"]:
                try:
                    pkt = json.loads(gzip.decompress(data))
                except (OSError, EOFError, ValueError):
                    os.replace(path, self.p("bad", name))
                    self.log("bad packet", packet=name)
                    continue
                self.apply(m.group("pilot"), pkt)
                pl["applied"] = seq
                n += 1
            os.remove(path)
        if n:
            self.save()
        return n

    def _own(self, pilot, rel):
        """Is `rel` a file this pilot may write: under ledger/, named with the stem of a lease it
        was given, and neither an in-flight file nor a file the station writes?"""
        d, name = os.path.split(os.path.normpath(rel))
        if d != "ledger" or not name or name.startswith("."):
            return False
        return any(owns(stem_of(b), name) for b in self.pilot(pilot)["assigned"])

    def apply(self, pilot, pkt):
        pl = self.pilot(pilot)
        refused = []
        for rel, b64 in sorted(pkt.get("files", {}).items()):
            if self._own(pilot, rel):
                data = base64.b64decode(b64)
                first = not os.path.exists(os.path.join(self.run_dir, rel))
                write_bytes_atomic(os.path.join(self.run_dir, rel), data)
                if first and rel.endswith(".jsonl"):
                    self.log("first rows", pilot=pilot, path=rel, rows=data.count(b"\n"), sent=pkt.get("t"))
            else:
                refused.append(rel)
        want = needs_sky_fit(self.engine, controller.Run(self.run_dir).head())
        for rel, b64 in sorted(pkt.get("artifacts", {}).items()):
            d, name = os.path.split(os.path.normpath(rel))
            if d == "artifacts" and re.match(r"^sky_proposal(\.v\d\d)?\.json$", name):
                made = spool.create_exclusive(os.path.join(self.run_dir, rel), base64.b64decode(b64).decode("utf-8"))
                self.log("artifact", pilot=pilot, path=rel, created=made, wanted=rel == want)
            else:
                refused.append(rel)
        for name, b64 in sorted(pkt.get("logs", {}).items()):
            if "/" in name or name.startswith("."):
                refused.append(name)
                continue
            if not name.startswith("lease-"):
                name = "%s.%s" % (pilot, name)              # worker logs: pids repeat across hosts
            write_bytes_atomic(os.path.join(self.run_dir, "logs", name), base64.b64decode(b64))
        for base, text in sorted(pkt.get("inflight", {}).items()):
            ticket = pl["assigned"].get(base)
            if ticket is not None and not os.path.exists(self.sp.p("done", base + ".json")):
                write_bytes_atomic(ticket["shard"] + ".inflight", text.encode("utf-8"))
        card = pkt.get("card")
        if card is not None and pkt.get("exit") is None:
            controller.write_atomic(self.sp.p("pilots", pilot + ".json"), json.dumps(card))
        for rec in pkt.get("ends", []):
            base = rec.get("lease")
            ticket = pl["assigned"].get(base)
            if ticket is None:
                refused.append("record %s" % base)
                continue
            rec = dict(rec, shard=ticket["shard"], pilot=pilot)       # the AP's path: a strike writes beside it
            if os.path.exists(self.sp.p("done", base + ".json")):
                continue                                  # a packet sent again, or a lease closed meanwhile
            kept = spool.create_exclusive(self.sp.p("done", base + ".json"), json.dumps(rec))
            try:
                os.remove(ticket["shard"] + ".inflight")
            except OSError:
                pass
            self.log("record", pilot=pilot, lease=base, kept=kept, status=rec.get("status"), rows=rec.get("rows"),
                     missing=rec.get("missing"), killed=rec.get("killed"))
        if pkt.get("exit") is not None:
            pl["exited"] = pkt["exit"]
            try:
                os.remove(self.sp.p("pilots", pilot + ".json"))
            except OSError:
                pass
            self.log("pilot exit", pilot=pilot, status=pkt["exit"], host=pkt.get("host"))
        if refused:
            self.log("refused", pilot=pilot, items=refused)

    # -- assignment and downlink

    def live(self):
        """Pilots that have not said they left and whose counter advanced within stale_after."""
        out = []
        for name, pl in sorted(self.state["pilots"].items()):
            card = spool.read_json(self.sp.p("pilots", name + ".json"))
            if pl["exited"] is None and card is not None and \
                    self.sp.unchanged(("card", name + ".json"), card.get("beat")) <= self.sp.stale_after:
                out.append(name)
        return out

    def holding(self, pilot):
        """Leases given to `pilot` with no record yet."""
        return [b for b in self.pilot(pilot)["assigned"] if not os.path.exists(self.sp.p("done", b + ".json"))]

    def assign(self):
        """Give open tickets to pilots with free slots, by the spool transport's claim (a rename)
        made here for them.  While the sky proposal is missing, one lease at most is out."""
        head = controller.Run(self.run_dir).head()
        if head is None or head.get("state") in controller.STATES_OVER:
            return 0
        want = needs_sky_fit(self.engine, head)
        gated = want is not None and not os.path.exists(os.path.join(self.run_dir, want))
        cards = {n[:-5]: spool.read_json(self.sp.p("pilots", n)) for n in self.sp.names("pilots")}
        free = {}
        for name, card in cards.items():
            if card is None or self.pilot(name)["exited"] is not None:
                continue
            if self.sp.unchanged(("card", name + ".json"), card.get("beat")) > self.sp.stale_after:
                continue                                 # lost: its counter stood still (spool.Spool.live_slots)
            free[name] = int(card.get("slots", 1)) - len(self.holding(name))
        out = sum(len(self.holding(p)) for p in self.state["pilots"])
        given = 0
        for ticket_name in self.sp.names("open"):
            if gated and out + given >= 1:
                break
            cand = sorted((n for n, f in free.items() if f > 0), key=lambda n: (-free[n], n))
            if not cand:
                break
            who = cand[0]
            base = ticket_name[:-5]
            src, dst = self.sp.p("open", ticket_name), self.sp.p("claimed", "%s.%s.json" % (base, who))
            ticket = spool.read_json(src)
            if ticket is None:
                continue
            try:
                os.rename(src, dst)
            except OSError:
                continue
            self.pilot(who)["assigned"][base] = ticket
            free[who] -= 1
            given += 1
            self.log("assign", pilot=who, lease=base, rows=ticket.get("n"), gated=gated)
        if given:
            self.save()
        return given

    def sha(self, rel):
        path = os.path.join(self.run_dir, rel)
        try:
            st = os.stat(path)
        except OSError:
            return None
        got = self.shas.get(rel)
        if got is None or got[:2] != (st.st_size, st.st_mtime_ns):
            data = _read(path)
            if data is None:
                return None
            got = (st.st_size, st.st_mtime_ns, sha256_bytes(data))
            self.shas[rel] = got
        return got[2]

    def manifest(self, pilot, head):
        """The files a worker of `pilot` reads, by relative path, with their sha256."""
        rels = ["engine.json", "config.json"]
        for d in ("plans", "artifacts"):
            rels += ["%s/%s" % (d, n) for n in sorted(os.listdir(os.path.join(self.run_dir, d)))
                     if not n.startswith(".") and ".tmp." not in n] if os.path.isdir(os.path.join(self.run_dir, d)) else []
        v = int((head or {}).get("version", 0))
        mine = set(stem_of(b) for b in self.pilot(pilot)["assigned"])
        ledger = os.path.join(self.run_dir, "ledger")
        for n in sorted(os.listdir(ledger)) if os.path.isdir(ledger) else []:
            sv = shard_version(n)
            if sv is not None and sv < v and n.endswith(".jsonl") and ".tmp." not in n \
                    and not any(owns(s, n) for s in mine):
                rels.append("ledger/" + n)
        out = {}
        for rel in rels:
            s = self.sha(rel)
            if s is not None:
                out[rel] = s
        return out

    def downlink(self):
        run = controller.Run(self.run_dir)
        head = run.head()
        for pilot, pl in sorted(self.state["pilots"].items()):
            if pl["exited"] is not None:
                continue
            tickets, closed = {}, []
            for base, ticket in sorted(pl["assigned"].items()):
                if os.path.exists(self.sp.p("done", base + ".json")):
                    closed.append(base)
                    continue
                lease, keys = _read(ticket["lease"]), _read(ticket["keys"])
                if lease is None or keys is None:
                    continue
                tickets[base] = dict(ticket=ticket, lease=lease.decode("utf-8"), keys=keys.decode("utf-8"))
            body = dict(applied=pl["applied"], head=head, tickets=tickets, closed=closed[-200:],
                        files=self.manifest(pilot, head), stale_after=self.sp.stale_after)
            text = json.dumps(body, sort_keys=True)
            digest = sha256_bytes(text.encode())
            if self.sent.get(pilot) != digest:
                controller.write_atomic(self.p("to", pilot + ".json"), text)
                self.sent[pilot] = digest

    def step(self):
        """One pass: ingest, tick, assign, downlink.  Returns the tick's action."""
        self.ingest()
        act = self.sp.tick(self.fleet, self.min_lease_rows)
        if any(pl["exited"] == EXIT_REDLINE for pl in self.state["pilots"].values()):
            # The pilot stopped its own copy of the run.  Its record says so too, unless the lease
            # was already closed as lost; and a run that is DONE has no later tick.
            self.sp.off = self.sp.off or 1
            self.sp.stop_off(1.0)
        self.assign()
        self.downlink()
        return act


def station(run_dir, duration=3300.0, poll=2.0, fleet=1, stale_after=600.0, min_lease_rows=32, linger=900.0):
    """Run the station for at most `duration` seconds.  One station at a time per run directory
    (flock on ctl/station.lock; the AP is one host).  Returns the run's exit status when the run
    is over and every pilot it knows has left or `linger` seconds have passed, else EXIT_BUDGET."""
    import fcntl
    os.makedirs(os.path.join(run_dir, "ctl"), exist_ok=True)
    lockf = open(os.path.join(run_dir, "ctl", "station.lock"), "a")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("ledger ospool: another station runs on %s" % run_dir, flush=True)
        return EXIT_BUDGET
    st = Station(run_dir, fleet=fleet, stale_after=stale_after, min_lease_rows=min_lease_rows)
    st.log("station start", duration=duration, fleet=fleet, stale_after=stale_after)
    t_end, t_over = time.time() + duration, None
    try:
        while time.time() < t_end:
            st.step()
            head = controller.Run(run_dir).head()
            if head is not None and head.get("state") in controller.STATES_OVER:
                t_over = t_over or time.time()
                live = st.live()
                if not live or time.time() - t_over > linger:
                    st.log("station end", state=head["state"], pilots_left=live)
                    if head["state"] == "DONE":
                        return EXIT_DONE
                    return EXIT_REDLINE if controller.off_noloop(head) else EXIT_FAILED
            time.sleep(poll)
        st.log("station budget")
        return EXIT_BUDGET
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN)
        lockf.close()


# ---- the pilot, on an execute node -------------------------------------------------------------------

class Relay:
    """Moves files between a pilot's replica of the run directory and the AP.  `link` reaches
    the AP's run directory (ChirpLink in a job, DirLink in a test)."""

    def __init__(self, link, replica, me, uplink_every=20.0):
        self.link, self.replica, self.me, self.uplink_every = link, replica, me, uplink_every
        self.seq, self.last_put, self.applied = 0, 0.0, 0
        self.acked = {}          # item -> sha256 the station has
        self.pending = {}        # item -> (sha256, seq that carried it)
        self.fetched = {}        # relative path -> sha256 of the mirror copy
        self.stubs = set()       # done/ records this relay wrote for leases another process closed
        self.stems = set()       # stems of leases given to this pilot whose files may still change
        self.tickets_seen = set()
        self.exit_status = None
        self.stale_after = None      # the station's, from the downlink
        self.last_down = time.monotonic()
        self.errors = 0
        self.lock = threading.Lock()
        self.tmp = os.path.join(replica, ".relay")
        for d in ("spool/open", "spool/claimed", "spool/done", "spool/pilots", "leases", "ledger", "logs",
                  "artifacts", "plans", "ctl", ".relay"):
            os.makedirs(os.path.join(replica, d), exist_ok=True)

    def r(self, *parts):
        return os.path.join(self.replica, *parts)

    # -- uplink

    def _item(self, out, kind, key, data):
        """Add an item to the packet unless the station has this content.  True if the content
        is new: not yet sent at all."""
        sha = sha256_bytes(data if isinstance(data, bytes) else data.encode())
        name = "%s:%s" % (kind, key)
        if self.acked.get(name) == sha:
            return False
        out.setdefault(kind, {})[key] = base64.b64encode(data).decode("ascii") if isinstance(data, bytes) else data
        fresh = self.pending.get(name, (None,))[0] != sha
        self.pending[name] = (sha, self.seq + 1)
        return fresh

    def packet(self, final=False):
        """The packet to send now, or None.  A packet goes at once for a lease that ended or a new
        artifact, else every `uplink_every` seconds, and carries everything the station has not
        acknowledged.  Ends are read first: a record is written after its engine stopped, so
        files read after it are the lease's last."""
        out, ends, urgent = {}, [], False
        for name in sorted(os.listdir(self.r("spool", "done"))):
            base = name[:-5]
            if not name.endswith(".json") or base in self.stubs:
                continue
            raw = _read(self.r("spool", "done", name))
            if raw is None:
                continue
            sha = sha256_bytes(raw)
            if self.acked.get("end:" + base) == sha:
                continue
            ends.append(json.loads(raw))
            urgent |= self.pending.get("end:" + base, (None,))[0] != sha
            self.pending["end:" + base] = (sha, self.seq + 1)
            log = _read(self.r("logs", base + ".log"))
            if log is not None:
                self._item(out, "logs", base + ".log", log[-LOG_CAP:])
        card = spool.read_json(self.r("spool", "pilots", self.me + ".json"))
        held = list((card or {}).get("leases", []))
        for stem in sorted(self.stems):
            # The shard is read before its draws, which the engine writes first: a row sent has its draws.
            for path in [p for head in ("shard-", SIDECAR_PREFIX)
                         for p in sorted(glob.glob(self.r("ledger", "%s%s*" % (head, stem))))]:
                n = os.path.basename(path)
                if not owns(stem, n):
                    continue
                data = _read(path)
                if data is not None:
                    self._item(out, "files", "ledger/" + n, data)
        inflight = {}
        for base in held:
            t = _read(self.r("ledger", "shard-%s.jsonl.inflight" % stem_of(base)))
            if t is not None:
                inflight[base] = t.decode("utf-8", "replace").strip()
        for path in sorted(glob.glob(self.r("artifacts", "sky_proposal*.json"))):
            rel = "artifacts/" + os.path.basename(path)
            data = _read(path)
            if data is not None and self.fetched.get(rel) != sha256_bytes(data):
                urgent |= self._item(out, "artifacts", rel, data)
        if final:
            for path in sorted(glob.glob(self.r("logs", "worker-*.log")) + glob.glob(self.r("ctl", "pilots", "*.jsonl"))
                               + [self.r("ctl", "relay.jsonl")]):
                data = _read(path)
                if data is not None:
                    self._item(out, "logs", os.path.basename(path), data[-LOG_CAP:])
        due = time.monotonic() - self.last_put >= self.uplink_every
        if not (urgent or final or due):
            return None
        out.update(pilot=self.me, host=socket.gethostname(), seq=self.seq + 1, card=card, inflight=inflight, ends=ends,
                   exit=self.exit_status if final else None, t=time.time())
        return out

    def send(self, final=False):
        pkt = self.packet(final)
        if pkt is None:
            return False
        data = gzip.compress(json.dumps(pkt, sort_keys=True).encode())
        name = "%s.%08d.%s.pkt" % (self.me, pkt["seq"], sha256_bytes(data)[:16])
        local = os.path.join(self.tmp, name)
        with open(local, "wb") as f:
            f.write(data)
        try:
            self.link.put(local, "ospool/inbox/" + name)
        finally:
            os.remove(local)
        self.seq = pkt["seq"]
        self.last_put = time.monotonic()
        return True

    # -- downlink

    def _mirror(self, rel, sha):
        """Fetch one file of the manifest into the replica.  True if the replica now holds `sha`."""
        if self.fetched.get(rel) == sha:
            return True
        local = self.r(rel)
        data = _read(local)
        if data is not None and sha256_bytes(data) == sha:
            self.fetched[rel] = sha
            return True
        tmp = os.path.join(self.tmp, "fetch")
        if not self.link.fetch(rel, tmp):
            return False
        data = _read(tmp)
        if data is None or sha256_bytes(data) != sha:
            return False                                 # it changed since the manifest was made: next pass
        os.makedirs(os.path.dirname(local), exist_ok=True)
        os.replace(tmp, local)
        self.fetched[rel] = sha
        return True

    def _local_ticket(self, base, item):
        """Write the lease files and the open ticket of a lease given to this pilot, with paths
        in the replica."""
        t = dict(item["ticket"])
        for k, d in (("lease", "leases"), ("keys", "leases"), ("shard", "ledger")):
            t[k] = self.r(d, os.path.basename(t[k]))
        controller.write_atomic(t["lease"], item["lease"])
        controller.write_atomic(t["keys"], item["keys"])
        t["base"] = base
        controller.write_atomic(self.r("spool", "open", base + ".json"), json.dumps(t))

    def receive(self):
        """Read the downlink and HEAD.  True if the station has seen this pilot."""
        tmp = os.path.join(self.tmp, "head")
        if self.link.fetch("HEAD.json", tmp):
            data = _read(tmp)
            try:
                json.loads(data)
                if data != _read(self.r("HEAD.json")):
                    os.replace(tmp, self.r("HEAD.json"))
            except (TypeError, ValueError):
                pass
        tmp = os.path.join(self.tmp, "to")
        if not self.link.fetch("ospool/to/%s.json" % self.me, tmp):
            return False
        try:
            down = json.load(open(tmp))
        except (OSError, ValueError):
            return False
        self.last_down = time.monotonic()
        self.stale_after = down.get("stale_after", self.stale_after)
        self.applied = max(self.applied, int(down.get("applied", 0)))
        for name, (sha, seq) in list(self.pending.items()):
            if seq <= self.applied:
                self.acked[name] = sha
                del self.pending[name]
        complete = all([self._mirror(rel, sha) for rel, sha in sorted(down.get("files", {}).items())])
        closed = set(down.get("closed", []))
        claimed = set(n[:-5].rsplit(".", 1)[0] for n in os.listdir(self.r("spool", "claimed")) if n.endswith(".json"))
        done = set(n[:-5] for n in os.listdir(self.r("spool", "done")) if n.endswith(".json"))
        for base in sorted(closed & claimed - done):     # closed by the station: the pilot stops its engine
            if spool.create_exclusive(self.r("spool", "done", base + ".json"),
                                      json.dumps(dict(lease=base, closed_by="station", killed=True))):
                self.stubs.add(base)
        if complete:                                     # a lease starts only on a whole mirror (sky proposal, shards)
            for base, item in sorted(down.get("tickets", {}).items()):
                if base in self.tickets_seen:
                    continue
                self._local_ticket(base, item)
                self.tickets_seen.add(base)
                self.stems.add(stem_of(base))
        return True

    def give_back(self):
        """Record each ticket this pilot was given and never started as stopped by it, which is
        evidence of nothing: the station leases its rows again at once, and does not wait
        stale_after for a lease no engine holds."""
        from .inproc import lease_record
        for name in sorted(os.listdir(self.r("spool", "open"))):
            ticket = spool.read_json(self.r("spool", "open", name))
            if ticket is None:
                continue
            base = ticket["base"]
            rec = lease_record(ticket, base, self.r("logs", base + ".log"), None, True, 0.0)
            rec.update(pilot=self.me, host=socket.gethostname(), unstarted=True)
            spool.create_exclusive(self.r("spool", "done", base + ".json"), json.dumps(rec))
            os.remove(self.r("spool", "open", name))

    def step(self, final=False):
        with self.lock:
            try:
                self.send(final)
                if not final:
                    self.receive()
                self.errors = 0
            except (LinkError, OSError) as err:
                self.errors += 1
                _log(self.replica, "relay.jsonl", dict(event="link error", error=repr(err), errors=self.errors))


def _resident_command(replica, engine):
    return " ".join([
        shlex.quote(sys.executable), "-u", "-m", "RIFT.ledger.resident",
        "--run-dir", shlex.quote(replica),
        "--backend", shlex.quote(engine["backend"]),
        "--sky-proposal", shlex.quote(engine.get("sky_proposal", "network-2d")),
        "--ipc-r", "{ipc_r}", "--ipc-w", "{ipc_w}",
    ])


def pilot(link, work, engines=1, gpus=None, budget=float("inf"), poll=1.0, uplink_every=20.0,
          orphan_after=7200.0, engine_idle=3600.0, resident_cancel_grace=5.0, event_dir=None, me=None):
    """One OSPool pilot: a replica of the run directory in `work`/run, the spool pilot loop on it,
    and a relay thread.  Its card advances, and reaches the station, at least four times per
    stale_after of the station, which the downlink gives.  It exits with the spool pilot's
    status; with EXIT_BUDGET if it heard nothing from the station for `orphan_after` seconds."""
    me = me or spool.pilot_id()
    replica = os.path.abspath(os.path.join(work, "run"))
    relay = Relay(link, replica, me, uplink_every=uplink_every)
    # The card before anything else, so the station knows this pilot.
    controller.write_atomic(relay.r("spool", "pilots", me + ".json"), json.dumps(
        dict(host=socket.gethostname(), slots=int(engines), pid=os.getpid(), leases=[], beat=0)))
    t0 = time.monotonic()
    while True:
        relay.step()
        if relay.fetched.get("engine.json") and relay.fetched.get("config.json"):
            break
        head = spool.read_json(relay.r("HEAD.json"))
        if head is not None and head.get("state") in controller.STATES_OVER:
            print("ledger ospool: the run is over (%s); this pilot does nothing" % head["state"], flush=True)
            relay.exit_status = 0 if head["state"] == "DONE" else 4
            relay.step(final=True)
            return relay.exit_status
        if time.monotonic() - t0 > orphan_after:
            relay.exit_status = EXIT_BUDGET
            relay.step(final=True)
            return EXIT_BUDGET
        time.sleep(poll)
    engine = json.load(open(relay.r("engine.json")))
    stale_after = float(relay.stale_after or 600.0)
    relay.uplink_every = min(relay.uplink_every, stale_after / 4.0)
    if engine.get("mode") != "resident":
        raise SystemExit("ledger ospool: the run's engine is not a resident engine; the OSPool transport runs "
                         "resident engines only")
    stop = threading.Event()

    def loop():
        while not stop.wait(poll):
            relay.step()
            if time.monotonic() - relay.last_down > orphan_after:
                _log(replica, "relay.jsonl", dict(event="orphan", seconds=orphan_after))
                os.kill(os.getpid(), signal.SIGTERM)     # the spool loop stops its engines and records it
                return

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    rc = None
    try:
        rc = spool.run(replica, None, cwd=event_dir or work, engines=engines, gpus=gpus, budget=budget, fleet=1,
                       stale_after=stale_after * 6.0 / 8.0, poll=poll, engine_idle=engine_idle, min_left=min(30.0, budget / 10.0),
                       resident_command=_resident_command(replica, engine),
                       resident_cancel_grace=resident_cancel_grace, me=me, ticker=False)
        return rc
    finally:
        stop.set()
        th.join(timeout=60)
        relay.exit_status = EXIT_BUDGET if rc is None else rc
        with relay.lock:
            relay.give_back()
        for _ in range(5):                                # the last rows and records; then the exit
            relay.step(final=True)
            if relay.errors == 0:
                break
            time.sleep(poll)


# ---- what a pilot is sent: event bundle, code, submit file --------------------------------------------

# ILE options whose value is a file the engine reads.  --psd-file values are IFO=path.
FILE_OPTIONS = {"--cache": "cache", "--cache-file": "cache", "-c": "cache", "--psd-file": "psd", "-p": "psd",
                "--distance-marginalization-lookup-table": "file", "-l": "file"}
EVENT_DIR_MARK = "@EVENT_DIR@"


def ile_files(tokens):
    """[(path as the ILE arguments give it, kind)] for the file options of `tokens`."""
    out, i = [], 0
    while i < len(tokens):
        tok, val = tokens[i], None
        if tok in FILE_OPTIONS and i + 1 < len(tokens):
            kind, val, i = FILE_OPTIONS[tok], tokens[i + 1], i + 2
        else:
            kind = next((k for opt, k in FILE_OPTIONS.items() if opt.startswith("--") and tok.startswith(opt + "=")), None)
            if kind is not None:
                val = tok.split("=", 1)[1]
            i += 1
        if val is None:
            continue
        if kind == "psd":
            val = val.split("=", 1)[1] if "=" in val else val
        out.append((val, kind))
    return out


def _tar_add_bytes(tar, name, data):
    import io
    import tarfile
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(data), 0, 0o644
    tar.addfile(info, io.BytesIO(data))


def _deterministic_targz(members, dest_dir, prefix):
    """Write {name: bytes} as a gzip tar with fixed times, named by the sha256 of its bytes."""
    import io
    import tarfile
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in sorted(members):
            _tar_add_bytes(tar, name, members[name])
    data = gzip.compress(raw.getvalue(), mtime=0)
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, "%s-%s.tar.gz" % (prefix, sha256_bytes(data)[:16]))
    if not os.path.exists(path):
        write_bytes_atomic(path, data)
    return path


class _MissingEventFile(SystemExit):
    """Raised when a relative ILE event file (cache/PSD) is not staged yet."""


def build_event_bundle(engine, dest_dir):
    """The files the ILE arguments of `engine` name, at the same relative paths, and the frames
    of each cache under frames/, with the cache rewritten to name them under EVENT_DIR_MARK.
    An absolute path in the ILE arguments is refused: a pilot could not find it."""
    cwd = engine["cwd"]
    members, templated = {}, []
    for val, kind in ile_files(list(engine.get("ile_args", []))):
        if os.path.isabs(val):
            raise SystemExit("ledger ospool: the ILE arguments name %s by an absolute path; a pilot runs in another "
                             "directory.  Start the run from a directory where the arguments are relative." % val)
        src = os.path.join(cwd, val)
        data = _read(src)
        if data is None:
            raise _MissingEventFile("ledger ospool: %s, named in the ILE arguments, is not in %s" % (val, cwd))
        if kind == "cache":
            lines = []
            for line in data.decode().splitlines():
                parts = line.split()
                if not parts:
                    continue
                url = parts[-1]
                path = url[len("file://localhost"):] if url.startswith("file://localhost") else (
                    url[len("file://"):] if url.startswith("file://") else url)
                frame = _read(path if os.path.isabs(path) else os.path.join(cwd, path))
                if frame is None:
                    raise SystemExit("ledger ospool: frame %s of cache %s is not readable here" % (path, val))
                members["frames/" + os.path.basename(path)] = frame
                parts[-1] = "file://localhost%s/frames/%s" % (EVENT_DIR_MARK, os.path.basename(path))
                lines.append(" ".join(parts))
            data = ("\n".join(lines) + "\n").encode()
            templated.append(val)
        members[os.path.normpath(val)] = data
    members[".bundle.json"] = json.dumps(dict(templated=sorted(templated)), sort_keys=True).encode()
    return _deterministic_targz(members, dest_dir, "event")


def unpack_event_bundle(tarball, event_dir):
    import tarfile
    os.makedirs(event_dir, exist_ok=True)
    with tarfile.open(tarball) as tar:
        for m in tar.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/") or not m.isfile():
                raise SystemExit("ledger ospool: bad member %r in %s" % (m.name, tarball))
        try:
            tar.extractall(event_dir, filter="data")
        except TypeError:                                # Python before the extraction filters
            tar.extractall(event_dir)
    info = json.load(open(os.path.join(event_dir, ".bundle.json")))
    for rel in info.get("templated", []):
        path = os.path.join(event_dir, rel)
        text = open(path).read().replace(EVENT_DIR_MARK, os.path.abspath(event_dir))
        controller.write_atomic(path, text)


def build_code_tarball(dest_dir, extra=("htchirp",)):
    """This host's RIFT package, without byte code, for PYTHONPATH in the pilot; with the pure-Python
    packages in `extra` that import here (htchirp: an image may lack the chirp client)."""
    import importlib
    import RIFT
    members = {}
    roots = [("RIFT", os.path.dirname(os.path.abspath(RIFT.__file__)))]
    for name in extra:
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        roots.append((name, os.path.dirname(os.path.abspath(mod.__file__))))
    for top, root in roots:
        for d, dirs, files in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for f in sorted(files):
                if f.endswith((".pyc", ".pyo")):
                    continue
                full = os.path.join(d, f)
                members[os.path.join(top, os.path.relpath(full, root))] = _read(full)
    return _deterministic_targz(members, dest_dir, "rift-code")


PILOT_SH = """#!/bin/bash
# OSPool pilot of a RIFT ledger run (RIFT/ledger/ospool.py), written by rift-run ospool-submit.
# Arguments: event bundle, code tarball ("-" for none), budget seconds, engines, poll seconds, python.
work=$PWD
py=${6:-python3}
if [ "$2" != "-" ]; then
  mkdir -p "$work/code" && tar -xzf "$(basename "$2")" -C "$work/code" || exit 6
  export PYTHONPATH="$work/code${PYTHONPATH:+:$PYTHONPATH}"
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export CUPY_CACHE_DIR="$work/cupy_cache"       # the sandbox: a pilot compiles its kernels once
mkdir -p "$CUPY_CACHE_DIR"
if [ -z "${CUDA_PATH:-}" ]; then
  _nv=$("$py" -c 'import os, sys; sp = [p for p in sys.path if p and os.path.isdir(os.path.join(p, "nvidia"))]; print(os.path.join(sp[0], "nvidia") if sp else "")' 2>/dev/null || true)
  if [ -n "$_nv" ] && [ -d "$_nv/cuda_runtime" ]; then
    export CUDA_PATH="$_nv/cuda_runtime"
    _nv_libs=""
    for _d in "$_nv"/cuda_nvrtc/lib "$_nv"/cuda_runtime/lib "$_nv"/cublas/lib "$_nv"/cufft/lib "$_nv"/curand/lib; do
      [ -d "$_d" ] && _nv_libs="${_nv_libs:+$_nv_libs:}$_d"
    done
    [ -n "$_nv_libs" ] && export LD_LIBRARY_PATH="$_nv_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi
echo "pilot start $(date +%s) host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-none}"
"$py" -u -m RIFT.ledger.ospool pilot --work "$work" --event-bundle "$(basename "$1")" \\
    --budget "$3" --engines "$4" --poll "$5"
rc=$?
echo "pilot end $(date +%s) rc $rc cupy_cache_files $(ls "$CUPY_CACHE_DIR" | wc -l)"
echo "{\\"exit\\": $rc, \\"host\\": \\"$(hostname)\\"}" > pilot_exit.json
exit $rc
"""


def write_submit(run_dir, fleet, image, event_bundle=None, ship_code=False, budget=8 * 3600.0, engines=1,
                 request_memory="16GB", request_disk="8GB", request_cpus=4,
                 require_gpus="(GlobalMemoryMb >= 15000) && (Capability >= 7.0)", project=None, log_dir=None,
                 poll=2.0, stale_after=600.0, station_for=3300.0, python="python3", gpus=True,
                 accounting_group=None, accounting_group_user=None, pools=None, flock_local=None,
                 avoid_hosts=None, online_cbc_iir_gpu=None, container_is_common=None,
                 defer_bundle_if_missing=False):
    """Write ospool/pilot.sub, ospool/pilot.sh, ospool/station.sub, ospool/station.cron, and
    ospool/ledger_osg.dag for `fleet` pilots.  Returns their paths.  Supports both a single
    image string (OSDF/CVMFS/vanilla) and a container-family YAML manifest via
    ``RIFT.misc.container_manifest`` (multi-arch CUDA 11.8/12.8 container-universe selection).
    Conventions from dag_utils.write_ILE_sub_simple's OSG branch: periodic_release on transfer
    holds, machine history, DESIRED_SITES and UNDESIRED_SITES from the environment,
    RIFT_REQUIRE_GPUS overriding require_gpus."""
    engine = json.load(open(os.path.join(run_dir, "engine.json")))
    if engine.get("mode") != "resident":
        raise SystemExit("ledger ospool: the run's engine is not resident")
    args = list(engine.get("ile_args", []))
    if engine.get("backend") != "fake":
        missing = [f for f in REDLINE if f not in args]
        if missing:
            raise SystemExit("ledger ospool: the ILE arguments lack %s; every engine must reach the NoLoop likelihood"
                             % " ".join(missing))
    if stale_after * 2 > station_for:
        raise SystemExit("ledger ospool: --station-for must be at least twice --stale-after")
    d = os.path.join(run_dir, "ospool")
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(d, "exit"), exist_ok=True)
    log_dir = os.path.abspath(log_dir or os.path.join(d, "logs"))
    os.makedirs(log_dir, exist_ok=True)
    import RIFT
    rift_parent = os.path.dirname(os.path.dirname(os.path.abspath(RIFT.__file__)))
    bundle_pre = None
    if event_bundle:
        bundle = event_bundle
    else:
        try:
            bundle = build_event_bundle(engine, d)
        except _MissingEventFile:
            if not defer_bundle_if_missing:
                raise
            # Asimov stages local.cache and XML PSDs in before_submit(), after build_dag().
            bundle = os.path.abspath(os.path.join(d, "event.tgz"))
            bundle_pre = os.path.join(d, "make_bundle.sh")
            with open(bundle_pre, "w") as f:
                f.write("#!/bin/bash\nset -eu\n")
                f.write("export PYTHONPATH=%s${PYTHONPATH:+:$PYTHONPATH}\n" % shlex.quote(rift_parent))
                f.write("exec %s -u -m RIFT.ledger.ospool bundle --run-dir %s --dest %s\n"
                        % (shlex.quote(sys.executable), shlex.quote(os.path.abspath(run_dir)), shlex.quote(bundle)))
            os.chmod(bundle_pre, 0o755)
    if "://" not in bundle:
        bundle = os.path.abspath(bundle)
    code = build_code_tarball(d) if ship_code else None
    sh = os.path.join(d, "pilot.sh")
    with open(sh, "w") as f:
        f.write(PILOT_SH)
    os.chmod(sh, 0o755)
    inputs = [bundle] + ([code] if code else [])

    # Resolve container-family manifest (family.yaml) if supplied.
    req_clauses = []
    manifest_req_gpus = None
    manifest_transfer_override = None
    if image == "vanilla":
        universe_lines = ["universe                = vanilla"]
    else:
        from RIFT.misc.container_manifest import (
            build_capability_defined_requirement,
            build_container_image_select,
            build_require_gpus_floor,
            build_transfer_input_expr,
            is_container_manifest,
            load_container_manifest,
        )
        if is_container_manifest(image):
            manifest = load_container_manifest(image)
            container_img = build_container_image_select(manifest, request_gpu=bool(gpus))
            universe_lines = [
                "universe                = container",
                "container_image         = %s" % container_img,
            ]
            if gpus:
                manifest_req_gpus = build_require_gpus_floor(manifest)
                cap_req = build_capability_defined_requirement(manifest)
                if cap_req:
                    req_clauses.append(cap_req)
                tx_expr = build_transfer_input_expr(manifest)
                if tx_expr:
                    inputs.append(tx_expr)
                    manifest_transfer_override = ", ".join(inputs)
        else:
            universe_lines = [
                "universe                = container",
                "container_image         = %s" % image,
            ]

    base_req_gpus = os.environ.get("RIFT_REQUIRE_GPUS") or require_gpus
    if manifest_req_gpus and base_req_gpus and manifest_req_gpus not in base_req_gpus:
        eff_require_gpus = "(%s) && (%s)" % (base_req_gpus, manifest_req_gpus)
    else:
        eff_require_gpus = base_req_gpus or manifest_req_gpus
    lines = [
        "# RIFT ledger run %s: OSPool/OSG pilots (RIFT/ledger/ospool.py).  Submit from this directory's" % run_dir,
        "# parent with condor_submit (or condor_submit_dag ospool/ledger_osg.dag).",
    ] + universe_lines + [
        "executable              = %s" % sh,
        "arguments               = %s %s %d %d %g %s" % (os.path.basename(bundle), os.path.basename(code) if code else "-",
                                                         int(budget), int(engines), poll, python),
        "initialdir              = %s" % run_dir,
        "transfer_input_files    = %s" % ", ".join(inputs),
    ] + ([
        "MY.TransferInput        = \"%s\"" % manifest_transfer_override.replace('"', '\\"'),
    ] if manifest_transfer_override else []) + [
        "transfer_output_files   = pilot_exit.json",
        "transfer_output_remaps  = \"pilot_exit.json = ospool/exit/$(Cluster).$(Process).json\"",
        "should_transfer_files   = YES",
        "when_to_transfer_output = ON_EXIT",
        "want_io_proxy           = true",
    ] + ([
        "request_gpus            = 1",
        "require_gpus            = %s" % eff_require_gpus,
    ] if gpus else []) + [
        # CPU pilots: JAX on its CPU backend (the JAX resident backend accepts it only when told)
        "environment             = \"OMP_NUM_THREADS=1%s\"" % ("" if gpus else " JAX_PLATFORMS=cpu"),
        "request_cpus            = %d" % int(request_cpus),
        "request_memory          = %s" % request_memory,
        "request_disk            = %s" % request_disk,
        "output                  = %s/pilot.$(Cluster).$(Process).out" % log_dir,
        "error                   = %s/pilot.$(Cluster).$(Process).err" % log_dir,
        "log                     = %s/pilot.log" % log_dir,
        "periodic_release        = ((HoldReasonCode == 45) && (HoldReasonSubCode == 0)) || (HoldReasonCode == 13)",
        "job_machine_attrs       = Machine",
        "job_machine_attrs_history_length = 4",
        "# 0 done, 4 failed, 5 off the NoLoop path: the run is over.  3 (budget) and 6 (bad device) start again.",
        "on_exit_remove          = (ExitCode =?= 0) || (ExitCode =?= 4) || (ExitCode =?= 5) || (NumJobStarts >= 3)",
    ]
    if project:
        lines.append("+ProjectName            = \"%s\"" % project)
    if accounting_group:
        lines.append("accounting_group        = %s" % accounting_group)
    if accounting_group_user:
        lines.append("accounting_group_user   = %s" % accounting_group_user)
    if pools:
        lines.append("+POOLS                  = \"%s\"" % pools)
    if flock_local is not None:
        lines.append("MY.flock_local          = %s" % ("True" if flock_local else "False"))
    if online_cbc_iir_gpu is not None:
        lines.append("+Online_CBC_IIR_GPU_x2200 = %s" % ("True" if online_cbc_iir_gpu else "False"))
    if container_is_common is not None:
        lines.append("container_is_common     = %s" % ("True" if container_is_common else "False"))
    if python.startswith("/cvmfs/software.igwn.org/"):
        req_clauses.append("(HAS_CVMFS_software_igwn_org =?= TRUE)")
    for host in (avoid_hosts or ()):
        if host:
            req_clauses.append('(TARGET.Machine =!= "%s")' % host)
    if req_clauses:
        lines.append("requirements            = %s" % " && ".join(req_clauses))
    for env, attr in (("OSG_DESIRED_SITES", "+DESIRED_SITES"), ("OSG_UNDESIRED_SITES", "+UNDESIRED_SITES")):
        if env in os.environ:
            lines.append("%-23s = %s" % (attr, os.environ[env]))
    lines.append("queue %d" % int(fleet))
    sub = os.path.join(d, "pilot.sub")
    with open(sub, "w") as f:
        f.write("\n".join(lines) + "\n")
    _local_rr = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "bin", "rift-run")
    rift_run = _local_rr if os.path.isfile(_local_rr) else (shutil.which("rift-run") or _local_rr)
    cron = os.path.join(d, "station.cron")
    with open(cron, "w") as f:
        f.write("# Append to the crontab (crontab -l, add this line, install the whole text); never `crontab FILE`.\n")
        f.write("*/5 * * * * cd %s && flock -n ctl/station.flock timeout %d %s -u %s --transport ospool --run-dir %s "
                "--fleet %d --station-for %d --stale-after %d >> ctl/station.log 2>&1\n" % (
                    shlex.quote(run_dir), int(station_for) + 300, shlex.quote(sys.executable), shlex.quote(rift_run),
                    shlex.quote(run_dir), int(fleet) * int(engines), int(station_for), int(stale_after)))
    import RIFT
    station_sub = os.path.join(d, "station.sub")
    station_lines = [
        "# Station of the ledger run %s (RIFT/ledger/ospool.py): a local-universe job on the access" % run_dir,
        "# point, beside the run directory.  It ends with the run, or after --station-for seconds (status 3).",
        "universe    = local",
        "executable  = %s" % sys.executable,
        "arguments   = -u %s --transport ospool --run-dir %s --fleet %d --station-for %d --stale-after %d --poll %g" % (
            rift_run, run_dir, int(fleet) * int(engines), int(station_for), int(stale_after), poll),
        "initialdir  = %s" % run_dir,
        "environment = \"PYTHONPATH=%s OMP_NUM_THREADS=1\"" % os.path.dirname(os.path.dirname(os.path.abspath(RIFT.__file__))),
        "output      = %s/station.$(Cluster).out" % log_dir,
        "error       = %s/station.$(Cluster).err" % log_dir,
        "log         = %s/station.log" % log_dir,
    ]
    if accounting_group:
        station_lines.append("accounting_group = %s" % accounting_group)
    if accounting_group_user:
        station_lines.append("accounting_group_user = %s" % accounting_group_user)
    station_lines.append("queue")
    with open(station_sub, "w") as f:
        f.write("\n".join(station_lines) + "\n")
    dag_path = os.path.join(d, "ledger_osg.dag")
    dag_lines = [
        "# Self-contained OSG/OSPool ledger DAG: station (local) + chirp-linked GPU pilots.",
        "JOB station %s" % station_sub,
        "RETRY station 100",
        "ABORT-DAG-ON station 4 RETURN 4",
        "ABORT-DAG-ON station 5 RETURN 5",
        "JOB pilots %s" % sub,
        "RETRY pilots 3",
    ]
    if bundle_pre:
        dag_lines.append("SCRIPT PRE pilots %s" % bundle_pre)
    dag_lines.append("")
    with open(dag_path, "w") as f:
        f.write("\n".join(dag_lines))
    return dict(submit=sub, wrapper=sh, cron=cron, station=station_sub, dag=dag_path,
                event_bundle=bundle, bundle_pre=bundle_pre, code=code)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m RIFT.ledger.ospool")
    ap.add_argument("role", choices=["pilot", "bundle"])
    ap.add_argument("--run-dir")
    ap.add_argument("--dest")
    ap.add_argument("--work", default=".")
    ap.add_argument("--event-bundle")
    ap.add_argument("--event-dir")
    ap.add_argument("--budget", type=float, default=float("inf"))
    ap.add_argument("--engines", type=int, default=1)
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("--uplink-every", type=float, default=20.0)
    ap.add_argument("--engine-idle", type=float, default=3600.0)
    ap.add_argument("--link-dir", help="testing: the AP's run directory as a local directory")
    ap.add_argument("--link-faults", help="testing, with --link-dir: seed=S,put=P,fetch=Q")
    opts = ap.parse_args(argv)
    if opts.role == "bundle":
        if not opts.run_dir:
            raise SystemExit("ledger ospool bundle: --run-dir is required")
        engine = json.load(open(os.path.join(opts.run_dir, "engine.json")))
        dest_dir = os.path.dirname(os.path.abspath(opts.dest)) if opts.dest else os.path.join(opts.run_dir, "ospool")
        built = build_event_bundle(engine, dest_dir)
        if opts.dest and os.path.abspath(built) != os.path.abspath(opts.dest):
            os.replace(built, os.path.abspath(opts.dest))
        return 0
    work = os.path.abspath(opts.work)
    event_dir = os.path.abspath(opts.event_dir or os.path.join(work, "event"))
    if opts.event_bundle:
        unpack_event_bundle(os.path.join(work, opts.event_bundle) if not os.path.isabs(opts.event_bundle)
                            else opts.event_bundle, event_dir)
    link = DirLink(os.path.abspath(opts.link_dir), opts.link_faults) if opts.link_dir else ChirpLink(work)
    return pilot(link, work, engines=opts.engines, budget=opts.budget, poll=opts.poll, uplink_every=opts.uplink_every,
                 engine_idle=opts.engine_idle, event_dir=event_dir)


if __name__ == "__main__":
    sys.exit(main())
