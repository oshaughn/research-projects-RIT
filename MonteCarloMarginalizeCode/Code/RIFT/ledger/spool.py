"""The spool transport: pilots on a filesystem that several hosts share.

A run is N copies of one command, `rift-run --transport spool`, each in its own scheduler
job.  There is no other process.  Each copy is a pilot with `engines` slots, and loops:

    the run is over (HEAD)          stop its engines and exit with the run's status
    an open lease and a free slot   claim the lease, start an engine on it
    an engine ended                 write what it left to spool/done/
    a free slot and no open lease   take the tick lock: settle new records, close leases whose
                                    pilot is gone, run the controller tick, write tickets

Files, all under the run directory:

    spool/open/<lease>.json             a ticket: the lease the controller wrote
    spool/claimed/<lease>.<pilot>.json  the same ticket after one pilot renamed it
    spool/done/<lease>.json             the record of the launch (inproc.lease_record)
    spool/pilots/<pilot>.json           the pilot's card: host, slots, the leases its engines
                                        hold, and a counter it raises while it lives
    ctl/tick.lock.<n>, start.lock.<n>   turn n of a lock, made by its holder (Lock)
    <lock>.<n>.beat, <lock>.<n>.free    the holder of turn n lives; the holder of turn n is done
    ctl/pilots/<pilot>.jsonl            what one pilot did: start, claims, engine ends, locks broken, exit

Rules.  A claim is one rename, and only its winner holds the new name.  A pilot records and
never judges: the pilot that holds the tick lock applies the one-host transport's rules
(inproc.settle) to each record once.  A pilot the scheduler stops (SIGTERM) or whose budget
ends stops its engines and says so in the record, which is evidence of nothing.  A pilot that
dies without a record is found by its card.  A claimed lease is live while its pilot's card
names it under a counter that advances.  A pilot that has watched that stay the same for
`stale_after` seconds of its own clock closes the lease as stopped; its rows stay, and a
record written later is ignored.  A pilot that has just started therefore closes nothing
in its first `stale_after` seconds.  The tick gives
no second lease to a row a running lease will write, and closes no version while a claimed
lease has no record or a record is unread: the record carries what the engine's log said
about the NoLoop path.  Every tick counts the lines off that path over every record, and
stops the run before it writes anything else, so the stop does not depend on the tick that
first read the record.  A record, like a lock, is written under another name and linked, so
its name never shows without its content.  A launch that ended on SIGTERM was stopped,
whether the signal reached the pilot first or its engine.
A pilot whose leases end three times
in a row with rows missing and no evidence against one point takes no more leases, so a
node with a bad device takes three leases at most.  While another pilot is live it waits
and leaves with the run's status, so that the scheduler node it runs in does not fail a run
that certifies; alone it leaves with status 6.  A tick reads a ticket claimed since its
listing under the new name, so the ticket's rows get no second lease.

An engine ends with its lease.  A pilot kills an engine that shows no sign of work for
`engine_idle` seconds, and records that as the engine's own death (inproc.settle).  It kills
the engine of a lease that another pilot closed.  And an engine runs under a leash (LEASH)
that kills it when its pilot is gone, whatever ended the pilot.

A lease closed because its pilot was lost carries the key that was in flight and the lost
pilot's host.  Such a key goes last in its next lease and earns no strike, and the state
file lists the hosts that lost a pilot on it (`lost_on`).  A scheduler may end a job with no
signal, so a lost pilot is evidence of nothing about its point.  A point that takes its
whole job down each time is therefore never failed: each try costs a pilot, and `lost_on`
names the point.

Nothing here uses flock, a process id of another host, a signal to another pilot, or a
clock of another host.  Nor does it read a file time that another pilot set: an NFS 4.2
client can keep the times it sets on a file it created to itself, and at CIT on 2026-11-26
no other node saw them, while the content of the file was current at every read.  The two
locks compare times of creation, which every client sees, and only to decide when to take
over: who holds a lock does not depend on a time.  Nor does it ask by name whether a
file exists that another pilot may have made: a client there that asked for a name before
the file existed did not find it for most of a minute afterwards, while a listing of the
directory was current.  HEAD.json and the state file are looked for in a listing, and one
that is listed and cannot be read is never taken as absent.
"""
import contextlib
import errno
import glob
import json
import os
import random
import select
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

from . import controller
from .inproc import (
    BARREN_LIMIT, EXIT_BUDGET, EXIT_DONE, EXIT_ENGINE, EXIT_FAILED, EXIT_REDLINE,
    Still, _cancel_resident_jobs, _dispatch_resident_lease, _log, _off_noloop,
    _shutdown_resident_workers, _spawn_resident, _stop_off_noloop,
    engine_signs, lease_record, settle,
)

LOCK_STALE = 120.0        # seconds without a renewal; a holder renews its lock six times in that span
IO_ERRORS = 10            # passes of a pilot's loop in a row that may end on an OSError

# A pilot starts each engine under this program, which leads the engine's process group and
# ends with the engine's status.  It reads a pipe whose other end only the pilot holds.  The
# read returns when that end closes, which is when the pilot is gone, however it went; the
# whole group is killed then.  A SIGTERM to this program goes to the group, so the engine
# never runs on without it.
LEASH = r"""
import os, signal, subprocess, sys, threading
def gone():
    os.read(int(sys.argv[1]), 1)
    os.killpg(0, signal.SIGKILL)
def stop(n, frame):
    signal.signal(n, signal.SIG_DFL)
    os.killpg(0, n)
threading.Thread(target=gone, daemon=True).start()
signal.signal(signal.SIGTERM, stop)
extra = [int(x) for x in os.environ["RIFT_LEASH_PASS_FDS"].split(",")] if os.environ.get("RIFT_LEASH_PASS_FDS") else []
if extra:
    p = subprocess.Popen(sys.argv[2], shell=True, pass_fds=extra)
    for fd in extra:
        os.close(fd)
    rc = p.wait()
else:
    rc = subprocess.call(sys.argv[2], shell=True)
if rc < 0:
    try:
        signal.signal(-rc, signal.SIG_DFL)
    except (OSError, ValueError):
        pass
    os.killpg(0, -rc)
sys.exit(rc if rc >= 0 else 128 - rc)
"""


def create_exclusive(path, text):
    """Create `path` holding `text` unless it exists.  True if this call made it.  The text is
    written under another name and linked, so `path` is never seen without its content: a
    pilot killed in this call leaves no empty record and no lock without a holder's name."""
    tmp = "%s.new.%s.%d.%s" % (path, socket.gethostname(), os.getpid(), controller.TOKEN)
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
        return True
    except OSError as err:
        if err.errno in (errno.EPERM, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise SystemExit("ledger run: %s is on a filesystem with no hard links, which the spool "
                             "transport needs" % path)
        return os.stat(tmp).st_nlink == 2         # the link was made and its reply was lost
    finally:
        os.remove(tmp)


def read_json(path):
    """A JSON file another host may be writing or removing: None until it is whole."""
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def listed_json(path):
    """(listed, content) of a JSON file another host may have made.  Whether it exists is read
    from a listing of its directory (see the module text).  (True, None) is a file this host
    cannot read yet; it is not an absent one."""
    d, name = os.path.split(path)
    try:
        if name not in os.listdir(d):
            return False, None
    except FileNotFoundError:
        return False, None
    return True, read_json(path)


class LockLost(Exception):
    """Another pilot broke this holder's lock: the holder writes nothing more."""


class Lock:
    """A lock taken in numbered turns.  Turn n is the file `<lock>.<n>`, made by an exclusive
    create, and the holder is the pilot that made the highest one.  A pilot takes the lock by
    making the next turn, once the highest is marked free or its holder has shown no sign of life
    for `stale` seconds by the filesystem's own times.  Nobody replaces or removes the highest turn,
    so a pilot that stands still anywhere in here, for however long, cannot undo a turn made
    meanwhile: it makes a turn that exists, which fails, or one below the highest, which holds nothing.
    The times decide when to take over and never who holds.  A holder removes the turns below its own."""

    def __init__(self, path, me, stale=LOCK_STALE):
        self.path, self.me, self.stale = path, me, stale
        self.turn = 0             # the turn this holder made
        self.broken = []          # turns of holders that showed no life, which this one ended

    def file(self, turn, kind=""):
        return "%s.%08d%s" % (self.path, turn, kind)

    def look(self):
        """(now, {turn: names of its files}), from the filesystem's clock and a listing.  The new file
        gives the time; and a client that has just changed a directory does not list it from a
        cache that misses what another client did there."""
        d, name = os.path.split(self.path)
        probe, turns = "%s.probe.%s" % (self.path, self.me), {}
        with open(probe, "w"):
            pass
        now = os.stat(probe).st_mtime
        os.remove(probe)
        for f in os.listdir(d):
            n, _, kind = f[len(name) + 1:].partition(".")
            if f.startswith(name + ".") and n.isdigit():
                turns.setdefault(int(n), set()).add(kind)
        return now, turns

    @staticmethod
    def top(turns):
        return max([n for n in turns if "" in turns[n]], default=0)

    def take(self):
        self.turn = 0
        try:
            now, turns = self.look()
            top, old = self.top(turns), None
            if top and "free" not in turns[top]:
                old = now - os.stat(self.file(top, ".beat" if "beat" in turns[top] else "")).st_mtime
                if old <= self.stale:
                    return False
            if not create_exclusive(self.file(top + 1), self.me):
                return False
            self.turn = top + 1
            turns = self.look()[1]
            if self.top(turns) != self.turn:      # the look above was of long ago
                return False
        except OSError:
            self.release()
            return False
        if old is not None:
            self.broken.append(dict(lock=os.path.basename(self.file(top)), age=old))
        for n in turns:
            for kind in turns[n] if n < self.turn else ():
                try:
                    os.remove(self.file(n, kind and "." + kind))
                except OSError:
                    pass
        return True

    def held(self):
        """Is the highest turn this holder's?"""
        try:
            return self.turn > 0 and self.top(self.look()[1]) == self.turn
        except OSError:
            return False

    def fence(self):
        """Raise unless the lock is still this holder's.  controller.write_atomic calls it just before
        each rename, so a holder whose lock was taken over publishes nothing.  The instant
        between this look and the rename stays open: a filesystem has no compare-and-rename."""
        if not self.held():
            raise LockLost(self.path)

    def renew(self):
        """Show a sign of life: a new file beside this holder's turn, since other clients see a time of
        creation and not one set with utime (module text).  Only this holder writes it, and a late one
        says nothing about a later turn."""
        try:
            controller.write_atomic(self.file(self.turn, ".beat"), self.me)
        except OSError:
            pass                                  # the next one may do better

    @contextlib.contextmanager
    def renewed(self):
        """Keep the lock young while the body runs, however long a fit takes: a thread renews it every
        `stale`/6 seconds.  A process that stands still renews nothing, so its lock is broken as before."""
        over = threading.Event()

        def keep():
            while not over.wait(self.stale / 6.0):
                self.renew()
        thread = threading.Thread(target=keep, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            over.set()
            thread.join()

    def wait(self, timeout=600.0, pause=0.5):
        t_end = time.time() + timeout
        while not self.take():
            if time.time() > t_end:
                raise SystemExit("ledger run: could not take %s in %d s" % (self.path, timeout))
            time.sleep(pause)
        return self

    def release(self):
        """Mark this holder's turn free.  If that fails the next holder waits `stale` seconds."""
        turn, self.turn = self.turn, 0
        try:
            if turn:
                create_exclusive(self.file(turn, ".free"), self.me)
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def pilot_id():
    return "%s-%d-%06x" % (socket.gethostname().split(".")[0], os.getpid(), random.SystemRandom().randrange(16 ** 6))


def start_lock(run_dir, me=None):
    """Held around the first start of a run, so that N pilots starting at once create one."""
    os.makedirs(run_dir, exist_ok=True)
    return Lock(os.path.join(run_dir, "start.lock"), me or pilot_id()).wait()


class Spool:
    def __init__(self, run_dir, me, stale_after, card=None):
        self.run_dir, self.me, self.stale_after = run_dir, me, stale_after
        self.about, self.count = dict(card or {}), 0     # what this pilot's card says of it; its counter
        self.owed, self.told = False, set()              # its last tick ended early; leases it reported unread
        self.off = 0                                     # log lines off the NoLoop path that this pilot found
        self.seen, self.clock = {}, time.monotonic       # {what was watched: (its value, when first seen)}
        for d in ("open", "claimed", "done", "pilots"):
            os.makedirs(self.p(d), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "ctl", "pilots"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
        self.card = self.p("pilots", me + ".json")
        self.lock = Lock(os.path.join(run_dir, "ctl", "tick.lock"), me)

    def p(self, *parts):
        return os.path.join(self.run_dir, "spool", *parts)

    def event(self, what, **fields):
        """One line in this pilot's own log."""
        while self.lock.broken:
            _log(self.run_dir, os.path.join("pilots", self.me + ".jsonl"), dict(self.lock.broken.pop(), event="lock broken"))
        _log(self.run_dir, os.path.join("pilots", self.me + ".jsonl"), dict(fields, event=what))

    def beat(self, leases=()):
        """Write this pilot's card again, naming the leases its engines hold, with the counter one higher."""
        self.count += 1
        try:
            controller.write_atomic(self.card, json.dumps(dict(self.about, leases=sorted(leases), beat=self.count)))
        except OSError:
            pass

    def unchanged(self, what, value):
        """Seconds of this pilot's own clock for which it has seen `what` hold `value`."""
        now = self.clock()
        if what not in self.seen or self.seen[what][0] != value:
            self.seen[what] = (value, now)
        return now - self.seen[what][1]

    def idle(self, out):
        """{lease: seconds} for the claimed tickets of `out` (see outstanding): for how long this
        pilot has seen no sign of life for the lease.  The sign is the counter of the card of
        the pilot that claimed it, while that card names the lease."""
        cards, ages = {}, {}
        for base, (path, pilot) in sorted(out.items()):
            if pilot is None:
                continue
            if pilot not in cards:
                cards[pilot] = read_json(self.p("pilots", pilot + ".json")) or {}
            card = cards[pilot]
            ages[base] = self.unchanged(("lease", base, pilot), card.get("beat") if base in card.get("leases", ()) else None)
        for what in [w for w in self.seen if w[0] == "lease" and w[1] not in ages]:
            del self.seen[what]
        return ages

    def live_slots(self):
        """Engine slots of the pilots whose counter this pilot has seen advance within stale_after."""
        slots, names = 0, self.names("pilots")
        for name in names:
            card = read_json(self.p("pilots", name))
            if card and self.unchanged(("card", name), card.get("beat")) <= self.stale_after:
                slots += int(card.get("slots", 1))
        for what in [w for w in self.seen if w[0] == "card" and w[1] not in names]:
            del self.seen[what]
        return slots

    def names(self, d):
        return sorted(n for n in os.listdir(self.p(d)) if n.endswith(".json"))

    def claim(self):
        """Take one open ticket.  Returns (ticket, its path under claimed/) or None."""
        for name in self.names("open"):
            src, dst = self.p("open", name), self.p("claimed", "%s.%s.json" % (name[:-5], self.me))
            try:
                os.rename(src, dst)
            except OSError:
                # Another pilot took it; or the rename happened and its reply was lost, which
                # the new name shows, since only this pilot could have made it.
                if not os.path.exists(dst):
                    continue
            ticket = read_json(dst)
            if ticket is None:
                continue
            return ticket, dst
        return None

    def outstanding(self):
        """Tickets open, and tickets claimed with no record yet: {lease base: (path, pilot)}."""
        done = set(n[:-5] for n in self.names("done"))
        out = {n[:-5]: (self.p("open", n), None) for n in self.names("open")}
        for n in self.names("claimed"):
            base, pilot = n[:-5].rsplit(".", 1)
            if base not in done:
                out[base] = (self.p("claimed", n), pilot)
        return out, done

    def worth_a_tick(self, settled):
        """Without the lock and without reading the ledger: is there anything for a tick to do?"""
        out, done = self.outstanding()
        if self.owed or done - settled or not out:
            return True
        return any(age > self.stale_after for age in self.idle(out).values())

    def tick(self, fleet, min_lease_rows, cleanup=None):
        """One tick under the lock.  Returns the controller's action, "over" after an engine log
        off the NoLoop path, or None when there was nothing to do or another pilot holds the lock."""
        state_file = os.path.join(self.run_dir, "ctl", "supervisor_state.json")
        head_file = os.path.join(self.run_dir, "HEAD.json")
        listed, state = listed_json(state_file)
        if listed and state is None:
            return None
        if not self.worth_a_tick(set((state or {}).get("settled", []))) or not self.lock.take():
            return None
        try:
            self.owed = True
            with self.lock.renewed():
                act = self._tick_locked(state_file, head_file, fleet, min_lease_rows, cleanup)
            self.owed = act is None
            return act
        except LockLost:
            self.event("lock lost")
            return None
        finally:
            self.lock.release()

    def stop_off(self, poll):
        """This pilot found lines off the NoLoop path: stop the run, also one that is DONE, and
        return the exit status.  The pilot leaves by no other way, whatever made it leave, since
        a run that is DONE has no later tick.  It writes HEAD under the lock: a ticker that had
        not seen the lines could otherwise write DONE after it."""
        while True:
            head = listed_json(os.path.join(self.run_dir, "HEAD.json"))[1]
            if controller.off_noloop(head):
                return EXIT_REDLINE
            if head is None or not self.lock.take():
                time.sleep(poll)
                continue
            try:
                with self.lock.renewed():
                    _stop_off_noloop(self.run_dir, self.off, self.lock.fence)
            except LockLost:
                self.event("lock lost")
            finally:
                self.lock.release()

    def _tick_locked(self, state_file, head_file, fleet, min_lease_rows, cleanup):
        """The body of `tick`.  Every file it publishes is written through the lock's fence."""
        listed, state = listed_json(state_file)
        if (listed and state is None) or listed_json(head_file) == (True, None):
            return None                       # a file this host cannot read yet is not an absent one
        state = state or dict(launches=0, strikes={})
        state.setdefault("strikes", {})
        settled = state.setdefault("settled", [])
        out, done = self.outstanding()
        # leases with no sign of life: closed as stopped, which is evidence of nothing
        for base, age in sorted(self.idle(out).items()):
            path, pilot = out[base]
            ticket = read_json(path)
            if age > self.stale_after and ticket is not None:
                self.lock.fence()
                rec = lease_record(ticket, base, os.path.join(self.run_dir, "logs", base + ".log"), None, True, age, cleanup)
                rec.update(pilot=pilot, host=pilot.rsplit("-", 2)[0], stale=True)
                create_exclusive(self.p("done", base + ".json"), json.dumps(rec))
        # records not yet settled, each once; lines off the NoLoop path over every record
        off = 0
        for name in self.names("done"):
            base = name[:-5]
            rec = read_json(self.p("done", name))
            if rec is None:
                continue
            off += rec.get("off_noloop", 0)
            if rec.get("stale") and not rec.get("off_noloop", 0):     # its engine may have written since
                off += _off_noloop(os.path.join(self.run_dir, "logs", base + ".log"))
            if base in settled:
                continue
            self.lock.fence()
            settle(state, rec)
            settled.append(base)
            _log(self.run_dir, "leases.jsonl", rec)
            for path in glob.glob(self.p("claimed", base + ".*.json")):
                try:
                    os.remove(path)
                except OSError:
                    pass
        self.lock.fence()
        if off:
            _stop_off_noloop(self.run_dir, off, self.lock.fence)       # first: a ticker that dies after this line leaves the run stopped
        controller.write_atomic(state_file, json.dumps(state), self.lock.fence)
        if off:
            return "over"
        # rows a lease still open or running will write get no second lease
        out, done = self.outstanding()
        unread = done - set(settled)                  # a record that landed during this tick, or could not be read
        busy, running = [], 0
        for base, (path, pilot) in out.items():
            ticket = read_json(path)
            if ticket is None and pilot is None:
                # claimed since the listing: a claim is a rename, so the ticket is under claimed/
                for n in self.names("claimed"):
                    if n[:-5].rsplit(".", 1)[0] == base:
                        path, pilot = self.p("claimed", n), n[:-5].rsplit(".", 1)[1]
                        ticket = read_json(path)
            meta = read_json(ticket["keys"]) if ticket else None
            if meta is None:
                # A lease that is out, open or claimed, and this host cannot say of which rows: they
                # may be coming, and its record may say more.  The next tick looks again.
                if base not in self.told:
                    self.told.add(base)
                    self.event("lease unread", lease=base, ticket=ticket is not None)
                return None
            running += pilot is not None
            busy.extend((ticket["version"], s, i) for s, i in meta["keys"])
        parts = max(int(fleet), self.live_slots() - running, 1)
        stale_tickets = [path for path, pilot in out.values() if pilot is None]
        while True:
            act = controller.tick(controller.Run(self.run_dir, self.lock.fence), parts, defer=state.get("defer", []), busy=busy,
                                  min_lease_rows=min_lease_rows, hold=running > 0 or bool(unread))
            _log(self.run_dir, "ticks.jsonl", dict({k: v for k, v in act.items() if k != "leases"}, pilot=self.me))
            if act["action"] in ("again", "done", "failed"):
                # the version closed with every row in: a ticket still open would only repeat rows
                for path in stale_tickets:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                stale_tickets, busy = [], []
            if act["action"] != "again":
                break
        for lease in act.get("leases", []):           # a lease with no ticket, after a lost lock: its rows are leased again
            base = os.path.basename(lease["lease"])[:-4]
            controller.write_atomic(self.p("open", base + ".json"), json.dumps(dict(lease, base=base)), self.lock.fence)
        return act["action"]


def _run_resident(run_dir, resident_command, cwd=None, engines=1, gpus=None, budget=float("inf"), fleet=1,
                  stale_after=180.0, min_lease_rows=32, poll=2.0, min_left=30.0, cleanup=None,
                  engine_idle=3600.0, resident_cancel_grace=5.0, me=None, ticker=True):
    me = me or pilot_id()
    leash_r, leash_w = os.pipe()
    wake_r, wake_w = os.pipe()
    os.set_blocking(wake_r, False)
    os.set_blocking(wake_w, False)
    still = Still(engine_idle / 2.0)
    sp = Spool(run_dir, me, stale_after, card=dict(host=socket.gethostname(), slots=int(engines), pid=os.getpid()))
    sp.beat()
    sp.event("start", host=socket.gethostname(), slots=int(engines), fleet=int(fleet), stale_after=stale_after)

    def leave(status):
        sp.event("exit", status=status)
        return status

    sp.off = sum(_off_noloop(f) for f in glob.glob(os.path.join(run_dir, "logs", "*.log*")))
    if sp.off and listed_json(os.path.join(run_dir, "HEAD.json"))[0]:
        os.close(leash_w)
        os.close(leash_r)
        os.close(wake_w)
        os.close(wake_r)
        try:
            os.remove(sp.card)
        except OSError:
            pass
        return leave(sp.stop_off(poll))

    t_end = time.time() + budget
    slots = {}
    workers = {}
    stopping, barren, last_beat, errors = [False], 0, None, 0

    def on_term(signum, frame):
        stopping[0] = True
        try:
            os.write(wake_w, b"x")
        except OSError:
            pass

    def record_done(slot, stopped):
        nonlocal barren
        job = slots[slot]
        if job.get("wall") is None:
            job["wall"] = time.time() - job["t0"]
        rc = job["rc"]
        stopped_flag = bool(
            stopped
            or job.get("stopped")
            or job.get("sigkilled")
            or job.get("preempted")
            or rc in (-signal.SIGTERM, 128 + signal.SIGTERM)
        )
        rec = lease_record(job["ticket"], job["base"], job["logf"], rc, stopped_flag, job["wall"], cleanup)
        extra_off = 0
        for log_path in (job.get("idle_log"), job.get("boot_log")):
            if log_path:
                extra_off += _off_noloop(log_path)
        if extra_off:
            rec["off_noloop"] += extra_off
        rec.update(pilot=me, host=socket.gethostname(), **(dict(hung=True) if job.get("hung") else {}))
        still.seen.pop(job["base"], None)
        kept = create_exclusive(sp.p("done", job["base"] + ".json"), json.dumps(rec))
        sp.off += rec["off_noloop"]
        del slots[slot]
        sp.event("engine ended", lease=job["base"], status=rec["status"], stopped=stopped_flag, rows=rec["rows"],
                 missing=rec["missing"], recorded=kept)
        if not stopped_flag:
            evidence = rec["in_flight"] is not None and rec["rows"]
            barren = barren + 1 if rec["missing"] and not evidence else 0

    old = signal.signal(signal.SIGTERM, on_term)
    try:
        while True:
            try:
                if last_beat is None or time.monotonic() - last_beat > stale_after / 6.0:
                    sp.beat(job["base"] for job in slots.values())
                    sp.idle(sp.outstanding()[0])
                    last_beat = time.monotonic()

                for slot, w in list(workers.items()):
                    w.drain()
                    if w.state == "starting" and w.pop_op("ready") is not None:
                        w.state = "idle"
                        if slot in slots and slots[slot]["state"] == "waiting_ready":
                            job = slots[slot]
                            job["idle_log"] = w.idle_log(run_dir)
                            if _dispatch_resident_lease(w, job["ticket"], job["base"], job["logf"]):
                                job["state"] = "running"
                            else:
                                w.reap()
                                job["done"] = True
                                job["rc"] = w.proc.returncode
                                job["wall"] = time.time() - job["t0"]
                                w.close_fds()
                                w.state = "dead"
                                workers.pop(slot, None)
                                continue
                    if slot in slots and slots[slot]["state"] == "running":
                        job = slots[slot]
                        msg = w.pop_op("lease_done", job["base"])
                        if msg is not None:
                            job["done"] = True
                            job["rc"] = int(msg.get("status", 0))
                            job["preempted"] = bool(msg.get("preempted", False))
                            job["wall"] = time.time() - job["t0"]
                            w.state = "idle"
                            continue
                    if w.eof or w.proc.poll() is not None:
                        w.reap()
                        rc = w.proc.returncode
                        w.close_fds()
                        w.state = "dead"
                        workers.pop(slot, None)
                        if slot in slots and not slots[slot]["done"]:
                            job = slots[slot]
                            job["done"] = True
                            job["rc"] = rc
                            job["wall"] = time.time() - job["t0"]

                if slots:
                    closed = set(n[:-5] for n in sp.names("done"))
                    revoked = [s for s, job in slots.items() if job["base"] in closed and not job["done"]]
                    if revoked:
                        _cancel_resident_jobs([(slots[s], workers.get(s)) for s in revoked], resident_cancel_grace, workers)
                        for s in revoked:
                            record_done(s, True)

                for slot, job in list(slots.items()):
                    if (
                        not job["done"]
                        and engine_idle
                        and still.seconds(job["base"], engine_signs(job["ticket"]["shard"], job["logf"])) > engine_idle
                    ):
                        job["hung"] = True
                        w = workers.pop(slot, None)
                        job["rc"] = w.kill() if w is not None else -signal.SIGKILL
                        job["done"] = True
                        job["wall"] = time.time() - job["t0"]
                        record_done(slot, False)

                for slot in [s for s, job in list(slots.items()) if job["done"]]:
                    record_done(slot, False)

                head = listed_json(os.path.join(run_dir, "HEAD.json"))[1]
                over = head is not None and head["state"] in controller.STATES_OVER
                if over or sp.off or stopping[0] or t_end - time.time() < min_left:
                    if slots:
                        rem = [s for s in slots if not slots[s]["done"]]
                        _cancel_resident_jobs([(slots[s], workers.get(s)) for s in rem], resident_cancel_grace, workers)
                        for s in list(slots):
                            record_done(s, True)
                    _shutdown_resident_workers(workers, resident_cancel_grace)
                    if sp.off:
                        return leave(sp.stop_off(poll))
                    if over:
                        print("ledger run %s" % head["state"].lower(), flush=True)
                        if head["state"] == "DONE":
                            return leave(EXIT_DONE)
                        return leave(EXIT_REDLINE if controller.off_noloop(head) else EXIT_FAILED)
                    print("ledger run: this pilot's budget is spent or it was told to stop; the run resumes "
                          "with any pilot", flush=True)
                    return leave(EXIT_BUDGET)

                if barren >= BARREN_LIMIT:
                    if not slots and sp.about["slots"]:
                        _shutdown_resident_workers(workers, resident_cancel_grace)
                        print("ledger run: %d leases in a row ended on this pilot with rows missing and no evidence "
                              "against one point; its engine is not working, see %s.  It marked no point failed, "
                              "and takes no more leases." % (barren, os.path.join(run_dir, "logs")), flush=True)
                        sp.about["slots"] = 0             # the card offers the others no slot of this pilot
                        sp.beat()
                        sp.event("no more leases", barren=barren)
                    # As in run(): beside a live pilot wait and leave with the run's status; alone leave.
                    if not slots and not sp.live_slots():
                        return leave(EXIT_ENGINE)
                    time.sleep(poll)
                    continue

                busy = False
                while len(slots) < engines:
                    got = sp.claim()
                    if got is None:
                        break
                    ticket, path = got
                    slot = min(set(range(int(engines))) - set(slots))
                    base = ticket["base"]
                    logf = os.path.join(run_dir, "logs", base + ".log")
                    w = workers.get(slot)
                    if w is None or w.state == "dead" or w.proc.poll() is not None:
                        if w is not None:
                            w.close_fds()
                        try:
                            w = _spawn_resident(
                                resident_command, slot, run_dir, cwd=cwd, gpus=gpus,
                                leash_r=leash_r, boot_tag=me,
                            )
                        except OSError as err:
                            raise SystemExit("ledger run: this pilot cannot start an engine: %s" % err)
                        workers[slot] = w
                    job = dict(
                        ticket=ticket, path=path, base=base, logf=logf, t0=time.time(),
                        done=False, rc=None, killed=False, sigkilled=False, preempted=False,
                        wall=None, state="waiting_ready", boot_log=w.boot_log, idle_log=w.idle_log(run_dir),
                    )
                    if w.state == "idle":
                        if _dispatch_resident_lease(w, ticket, base, logf):
                            job["state"] = "running"
                        else:
                            w.reap()
                            job["done"] = True
                            job["rc"] = w.proc.returncode
                            job["wall"] = time.time() - job["t0"]
                            w.close_fds()
                            w.state = "dead"
                            workers.pop(slot, None)
                    slots[slot] = job
                    sp.beat(j["base"] for j in slots.values())
                    sp.event("claim", lease=base, rows=ticket["n"], pid=w.proc.pid, worker_pid=w.worker_pid)
                    busy = True

                if ticker and len(slots) < engines and sp.tick(fleet, min_lease_rows, cleanup) in ("run", "again", "done", "failed", "over"):
                    busy = True
                if not busy:
                    fds = [wake_r] + [w.from_r for w in workers.values() if w.from_r is not None]
                    timeout = min(poll, 0.1, max(0.02, stale_after / 12.0)) if slots else poll
                    try:
                        select.select(fds, [], [], timeout)
                    except InterruptedError:
                        pass
                    try:
                        os.read(wake_r, 64)
                    except OSError:
                        pass
                errors = 0
            except OSError as err:
                errors += 1
                try:
                    sp.event("io error", error=repr(err), passes=errors)
                except OSError:
                    pass
                if errors >= IO_ERRORS:
                    raise
                time.sleep(poll)
    finally:
        for w in list(workers.values()):
            if w.state != "dead":
                w.kill()
        workers.clear()
        signal.signal(signal.SIGTERM, old)
        for fd in (leash_w, leash_r, wake_w, wake_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(sp.card)
        except OSError:
            pass


def run(run_dir, engine_command, cwd=None, engines=1, gpus=None, budget=float("inf"), fleet=1, stale_after=180.0,
        min_lease_rows=32, poll=2.0, min_left=30.0, cleanup=None, engine_idle=3600.0,
        resident_command=None, resident_cancel_grace=5.0, me=None, ticker=True):
    """One pilot.  engine_command, cleanup and engine_idle are as in inproc.run.  `fleet` is
    the number of engine slots expected over all pilots: a version's rows are cut into at
    least that many leases, and a pilot that arrives late finds the ones not yet claimed.
    `me` names the pilot (default: pilot_id()).  A pilot with `ticker` False never runs a
    tick: another process writes its tickets (the OSPool transport, RIFT/ledger/ospool.py)."""
    if resident_command is not None:
        return _run_resident(
            run_dir, resident_command, cwd=cwd, engines=engines, gpus=gpus, budget=budget, fleet=fleet,
            stale_after=stale_after, min_lease_rows=min_lease_rows, poll=poll, min_left=min_left,
            cleanup=cleanup, engine_idle=engine_idle, resident_cancel_grace=resident_cancel_grace,
            me=me, ticker=ticker,
        )
    me = me or pilot_id()
    leash_r, leash_w = os.pipe()              # this pilot alone holds leash_w, and never writes to it
    still = Still(engine_idle / 2.0)
    sp = Spool(run_dir, me, stale_after, card=dict(host=socket.gethostname(), slots=int(engines), pid=os.getpid()))
    sp.beat()
    sp.event("start", host=socket.gethostname(), slots=int(engines), fleet=int(fleet), stale_after=stale_after)

    def leave(status):
        sp.event("exit", status=status)
        return status
    sp.off = sum(_off_noloop(f) for f in glob.glob(os.path.join(run_dir, "logs", "*.log*")))
    if sp.off and listed_json(os.path.join(run_dir, "HEAD.json"))[0]:
        return leave(sp.stop_off(poll))
    t_end = time.time() + budget
    slots = {}                # slot -> dict(ticket, path, base, logf, lf, eng, t0)
    stopping, barren, last_beat, errors = [False], 0, None, 0

    def on_term(signum, frame):
        stopping[0] = True

    def finish(slot, stopped):
        nonlocal barren
        job = slots[slot]                         # it leaves `slots` once its record is written
        if stopped and job["eng"].poll() is None:
            job["stopped"] = True
            try:
                os.killpg(job["eng"].pid, signal.SIGKILL)
            except OSError:
                pass
        job["eng"].wait()
        # Stopped by this pilot, or by the SIGTERM that stops a whole job: a scheduler may signal
        # the engine as well as the pilot, and either may notice first.  Any other end is the engine's own.
        stopped = job.get("stopped", False) or job["eng"].returncode in (-signal.SIGTERM, 128 + signal.SIGTERM)
        job["lf"].close()
        rec = lease_record(job["ticket"], job["base"], job["logf"], job["eng"].returncode, stopped,
                           time.time() - job["t0"], cleanup)
        rec.update(pilot=me, host=socket.gethostname(), **(dict(hung=True) if job.get("hung") else {}))
        still.seen.pop(job["base"], None)
        kept = create_exclusive(sp.p("done", job["base"] + ".json"), json.dumps(rec))   # a record of a lease closed as stale stays
        sp.off += rec["off_noloop"]
        del slots[slot]
        sp.event("engine ended", lease=job["base"], status=rec["status"], stopped=bool(stopped), rows=rec["rows"],
                 missing=rec["missing"], recorded=kept)
        if not stopped:
            evidence = rec["in_flight"] is not None and rec["rows"]
            barren = barren + 1 if rec["missing"] and not evidence else 0

    old = signal.signal(signal.SIGTERM, on_term)
    try:
        while True:
            try:
                if last_beat is None or time.monotonic() - last_beat > stale_after / 6.0:
                    sp.beat(job["base"] for job in slots.values())
                    sp.idle(sp.outstanding()[0])      # a pilot with no free slot watches the others too
                    last_beat = time.monotonic()
                if slots:
                    # A lease of this pilot that has a record was closed by another pilot, which
                    # could not see this one for stale_after seconds.  Its rows are leased again.
                    closed = set(n[:-5] for n in sp.names("done"))
                    for slot in [s for s, job in slots.items() if job["base"] in closed]:
                        finish(slot, True)
                for slot, job in list(slots.items()):
                    if (engine_idle and job["eng"].poll() is None
                            and still.seconds(job["base"], engine_signs(job["ticket"]["shard"], job["logf"])) > engine_idle):
                        job["hung"] = True                # its own failure, judged like any other death
                        try:
                            os.killpg(job["eng"].pid, signal.SIGKILL)
                        except OSError:
                            pass
                        finish(slot, False)
                for slot in [s for s, job in slots.items() if job["eng"].poll() is not None]:
                    finish(slot, False)
                head = listed_json(os.path.join(run_dir, "HEAD.json"))[1]
                over = head is not None and head["state"] in controller.STATES_OVER
                if over or sp.off or stopping[0] or t_end - time.time() < min_left:
                    for slot in list(slots):
                        finish(slot, True)
                    if sp.off:
                        return leave(sp.stop_off(poll))
                    if over:
                        print("ledger run %s" % head["state"].lower(), flush=True)
                        if head["state"] == "DONE":
                            return leave(EXIT_DONE)
                        return leave(EXIT_REDLINE if controller.off_noloop(head) else EXIT_FAILED)
                    print("ledger run: this pilot's budget is spent or it was told to stop; the run resumes "
                          "with any pilot", flush=True)
                    return leave(EXIT_BUDGET)
                if barren >= BARREN_LIMIT:
                    if not slots and sp.about["slots"]:
                        print("ledger run: %d leases in a row ended on this pilot with rows missing and no evidence "
                              "against one point; its engine is not working, see %s.  It marked no point failed, "
                              "and takes no more leases." % (barren, os.path.join(run_dir, "logs")), flush=True)
                        sp.about["slots"] = 0             # the card offers the others no slot of this pilot
                        sp.beat()
                        sp.event("no more leases", barren=barren)
                    # While another pilot is live this one waits and leaves with the run's status, which is
                    # what a scheduler that runs each pilot as a node of one stage reads.  Alone it leaves.
                    if not slots and not sp.live_slots():
                        return leave(EXIT_ENGINE)
                    time.sleep(poll)
                    continue
                busy = False
                while len(slots) < engines:
                    got = sp.claim()
                    if got is None:
                        break
                    ticket, path = got
                    slot = min(set(range(int(engines))) - set(slots))
                    base = ticket["base"]
                    logf = os.path.join(run_dir, "logs", base + ".log")
                    cmd = engine_command.format(lease=shlex.quote(ticket["lease"]), keys=shlex.quote(ticket["keys"]),
                                                shard=shlex.quote(ticket["shard"]), n=ticket["n"], log=shlex.quote(logf),
                                                base=base)
                    env = dict(os.environ)
                    if gpus:
                        env["CUDA_VISIBLE_DEVICES"] = str(gpus[slot % len(gpus)])
                    try:
                        lf = open(logf, "ab")
                        eng = subprocess.Popen([sys.executable, "-c", LEASH, str(leash_r), cmd], stdout=lf,
                                               stderr=subprocess.STDOUT, start_new_session=True, cwd=cwd, env=env,
                                               pass_fds=(leash_r,))
                    except OSError as err:        # not a pass to make again: each would take one more lease
                        raise SystemExit("ledger run: this pilot cannot start an engine: %s" % err)
                    slots[slot] = dict(ticket=ticket, path=path, base=base, logf=logf, lf=lf, eng=eng, t0=time.time())
                    sp.beat(job["base"] for job in slots.values())      # the card names the lease from now on
                    sp.event("claim", lease=base, rows=ticket["n"], pid=eng.pid)
                    busy = True
                if ticker and len(slots) < engines and sp.tick(fleet, min_lease_rows, cleanup) in ("run", "again", "done", "failed", "over"):
                    busy = True
                if not busy:
                    time.sleep(poll)
                errors = 0
            except OSError as err:
                # A listing or a read that failed: nothing was read this pass.  Each step of a pass
                # can be made again, so the pilot keeps its engines and looks again.
                errors += 1
                try:
                    sp.event("io error", error=repr(err), passes=errors)
                except OSError:
                    pass
                if errors >= IO_ERRORS:
                    raise
                time.sleep(poll)
    finally:
        for job in slots.values():                # an exception in this pilot: its engines do not outlive it
            try:
                os.killpg(job["eng"].pid, signal.SIGKILL)
            except OSError:
                pass
        signal.signal(signal.SIGTERM, old)
        os.close(leash_w)
        os.close(leash_r)
        try:
            os.remove(sp.card)
        except OSError:
            pass
