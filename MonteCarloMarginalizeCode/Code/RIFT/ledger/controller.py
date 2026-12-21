"""The controller of one ledger run: a stateless tick over a directory.

A run directory holds

    config.json, config.sha256               seed, sizes, stop rule, prior box, grid header; fixed at the first start
    engine.json, engine_history.jsonl        the engine command, and the hash of each version of it a start accepted
    artifacts/proposal-vNN-<sha16>.json      one proposal per version, never rewritten; a fitted one names
                                             the CPU model of the host that fitted it (`fitted_on`)
    plans/plan-vNN-iAAAAAA-iBBBBBB.dat       draws [A, B) of every stream of version NN, and its .sha256
    HEAD.json                                state, current version, draws planned per stream
    leases/lease-vNN-nKKKK.{dat,json}        points for one engine process, and their keys
    ledger/shard-vNN-nKKKK*.jsonl            rows, one line per finished key
    certificate.json                         the reported estimate, written once at the stop; it names the CPU
                                             model of the host that wrote it (`certified_on`)
    posterior_weighted.dat, posterior_samples.dat
    ledger/extr-vNN-nKKKK*.jsonl             extrinsic draws of a shard's rows (engine setting extrinsic_draws)
    extrinsic_posterior_samples.dat          joint samples with extrinsic parameters, when the frozen round has them

A key is (version, stream, index).  Its point is draw `index` of stream `stream` from the
version's proposal.  The plan file written when the draws are first made is the record
of the points and of their weights ln p - ln q: later ticks read it and never draw a
planned key again.  A tick reads the whole ledger and decides from the files alone:

    learning version complete   fit the next proposal; it is frozen when the freeze rule holds
    frozen version complete     estimate over its rows; stop, or plan more draws
    rows missing                write leases for them, except for rows a running lease will write

Version 1 is the prior on the box.  No earlier fit and no other run's product enters.
"""
import glob
import hashlib
import json
import os
import platform
import socket
import subprocess

import numpy as np

from . import adapt, estimator, extrinsic
from .proposal import PriorProposal, draw_plan, proposal_from_json
from .space import GRID_COLUMNS, PARAMS, Box, from_grid

DEFAULTS = dict(seed=20261119, n_streams=4, learn_per_stream=375, frozen_per_stream=375, max_learn_versions=12,
                target_n_eff=1000.0, lnz_tol=0.05, k_max=0.7, chi2_max=11.3, max_frozen_per_stream=2000,
                min_extension=64, extension_margin=1.1, extension_factor=1.5, lnl_offset=0.0,
                n_max_samples=400000, max_failed_fraction=0.002, max_failed_fraction_learn=0.2,
                freeze_check="psi", block_a_coords="mc", min_bin_n_eff=10.0, extrinsic_required=False)
# freeze_check: "psi" freezes on the tail index of p Lhat / psi over every learning row (adapt.frozen).
# "own" also requires the newest learning version's own rows to pass against that version's density,
# an out-of-sample test of the proposal the fits have converged to.  A run made before the setting
# existed reads as "psi".
FREEZE_CHECKS = ("psi", "own")
# block_a_coords: the coordinates the block-A mixture is fitted and drawn in, "mc" (mc, delta, s1z,
# s2z) or "mu" (mu1, delta, mu2, s2z: ledger.mu_coords, for low-mass binaries).  A run made before
# the setting existed reads as "mc".
BLOCK_A_COORDS = ("mc", "mu")
# min_bin_n_eff: the stop needs every marginal's every equal-probability bin to hold this many
# effective rows (estimator.bin_n_eff).  A run made before the setting existed reads 0, no check.
GRID_HEADER = ["# RIFT_HYPERPIPELINE_V1", "# lnL sigma_lnL " + " ".join(GRID_COLUMNS)]
PLAN_COLUMNS = ("stream", "index", "ok", "ln_pq", "mc", "delta", "s1z", "s2z") + GRID_COLUMNS
STATES_OVER = ("DONE", "FAILED")
# Tables that are draws made with floating-point weights: `verify` on another CPU model compares
# them by the hash the certificate records, not by drawing them again.
DRAWN_TABLES = ("posterior_samples.dat", extrinsic.EXTRINSIC_TABLE)
OFF_REASON = "an engine left the NoLoop likelihood path"


def off_noloop(head):
    """Is this the HEAD of a run that was stopped because an engine left the NoLoop path?"""
    return bool(head) and head["state"] == "FAILED" and head.get("reason") == OFF_REASON

# The certificate's format.  Raise it when a field is added or a fixed text changes: `verify`
# compares a certificate of another format on the fields it holds, and not on its texts.
CERT_FORMAT = 4
CERT_TEXTS = ("reading", "note")
TOKEN = os.urandom(3).hex()                        # of this process, for the names of its temporary files


def write_atomic(path, text, fence=None):
    """Write a file whole, by rename.  `fence` is called with the content on disk and just before the
    rename; it raises when the writer may no longer write (spool.Lock.fence)."""
    # hosts that share the directory share pids, and so do containers on one host
    tmp = "%s.tmp.%s.%d.%s" % (path, socket.gethostname(), os.getpid(), TOKEN)
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    if fence is not None:
        try:
            fence()
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
    os.rename(tmp, path)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def cpu_model():
    """This host's architecture and CPU model, as a fit records it.  A fit is an iteration that
    stops on a threshold, and two CPU models round its steps differently: at CIT on 2026-12-01
    an AMD EPYC 9554 refitted to other bytes a fit that a Xeon E5-2670 had made."""
    name = ""
    try:
        with open("/proc/cpuinfo") as f:
            lines = [x.split(":", 1) for x in f.read().split("\n") if ":" in x]
        seen = {}
        for k, v in lines:
            seen.setdefault(k.strip(), v.strip())
        name = seen.get("model name") or " ".join(
            "%s %s" % (k, seen[k]) for k in ("CPU implementer", "CPU part") if k in seen)
    except OSError:
        try:
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return ("%s %s" % (platform.machine(), name or platform.processor())).strip()


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def init(path, box, grid_header=None, fence=None, **overrides):
    """Write config.json.  Refuses to replace one.  `fence` is as in write_atomic."""
    unknown = sorted(set(overrides) - set(DEFAULTS))
    if unknown:
        raise ValueError("unknown configuration keys: %s" % unknown)
    def _coerce_cfg(default, val):
        if isinstance(default, bool):
            if isinstance(val, bool):
                return val
            s = str(val).strip().lower()
            if s in ("1", "true", "yes", "on"):
                return True
            if s in ("0", "false", "no", "off"):
                return False
            raise ValueError("expected boolean, got %r" % (val,))
        return type(default)(val)

    cfg = dict(DEFAULTS)
    cfg.update({k: _coerce_cfg(DEFAULTS[k], v) for k, v in overrides.items()})
    if cfg["freeze_check"] not in FREEZE_CHECKS:
        raise ValueError("freeze_check must be one of %s, got %r" % (FREEZE_CHECKS, cfg["freeze_check"]))
    if cfg["block_a_coords"] not in BLOCK_A_COORDS:
        raise ValueError("block_a_coords must be one of %s, got %r" % (BLOCK_A_COORDS, cfg["block_a_coords"]))
    if cfg["min_extension"] < 1:
        raise ValueError("min_extension must be at least 1, or a frozen round may never grow")
    cfg["box"] = box.to_json()
    default_header = ["# RIFT_HYPERPIPELINE_V1", "# lnL sigma_lnL " + " ".join(box.grid_columns)]
    cfg["grid_header"] = list(grid_header or default_header)
    if cfg["grid_header"][-1].split()[1:] != ["lnL", "sigma_lnL"] + list(box.grid_columns):
        raise ValueError("unsupported grid columns: %s" % cfg["grid_header"][-1])
    os.makedirs(path, exist_ok=True)
    if fence is not None:
        fence()                                       # else another start made the file, which is no error
    if os.path.exists(os.path.join(path, "config.json")):
        raise FileExistsError("config.json exists in %s" % path)
    write_atomic(os.path.join(path, "config.json"), json.dumps(cfg, indent=1, sort_keys=True), fence)
    write_atomic(os.path.join(path, "config.sha256"), sha256_file(os.path.join(path, "config.json")) + "\n", fence)
    return cfg


def engine_history(path, accept_change=False, record=False):
    """Hashes of engine.json, one per version of the file that a start accepted.  Rows do not
    name the command that made them, so a run may not change its engine: with `record`, a
    file that differs from the last accepted one ends the start, unless `accept_change`
    says the new file gives the same likelihood (a moved run), and then it is added."""
    log, engine = os.path.join(path, "engine_history.jsonl"), os.path.join(path, "engine.json")
    seen = [json.loads(x)["sha256"] for x in open(log) if x.strip()] if os.path.exists(log) else []
    now = sha256_file(engine) if os.path.exists(engine) else None
    if not record or now is None or (seen and seen[-1] == now):
        return seen
    if seen and not accept_change:
        raise SystemExit("rift-run: %s changed since this run last started.  Its rows do not record the command "
                         "that made them, so one run cannot mix two engines.  If only paths changed (the run was "
                         "moved), start once with --accept-engine-change; the certificate will list both." % engine)
    with open(log, "a") as f:
        f.write(json.dumps(dict(sha256=now)) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return seen + [now]


class Run:
    def __init__(self, path, fence=None):
        """`fence` is passed to every write of this object and of `tick` (write_atomic)."""
        self.path, self.fence = path, fence
        self.cfg = json.load(open(os.path.join(path, "config.json")))
        fixed = os.path.join(path, "config.sha256")         # absent in a run made before the hash was recorded
        if os.path.exists(fixed) and open(fixed).read().strip() != sha256_file(os.path.join(path, "config.json")):
            raise SystemExit("%s was edited after the run began; a run's configuration is fixed at its first "
                             "start, because its leases and its certificate both read it" % os.path.join(path, "config.json"))
        self.box = Box.from_json(self.cfg["box"])

    def p(self, *parts):
        return os.path.join(self.path, *parts)

    def write(self, path, text):
        write_atomic(path, text, self.fence)

    # ---- proposals -------------------------------------------------------------

    def artifacts(self):
        out = [json.load(open(f)) for f in sorted(glob.glob(self.p("artifacts", "proposal-v??-*.json")))]
        if [a["version"] for a in out] != list(range(1, len(out) + 1)):
            raise SystemExit("artifact versions are not 1..n: %s" % [a["version"] for a in out])
        return out

    def publish(self, version, kind, prop, info):
        text = canonical(dict(version=version, kind=kind, proposal=prop.to_json(), fit=info))
        sha = hashlib.sha256(text.encode()).hexdigest()
        self.write(self.p("artifacts", "proposal-v%02d-%s.json" % (version, sha[:16])), text)
        return sha

    def head(self):
        """HEAD.json, or None if the run directory does not list it.  Whether it exists is read
        from a listing, never by asking for the name: on a shared filesystem a host that asked
        before another host wrote the file can be told for most of a minute that it is absent
        (RIFT/ledger/spool.py), and a tick that believed that would write HEAD again from the
        last artifact, over a run that had been stopped."""
        return json.load(open(self.p("HEAD.json"))) if "HEAD.json" in os.listdir(self.path) else None

    def set_head(self, **kw):
        self.write(self.p("HEAD.json"), canonical(kw))
        return kw

    # ---- plans -----------------------------------------------------------------

    def plan_files(self, version):
        files = sorted(glob.glob(self.p("plans", "plan-v%02d-i*-i*.dat" % version)))
        spans = [tuple(int(x[1:]) for x in os.path.basename(f)[:-4].split("-")[2:4]) for f in files]
        at = 0
        for lo, hi in spans:
            if lo != at:
                raise SystemExit("plan files of version %d do not tile the indices: %s" % (version, spans))
            at = hi
        return files, at

    def plan(self, version, prop=None, per_stream=None):
        """The recorded plan of a version.  With a proposal and a size, draws not yet
        planned are made and recorded first."""
        files, covered = self.plan_files(version)
        plan_cols = ("stream", "index", "ok", "ln_pq", "mc", "delta", "s1z", "s2z") + tuple(self.box.grid_columns)
        if prop is not None and per_stream is not None and covered < per_stream:
            pl = draw_plan(prop, self.box, self.cfg["n_streams"], covered, per_stream)
            lines = ["# RIFT ledger plan, version %d, indices [%d, %d) of %d streams"
                     % (version, covered, per_stream, self.cfg["n_streams"]), "# " + " ".join(plan_cols)]
            for j in range(len(pl["ok"])):
                vals = [pl["ln_pq"][j]] + list(pl["a"][j]) + list(pl["grid"][j])
                lines.append("%d %d %d " % (pl["stream"][j], pl["index"][j], pl["ok"][j])
                             + " ".join(repr(float(v)) for v in vals))
            name = self.p("plans", "plan-v%02d-i%06d-i%06d.dat" % (version, covered, per_stream))
            self.write(name, "\n".join(lines) + "\n")
            self.write(name + ".sha256", sha256_file(name) + "\n")
            files.append(name)
        if not files:
            raise SystemExit("version %d has no plan" % version)
        parts = []
        for f in files:
            lo, hi = (int(x[1:]) for x in os.path.basename(f)[:-4].split("-")[2:4])
            try:
                part = np.loadtxt(f, comments="#", ndmin=2)
            except ValueError:
                part = np.zeros((0, 0))
            want = np.repeat(np.arange(self.cfg["n_streams"]), hi - lo), np.tile(np.arange(lo, hi), self.cfg["n_streams"])
            # the hash is absent in a run made before it was recorded; the row check still holds there
            cut = os.path.exists(f + ".sha256") and open(f + ".sha256").read().strip() != sha256_file(f)
            if cut or part.shape != (len(want[0]), len(plan_cols)) or not (
                    np.array_equal(np.sort(part[:, 0] * 10 ** 9 + part[:, 1]), want[0] * 10 ** 9 + want[1])):
                raise SystemExit("plan file %s does not hold draws [%d, %d) of %d streams; it was cut or edited"
                                 % (f, lo, hi, self.cfg["n_streams"]))
            parts.append(part)
        t = np.vstack(parts)
        t = t[np.lexsort((t[:, 1], t[:, 0]))]
        return dict(stream=t[:, 0].astype(int), index=t[:, 1].astype(int), ok=t[:, 2] > 0.5, ln_pq=t[:, 3],
                    a=t[:, 4:8], grid=t[:, 8:8 + len(self.box.grid_columns)])

    # ---- ledger ----------------------------------------------------------------

    def ledger(self):
        """Canonical row per key: the first one in shard-name order.  A shard may end in a
        partial line (its engine was killed); a bad line anywhere else is an error."""
        rows, stat = {}, dict(shards=0, rows=0, repeats=0, repeat_mismatch=0, partial_lines=0)
        void = []
        for f in sorted(glob.glob(self.p("ledger", "shard-*.jsonl"))):
            stat["shards"] += 1
            lines = open(f).read().split("\n")
            for n, line in enumerate(lines):
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    if n != len(lines) - 1:
                        raise SystemExit("bad line %d in %s" % (n + 1, f))
                    stat["partial_lines"] += 1
                    continue
                key = (r["v"], r["s"], r["i"])
                if r.get("status") == "INVALID":
                    void.append((key, f))
                    continue
                if key in rows:
                    stat["repeats"] += 1
                    stat["repeat_mismatch"] += rows[key]["lnL"] != r["lnL"]
                else:
                    rows[key] = r
                    stat["rows"] += 1
        if void:
            # an engine found its own row for a key untrustworthy; nothing here can repair that
            raise SystemExit("the engine voided %d key(s), first %s in %s: its ILE options make the sampler "
                             "run twice per point.  Fix the ILE arguments and start a new run." % (
                                 len(void), void[0][0], void[0][1]))
        return rows, stat

    def lnl(self, rows, version, pl):
        """ln L minus the offset, aligned with a plan: nan where missing, -inf where failed.
        A row with status OK must carry the point it evaluated, and that point must be
        its key's: masses to 1e-9 relative, spins to 1e-9."""
        out = np.full(len(pl["ok"]), np.nan)
        for j in np.flatnonzero(pl["ok"]):
            r = rows.get((version, int(pl["stream"][j]), int(pl["index"][j])))
            if r is None:
                continue
            val = r.get("lnL")
            if r["status"] != "OK" or val is None or not np.isfinite(val):
                out[j] = -np.inf
                continue
            pt, g = np.asarray(r.get("point", []), dtype=float), pl["grid"][j]
            n_grid = len(self.box.grid_columns)
            bad_pt = (pt.shape != (n_grid,) or np.any(np.abs(pt[:2] / g[:2] - 1) > 1e-9)
                      or np.any(np.abs(pt[2:8] - g[2:8]) > 1e-9))
            if not bad_pt and n_grid > 8:
                bad_pt = bool(np.any(np.abs(pt[8:] - g[8:]) > 1e-9 + 1e-9 * np.abs(g[8:])))
            if bad_pt:
                raise SystemExit("row %s does not carry its key's point %s" % (r, list(g)))
            out[j] = val
        return out

    def lease_text(self, grid_rows):
        return "\n".join(self.cfg["grid_header"]) + "\n" + "".join(
            " ".join("%.18e" % v for v in [0.0, 0.0] + list(g)) + "\n" for g in grid_rows)

    def write_leases(self, version, pl, missing, parts=1, defer=(), known_good=None, min_rows=1):
        """One lease per engine: the missing rows, split into `parts` contiguous pieces of at
        least `min_rows` rows.
        Keys in `defer` (version, stream, index) go last.  A lease that holds only such keys
        starts with plan row `known_good`, a key that already has a row: an engine that
        writes it again and then dies has shown that it works, so the death counts against
        the key it died on.  The repeated row is not used.

        A lease name is never given two contents: its grid file is made with an exclusive
        create, so two ticks at once, which a shared filesystem cannot rule out, take
        different names."""
        out = []
        k = len(glob.glob(self.p("leases", "lease-*.json")))
        todo = np.flatnonzero(missing)
        late = set(tuple(d[1:]) for d in defer if d[0] == version)
        if late:
            is_late = np.array([(int(pl["stream"][i]), int(pl["index"][i])) in late for i in todo])
            todo = np.concatenate([todo[~is_late], todo[is_late]])
        for j in np.array_split(todo, max(1, min(int(parts), int(missing.sum()) // max(1, int(min_rows))))):
            if known_good is not None and late and all((int(pl["stream"][i]), int(pl["index"][i])) in late for i in j):
                j = np.concatenate([[int(known_good)], j])
            text = self.lease_text(pl["grid"][j])
            while True:
                stem = "v%02d-n%04d" % (version, k)
                k += 1
                try:
                    fd = os.open(self.p("leases", "lease-%s.dat" % stem), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                    break
                except FileExistsError:
                    continue
            with os.fdopen(fd, "w") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            self.write(self.p("leases", "lease-%s.json" % stem), canonical(dict(
                version=version, seed=self.cfg["seed"], n_max_samples=self.cfg["n_max_samples"],
                keys=[[int(pl["stream"][i]), int(pl["index"][i])] for i in j],
                grid_sha256=hashlib.sha256(text.encode()).hexdigest())))
            out.append(dict(lease=self.p("leases", "lease-%s.dat" % stem), keys=self.p("leases", "lease-%s.json" % stem),
                            shard=self.p("ledger", "shard-%s.jsonl" % stem), n=int(len(j)), version=version))
        return out


def load_history(run, arts, rows, head=None):
    """Every version with its proposal, recorded plan and rows.  With HEAD, the current
    version is planned up to HEAD's size first."""
    hist = []
    for a in arts:
        prop = proposal_from_json(a["proposal"], run.box)
        grow = head is not None and a["version"] == head["version"]
        pl = run.plan(a["version"], prop if grow else None, head["per_stream"] if grow else None)
        hist.append(dict(prop=prop, plan=pl, lnl=run.lnl(rows, a["version"], pl), kind=a["kind"], fit=a["fit"]))
    return hist


def fit_next(run, hist):
    """hist: closed learning versions, oldest first."""
    a, ln_pl = [], []
    for h in hist:
        sel = h["plan"]["ok"] & np.isfinite(h["lnl"])
        a.append(h["plan"]["a"][sel])
        ln_pl.append(run.box.ln_prior_A(h["plan"]["a"][sel]) + h["lnl"][sel])
    props = [h["prop"] for h in hist]
    prop, info = adapt.next_version(np.vstack(a), np.concatenate(ln_pl), props, run.cfg["seed"] + 1000 * len(props),
                                    coords=run.cfg.get("block_a_coords", "mc"))
    if run.cfg.get("freeze_check", "psi") == "own":
        # The newest version's rows were drawn from its own proposal: weigh them against it alone.
        info.update(adapt.own_tail(a[-1], ln_pl[-1], hist[-1]["prop"]))
    return prop, info


def tick(run, engines=1, defer=(), busy=(), min_lease_rows=1, hold=False):
    """One tick.  Returns the next action: again, run (with leases), wait, done or failed.
    `defer` lists keys the transport wants at the end of their lease.  `busy` lists keys
    (version, stream, index) that a lease still open or running will write: they get no
    second lease, and while only such rows are missing the action is wait.  With `hold`
    a complete version is not closed either: the transport has a launch whose record,
    and so whose log, it has not read yet."""
    cfg = run.cfg
    for d in ("artifacts", "plans", "leases", "ledger"):
        os.makedirs(run.p(d), exist_ok=True)
    arts = run.artifacts()
    if not arts:
        sha = run.publish(1, "learn", PriorProposal(run.box, cfg["seed"]), None)
        run.set_head(state="LEARN", version=1, per_stream=cfg["learn_per_stream"], proposal_sha=sha)
        return dict(action="again", note="published version 1")
    head = run.head()
    v = len(arts)
    if head is None or head["version"] != v:        # the tick died between the artifact and HEAD
        kind = arts[-1]["kind"]
        head = run.set_head(state="LEARN" if kind == "learn" else "FROZEN", version=v, proposal_sha=None,
                            per_stream=cfg["learn_per_stream"] if kind == "learn" else cfg["frozen_per_stream"])
    if head["state"] in STATES_OVER:
        return dict(action=head["state"].lower())
    rows, stat = run.ledger()
    hist = load_history(run, arts, rows, head)
    cur = hist[-1]
    missing = cur["plan"]["ok"] & np.isnan(cur["lnl"])
    if cfg.get("extrinsic_required") and cur["kind"] == "frozen":
        missing |= lacks_extrinsic(run, v, cur["plan"], cur["lnl"], (cfg.get("final_of") or {}).get("shards"))
    coming = set((int(s), int(i)) for ver, s, i in busy if ver == v)
    if missing.any():
        todo = missing & np.array([(int(s), int(i)) not in coming
                                   for s, i in zip(cur["plan"]["stream"], cur["plan"]["index"])])
        if not todo.any():
            return dict(action="wait", ledger=stat, missing=int(missing.sum()))
        good = np.flatnonzero(cur["plan"]["ok"] & np.isfinite(cur["lnl"]))
        return dict(action="run", ledger=stat, leases=run.write_leases(
            v, cur["plan"], todo, engines, defer, known_good=good[0] if len(good) else None, min_rows=min_lease_rows))
    if hold:
        return dict(action="wait", ledger=stat, missing=0)
    if cur["kind"] == "learn":
        good = int(np.isfinite(cur["lnl"]).sum())
        bad = int((cur["plan"]["ok"] & ~np.isfinite(cur["lnl"])).sum())
        if bad > cfg["max_failed_fraction_learn"] * (good + bad):
            # failed rows cost a learning version only efficiency, but this many say the engine or the box is wrong
            run.set_head(**dict(head, state="FAILED", reason="version %d: %d of %d evaluations failed" % (v, bad, good + bad)))
            return dict(action="failed")
        if v >= cfg["max_learn_versions"]:
            run.set_head(**dict(head, state="FAILED", reason="no freeze by version %d" % v))
            return dict(action="failed")
        if sum(int(np.isfinite(h["lnl"]).sum()) for h in hist) < adapt.N_FIT:
            run.set_head(**dict(head, state="FAILED", reason="%d evaluations are needed for a fit" % adapt.N_FIT))
            return dict(action="failed")
        prop, info = fit_next(run, hist)
        is_frozen = adapt.frozen([h["fit"] for h in hist if h["fit"]] + [info])
        info["frozen"] = bool(is_frozen)
        info["fitted_on"] = cpu_model()
        sha = run.publish(v + 1, "frozen" if is_frozen else "learn", prop, info)
        run.set_head(state="FROZEN" if is_frozen else "LEARN", version=v + 1, proposal_sha=sha,
                     per_stream=cfg["frozen_per_stream"] if is_frozen else cfg["learn_per_stream"])
        return dict(action="again", note="published version %d (%s)" % (v + 1, "frozen" if is_frozen else "learn"), fit=info)
    res = estimator.frozen_estimate(cfg, cur["plan"], cur["lnl"])
    allowed = cfg["max_failed_fraction"] * len(cur["plan"]["ok"])
    # A failed row is a property of its point, so more draws fail at the same rate: a count this far
    # above the limit (three standard deviations of a count at the limit) will not come back under it.
    hopeless = res["failed_rows"] > allowed + 3.0 * np.sqrt(max(allowed, 1.0))
    # A final stage is for its extrinsic posterior.  By here every row has a sidecar line or was
    # evaluated in this stage without one, and a row evaluated again gives the same draws, so
    # draws that are missing or bad stay so: stop before the round is extended.
    lost = None
    if cfg.get("extrinsic_required"):
        sel = np.flatnonzero(cur["plan"]["ok"] & np.isfinite(cur["lnl"]))
        lost = _extrinsic_records(run, v, cur["plan"], sel, _rows_of(rows, v, cur["plan"], sel))[1].get("error")
        if lost and coming:                         # a lease still open may be writing them
            return dict(action="wait", ledger=stat, missing=0)
    if res["stop"] or hopeless or lost or head["per_stream"] >= cfg["max_frozen_per_stream"]:
        res, tables = certificate(run, hist, rows, stat)
        for name, text in tables.items():
            run.write(run.p(name), text)
        run.write(run.p("certificate.json"), json.dumps(res, indent=1, sort_keys=True))
        run.set_head(**dict(head, state="DONE" if res["certified"] else "FAILED",
                            reason="stop rule met" if res["certified"] else lost if lost else (
                                "%d failed rows of %d draws" % (res["failed_rows"], len(cur["plan"]["ok"])) if hopeless
                                else "draw limit reached with a check failing")))
        return dict(action="done" if res["certified"] else "failed", n_eff=res["estimate"]["n_eff"])
    per = estimator.extend(cfg, head["per_stream"], res["forecast_more"])
    run.set_head(**dict(head, per_stream=per))
    return dict(action="again", note="frozen round extended to %d per stream" % per, n_eff=res["estimate"]["n_eff"],
                checks=res["checks"], efficiency=res["efficiency"])


def lacks_extrinsic(run, version, pl, lnl, copied=None):
    """Rows of a frozen version with a finite ln L and no sidecar line (extrinsic.py): under the
    configuration key `extrinsic_required` (a final stage) the tick leases them again.  A row is
    the same when evaluated again, so its first row stands and the new run adds the draws.
    `copied` names the shards the final stage copied from its run.  A key with a row in any other
    shard was evaluated here already; an engine that wrote no draws for it will not write them on
    a second try, so it is not leased again, and the final stage fails (`tick`)."""
    # Shards first: a row's sidecar line is written before the row, so a row read here has its line
    # by the time the sidecars are read, even while an engine is writing.
    tried = set()
    if copied is not None:
        copied = set(copied)
        for f in sorted(glob.glob(run.p("ledger", "shard-*.jsonl"))):
            if os.path.basename(f) in copied:
                continue
            for line in open(f).read().split("\n"):
                try:
                    r = json.loads(line)
                except ValueError:                      # empty, or the partial last line of a killed engine
                    continue
                if r.get("v") == version:
                    tried.add((r["v"], r["s"], r["i"]))
    side = extrinsic.read_sidecars(run.p("ledger"), version)
    return pl["ok"] & np.isfinite(lnl) & np.array(
        [(version, int(s), int(i)) not in side and (version, int(s), int(i)) not in tried
         for s, i in zip(pl["stream"], pl["index"])], dtype=bool)


# Directories a final stage copies from its certified run; the rest it starts empty.
FINAL_COPIED = ("artifacts", "plans", "leases", "ledger")
# Settings a final stage may change: how far and in what steps the frozen round grows.  The rest
# are the certified run's: they made the copied rows and plans (seed, n_streams, n_max_samples),
# shift the reported ln Z (lnl_offset), or are the checks the certificate rests on.
FINAL_SETTINGS = ("max_frozen_per_stream", "min_extension", "extension_margin", "extension_factor")


def make_final(parent, child, target_n_eff, overrides=None, engine_update=None):
    """Start a final stage of the certified run `parent` in the new directory `child`.

    The child is a copy of the parent's proposals, plans, leases and rows, at the parent's
    frozen version, with a larger target (`target_n_eff`), `extrinsic_required` set, and
    `final_of` naming the parent and the hash of its certificate.  Its HEAD is the parent's,
    set back to FROZEN, so the next tick leases the extrinsic draws the parent's frozen rows lack
    and then extends the same frozen round until the stop rule holds at the new target.  The
    parent is not changed, so its certificate stays verifiable.  `max_frozen_per_stream` is
    raised to twice the draws the parent's efficiency forecasts, unless `overrides` sets it;
    `overrides` may hold the keys of FINAL_SETTINGS only.  The stage certifies only with its
    extrinsic posterior table.
    `engine_update` is merged into the copied engine.json, whose run-directory paths are
    rewritten to the child's.  Returns the child's configuration."""
    parent, child = os.path.abspath(parent), os.path.abspath(child)
    prun = Run(parent)
    head = prun.head() or {}
    cert_path = prun.p("certificate.json")
    if head.get("state") != "DONE" or not os.path.exists(cert_path):
        raise SystemExit("rift-run final: %s is not a finished run with a certificate (state %s)"
                         % (parent, head.get("state")))
    cert = json.load(open(cert_path))
    if not cert.get("certified"):
        raise SystemExit("rift-run final: the certificate of %s is not certified" % parent)
    if os.path.exists(os.path.join(child, "config.json")):
        raise FileExistsError("config.json exists in %s" % child)
    cfg = dict(prun.cfg)
    n_eff, per = float(cert["estimate"]["n_eff"]), int(cert["per_stream"])
    if target_n_eff <= n_eff:
        raise SystemExit("rift-run final: target n_eff %g is not above the certified %g" % (target_n_eff, n_eff))
    cfg.update(target_n_eff=float(target_n_eff),
               max_frozen_per_stream=max(int(cfg["max_frozen_per_stream"]),
                                         int(np.ceil(2.0 * per * target_n_eff / max(n_eff, 1.0)))))
    fixed = sorted(set(overrides or {}) - set(FINAL_SETTINGS))
    if fixed:
        raise SystemExit("rift-run final: --set %s: a final stage keeps the certified run's settings and reuses its "
                         "rows; it may set only %s" % (", ".join(fixed), ", ".join(FINAL_SETTINGS)))
    cfg.update({k: type(DEFAULTS[k])(v) for k, v in (overrides or {}).items()})
    if cfg["min_extension"] < 1 or cfg["max_frozen_per_stream"] < per:
        raise SystemExit("rift-run final: min_extension must be at least 1 and max_frozen_per_stream at least the "
                         "certified round's %d" % per)
    shards = sorted(os.path.basename(f) for f in glob.glob(prun.p("ledger", "shard-*.jsonl")))
    cfg.update(extrinsic_required=True,
               final_of=dict(run=parent, certificate_sha256=sha256_file(cert_path), version=int(cert["version"]),
                             per_stream=per, n_eff=n_eff, shards=shards))
    import shutil
    os.makedirs(child, exist_ok=True)
    for d in FINAL_COPIED:
        if os.path.isdir(prun.p(d)):
            shutil.copytree(prun.p(d), os.path.join(child, d), dirs_exist_ok=False)
    engine = json.load(open(prun.p("engine.json")))
    for k in ("command", "resident_command", "cleanup"):
        if isinstance(engine.get(k), str):
            engine[k] = engine[k].replace(parent, child)
    engine.update(engine_update or {})
    write_atomic(os.path.join(child, "engine.json"), json.dumps(engine, indent=1, sort_keys=True))
    if engine.get("cleanup"):
        os.makedirs(os.path.dirname(engine["cleanup"]), exist_ok=True)
    write_atomic(os.path.join(child, "HEAD.json"),
                 canonical(dict({k: v for k, v in head.items() if k != "reason"}, state="FROZEN")))
    # config.json last: it marks the directory as a started run
    write_atomic(os.path.join(child, "config.json"), json.dumps(cfg, indent=1, sort_keys=True))
    write_atomic(os.path.join(child, "config.sha256"), sha256_file(os.path.join(child, "config.json")) + "\n")
    return cfg


def certificate(run, hist, rows, stat):
    """The certificate of the frozen round `hist[-1]` and the text of its two tables, from the
    directory's files alone.  `tick` writes them; `verify` builds them again and compares."""
    cfg, cur, v = run.cfg, hist[-1], len(hist)
    per_stream = int(len(cur["plan"]["ok"]) // cfg["n_streams"])
    res = estimator.frozen_estimate(cfg, cur["plan"], cur["lnl"])
    engine_file = run.p("engine.json")
    res.update(format=CERT_FORMAT, certified_on=cpu_model(), version=v, per_stream=per_stream,
               draws=int(len(cur["plan"]["ok"])), ledger=stat,
               open_indices=int((cur["plan"]["ok"] & np.isnan(cur["lnl"])).sum()),
               proposals=[os.path.basename(f) for f in sorted(glob.glob(run.p("artifacts", "proposal-v??-*.json")))],
               plans={os.path.basename(f): sha256_file(f) for f in run.plan_files(v)[0]},
               fits=[h["fit"] for h in hist if h["fit"]], config=cfg,
               engine_sha256=sha256_file(engine_file) if os.path.exists(engine_file) else None,
               engine_history=engine_history(run.path),
               integrator=dict(n_max_samples=cfg["n_max_samples"], note=(
                   "each ln L is one Monte Carlo estimate at this sample count; ln Z and its "
                   "error do not include that estimate's bias")),
               reading=("ln Z lies within [-2 lnZ_err, +2 lnZ_err + 3 lnZ_tail] of lnZ.  lnZ_tail estimates the "
                        "evidence beyond the largest weight seen; with it the interval missed the truth in at most "
                        "4% of certified rounds in simulation, for weight tails up to index 0.6.  A failed row has "
                        "weight zero and lowers ln Z by an amount that depends on the weight it would have had.  "
                        "A collapsed row is one whose extrinsic integral the sampler reported as collapsed: its "
                        "ln L is a lower bound, and `collapsed` gives the share of the weight such rows carry.  "
                        "`engine_history` with more than one entry means the engine file changed during the run "
                        "and a start accepted the change as giving the same likelihood."))
    tables = product_tables(run, cur, rows, v, res)
    # A final stage promises the joint extrinsic posterior: without that table it is not certified.
    res["certified"] = bool(res["stop"] and (not cfg.get("extrinsic_required") or extrinsic.EXTRINSIC_TABLE in tables))
    return res, tables


def _rows_of(rows, version, pl, sel):
    return [rows[(version, int(pl["stream"][j]), int(pl["index"][j]))] for j in sel]


def product_tables(run, cur, rows, version, res):
    """The frozen round as tables in the hyperpipeline grid format: every weighted row,
    and equal-weight draws from them.  Returns {file name: text}; counts, hashes and the
    collapsed rows' share of the weight go into `res`."""
    pl, lnl = cur["plan"], cur["lnl"]
    sel = np.flatnonzero(pl["ok"] & np.isfinite(lnl))
    res["collapsed"] = dict(rows=0, weight_share=0.0)
    if len(sel) == 0:
        res["products"] = dict(posterior_weighted=0, posterior_samples=0, sha256={})
        return {}
    ln_w = lnl[sel] + pl["ln_pq"][sel]
    mine = _rows_of(rows, version, pl, sel)
    sigma = np.array([r.get("sigma") or 0.0 for r in mine])
    table = np.column_stack([lnl[sel] + run.cfg["lnl_offset"], sigma, pl["grid"][sel]])
    head = run.cfg["grid_header"]

    def text(body, extra=""):
        return "\n".join(head[:-1] + [head[-1] + extra]) + "\n" + "".join(
            " ".join("%.18e" % v for v in row) + "\n" for row in body)

    w = np.exp(ln_w - ln_w.max())
    rng = np.random.default_rng([run.cfg["seed"], 909])
    n_out = max(1, int(res["estimate"]["n_eff"]))
    out = {"posterior_weighted.dat": text(np.column_stack([table, ln_w - ln_w.max()]), " ln_weight"),
           "posterior_samples.dat": text(table[rng.choice(len(sel), size=n_out, p=w / w.sum())])}
    collapsed = np.array([bool(r.get("collapsed")) for r in mine])
    res["collapsed"] = dict(rows=int(collapsed.sum()), weight_share=float(w[collapsed].sum() / w.sum()))
    extr = extrinsic_table(run, version, pl, sel, ln_w, mine, n_out)
    if extr is not None:
        info, text = extr
        if text is not None:
            out[extrinsic.EXTRINSIC_TABLE] = text
    res["products"] = dict(posterior_weighted=int(len(sel)), posterior_samples=n_out,
                           sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in out.items()})
    if extr is not None:
        res["products"]["extrinsic"] = info
    return out


def _extrinsic_records(run, version, pl, sel, mine):
    """The sidecar lines of the rows `sel`, whose ledger lines are `mine`, and their counts.
    `info["error"]` says why they give no table: an OK row with no sidecar line, a line whose ln L
    is not its row's, a line whose draws failed, or a distance draw off the lookup table."""
    by_key = extrinsic.read_sidecars(run.p("ledger"), version)
    recs = [by_key.get((version, int(pl["stream"][j]), int(pl["index"][j]))) for j in sel]
    bad = dict(missing=sum(r is None for r in recs),
               lnL_mismatch=sum(r is not None and r.get("lnL") != m.get("lnL") for r, m in zip(recs, mine)),
               failed=sum(r is not None and "error" in r for r in recs))
    checks = [float(r["dist_check"]) for r in recs if r is not None and "dist_check" in r]
    info = dict(rows=len(recs), dist_check_max=max(checks) if checks else None, **bad)
    if not recs or any(bad.values()) or (checks and max(checks) > extrinsic.DIST_CHECK_MAX):
        info["error"] = ("extrinsic draws incomplete or inconsistent with the rows; %s not written"
                         % extrinsic.EXTRINSIC_TABLE)
    return recs, info


def extrinsic_table(run, version, pl, sel, ln_w, mine, n_out):
    """The frozen round's joint samples with extrinsic parameters (RIFT/ledger/extrinsic.py), or
    None when no row has a sidecar line and the run is not a final stage.  Returns (info, text):
    text is None when the rows' draws give no table (_extrinsic_records).  Only a final stage's
    certificate depends on it."""
    recs, info = _extrinsic_records(run, version, pl, sel, mine)
    if info["missing"] == len(recs) and not run.cfg.get("extrinsic_required"):
        return None
    if "error" in info:
        return info, None
    k = min(len(r["ra"]) for r in recs)
    n = int(k * n_out)
    rng = np.random.default_rng([run.cfg["seed"], 910])
    text, pick, _ = extrinsic.posterior_table(pl["grid"][sel], recs, ln_w, n, rng, float(recs[0]["tref"]), float(n_out))
    info.update(draws_per_row=k, samples=n, distinct_rows=int(len(set(pick.tolist()))))
    return info, text


def status(run):
    arts, head = run.artifacts(), run.head()
    rows, stat = run.ledger()
    out = dict(head=head, versions=len(arts), ledger=stat, fits=[a["fit"] for a in arts if a["fit"]])
    by_v = {}
    for (v, _, _), _r in rows.items():
        by_v[v] = by_v.get(v, 0) + 1
    out["rows_by_version"] = by_v
    if os.path.exists(run.p("certificate.json")):
        c = json.load(open(run.p("certificate.json")))
        out["certificate"] = dict(estimate=c["estimate"], checks=c["checks"], group_chi2=c["group_chi2"],
                                  certified=c["certified"])
    return out


def _held_in(old, new):
    """Every value `old` holds is the one `new` holds; fixed texts are not compared."""
    if isinstance(old, dict) and isinstance(new, dict):
        return all(k in CERT_TEXTS or (k in new and _held_in(v, new[k])) for k, v in old.items())
    return canonical(old) == canonical(new)


def _apart_from_floats(a, b):
    """(a and b agree in everything but the values of their floating-point numbers, the largest
    relative difference between two such numbers).  A nan or an infinity against any other
    value is a disagreement, with a difference of inf."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False, 0.0
        parts = [_apart_from_floats(a[k], b[k]) for k in a]
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, 0.0
        parts = [_apart_from_floats(x, y) for x, y in zip(a, b)]
    elif isinstance(a, float) and isinstance(b, float):
        if a == b or (a != a and b != b):
            return True, 0.0
        if not (np.isfinite(a) and np.isfinite(b)):
            return False, float("inf")
        return True, abs(a - b) / max(abs(a), abs(b))
    else:
        return canonical(a) == canonical(b), 0.0
    return all(p[0] for p in parts), max([p[1] for p in parts] + [0.0])


def _cut_to(new, old):
    """`new` with only the fields `old` has, and no fixed texts: a certificate of an older format
    compared with one made now."""
    if isinstance(old, dict) and isinstance(new, dict):
        return {k: _cut_to(new[k], v) for k, v in old.items() if k in new and k not in CERT_TEXTS}
    return new


def _has_float(a):
    return isinstance(a, float) or any(_has_float(v) for v in (a.values() if isinstance(a, dict) else a
                                                                 if isinstance(a, list) else ()))


def verify(run):
    """Refit each proposal from the ledger and the recorded plans; compare with the
    published artifact.  A fit that names another CPU model than this host's (`fitted_on`)
    is not refitted and is listed as not compared; one that names none is compared.  Every
    artifact must be the file its name says: the name holds the hash of its content.
    Also build the certificate and its two tables again from the same
    files, and compare every field and both tables with what the directory holds.  A
    certificate of another format is compared on the fields it holds, texts apart, and the
    fields it lacks are listed.  A finished run without a certificate does not verify.

    A certificate that names another CPU model than this host's (`certified_on`) is not
    compared bit for bit (`exact` is False).  Counts, flags, names and hashes of plans are
    compared as on any host.  So is the table of weighted rows, whose numbers are recorded
    ones and their sums and differences.  The floating-point numbers of the certificate are
    not compared: the fields that hold them are listed, with the largest relative difference
    found.  The table of posterior samples is a draw made with such numbers; here the file
    must be the one whose hash the certificate records.  This holds for every format that names
    a model (3 on); an older one is cut to the fields it holds first.

    `verify_fits` and `verify_certificate` are the two parts; `verify_status` is the exit
    status of `rift-run verify`."""
    inputs = _verify_inputs(run)
    return dict(fits=verify_fits(run, inputs), certificate=verify_certificate(run, inputs), verified_on=inputs[4])


def _verify_inputs(run):
    arts, (rows, stat) = run.artifacts(), run.ledger()
    return arts, rows, stat, load_history(run, arts, rows), cpu_model()


def verify_fits(run, inputs=None):
    """The fits part of `verify`: one entry per fitted proposal."""
    arts, rows, stat, hist, here = inputs or _verify_inputs(run)
    fits = []
    files = sorted(glob.glob(run.p("artifacts", "proposal-v??-*.json")))
    for n in range(1, len(arts)):
        made = arts[n]["fit"].get("fitted_on")
        named = os.path.basename(files[n])[len("proposal-v00-"):-len(".json")] == sha256_file(files[n])[:16]
        if made is not None and made != here:
            fits.append(dict(version=n + 1, compared=False, same_bytes=None, fitted_on=made, name_is_hash=named))
            continue
        prop, info = fit_next(run, hist[:n])
        info["frozen"] = bool(adapt.frozen([h["fit"] for h in hist[:n] if h["fit"]] + [info]))
        if made is not None:
            info["fitted_on"] = made
        text = canonical(dict(version=n + 1, kind=arts[n]["kind"], proposal=prop.to_json(), fit=info))
        fits.append(dict(version=n + 1, compared=True, same_bytes=canonical(arts[n]) == text, fitted_on=made,
                         name_is_hash=named))
    return fits


def verify_certificate(run, inputs=None):
    """The certificate part of `verify`; None when there is no certificate and the run is not
    finished.  It refits nothing."""
    arts, rows, stat, hist, here = inputs or _verify_inputs(run)
    out = dict(certificate=None)
    if os.path.exists(run.p("certificate.json")):
        cert = json.load(open(run.p("certificate.json")))
        res, tables = certificate(run, hist, rows, stat)
        res = json.loads(canonical(res))
        made, exact, apart, drawn = cert.get("certified_on"), True, 0.0, DRAWN_TABLES
        fmt = cert.get("format", 1)
        if fmt >= 3 and made is not None and made != here:          # format 3 named the CPU model first
            exact, mine, theirs = False, dict(res, certified_on=made), json.loads(canonical(cert))
            if fmt != CERT_FORMAT:                                  # fields added since are not compared
                mine, theirs = _cut_to(dict(mine, format=fmt), theirs), _cut_to(theirs, theirs)
            for c in (mine, theirs):
                for name in drawn:
                    (c.get("products") or {}).get("sha256", {}).pop(name, None)
                (c.get("products") or {}).pop("extrinsic", None)
            parts = {k: _apart_from_floats(mine.get(k), theirs.get(k)) for k in set(mine) | set(theirs)}
            differs = sorted(k for k, (same, _) in parts.items() if not same)
            skipped = sorted(k for k in parts if _has_float(mine.get(k)) or _has_float(theirs.get(k))) + [
                name for name in drawn if name in tables]
            if fmt != CERT_FORMAT:
                skipped += sorted((set(res) - set(cert)) | (set(cert) & set(CERT_TEXTS)))
            apart = max(d for _, d in parts.values())
        elif fmt == CERT_FORMAT:
            differs = sorted(k for k in set(res) | set(cert) if canonical(res.get(k)) != canonical(cert.get(k)))
            skipped = []
        else:
            differs = sorted(k for k in cert if k not in CERT_TEXTS + ("format",)
                             and not (k in res and _held_in(cert[k], res[k])))
            skipped = sorted((set(res) - set(cert)) | (set(cert) & set(CERT_TEXTS)))
        out["certificate"] = dict(
            same_result=not differs, differs=differs, format=cert.get("format", 1), not_compared=skipped,
            certified_on=made, exact=exact, largest_float_difference=apart,
            lnZ_difference=res["estimate"]["lnZ"] - cert["estimate"]["lnZ"],
            n_eff_difference=res["estimate"]["n_eff"] - cert["estimate"]["n_eff"],
            plans_match={os.path.basename(f): sha256_file(f) == cert["plans"].get(os.path.basename(f))
                         for f in run.plan_files(len(arts))[0]},
            tables_match={name: os.path.exists(run.p(name))
                          and sha256_file(run.p(name)) == (
                              hashlib.sha256(text.encode()).hexdigest() if exact or name not in drawn
                              else (cert.get("products") or {}).get("sha256", {}).get(name))
                          for name, text in tables.items()})
        if off_noloop(run.head()):                # the certificate was written before the lines were found
            out["certificate"].update(same_result=False, differs=differs + ["HEAD.json: " + OFF_REASON])
    elif (run.head() or {}).get("state") == "DONE":
        out["certificate"] = dict(same_result=False, differs=["certificate.json is missing"], plans_match={},
                                  tables_match={}, exact=True)
    return out["certificate"]


def verify_status(out):
    """Exit status of `rift-run verify` for the output of `verify`: 1 when anything differs,
    2 when nothing differs and a fit or the certificate was not compared bit for bit, else 0."""
    cert = out["certificate"] or dict(same_result=True, plans_match={}, tables_match={}, exact=True)
    same = (all(f["name_is_hash"] and (f["same_bytes"] or not f["compared"]) for f in out["fits"])
            and cert["same_result"] and all(cert["plans_match"].values()) and all(cert["tables_match"].values()))
    return 1 if not same else 0 if cert["exact"] and all(f["compared"] for f in out["fits"]) else 2


def replay_lease(run, n):
    """A lease that repeats n ledger keys: the key in flight at each recorded engine kill,
    the last row kept before it, and a seeded random choice of the rest.  Rows go to replay/."""
    arts, (rows, _) = run.artifacts(), run.ledger()
    hist = load_history(run, arts, rows)
    want = []
    chaos = run.p("ctl", "chaos.jsonl")
    for rec in (json.loads(x) for x in open(chaos)) if os.path.exists(chaos) else []:
        if rec["kill"] != "engine":
            continue
        v = int(rec["lease"].split("-")[1][1:])
        if rec["in_flight"]:
            want.append((v,) + tuple(rec["in_flight"]))
        shard = run.p("ledger", "shard-%s.jsonl" % rec["lease"][6:])
        kept = [json.loads(x) for x in open(shard).read().split("\n")[:-1]] if os.path.exists(shard) else []
        if kept:
            want.append((v, kept[-1]["s"], kept[-1]["i"]))
    ok = sorted(k for k, r in rows.items() if r["status"] == "OK")
    rng = np.random.default_rng([run.cfg["seed"], 404])
    for j in rng.permutation(len(ok)):
        if len(want) >= n:
            break
        if ok[j] not in want:
            want.append(ok[j])
    want = [k for k in dict.fromkeys(want) if k in rows and rows[k]["status"] == "OK"]
    grid = []
    for v, s, i in want:
        pl = hist[v - 1]["plan"]
        grid.append(pl["grid"][int(np.flatnonzero((pl["stream"] == s) & (pl["index"] == i))[0])])
    os.makedirs(run.p("replay"), exist_ok=True)
    write_atomic(run.p("replay", "lease.dat"), run.lease_text(grid))
    write_atomic(run.p("replay", "lease.json"), canonical(dict(
        version=0, seed=run.cfg["seed"], n_max_samples=run.cfg["n_max_samples"],
        keys=[[s, i] for _, s, i in want], versions=[v for v, _, _ in want])))
    return dict(lease=run.p("replay", "lease.dat"), keys=run.p("replay", "lease.json"),
                shard=run.p("replay", "rows.jsonl"), n=len(want), version=0)


def replay_check(run):
    rows = run.ledger()[0]
    again = [json.loads(x) for x in open(run.p("replay", "rows.jsonl")) if x.strip()]
    fields = ("status", "lnL", "sigma", "ntotal", "point", "key_seed", "collapsed")
    same = [all(rows[(r["v"], r["s"], r["i"])].get(f) == r.get(f) for f in fields) for r in again]
    diff = [abs(rows[(r["v"], r["s"], r["i"])]["lnL"] - r["lnL"]) for r in again if r["lnL"] is not None]
    out = dict(keys=len(again), identical=int(sum(same)), largest_difference=float(max(diff)) if diff else None,
               versions=sorted(set(r["v"] for r in again)))
    write_atomic(run.p("replay", "result.json"), json.dumps(out, indent=1))
    return out


__all__ = ["DEFAULTS", "PARAMS", "Run", "init", "tick", "status", "verify", "verify_fits", "verify_certificate",
           "verify_status", "replay_lease", "replay_check", "from_grid"]
