"""Persistent and oneshot resident engine worker for RIFT ledger runs.

Persistent IPC mode:
    python -m RIFT.ledger.resident --run-dir DIR --backend NAME --ipc-r FD --ipc-w FD [--sky-proposal MODE] [--gpu GPU] [-- ILE_SCRIPT ILE_ARGS...]

Oneshot replay mode:
    python -m RIFT.ledger.resident --oneshot --run-dir DIR --backend NAME --lease LEASE.dat --keys LEASE.json --shard SHARD.jsonl --log LOG --n N [--sky-proposal MODE] [--gpu GPU] [-- ILE_SCRIPT ILE_ARGS...]
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np

from .backends import OPTIONAL_ENGINE_SETTINGS, assert_single_gpu_stack, engine_setting_keys, get_backend
from .backends.base import LEASE_PATH_KEY, read_lease
from .engine import check_ile_arguments, derive_key_seed
from .extrinsic import sidecar_path


def _allowed_gpu_stack(backend_name: str) -> str:
    low = (backend_name or "").lower()
    if low.startswith("cupy"):
        return "cupy"
    if low.startswith("jax"):
        return "jax"
    return "none"


def _flush_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            try:
                stream.flush()
            except Exception:
                pass


def _redirect_stdio(target_fd: int) -> None:
    _flush_stdio()
    os.dup2(target_fd, 1)
    os.dup2(target_fd, 2)
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:
                pass


def _open_log_fd(path: str) -> int:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)


def _write_ndjson(fd: int, payload: dict) -> None:
    data = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    view = memoryview(data)
    written = 0
    while written < len(data):
        written += os.write(fd, view[written:])


# Durability of a lease's files (RO, 2026-12-06).  Each shard line is written and flushed to
# the kernel when its row ends, so a reader on this node sees it at once and a killed worker
# loses no finished row.  fsync, which makes the lines survive the loss of the node, runs
# every SYNC_ROWS rows or SYNC_SECONDS seconds, and when the lease ends.  On CephFS at SPORC an
# fsync of the shard and of the in-flight file at each row cost 0.11 s of a 0.41 s row (job
# 22212520).  A node lost in mid-lease loses at most the rows since the last fsync: they are
# missing from the shard, and a later lease runs them again.
#
# The in-flight file is rewritten in place and never synced.  Its readers are on this node
# (the pilot's record of the lease, the idle watch), except a pilot that closes the lease of
# a lost pilot.  That close charges no strike; it only moves the key last (spool rule 14).
SYNC_ROWS = 32
SYNC_SECONDS = 10.0
_INFLIGHT_WIDTH = 80   # each record is padded to this width, so a rewrite never shortens the file


class _Inflight:
    """The key a worker is on, in SHARD.inflight, rewritten in place with one pwrite.  A reader
    never sees an empty file, and no fsync is made (see SYNC_ROWS)."""

    def __init__(self, path: str):
        self.path, self.fd = path, None

    def set(self, version: int, stream: int, index: int) -> None:
        text = json.dumps({"key": [int(version), int(stream), int(index)], "phase": "running"})
        data = text.ljust(_INFLIGHT_WIDTH).encode("utf-8")
        if self.fd is None:
            self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC, 0o644)
        os.pwrite(self.fd, data, 0)
        if len(data) > _INFLIGHT_WIDTH:          # a key wider than the pad: drop any old tail
            os.ftruncate(self.fd, len(data))

    def clear(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        _clear_inflight(self.path)


def _clear_inflight(path: str) -> None:
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _load_meta_and_args(run_dir: str, trailing: list[str], backend_name: str, sky_proposal: str):
    """Resolve ILE arguments and metadata from trailing CLI args or run_dir/engine.json."""
    eng_path = os.path.join(run_dir, "engine.json")
    cfg_path = os.path.join(run_dir, "config.json")
    eng_cfg = json.load(open(eng_path, encoding="utf-8")) if os.path.exists(eng_path) else {}
    cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}

    ile_script = None
    if trailing:
        if trailing[0].startswith("--"):
            ile_args = list(trailing)
        else:
            ile_script = trailing[0]
            ile_args = list(trailing[1:])
    else:
        ile_args = list(eng_cfg.get("ile_args", []))

    if ile_args and backend_name != "fake" and ile_script is not None:
        check_ile_arguments(ile_args, ile_script)

    if backend_name.startswith(("cupy", "jax")):
        # The worker takes every setting that changes the proposal or a row from the run's
        # engine record, never from code defaults or its environment.
        missing = [k for k in engine_setting_keys(backend_name)
                   if eng_cfg.get(k) is None and k not in OPTIONAL_ENGINE_SETTINGS]
        if missing:
            raise RuntimeError(f"{eng_path} lacks the engine settings {missing} of backend {backend_name!r}; "
                               f"bin/rift-run writes them at a run's first start (fail-closed)")
    meta = dict(eng_cfg)
    meta["run_dir"] = os.path.abspath(run_dir)
    meta["sky_proposal"] = sky_proposal
    if "box" in cfg and "box" not in meta:
        meta["box"] = cfg["box"]
    if cfg and "config" not in meta:
        meta["config"] = cfg
    if ile_script is not None:
        meta["ile_script"] = ile_script
    return ile_args, meta


def execute_lease(
    backend,
    lease_path: str,
    keys_path: str,
    shard_path: str,
    cancel_event: threading.Event | None = None,
    base: str | None = None,
) -> tuple[int, bool]:
    """Execute every point in a lease.  Each row's line is flushed when the row ends and
    synced every SYNC_ROWS rows or SYNC_SECONDS seconds and at the end; the in-flight file
    names the key being worked on."""
    meta = json.load(open(keys_path, encoding="utf-8"))
    keys = meta["keys"]
    versions = meta.get("versions") or [meta["version"]] * len(keys)
    grid = read_lease(lease_path)[1] if keys else np.zeros((0, 8))
    if len(grid) != len(keys):
        raise RuntimeError(f"lease row count mismatch: grid={len(grid)} keys={len(keys)}")

    shard_dir = os.path.dirname(os.path.abspath(shard_path))
    if shard_dir:
        os.makedirs(shard_dir, exist_ok=True)
    inflight_path = shard_path + ".inflight"
    lease_base = base or os.path.basename(lease_path)[:-4]
    backend.prepare_lease(dict(meta, base=lease_base, keys=keys_path, shard=shard_path, n=len(keys),
                               **{LEASE_PATH_KEY: lease_path}))

    rows_written = 0
    preempted = False
    t_last = time.monotonic()
    flight = _Inflight(inflight_path)
    synced_rows, t_sync = 0, t_last

    out = open(shard_path, "a", encoding="utf-8")
    extr_out = None        # the extrinsic sidecar, opened at the first row that has draws
    try:
        for lease_row, ((s, i), ver, g) in enumerate(zip(keys, versions, grid)):
            if cancel_event is not None and cancel_event.is_set():
                preempted = True
                break
            v, s, i = int(ver), int(s), int(i)
            flight.set(v, s, i)
            t_pre = float(time.monotonic() - t_last)
            key_seed = derive_key_seed(meta["seed"], v, s, i)
            point_row = [float(x) for x in g]
            res = backend.integrate_point(point_row, (v, s, i), key_seed, int(meta["n_max_samples"]))

            if cancel_event is not None and cancel_event.is_set():
                # A cancel that came during the row leaves its key with no row, as when M1 kills
                # the engine of a closed lease, and a later lease runs it.  A backend that saw the
                # cancel returns a failed row, which would be final for the key.
                preempted = True
                break
            status = str(res.get("status", "OK"))
            lnl = res.get("lnL")
            sigma = res.get("sigma")
            effsamp = res.get("effsamp")
            ntotal = int(res.get("ntotal", 0) or 0)
            pt = [float(x) for x in res.get("point", point_row)]
            row = dict(
                v=v,
                s=s,
                i=i,
                lease_row=int(lease_row),
                status=status,
                lnL=None,
                sigma=None,
                effsamp=None,
                ntotal=ntotal,
                key_seed=int(key_seed),
                point=pt,
                t_pre=float(res.get("t_pre", t_pre)),
                t_int=float(res.get("t_int", 0.0)),
                t_like=float(res.get("t_like", 0.0)),
            )
            if res.get("sky") is not None:
                row["sky"] = str(res["sky"])      # the sky proposal the row divided by (its file's sha256, 16 digits)
            if "target_ref" in res and res.get("target_ref") is not None:
                row["target_ref"] = float(res["target_ref"])   # the depth rule's reference ln L
            try:
                finite = lnl is not None and bool(np.isfinite(float(lnl)))
            except (TypeError, ValueError):
                finite = False
            if status == "OK" and finite:
                row["lnL"] = float(lnl)
                row["sigma"] = None if sigma is None else float(sigma)
                row["effsamp"] = None if effsamp is None else float(effsamp)
                if res.get("collapsed"):
                    row["collapsed"] = True
                    row["collapse_reason"] = str(res.get("collapse_reason", ""))[:200]
            else:
                row["status"] = "FAILED" if status == "OK" else status
                if res.get("reason") or res.get("error"):     # backends put their failure text under "error"
                    row["reason"] = str(res.get("reason") or res.get("error"))[:200]
                elif status == "OK":
                    row["reason"] = "backend returned non-finite lnL"

            if res.get("extrinsic") is not None and row["status"] == "OK":
                # The row's extrinsic draws go first, so a row in the shard has its line here.
                if extr_out is None:
                    extr_out = open(sidecar_path(shard_path), "a", encoding="utf-8")
                extr_out.write(json.dumps(dict(v=v, s=s, i=i, lnL=row["lnL"], **res["extrinsic"])) + "\n")
                extr_out.flush()
            out.write(json.dumps(row) + "\n")
            out.flush()                    # in the kernel now: a killed worker keeps this row
            rows_written += 1
            now = time.monotonic()
            if rows_written - synced_rows >= SYNC_ROWS or now - t_sync >= SYNC_SECONDS:
                if extr_out is not None:
                    os.fsync(extr_out.fileno())
                os.fsync(out.fileno())
                synced_rows, now = rows_written, time.monotonic()
                t_sync = now
            t_last = now
    finally:
        # The lease's lines are synced however it ends.  After an exception the in-flight
        # file stays, as before, for the pilot's record of the lease.
        try:
            if extr_out is not None:
                extr_out.flush()
                os.fsync(extr_out.fileno())
                extr_out.close()
            out.flush()
            os.fsync(out.fileno())
        finally:
            out.close()
            if flight.fd is not None:
                os.close(flight.fd)
                flight.fd = None

    flight.clear()
    if cancel_event is not None and cancel_event.is_set():
        preempted = True
        backend.on_cancel()
    return rows_written, preempted


def _parse_args(argv: list[str]):
    if "--" in argv:
        idx = argv.index("--")
        own, trailing = argv[:idx], argv[idx + 1:]
    else:
        own, trailing = argv, []
    ap = argparse.ArgumentParser(prog="python -m RIFT.ledger.resident")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--sky-proposal", default="network-2d", choices=["network-2d", "none"])
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--oneshot", action="store_true")
    ap.add_argument("--ipc-r", type=int)
    ap.add_argument("--ipc-w", type=int)
    ap.add_argument("--lease")
    ap.add_argument("--keys")
    ap.add_argument("--shard")
    ap.add_argument("--log")
    ap.add_argument("--n", type=int)
    opts = ap.parse_args(own)
    if opts.oneshot:
        if not (opts.lease and opts.keys and opts.shard):
            ap.error("--oneshot requires --lease, --keys, and --shard")
    else:
        if opts.ipc_r is None or opts.ipc_w is None:
            ap.error("persistent IPC mode requires --ipc-r and --ipc-w")
    return opts, trailing


def _ensure_high_fd(fd: int) -> int:
    if fd >= 3:
        return fd
    new_fd = os.dup(fd)
    while new_fd < 3:
        tmp = os.dup(new_fd)
        os.close(new_fd)
        new_fd = tmp
    os.close(fd)
    return new_fd


def _run_persistent(opts, trailing: list[str]) -> int:
    ipc_r = _ensure_high_fd(int(opts.ipc_r))
    ipc_w = _ensure_high_fd(int(opts.ipc_w))
    os.set_inheritable(ipc_r, False)
    os.set_inheritable(ipc_w, False)

    run_dir = os.path.abspath(opts.run_dir)
    idle_log = os.path.join(run_dir, "logs", f"worker-{os.getpid()}.log")
    idle_fd = _open_log_fd(idle_log)
    os.set_inheritable(idle_fd, False)
    _redirect_stdio(idle_fd)

    ile_args, meta = _load_meta_and_args(run_dir, trailing, opts.backend, opts.sky_proposal)
    assert_single_gpu_stack(_allowed_gpu_stack(opts.backend))
    backend = get_backend(opts.backend)
    init_info = backend.initialize(ile_args, meta, gpu=opts.gpu)
    _flush_stdio()

    cmd_queue: queue.Queue[dict] = queue.Queue()
    cancel_event = threading.Event()
    shutdown_event = threading.Event()
    state_lock = threading.Lock()
    state = {"active_base": None, "cancelled_bases": set()}

    def reader_loop() -> None:
        buf = b""
        while True:
            try:
                chunk = os.read(ipc_r, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                with state_lock:
                    shutdown_event.set()
                    cancel_event.set()
                backend.notify_cancel()
                cmd_queue.put({"op": "shutdown"})
                return
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                op = msg.get("op")
                if op == "cancel":
                    target_base = msg.get("base")
                    trigger = False
                    with state_lock:
                        if target_base is None:
                            if state["active_base"] is not None:
                                cancel_event.set()
                                trigger = True
                        else:
                            state["cancelled_bases"].add(target_base)
                            if state["active_base"] == target_base:
                                cancel_event.set()
                                trigger = True
                    if trigger:
                        backend.notify_cancel()
                elif op == "shutdown":
                    with state_lock:
                        shutdown_event.set()
                        if state["active_base"] is not None:
                            cancel_event.set()
                            backend.notify_cancel()
                    cmd_queue.put(msg)
                else:
                    cmd_queue.put(msg)

    reader = threading.Thread(target=reader_loop, daemon=True)
    reader.start()
    _write_ndjson(ipc_w, {"op": "ready", "pid": os.getpid(), "backend": opts.backend, "info": init_info})

    try:
        while True:
            msg = cmd_queue.get()
            op = msg.get("op")
            if op == "shutdown":
                break
            if op != "run_lease":
                continue

            base = msg["base"]
            log_path = msg["log"]
            with state_lock:
                state["active_base"] = base
                if base in state["cancelled_bases"] or shutdown_event.is_set():
                    cancel_event.set()
                    backend.notify_cancel()
                else:
                    cancel_event.clear()

            lease_fd = _open_log_fd(log_path)
            _redirect_stdio(lease_fd)
            os.close(lease_fd)
            try:
                print(
                    f"[ledger resident] pid={os.getpid()} backend={opts.backend} "
                    f"lease={base} n={msg.get('n')}",
                    flush=True,
                )
                rows_written, preempted = execute_lease(
                    backend,
                    msg["lease"],
                    msg["keys"],
                    msg["shard"],
                    cancel_event=cancel_event,
                    base=base,
                )
            finally:
                _flush_stdio()
                _redirect_stdio(idle_fd)
                with state_lock:
                    state["cancelled_bases"].discard(base)
                    state["active_base"] = None
                    cancel_event.clear()

            _write_ndjson(
                ipc_w,
                {
                    "op": "lease_done",
                    "base": base,
                    "status": 0,
                    "rows": int(rows_written),
                    "preempted": bool(preempted),
                },
            )
    finally:
        try:
            backend.close()
        finally:
            _flush_stdio()
            try:
                _write_ndjson(ipc_w, {"op": "bye", "pid": os.getpid()})
            except OSError:
                pass
            for fd in (ipc_r, ipc_w, idle_fd):
                try:
                    os.close(fd)
                except OSError:
                    pass
    return 0


def _run_oneshot(opts, trailing: list[str]) -> int:
    run_dir = os.path.abspath(opts.run_dir)
    if opts.log:
        log_fd = _open_log_fd(opts.log)
        _redirect_stdio(log_fd)
        os.close(log_fd)
    ile_args, meta = _load_meta_and_args(run_dir, trailing, opts.backend, opts.sky_proposal)
    assert_single_gpu_stack(_allowed_gpu_stack(opts.backend))
    backend = get_backend(opts.backend)
    backend.initialize(ile_args, meta, gpu=opts.gpu)
    try:
        base = os.path.basename(opts.lease)[:-4] if opts.lease.endswith(".dat") else os.path.basename(opts.lease)
        print(f"[ledger resident oneshot] pid={os.getpid()} backend={opts.backend} lease={base}", flush=True)
        execute_lease(backend, opts.lease, opts.keys, opts.shard, cancel_event=None, base=base)
    finally:
        backend.close()
        _flush_stdio()
    return 0


def main(argv: list[str] | None = None) -> int:
    opts, trailing = _parse_args(list(sys.argv[1:] if argv is None else argv))
    if opts.oneshot:
        return _run_oneshot(opts, trailing)
    return _run_persistent(opts, trailing)


if __name__ == "__main__":
    sys.exit(main())
