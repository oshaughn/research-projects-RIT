"""Lightweight CPU-only fake resident backend matching test/ledger/fake_engine.py."""
from __future__ import annotations

import os
import threading
import time

import numpy as np

from ..proposal import ln_normal
from ..space import Box, from_grid
from .base import ResidentBackend, lease_rows_from_meta

MU = np.array([30.0, 0.25, 0.30, -0.30])
SD = np.array([1.0, 0.05, 0.06, 0.06])
RHO = 0.6
SIGMA = 0.10
COV = np.diag(SD ** 2)
COV[0, 2] = COV[2, 0] = RHO * SD[0] * SD[2]
BOX = dict(mc_range=[21.4, 42.0], eta_range=[0.0454, 0.25], chi_max=0.99)


def _truthy(val) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() not in ("", "0", "false", "no")


def _match_key(spec, key_str: str) -> bool:
    if not spec:
        return False
    tokens = [t.strip() for t in str(spec).split(",") if t.strip()]
    return "all" in tokens or key_str in tokens


class FakeBackend(ResidentBackend):
    """Deterministic known-answer Gaussian backend with fault-injection hooks."""

    def __init__(self) -> None:
        self._box: Box | None = None
        self._chol: np.ndarray | None = None
        self._meta: dict = {}
        self._lease_meta: dict = {}
        self._cancelled = threading.Event()
        self._off_noloop_emitted = False

    def _flag(self, meta_key: str, env_key: str, default=None):
        if meta_key in self._lease_meta and self._lease_meta[meta_key] is not None:
            return self._lease_meta[meta_key]
        if meta_key in self._meta and self._meta[meta_key] is not None:
            return self._meta[meta_key]
        val = os.environ.get(env_key)
        return default if val is None else val

    def _consume_once(self) -> bool:
        """Return True if a one-shot fault should fire now (or if no once-file is configured)."""
        path = self._flag("once_file", "LEDGER_FAKE_ONCE_FILE")
        if not path:
            return True
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        os.close(fd)
        return True

    def initialize(self, ile_args: list[str], meta: dict, gpu: str | None = None) -> dict:
        self._meta = dict(meta or {})
        self._lease_meta = {}
        box_cfg = self._meta.get("box") or BOX
        self._box = Box.from_json(box_cfg)
        self._chol = np.linalg.cholesky(COV)

        if _truthy(self._flag("broken", "LEDGER_FAKE_BROKEN")):
            os._exit(7)
        if _truthy(self._flag("fd_chatter", "LEDGER_FAKE_FD_CHATTER")):
            os.write(1, b"[fake-c-stdout] initialize\n")
            os.write(2, b"[fake-c-stderr] initialize\n")
        return {"backend": "fake", "gpu": gpu, "pid": os.getpid()}

    def prepare_lease(self, lease_meta: dict) -> None:
        self._lease_meta = dict(lease_meta or {})
        # Read the lease as the real backends do, so a lease-key or format drift fails here too.
        self._lease_rows, _ = lease_rows_from_meta(self._lease_meta)
        self._cancelled.clear()
        self._off_noloop_emitted = False
        if _truthy(self._flag("off_noloop", "LEDGER_FAKE_OFF_NOLOOP")):
            os.write(1, b" this is the old vectorized code path not the xpy path\n")
            self._off_noloop_emitted = True
        if _truthy(self._flag("fd_chatter", "LEDGER_FAKE_FD_CHATTER")):
            base = self._lease_meta.get("base", "lease")
            os.write(1, f"[fake-c-stdout] prepare_lease {base}\n".encode("utf-8"))
            os.write(2, f"[fake-c-stderr] prepare_lease {base}\n".encode("utf-8"))

    def notify_cancel(self) -> None:
        self._cancelled.set()

    def on_cancel(self) -> None:
        if _truthy(self._flag("hang_on_cancel", "LEDGER_FAKE_HANG_ON_CANCEL")):
            time.sleep(1e6)

    def integrate_point(
        self,
        point_row: list[float],
        key: tuple[int, int, int],
        key_seed: int,
        n_max_samples: int,
    ) -> dict:
        if self._box is None or self._chol is None:
            raise RuntimeError("FakeBackend.initialize must be called before integrate_point")
        v, s, i = int(key[0]), int(key[1]), int(key[2])
        key_str = f"{v}/{s}/{i}"
        t0 = time.monotonic()

        if _truthy(self._flag("fd_chatter", "LEDGER_FAKE_FD_CHATTER")):
            os.write(1, f"[fake-c-stdout] integrate {key_str}\n".encode("utf-8"))
            os.write(2, f"[fake-c-stderr] integrate {key_str}\n".encode("utf-8"))

        pause = float(self._flag("sleep", "LEDGER_FAKE_SLEEP", 0.0) or 0.0)
        hang_on_cancel = _truthy(self._flag("hang_on_cancel", "LEDGER_FAKE_HANG_ON_CANCEL"))
        if pause > 0.0:
            if hang_on_cancel:
                deadline = time.monotonic() + pause
                while time.monotonic() < deadline:
                    if self._cancelled.is_set():
                        time.sleep(1e6)
                    time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
            else:
                time.sleep(pause)

        if hang_on_cancel and self._cancelled.is_set():
            time.sleep(1e6)

        if _match_key(self._flag("hang_key", "LEDGER_FAKE_HANG"), key_str) and self._consume_once():
            time.sleep(1e6)

        if _match_key(self._flag("crash_key", "LEDGER_FAKE_CRASH_KEY"), key_str) and self._consume_once():
            os._exit(7)

        fail_frac = float(self._flag("fail_frac", "LEDGER_FAKE_FAIL", 0.0) or 0.0)
        pt = [float(x) for x in point_row]
        if fail_frac and np.random.default_rng([int(key_seed), 88]).random() < fail_frac:
            t_int = float(time.monotonic() - t0)
            return dict(
                status="FAILED",
                lnL=None,
                sigma=None,
                effsamp=None,
                ntotal=0,
                point=pt,
                t_pre=0.0,
                t_int=t_int,
                t_like=0.0,
                reason="fake failure",
            )

        a = from_grid(np.asarray([pt], dtype=float))[0]
        val = float((ln_normal(a, MU, self._chol) - self._box.ln_prior_A(a))[0])
        rng = np.random.default_rng(int(key_seed))
        z = float(rng.standard_normal())
        lnl = float(val + SIGMA * z - 0.5 * SIGMA ** 2)
        t_int = float(time.monotonic() - t0)
        row = dict(
            status="OK",
            lnL=lnl,
            sigma=float(SIGMA),
            effsamp=float(min(int(n_max_samples), 1.0 / (SIGMA ** 2))),
            ntotal=int(n_max_samples),
            point=pt,
            t_pre=0.0,
            t_int=t_int,
            t_like=t_int,
        )
        coll_frac = float(self._flag("collapsed_frac", "LEDGER_FAKE_COLLAPSED", 0.0) or 0.0)
        if coll_frac and np.random.default_rng([int(key_seed), 99]).random() < coll_frac:
            row["collapsed"] = True
            row["collapse_reason"] = "fake collapsed"
        k = int(self._flag("extrinsic", "LEDGER_FAKE_EXTRINSIC", 0) or 0)
        if k:                              # K draws with distance N(100 mc, 30), as in test/ledger/fake_engine.py
            r = np.random.default_rng([int(key_seed), 55])
            draws = dict(ra=r.uniform(0, 2 * np.pi, k), dec=r.uniform(-1, 1, k), tgeo=r.normal(0, 1e-3, k),
                         phiorb=r.uniform(0, 2 * np.pi, k), incl=r.uniform(0, np.pi, k), psi=r.uniform(0, np.pi, k),
                         dist=100.0 * float(a[0, 0]) + 30.0 * r.standard_normal(k), lnL_draw=np.full(k, lnl))
            row["extrinsic"] = dict(tref=1126259462.391, dist_check=0.0,
                                    **{name: [float(x) for x in x_k] for name, x_k in draws.items()})
        return row

    def close(self) -> None:
        return None
