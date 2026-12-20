"""Abstract interface and GPU-stack guard for resident ledger backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
import sys
import threading
import warnings

import numpy as np

# Key of ``prepare_lease``'s argument that holds the lease grid file path.  resident.py
# sets it; every backend reads the rows from that file with :func:`read_lease`.
LEASE_PATH_KEY = "lease"
# Columns of a lease line before the 8 grid coordinates (controller.Run.lease_text
# writes "0.0 0.0 m1 m2 a1x a1y a1z a2x a2y a2z").
LEASE_LEADING_COLUMNS = 2


def read_lease(path: str) -> tuple[list[str], np.ndarray]:
    """Read a lease file in the format ``controller.Run.lease_text`` writes.

    Returns ``(header_lines, grid)``: the ``#`` lines, and the grid coordinates of each
    row (the columns after the leading two), shape ``(n_rows, 8)``.
    """
    header: list[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("#"):
                header.append(s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # header-only lease: no rows
        raw = np.loadtxt(path, comments="#", ndmin=2)
    if raw.size == 0:
        n_cols = len(header[-1].split()[1:]) - LEASE_LEADING_COLUMNS if header else 8
        return header, np.zeros((0, max(n_cols, 8)))
    return header, raw[:, LEASE_LEADING_COLUMNS:]


def lease_rows_from_meta(lease_meta: dict) -> tuple[list[tuple[float, ...]], list[str]]:
    """Rows (8- or 10-tuples, the backends' row keys) and header lines of the lease named by
    ``lease_meta[LEASE_PATH_KEY]``.  Raises ``ValueError`` if the key is missing."""
    path = (lease_meta or {}).get(LEASE_PATH_KEY)
    if not path:
        raise ValueError(f"prepare_lease needs the lease file path under key {LEASE_PATH_KEY!r}")
    header, grid = read_lease(str(path))
    return [tuple(float(x) for x in g) for g in grid], header

# Top-level import names that make up each GPU stack.
GPU_STACK_ROOTS = {
    "cupy": ("cupy", "cupyx", "cupy_backends"),
    "jax": ("jax", "jaxlib"),
}


def _forbidden_stacks(allowed: str) -> tuple[str, ...]:
    norm = (allowed or "none").lower()
    if norm in ("none", "cpu", "fake"):
        return ("cupy", "jax")
    if norm == "cupy":
        return ("jax",)
    if norm == "jax":
        return ("cupy",)
    raise ValueError(f"Unknown GPU stack {allowed!r}; expected 'cupy', 'jax', or 'none'")


def assert_single_gpu_stack(allowed: str) -> None:
    """Enforce mutual exclusion between ``cupy`` and ``jax`` in this process.

    ``allowed`` names the GPU stack permitted in this process (``"cupy"``,
    ``"jax"``, or ``"none"`` / ``"cpu"``).  Raises ``RuntimeError`` if a
    disallowed stack is already loaded in ``sys.modules``, or if
    :func:`block_gpu_stacks` already blocked the stack ``allowed`` names.
    Raises ``ValueError`` for unrecognized stack names.
    """
    forbidden = _forbidden_stacks(allowed)
    present = [
        stack for stack in forbidden
        if any(
            mod is not None and name.partition(".")[0] in GPU_STACK_ROOTS[stack]
            for name, mod in list(sys.modules.items())
        )
    ]
    if present:
        raise RuntimeError(
            f"GPU stack conflict: allowed={allowed!r} forbids {', '.join(present)} in sys.modules"
        )
    blocker = _BLOCKER
    norm = (allowed or "none").lower()
    if blocker is not None and norm in GPU_STACK_ROOTS and norm in blocker.stacks:
        raise RuntimeError(
            f"GPU stack conflict: allowed={allowed!r} but this process already blocked {norm!r} imports"
        )


class _GpuStackBlocker:
    """``sys.meta_path`` finder that makes importing a blocked GPU stack raise ImportError.

    Unlike a ``None`` placeholder in ``sys.modules``, it leaves no entry behind, so
    code that probes ``sys.modules`` (scipy's array-API helpers look up
    ``sys.modules["jax"].Array``) sees the stack as absent.
    """

    def __init__(self, stacks: tuple[str, ...], allowed: str) -> None:
        self.stacks = tuple(stacks)
        self.allowed = allowed
        self.roots = frozenset(r for s in self.stacks for r in GPU_STACK_ROOTS[s])

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in self.roots:
            raise ModuleNotFoundError(
                f"import of {fullname!r} is blocked: this process uses GPU stack {self.allowed!r}",
                name=fullname,
            )
        return None


_BLOCKER: _GpuStackBlocker | None = None
_BLOCKER_LOCK = threading.Lock()


def block_gpu_stacks(allowed: str, fail_if_loaded: bool = True) -> None:
    """Make every GPU stack except ``allowed`` unimportable in this process.

    With ``fail_if_loaded`` (the default) first calls :func:`assert_single_gpu_stack`,
    so a disallowed stack that is already imported fails closed with ``RuntimeError``.
    Removes any legacy ``None`` placeholders for the blocked stacks from
    ``sys.modules`` and installs one finder at the front of ``sys.meta_path``.
    Idempotent for the same ``allowed``; a second call with a different one raises
    ``RuntimeError``, because one process holds one GPU stack.
    """
    global _BLOCKER
    stacks = _forbidden_stacks(allowed)
    norm = (allowed or "none").lower()
    with _BLOCKER_LOCK:
        if _BLOCKER is not None:
            if set(_BLOCKER.stacks) != set(stacks):
                raise RuntimeError(
                    f"GPU stack conflict: blocker for {_BLOCKER.allowed!r} already installed, "
                    f"cannot switch to {norm!r}"
                )
        if fail_if_loaded:
            assert_single_gpu_stack(norm)
        blocker = _BLOCKER or _GpuStackBlocker(stacks, norm)
        roots = blocker.roots
        for name in [n for n, m in list(sys.modules.items()) if m is None and n.partition(".")[0] in roots]:
            sys.modules.pop(name, None)
        if blocker not in sys.meta_path:
            sys.meta_path.insert(0, blocker)
        _BLOCKER = blocker


class ResidentBackend(ABC):
    """Per-worker resident backend protocol for RIFT ledger execution."""

    @abstractmethod
    def initialize(self, ile_args: list[str], meta: dict, gpu: str | None = None) -> dict:
        """Load data/PSDs and compile any persistent state for the worker process."""

    def prepare_lease(self, lease_meta: dict) -> None:
        """Optional per-lease hook run before points in a lease are integrated."""
        return None

    @abstractmethod
    def integrate_point(
        self,
        point_row: list[float],
        key: tuple[int, int, int],
        key_seed: int,
        n_max_samples: int,
    ) -> dict:
        """Evaluate and integrate one intrinsic grid point deterministically."""

    def notify_cancel(self) -> None:
        """Non-blocking hook invoked from the IPC reader when a cancel arrives."""
        return None

    def on_cancel(self) -> None:
        """Optional hook invoked on the worker main thread before acknowledging cancel."""
        return None

    def close(self) -> None:
        """Release resources held by this backend before worker shutdown."""
        return None
