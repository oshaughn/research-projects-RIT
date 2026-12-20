"""Lazy backend registry for resident ledger execution.

Importing ``RIFT.ledger.backends`` never imports ``cupy`` or ``jax``.
"""
from __future__ import annotations

import importlib
from typing import Callable, Union

from .base import ResidentBackend, assert_single_gpu_stack, block_gpu_stacks

Loader = Union[type[ResidentBackend], Callable[[], object], str]

_REGISTRY: dict[str, Loader] = {}


def register_backend(name: str, loader: Loader) -> None:
    """Register a backend class, zero-arg loader callable, or ``module:attr`` path."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid backend name {name!r}")
    _REGISTRY[name] = loader


def list_backends() -> list[str]:
    """Return registered backend names without invoking lazy loaders."""
    return sorted(_REGISTRY)


def _resolve_spec(spec: str):
    module_name, _, attr_name = spec.partition(":")
    if not module_name or not attr_name:
        raise ValueError(f"Invalid lazy backend spec {spec!r}; expected 'module:attr'")
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def get_backend(name: str) -> ResidentBackend:
    """Resolve and instantiate the registered backend for ``name``."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown resident backend {name!r}; registered: {list_backends()}")
    target = _REGISTRY[name]
    if isinstance(target, str):
        target = _resolve_spec(target)
    elif callable(target) and not (isinstance(target, type) and issubclass(target, ResidentBackend)):
        target = target()
    if isinstance(target, type) and issubclass(target, ResidentBackend):
        return target()
    if isinstance(target, ResidentBackend):
        return target
    raise TypeError(f"Backend {name!r} resolved to {target!r}, expected ResidentBackend")


def _load_cupy_noloop():
    assert_single_gpu_stack("cupy")
    try:
        return _resolve_spec("RIFT.ledger.backends.cupy_noloop:CupyNoLoop2DSkyBackend")
    except ModuleNotFoundError as exc:
        raise NotImplementedError(
            "Backend 'cupy-noloop-2dsky' is not available in this build"
        ) from exc


def engine_settings(backend: str, given: dict | None = None, environ=None) -> dict:
    """Every engine setting of a GPU backend that can change its sky proposal or its rows, with
    defaults filled in: what bin/rift-run writes into engine.json at a run's first start and
    what the worker reads back.  ``given`` holds the values asked for (None: default).  Raises
    ValueError for a value that does not apply to ``backend``.  Imports no GPU stack."""
    from ._sky_proposal import PILOT_DEFAULTS, pilot_settings

    given = {k: v for k, v in (given or {}).items() if v is not None}
    out: dict = {}
    if backend.startswith("cupy"):
        from .cupy_noloop import CUPY_DEFAULTS, cupy_settings

        out.update(pilot_settings({k: given.get(k) for k in PILOT_DEFAULTS}))
        out.update(cupy_settings({k: given.get(k) for k in CUPY_DEFAULTS}, first_start=True))
    stray = sorted(set(given) - set(out))
    if stray:
        raise ValueError(f"settings {stray} do not apply to resident backend {backend!r}")
    return out


# Settings whose value None means "off": a record made before they existed lacks them, and
# reads as None.  Every other setting must be in the record.
OPTIONAL_ENGINE_SETTINGS = frozenset({"target_sigma", "target_min_draws", "target_depth", "target_unreferenced",
                                      "extrinsic_draws", "time_quadrature"})


def engine_setting_keys(backend: str) -> list:
    """The engine.json keys :func:`engine_settings` writes for ``backend``."""
    return sorted(engine_settings(backend, environ={}))


register_backend("fake", "RIFT.ledger.backends.fake:FakeBackend")
register_backend("cupy-noloop-2dsky", _load_cupy_noloop)

__all__ = [
    "ResidentBackend",
    "assert_single_gpu_stack",
    "block_gpu_stacks",
    "OPTIONAL_ENGINE_SETTINGS",
    "engine_setting_keys",
    "engine_settings",
    "register_backend",
    "get_backend",
    "list_backends",
]
