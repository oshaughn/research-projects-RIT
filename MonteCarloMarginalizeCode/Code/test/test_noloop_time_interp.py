import os

os.environ.setdefault("RIFT_LOWLATENCY", "1")

import numpy as np

from RIFT.likelihood.factored_likelihood import (
    _cubic_Q_window_numpy,
    _nearest_Q_window_numpy,
)


def test_cubic_q_window_matches_nearest_at_integer_samples():
    q = (np.arange(40) + 1j * np.arange(40, 80)).reshape(20, 2)
    start = np.asarray([2, 7, 12], dtype=np.int32)

    nearest = _nearest_Q_window_numpy(q, start, 5)
    cubic = _cubic_Q_window_numpy(q, start, np.zeros(len(start)), 5)

    assert np.allclose(cubic, nearest)


def test_cubic_q_window_reproduces_linear_midpoints():
    q = (np.arange(40) + 1j * np.arange(40, 80)).reshape(20, 2)
    start = np.asarray([3], dtype=np.int32)

    cubic = _cubic_Q_window_numpy(q, start, np.asarray([0.5]), 4)
    expected = 0.5 * (q[3:7] + q[4:8])

    assert np.allclose(cubic[0], expected)


def test_cubic_q_window_reproduces_cubic_polynomial():
    times = np.arange(30, dtype=float)
    values = times**3 - 2.0 * times**2 + 0.5 * times - 7.0
    q = np.column_stack([values, values + 1j * values])
    start = np.asarray([10], dtype=np.int32)
    frac = np.asarray([0.37])

    cubic = _cubic_Q_window_numpy(q, start, frac, 3)
    target_times = start[0] + frac[0] + np.arange(3)
    expected_values = target_times**3 - 2.0 * target_times**2 + 0.5 * target_times - 7.0
    expected = np.column_stack([expected_values, expected_values + 1j * expected_values])

    assert np.allclose(cubic[0], expected)


# _q_inner_product_numpy builds the CPU Q window in tiles of extrinsic rows and contracts each
# tile; the untiled window was 16*n_extrinsic*npts*n_lm bytes (~10 GiB at 40000 x 800 x 21).
def _untiled_q_product(q, a, start, frac, npts, stencil, stride):
    if stencil == "nearest":
        window = _nearest_Q_window_numpy(q, start, npts)
    else:
        window = _cubic_Q_window_numpy(q, start, frac, npts, time_stride=stride)
    return np.einsum("ej,etj->et", a, window)


def test_cpu_q_product_tiling_is_exact(monkeypatch):
    import RIFT.likelihood.factored_likelihood as FL
    rng = np.random.default_rng(3)
    n_time, n_lm, n_ext, npts = 120, 5, 23, 17
    q = rng.normal(size=(n_time, n_lm)) + 1j * rng.normal(size=(n_time, n_lm))
    a = rng.normal(size=(n_ext, n_lm)) + 1j * rng.normal(size=(n_ext, n_lm))
    # rows hanging off both ends exercise the zero extension
    start = rng.integers(-10, n_time - npts + 10, size=n_ext).astype(np.int32)
    frac = rng.uniform(0.0, 1.0, size=n_ext)
    for stencil, stride in [("nearest", 1), ("cubic", 1), ("cubic", 3)]:
        f = None if stencil == "nearest" else frac
        ref = _untiled_q_product(q, a, start, f, npts, stencil, stride)
        for rows in (1, 7, n_ext, 10 * n_ext):
            monkeypatch.setattr(FL, "_Q_CPU_WINDOW_MAX_BYTES", rows * 16 * npts * n_lm)
            got = FL._q_inner_product_numpy(q, a, start, f, npts, stencil, time_stride=stride)
            assert got.shape == (n_ext, npts)
            assert got.tobytes() == ref.tobytes(), (stencil, stride, rows)


def test_cpu_q_product_peak_memory_is_one_tile(monkeypatch):
    import tracemalloc
    import RIFT.likelihood.factored_likelihood as FL
    rng = np.random.default_rng(4)
    n_time, n_lm, n_ext, npts = 400, 21, 1500, 200     # untiled window: 100.8 MB
    q = rng.normal(size=(n_time, n_lm)) + 1j * rng.normal(size=(n_time, n_lm))
    a = rng.normal(size=(n_ext, n_lm)) + 1j * rng.normal(size=(n_ext, n_lm))
    start = rng.integers(0, n_time - npts, size=n_ext).astype(np.int32)
    frac = rng.uniform(0.0, 1.0, size=n_ext)
    cap = 1 << 20
    monkeypatch.setattr(FL, "_Q_CPU_WINDOW_MAX_BYTES", cap)
    tracemalloc.start()
    try:
        FL._q_inner_product_numpy(q, a, start, frac, npts, "cubic")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    out_bytes = 16 * n_ext * npts
    # one live tile (each is freed before the next is built), plus small per-row temporaries
    assert peak < out_bytes + 1.6 * cap, peak


def test_noloop_with_one_row_tiles_matches_frozen_o4c(monkeypatch):
    """Whole NoLoop lnL(t) with one-row tiles against the frozen pre-tiling O4c NoLoop
    (test/noloop_o4c_reference.py), bit for bit, nearest and cubic, with and without
    phase marginalization."""
    from pathlib import Path
    import RIFT.likelihood.factored_likelihood as FL
    from test_noloop_accumulator_shapes import _inputs
    namespace = dict(vars(FL))
    ref_path = Path(__file__).with_name('noloop_o4c_reference.py')
    exec(compile(ref_path.read_text(), str(ref_path), 'exec'), namespace)
    legacy = namespace['_DiscreteFactoredLogLikelihoodViaArrayVectorNoLoopUnchunked']
    args = _inputs(n_ex=9, npts=16)
    args[1].dist *= np.geomspace(0.8, 2., 9)
    monkeypatch.setattr(FL, "_Q_CPU_WINDOW_MAX_BYTES", 1)
    for stencil in ("nearest", "cubic"):
        for pm in (False, True):
            kw = dict(time_interp=stencil, phase_marginalization=pm, xpy=np, return_lnLt=True)
            want = np.asarray(legacy(*args, **kw))
            got = np.asarray(FL.DiscreteFactoredLogLikelihoodViaArrayVectorNoLoop(*args, **kw))
            assert np.any(want != 0)
            assert got.tobytes() == want.tobytes(), (stencil, pm)


def test_cpu_q_product_rejects_mismatched_rows():
    import pytest
    import RIFT.likelihood.factored_likelihood as FL
    q = np.ones((50, 2), complex)
    start = np.zeros(4, dtype=np.int32)
    with pytest.raises(ValueError, match="rows"):
        FL._q_inner_product_numpy(q, np.ones((5, 2), complex), start, None, 8, "nearest")
