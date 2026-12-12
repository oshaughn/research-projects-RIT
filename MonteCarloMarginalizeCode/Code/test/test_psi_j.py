"""Geometry and prior invariants of the L-frame ILE polarization translation."""
import lal
import numpy as np
import pytest
from RIFT.lalsimutils import ChooseWaveformParams
from RIFT.likelihood.psi_j import projected_j_angle, psi_j_from_l, psi_l_from_j


def binary():
    return ChooseWaveformParams(m1=14*lal.MSUN_SI, m2=1.4*lal.MSUN_SI,
                                s1x=.85, s1y=.15, s1z=-.35, s2x=-.07, s2y=.08,
                                fref=40., fmin=30.)


def test_spin_two_response():
    # Independent Cartesian projection of a quadrupole about J. Its strain
    # must have zero cross component in the projected-J polarization basis.
    p = binary()
    j = p.TotalAngularMomentumAtReferenceOverM2()
    rng = np.random.default_rng(138)
    inc = np.r_[0., np.pi, rng.uniform(0., np.pi, 100)]
    phase, psi = rng.uniform(-10., 10., (2, len(inc)))
    a = np.pi/2 - phase
    n = np.column_stack((np.sin(inc)*np.cos(a), np.sin(inc)*np.sin(a), np.cos(inc)))
    east = np.column_stack((-np.sin(a), np.cos(a), np.zeros_like(a)))
    south = np.cross(east, n)
    strain = ((south - 1j*east) @ j)**2
    psi_l = psi_l_from_j(p, inc, phase, psi)
    expected = np.exp(-2j*psi)*np.sum(np.cross(n, j)**2, axis=-1)
    np.testing.assert_allclose(np.exp(-2j*psi_l)*strain, expected, atol=2e-14)
    assert np.all((psi_l >= 0.) & (psi_l < 2*np.pi))
    np.testing.assert_allclose(psi_j_from_l(p, inc, phase, psi_l),
                               psi % (2*np.pi), atol=5e-15)


def test_conditional_measure_and_intrinsic_dependence():
    p = binary()
    inc, phase = np.linspace(.1, 3., 7)[:, None], .6
    grid = np.arange(128)*2*np.pi/128
    physical = psi_l_from_j(p, inc, phase, grid)
    gaps = np.diff(np.sort(physical, axis=-1), axis=-1)
    np.testing.assert_allclose(gaps, 2*np.pi/len(grid))
    assert np.ptp(physical[:, 0]) > .1
    for key, value in [('m2', 3*lal.MSUN_SI), ('s1y', -.35), ('s2x', .3), ('fref', 80.)]:
        q = p.copy()
        setattr(q, key, value)
        assert not np.allclose(physical, psi_l_from_j(q, inc, phase, grid))


def test_singular_directions_and_invalid_inputs():
    p = binary()
    x, y, z = p.TotalAngularMomentumAtReferenceOverM2()
    i = np.arctan2(np.hypot(x, y), z)
    phi = np.arctan2(x, y)
    assert projected_j_angle(p, i, phi) == 0.
    assert projected_j_angle(p, np.pi-i, phi+np.pi) == 0.
    p.s1x = p.s1y = p.s2x = p.s2y = 0.
    np.testing.assert_array_equal(psi_l_from_j(p, np.array([0., .2, np.pi]), .7, .4), .4)
    p.s1x = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        projected_j_angle(p, .2, .3)


def test_cupy_projection():
    cp = pytest.importorskip("cupy")
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA driver")
    if not available:
        pytest.skip("no CUDA device")
    p = binary()
    angles = np.random.default_rng(812).uniform(0., np.pi, (3, 8192))
    result = psi_l_from_j(p, *cp.asarray(angles), xpy=cp)
    assert isinstance(result, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(result), psi_l_from_j(p, *angles), atol=1e-12)


def test_joint_fit_features_wrap_and_require_orientation():
    from RIFT.lalsimutils import convert_waveform_coordinates, projected_psi_names
    p = binary()
    p.fmin = p.fref = 20.
    p.incl, p.phiref, p.psi = .3, .8, .1
    columns = ['m1', 'm2', 's1x', 's1y', 's1z', 's2x', 's2y', 's2z', 'incl', 'phiref', 'psi']
    row = np.array([getattr(p, k) for k in columns])
    row[:2] /= lal.MSUN_SI
    rows = np.stack((row, row.copy()))
    rows[1, -1] += np.pi
    names = list(projected_psi_names)
    fit = convert_waveform_coordinates(rows, names, columns, fref=20.)
    expected = psi_j_from_l(p, p.incl, p.phiref, p.psi)
    np.testing.assert_allclose(fit[0], [expected % np.pi, np.cos(2*expected), np.sin(2*expected)])
    np.testing.assert_allclose(fit[0], fit[1])
    np.testing.assert_allclose(fit[0], [p.extract_param(k) for k in names])
    with pytest.raises(ValueError, match="columns"):
        convert_waveform_coordinates(rows[:, :-3], names, columns[:-3], fref=20.)
    with pytest.raises(ValueError, match="fref"):
        convert_waveform_coordinates(rows, names, columns)


def test_joint_chart_with_geometric4_and_exchanged_components():
    from RIFT.lalsimutils import (convert_waveform_coordinates, projected_psi_names,
                                 symmetry_sign_exchange)
    p = binary()
    p.fmin = p.fref = 20.
    p.incl, p.phiref, p.psi = 1.3, 1.25, .1
    columns = ['m1','m2','s1x','s1y','s1z','s2x','s2y','s2z','incl','phiref','psi']
    x = np.array([getattr(p, k) for k in columns])
    x[:2] /= lal.MSUN_SI
    rows = np.stack([x, x[[1,0,5,6,7,2,3,4,8,9,10]]])
    names = list(projected_psi_names)
    expected = [p.extract_param(k) for k in names]
    for fields in (names, names + ['rf_total_perp']):
        out = convert_waveform_coordinates(rows, fields, columns, fref=20.)
        np.testing.assert_allclose(out[:, :3], [expected, expected], atol=1e-13)
    assert symmetry_sign_exchange(names) == [1,1,1]
    p.fmin = 40.
    table = np.column_stack([rows, [40., 40.]])
    values = convert_waveform_coordinates(table, names, columns + ['fmin'], fref=20.)
    np.testing.assert_allclose(values[0], [p.extract_param(k) for k in names])
    assert not np.allclose(values[0], expected)


def test_geometric4_forwards_frequency_to_native_projection():
    from RIFT.lalsimutils import convert_waveform_coordinates
    columns = ['m1','m2','s1x','s1y','s1z','s2x','s2y','s2z','incl','phiref','psi']
    x = np.array([[14.,1.4,.85,.15,-.35,-.07,.08,0.,1.3,1.25,.1]])
    for frequency in (20., 80.):
        single = convert_waveform_coordinates(x, ['psiJ_projected'], columns, fref=frequency)
        both = convert_waveform_coordinates(x, ['rf_total_perp','psiJ_projected'], columns, fref=frequency)
        np.testing.assert_allclose(single[:,0], both[:,1])


COLUMNS = 'm1 m2 s1x s1y s1z s2x s2y s2z incl phiref psi'.split()
JOINT = ['psiJ_projected', 'rf_phase_excess']
ROW = np.array([[14., 1.4, .85, .15, -.35, -.07, .08, 0., 1.3, 1.25, .1]])


@pytest.mark.parametrize('unit', [1., lal.MSUN_SI])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_projection_mass_units_and_precision(unit, dtype):
    from RIFT.lalsimutils import convert_waveform_coordinates
    x = ROW.copy()
    x[:, :2] *= unit
    x = x.astype(dtype)
    original = x.copy()
    p = ChooseWaveformParams(**dict(zip(COLUMNS, x[0])), fref=20., fmin=20.)
    ref = binary()
    ref.fmin = ref.fref = 20.
    ref.incl, ref.phiref, ref.psi = ROW[0, -3:]
    expected = [ref.extract_param(name) for name in JOINT]
    # The fit, direct helper and scalar extraction should all see the same
    # binary. The precision of the supplied masses limits this comparison.
    with np.errstate(over='raise', invalid='raise'):
        fit = convert_waveform_coordinates(x, JOINT, COLUMNS, fref=20.)
        angle = psi_j_from_l(p, p.incl, p.phiref, p.psi)
    np.testing.assert_allclose(fit[0], expected, atol=1e-6)
    np.testing.assert_allclose(angle % np.pi, expected[0], atol=1e-6)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal([getattr(p, name) for name in COLUMNS], original[0])


@pytest.mark.parametrize('path', ['native', 'eos', 'central'])
def test_joint_reference_and_orientation_across_converters(path):
    from RIFT import lalsimutils as lsu
    from RIFT.physics.eos_affine import convert_waveform_coordinates_with_eos_central

    def convert(x, columns, fref=20.):
        kw = dict(coord_names=JOINT, low_level_coord_names=columns, fref=fref,
                  source_redshift=.3)
        if path == 'native':
            return lsu.convert_waveform_coordinates(x, **kw)
        kw.update(eos_class=object(), no_matter1=True, no_matter2=True)
        if path == 'central':
            return convert_waveform_coordinates_with_eos_central(
                x, np.zeros((len(x), 2)), m_max_all=2.5, **kw)[0]
        return lsu.convert_waveform_coordinates_with_eos(x, **kw)

    p = binary()
    p.incl, p.phiref, p.psi = ROW[0, -3:]
    p.m1 *= 1.3
    p.m2 *= 1.3
    p.fref = p.fmin = 20.
    expected = [p.extract_param(k) for k in JOINT]
    np.testing.assert_allclose(convert(ROW, COLUMNS)[0], expected)
    # One unphysical proposal must not discard its valid neighbors.
    draws = np.repeat(ROW, 4, axis=0)
    draws[1, 0] = 0.
    draws[2, 1] = -1.
    draws[-1, -1] += .2
    out = convert(draws, COLUMNS)
    np.testing.assert_allclose(out[[0, 3]], convert(draws[[0, 3]], COLUMNS))
    assert np.isneginf(out[1:3]).all()
    assert np.isneginf(convert(draws[1:3], COLUMNS)).all()
    # A redundant derived mass must not sort just the masses and leave
    # the Cartesian spins attached to the wrong bodies.
    swapped = ROW[:, [1, 0, 5, 6, 7, 2, 3, 4, 8, 9, 10]]
    for key, fn in [('mc', lsu.mchirp), ('eta', lsu.symRatio)]:
        derived = fn(swapped[:, 0], swapped[:, 1])
        np.testing.assert_allclose(convert(np.c_[swapped, derived], COLUMNS+[key]),
                                   convert(swapped, COLUMNS))
        np.testing.assert_allclose(convert(np.c_[derived, swapped], [key]+COLUMNS),
                                   convert(swapped, COLUMNS))
    with pytest.raises(ValueError, match='duplicate.*fref'):
        convert(np.c_[ROW, [20.], [80.]], COLUMNS+['fref', 'fref'])
    p.fmin = 40.
    starts = np.column_stack((np.repeat(ROW, 2, axis=0), [20., 40.]))
    np.testing.assert_allclose(convert(starts, COLUMNS+['fmin']), [expected, [p.extract_param(k) for k in JOINT]])
    with pytest.raises(ValueError, match='columns'):
        convert(ROW[:, :-3], COLUMNS[:-3])
    with pytest.raises(ValueError, match='fref'):
        convert(ROW, COLUMNS, fref=None)
    with pytest.raises(ValueError, match='fref'):
        convert(np.c_[ROW, [80.]], COLUMNS+['fref'])
    with pytest.raises(ValueError, match='fmin'):
        convert(np.c_[ROW, [np.nan]], COLUMNS+['fmin'])


def test_projected_reference_per_row():
    from RIFT.lalsimutils import convert_waveform_coordinates
    rows = np.column_stack((np.repeat(ROW, 2, axis=0), [20., 80.]))
    actual = convert_waveform_coordinates(rows, ['psiJ_projected'], COLUMNS+['fref'])
    expected = [convert_waveform_coordinates(ROW, ['psiJ_projected'], COLUMNS, fref=f)[0]
                for f in rows[:, -1]]
    np.testing.assert_allclose(actual, expected)


def test_cartesian_projection_with_rounded_spherical_summaries():
    from RIFT.lalsimutils import convert_waveform_coordinates as convert
    columns = COLUMNS + 'chi1 chi2 cos_theta1 cos_theta2 phi1 phi2 fref'.split()
    table = np.c_[ROW, [[.92, .11, -.38, 0., .17, 2.29, 20.]]]
    expected = convert(ROW, JOINT, COLUMNS, fref=20.)
    with np.errstate(divide='raise', invalid='raise'):
        np.testing.assert_allclose(convert(table, JOINT, columns, fref=20.), expected)
        np.testing.assert_allclose(convert(table, JOINT[:1], columns), expected[:, :1])


@pytest.mark.parametrize('mass', [2.3, 29.5])
def test_equal_mass_projection_is_continuous(mass):
    from RIFT.lalsimutils import convert_waveform_coordinates
    rows = np.repeat(ROW, 3, axis=0)
    rows[:, :2] = mass
    rows[0, 0] = np.nextafter(mass, 0.)
    rows[2, 0] = np.nextafter(mass, np.inf)
    with np.errstate(invalid='raise'):
        angles = convert_waveform_coordinates(rows, ['psiJ_projected'], COLUMNS, fref=20.)
    assert np.isfinite(angles).all()
    np.testing.assert_allclose(angles, angles[1, 0], atol=1e-13, rtol=0.)


@pytest.mark.parametrize('mass', [0., -1., np.nan, np.inf])
def test_projection_requires_positive_finite_masses(mass):
    p = binary()
    p.m1 = mass
    with pytest.raises(ValueError, match='positive'):
        projected_j_angle(p, 1., .2)


@pytest.mark.parametrize('eos', [False, True])
def test_redundant_single_precision_eta(eos):
    from RIFT import lalsimutils as lsu
    table = ROW.astype(np.float32)
    table[:, :2] = 1.4
    kw = dict(coord_names=JOINT, fref=20.)
    convert = lsu.convert_waveform_coordinates
    if eos:
        convert = lsu.convert_waveform_coordinates_with_eos
        kw.update(eos_class=object(), no_matter1=True, no_matter2=True)
    base = convert(table, low_level_coord_names=COLUMNS, **kw)
    extra = np.c_[table, np.float32(.25)]
    np.testing.assert_allclose(convert(extra, low_level_coord_names=COLUMNS+['eta'], **kw), base)
