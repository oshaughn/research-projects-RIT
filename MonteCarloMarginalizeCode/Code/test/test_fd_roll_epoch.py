"""Issue 559: the FD-mode branch of hlmoft rolls by a whole number of samples, so the
epoch must describe that roll.  A 4 s, 4096 Hz buffer with fd_alignment_postevent_time=2
falls back to fd_centering_factor=0.9: the roll is 1638 samples, not 1638.4, and the epoch
must be -(16384-1638)/4096 s, not -3.6 s.  The phase checks compare the absolute-time
Fourier transform of the rolled mode against a 16 s buffer and against raw ChooseFDModes,
whose inverse FFT puts t=0 at sample 0."""
import numpy as np
import pytest
import lal
import lalsimulation as lalsim

import RIFT.lalsimutils as lsu


def _params(T, srate):
    P = lsu.ChooseWaveformParams()
    P.m1, P.m2 = 40 * lal.MSUN_SI, 30 * lal.MSUN_SI
    P.s1z, P.s2z = 0.3, -0.1
    P.s1x = 0.2
    P.fmin = P.fref = 20.
    P.deltaT, P.deltaF = 1. / srate, 1. / T
    P.dist = 400e6 * lal.PC_SI
    P.approx = lalsim.IMRPhenomXPHM
    return P


def _h22(T, srate=4096, post=2.):
    h = lsu.hlmoft(_params(T, srate), Lmax=2, fd_alignment_postevent_time=post)[(2, 2)]
    return np.asarray(h.data.data), float(h.epoch), h.deltaT


def _slope_time(f, H, R):
    """Weighted phase slope of H/R over 30-300 Hz, as a time in seconds."""
    sel = (np.abs(f) > 30) & (np.abs(f) < 300) & (np.abs(R) > 0)
    ph = np.unwrap(np.angle(H[sel] / R[sel]))
    return np.polyfit(f[sel], ph, 1, w=np.abs(R[sel]))[0] / (2 * np.pi)


def _abs_ft(h, epoch, dt):
    f = np.fft.fftfreq(len(h), dt)
    return f, np.exp(-2j * np.pi * f * epoch) * np.fft.fft(h) * dt


def test_epoch_matches_integer_roll():
    _, epoch, dt = _h22(4.)
    # LIGOTimeGPS holds integer nanoseconds, so -3.60009765625 s is stored to 1 ns
    assert abs(epoch - (-(16384 - 1638) * dt)) < 1e-9
    assert abs(epoch - (-3.6)) > 9e-5              # the former nominal-fraction value


@pytest.mark.parametrize("T,srate", [(4., 4096), (2., 4096), (4., 16384)])
def test_fourier_phase_matches_long_buffer(T, srate):
    h, e, dt = _h22(T, srate)
    hr, er, _ = _h22(16., srate)
    f, H = _abs_ft(h, e, dt)
    step = int(round(16. / T))
    Hr = _abs_ft(hr, er, dt)[1][::step]
    # 0.4 sample at 4096 Hz is 97.7 us; require the label offset below 2 us
    assert abs(_slope_time(f, H, Hr)) < 2e-6


@pytest.mark.parametrize("T,post", [(4., 2.), (8., None), (16., None)])
def test_fourier_phase_matches_raw_ChooseFDModes(T, post):
    """Absolute check: a label error common to every buffer length cancels in the test above.
    post=None is the default fc=0.9, used by util_LALWriteFrame and ile_postproc_add_time;
    the old epoch was off by 195 us at 8 s and 146 us at 16 s."""
    P = _params(T, 4096)
    h, e, dt = _h22(T, 4096, post)
    f, H = _abs_ft(h, e, dt)
    hs = lalsim.SimInspiralChooseFDModes(P.m1, P.m2, P.s1x, P.s1y, P.s1z, P.s2x, P.s2y, P.s2z,
                                         P.deltaF, P.fmin * 0.964, 0.5 / P.deltaT, P.fref, P.phiref,
                                         P.dist, P.incl, P.to_lal_dict_extended(), P.approx)
    d = lsu.SphHarmFrequencySeries_to_dict(hs, 2)[(2, 2)]
    fr = np.asarray(lsu.evaluate_fvals(d, lal_convention=True))
    R = np.asarray(d.data.data)
    Ri = -(np.interp(f, fr, R.real) + 1j * np.interp(f, fr, R.imag))   # hlmoft flips the sign
    assert abs(_slope_time(f, H, Ri)) < 2e-6
