import pytest

from RIFT.calmarg.calibration import correction_type_for_ifo


@pytest.mark.parametrize(
    "ifo_name, expected",
    [("H1", "data"), ("L1", "data"), ("K1", "data"), ("V1", "template")],
)
def test_bilby_pipe_default_correction_types(ifo_name, expected):
    assert correction_type_for_ifo(None, ifo_name) == expected


@pytest.mark.parametrize("setting", ["data", "template"])
def test_global_correction_type(setting):
    assert correction_type_for_ifo(setting, "V1") == setting


def test_detector_specific_correction_types():
    setting = {"H1": "template", "V1": "data"}
    assert correction_type_for_ifo(setting, "H1") == "template"
    assert correction_type_for_ifo(setting, "V1") == "data"


def test_string_detector_specific_correction_types():
    def parse_dict(value):
        assert value == "{H1: data, V1: template}"
        return {"H1": "data", "V1": "template"}

    assert correction_type_for_ifo(
        "{H1: data, V1: template}", "V1", parse_dict=parse_dict
    ) == "template"


def test_missing_detector_is_rejected():
    with pytest.raises(ValueError, match="No calibration correction type"):
        correction_type_for_ifo({"H1": "data"}, "V1")


def test_saved_spline_priors():
    from types import SimpleNamespace
    bilby = pytest.importorskip("bilby")
    from RIFT.calmarg.calibration import dump_spline_priors

    ifo = SimpleNamespace(name="H1", minimum_frequency=20, maximum_frequency=512,
                          calibration_model=SimpleNamespace(n_points=5))
    expected = bilby.gw.prior.CalibrationPriorDict.constant_uncertainty_spline(
        0.2, 0.1, 20, 512, 5, "H1")
    settings = dict(spline_calibration_amplitude_uncertainty_dict='{"H1":0.2}',
                    spline_calibration_phase_uncertainty_dict={"H1": 0.1})
    data = SimpleNamespace(priors_dict=dict(expected, mass_1=1, recalib_L1_phase_0=2),
                           meta_data={"command_line_args": settings})
    selected = dump_spline_priors(data, ifo)
    assert selected.keys() == expected.keys()
    assert all(selected[k] is v for k, v in expected.items())
    for field, bad in [("frequency_1", expected["recalib_H1_frequency_0"]),
                       ("phase_2", expected["recalib_H1_amplitude_2"]),
                       ("amplitude_0", None)]:
        key = "recalib_H1_" + field
        data.priors_dict[key] = bad
        with pytest.raises(ValueError, match=key):
            dump_spline_priors(data, ifo)
        data.priors_dict[key] = expected[key]
    del settings["spline_calibration_phase_uncertainty_dict"]
    with pytest.raises(ValueError, match="phase"):
        dump_spline_priors(data, ifo)


def test_rift_prior_placeholders():
    import numpy as np
    from RIFT.calmarg.calibration import rift_log_prior

    with np.errstate(all="raise"):
        assert rift_log_prior(np.zeros(2), np.zeros(2)) is None
        p = np.array([0.1, 1.5])
        np.testing.assert_array_equal(rift_log_prior(p, np.zeros(2)), np.log(p))
        for bad in (0, -1, np.inf, np.nan):
            with pytest.raises(ValueError):
                rift_log_prior(np.array([1, bad]), np.zeros(2))
