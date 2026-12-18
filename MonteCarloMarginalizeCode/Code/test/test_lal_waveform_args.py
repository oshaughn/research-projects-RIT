import lal
import lalsimulation as lalsim
import pytest

from RIFT.lalsimutils import ChooseWaveformParams


def test_unknown_lal_waveform_args_warn_and_keep_known_values(monkeypatch, capsys):
    monkeypatch.delenv("RIFT_STRICT_LAL_WAVEFORM_ARGS", raising=False)
    params = ChooseWaveformParams(ampO=2)
    with pytest.warns(RuntimeWarning, match="'BadOption', 'OtherTypo'") as warnings:
        lal_dict = params.to_lal_dict_extended({
            "OtherTypo": 0,
            "PhenomXPrecVersion": 320,
            "BadOption": 0,
            "ampO": 4,
        })

    assert len(warnings) == 1
    assert capsys.readouterr().out == ""
    assert lalsim.SimInspiralWaveformParamsLookupPhenomXPrecVersion(lal_dict) == 320
    assert lal.DictLookupINT4Value(lal_dict, "ampO") == 2


def test_unknown_lal_waveform_args_fail_in_strict_mode(monkeypatch):
    monkeypatch.setenv("RIFT_STRICT_LAL_WAVEFORM_ARGS", "1")
    params = ChooseWaveformParams()
    with pytest.raises(ValueError, match="'PhenomXPrecVerison'"):
        params.to_lal_dict_extended({"PhenomXPrecVerison": 320})

    lal_dict = params.to_lal_dict_extended({"PhenomXPrecVersion": 320})
    assert lalsim.SimInspiralWaveformParamsLookupPhenomXPrecVersion(lal_dict) == 320
