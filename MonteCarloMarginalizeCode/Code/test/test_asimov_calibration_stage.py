"""Exercise the actual BasicIteration submit writers, without a running pool."""

import ast
from pathlib import Path

import pytest

from RIFT.misc import dag_utils as dag


def test_extr_uses_same_condor_options():
    builder = Path(__file__).resolve().parents[1] / "bin/create_event_parameter_pipeline_BasicIteration"
    options = {}
    for call in ast.walk(ast.parse(builder.read_text())):
        if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "write_ILE_sub_simple":
            kwargs = {arg.arg: arg.value for arg in call.keywords}
            tag = getattr(kwargs.get("tag"), "value", None)
            if tag in ("ILE", "ILE_extr"):
                options[tag] = kwargs["condor_commands"].id
    assert options == {"ILE": "ile_condor_commands", "ILE_extr": "ile_condor_commands"}


@pytest.mark.parametrize("data", ["data-dict={H1:a,L1:b}\n", "data-dict=None\n", ""])
def test_pickle_and_remote_calibration(tmp_path, monkeypatch, data):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RIFT_ASIMOV_STAGE_BILBY", "1")
    monkeypatch.setenv("RIFT_GETENV_OSG", "*RIFT*,OMP_NUM_THREADS")
    source = tmp_path / "source.ini"
    text = ("channel-dict={H1:STRAIN,L1:STRAIN}\n" + data +
            f"spline-calibration-envelope-dict = {{ 'H1': '{tmp_path}/hanford.dat', L1: {tmp_path}/livingston.dat, }}\n")
    source.write_text(text)
    (tmp_path / "hanford.dat").write_text("H")
    (tmp_path / "livingston.dat").write_text("L")
    job, _ = dag.write_bilby_pickle_sub(exe="/bin/true", bilby_ini_file=str(source),
                                        cache_file="not-yet-built.cache")
    job.write_sub_file()
    private = tmp_path / "bilby-calibration.ini"
    assert str(private) in Path("Bilby_pickle.sub").read_text()
    assert source.read_text() == text
    assert private.read_text().count("data-dict=") == 1
    assert "--data-dict" not in Path("Bilby_pickle.sub").read_text()
    for detector in ("H1", "L1"):
        staged = tmp_path / "cal_envelopes" / (detector + ".txt")
        assert staged.read_text() == detector[0]
        assert f"{detector}:{staged}" in private.read_text()

    job, _ = dag.write_calibration_uncertainty_reweighting_sub(
        exe="/bin/true", pickle_file=str(tmp_path / "inputs.pickle"),
        posterior_file=str(tmp_path / "posterior.dat"), transfer_files=[],
        use_osg=True, use_singularity=True, singularity_image="/cvmfs/cpu.sif")
    job.write_sub_file()
    submit = Path("Calib_reweight.sub").read_text()
    assert "--use_local_cal_files" in submit
    assert "./cal_envelopes" in submit
    assert "*RIFT*,OMP_NUM_THREADS" in submit
    assert "weight_files" in submit
    assert "inputs.pickle" in submit and "posterior.dat" in submit
    with pytest.raises(FileExistsError):
        dag._stage_asimov_bilby_ini(source)


@pytest.mark.parametrize("mapping", ["", "H1:relative.dat", "H1:/does/not/exist",
                                     "H1:{path},H1:{path}", "../a:{path}"])
def test_invalid_envelopes(tmp_path, monkeypatch, mapping):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.ini"
    source.write_text("spline-calibration-envelope-dict={" + mapping.format(path=source) + "}\n")
    with pytest.raises(ValueError):
        dag._stage_asimov_bilby_ini(source)
    assert not Path("bilby-calibration.ini").exists()


@pytest.mark.parametrize("mixed", [True, False])
def test_constant_spline_staging(tmp_path, monkeypatch, mixed):
    monkeypatch.chdir(tmp_path)
    envelope = tmp_path / "virgo.txt"
    envelope.write_text("envelope")
    mapping = f'{{"V1":"{envelope}"}}' if mixed else "None"
    source = tmp_path / "source.ini"
    source.write_text(f"spline-calibration-envelope-dict={mapping}\n"
                      'spline-calibration-amplitude-uncertainty-dict={"H1":0.2}\n'
                      'spline-calibration-phase-uncertainty-dict={"H1":0.1}\n')
    private = Path(dag._stage_asimov_bilby_ini(source)).read_text()
    assert 'amplitude-uncertainty-dict={"H1":0.2}' in private
    assert 'phase-uncertainty-dict={"H1":0.1}' in private
    assert {p.name for p in Path("cal_envelopes").iterdir()} == ({"V1.txt"} if mixed else set())
