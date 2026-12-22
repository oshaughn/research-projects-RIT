"""Paths, run sizes and commands shared by the ledger test files (test_ledger_run.py and
test_ledger_spool.py).  Not a test file; the fixtures are in conftest.py."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
RIFT_RUN = os.path.join(CODE, "bin", "rift-run")
for _p in (CODE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fake_engine  # noqa: E402
from RIFT.ledger import controller  # noqa: E402

SIZES = ["--set", "seed=7", "--set", "learn_per_stream=250", "--set", "frozen_per_stream=250", "--set", "target_n_eff=500"]
FINAL_CIP = ("1 --lnL-protect-overflow --no-plots --fit-method rf --parameter mc --parameter delta_mc "
             "--mc-range [21.418182160215295,41.97447913941358] --eta-range [0.045351473922902494,0.25] --chi-max 0.99 "
             "--chi-small-max 0.99 --parameter-implied xi --parameter-implied chiMinus --use-precessing "
             "--parameter-nofit chi1 --parameter-nofit chi2 --parameter-nofit cos_theta1 --parameter-nofit cos_theta2 "
             "--parameter-nofit phi1 --parameter-nofit phi2 --parameter-implied s1x --parameter-implied s1y "
             "--parameter-implied s2x --parameter-implied s2y --n-output-samples 2500 --n-eff 2500 --n-max 100000000 "
             "--fail-unless-n-eff 27 --downselect-parameter m2 --downselect-parameter-range [1,1000] "
             "--sampler-method AV --eccentricity-prior uniform --posterior-unique-draw")
ILE = ("--manual-logarithm-offset 224.5 --time-marginalization --vectorized --gpu --force-xpy --sampler-method AV "
       "--n-chunk 10000 --distance-marginalization")
ILE_EXE = os.path.join(CODE, "bin", "integrate_likelihood_extrinsic_batchmode")


def run_bounded(*args, **kwargs):
    """subprocess.run with a time limit, so a run that never ends fails its test."""
    kwargs.setdefault("timeout", 300)
    return subprocess.run(*args, **kwargs)


def _command(run_dir, extra=()):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([CODE, os.environ.get("PYTHONPATH", "")]))
    engine = "%s -B %s {lease} {keys} {shard}" % (sys.executable, os.path.join(HERE, "fake_engine.py"))
    box = fake_engine.BOX
    cmd = [sys.executable, "-B", RIFT_RUN, "--run-dir", run_dir, "--engine-command", engine,
           "--mc-range", json.dumps(box["mc_range"]), "--eta-range", json.dumps(box["eta_range"]),
           "--chi-max", str(box["chi_max"])] + SIZES + list(extra)
    return cmd, env


def _stub_command(work, extra=()):
    work.mkdir(exist_ok=True)
    (work / "args_ile.txt").write_text("X --manual-logarithm-offset 0 --time-marginalization --vectorized --gpu "
                                       "--force-xpy --sampler-method AV --n-chunk 2000\n")
    (work / "args_cip_list.txt").write_text(FINAL_CIP + "\n")
    (work / "grid.dat").write_text("\n".join(controller.GRID_HEADER) + "\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([CODE, os.environ.get("PYTHONPATH", "")]))
    cmd = [sys.executable, "-B", RIFT_RUN, "--run-dir", str(work / "ledger"), "--ile-args-file", str(work / "args_ile.txt"),
           "--prior-args-file", str(work / "args_cip_list.txt"), "--grid-template", str(work / "grid.dat"),
           "--ile-exe", os.path.join(HERE, "stub_ile.py"), "--set", "seed=9", "--set", "learn_per_stream=5",
           "--set", "max_learn_versions=1", "--set", "n_max_samples=4000"] + list(extra)
    return cmd, env


def verify_as(run_dir, how, fits=()):
    """(exit status, output) of `rift-run verify` on run_dir.  how: "cli" runs `rift-run verify`
    itself; "refit" runs controller.verify in this process; "certificate" runs only its
    certificate part, with `fits` as the fits.  In this process the status is
    controller.verify_status, the function rift-run returns, and the output passes through
    JSON as rift-run prints it."""
    if how == "cli":
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([CODE, os.environ.get("PYTHONPATH", "")]))
        out = run_bounded([sys.executable, "-B", RIFT_RUN, "verify", "--run-dir", run_dir], env=env,
                          stdout=subprocess.PIPE, text=True)
        return out.returncode, json.loads(out.stdout)
    run = controller.Run(run_dir)
    if how == "refit":
        out = controller.verify(run)
    else:
        assert how == "certificate", how
        out = dict(fits=[dict(f) for f in fits], certificate=controller.verify_certificate(run),
                   verified_on=controller.cpu_model())
    return controller.verify_status(out), json.loads(json.dumps(out))
