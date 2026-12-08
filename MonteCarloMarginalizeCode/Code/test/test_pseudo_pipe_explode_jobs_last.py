"""pseudo_pipe --cip-explode-jobs-auto: the final-group worker raise, and opts attribute typos."""
import ast
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

PSEUDO = Path(__file__).resolve().parents[1] / "bin" / "util_RIFT_pseudo_pipe.py"
TREE = ast.parse(PSEUDO.read_text())
BUILDER = PSEUDO.with_name("create_event_parameter_pipeline_BasicIteration")

# Written to opts but declared by no add_argument. Each entry needs a reason.
UNDECLARED_OK = {
    # Under --use-production-defaults with --use-osg. A dead write, but the same
    # block already sets condor_nogrid_nonworker = True, so it has no effect.
    "use_nogrid_nonworker",
}


def _final_explode_block():
    """The module-level `if opts.cip_explode_jobs_auto:` block (not the SNR one)."""
    node = [n for n in TREE.body if isinstance(n, ast.If)
            and isinstance(n.test, ast.Attribute)
            and n.test.attr == "cip_explode_jobs_auto"]
    assert len(node) == 1
    return compile(ast.Module(body=node, type_ignores=[]), str(PSEUDO), "exec")


@pytest.mark.parametrize("n_last_samples,n_last_workers,expected", [
    (30000, 8, 100),     # 3750 per worker > 300: raise to 30000/300
    (20000, 40, 66),     # 500 per worker, just over the line: raise
    (20000, 80, 80),     # 250 per worker: leave alone
])
def test_auto_raises_final_worker_count(n_last_samples, n_last_workers, expected):
    opts = SimpleNamespace(cip_explode_jobs_auto=True, n_output_samples_last=n_last_samples,
                           cip_explode_jobs_last=n_last_workers)
    exec(_final_explode_block(), {"opts": opts})
    assert opts.cip_explode_jobs_last == expected


@pytest.mark.parametrize("requested,initial_workers,expected_target,expected_quota", [
    (21040, 40, 300, 301),  # 70 workers must supply all 21,040 rows.
    (21000, 40, 300, 300),  # An exact split needs no extra rows.
])
def test_auto_workers_cover_extrinsic_grid(requested, initial_workers, expected_target, expected_quota):
    opts = SimpleNamespace(cip_explode_jobs_auto=True, n_output_samples_last=requested,
                           cip_explode_jobs_last=initial_workers,
                           last_iteration_extrinsic=True, last_iteration_extrinsic_nsamples=requested,
                           cip_n_eff_last=None, cip_n_eff_last_lower_bound=None,
                           use_eccentricity_squared_sampling=True, use_eccentricity_ln_sampling=True)
    exec(_final_explode_block(), {"opts": opts})

    tree = ast.parse(BUILDER.read_text())
    final_block = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                       and ast.unparse(node.test) == "indx == len(cip_args_lines) - 1 and opts.last_iteration_extrinsic")
    scope = {"opts": opts, "indx": 0, "cip_args_lines": [""], "cip_args_extra": ""}
    exec(compile(ast.Module(body=[final_block], type_ignores=[]), str(BUILDER), "exec"), scope)
    args = shlex.split(scope["cip_args_extra"])
    assert int(args[args.index("--n-eff") + 1]) == expected_target
    quota = int(args[args.index("--n-output-samples") + 1])
    assert quota == expected_quota
    assert opts.cip_explode_jobs_last * quota >= requested


def test_every_opts_write_is_a_declared_option():
    dests, stores = set(), set()
    for n in ast.walk(TREE):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "add_argument":
            dest = [k.value.value for k in n.keywords if k.arg == "dest"]
            longs = [a.value for a in n.args if isinstance(a, ast.Constant)
                     and str(a.value).startswith("--")]
            if dest or longs:
                dests.add(dest[0] if dest else longs[0][2:].replace("-", "_"))
        if (isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                and isinstance(n.value, ast.Name) and n.value.id == "opts"):
            stores.add(n.attr)
    assert stores - dests == UNDECLARED_OK
