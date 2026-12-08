"""Final-group CIP --n-eff overrides reach the extrinsic-stage workers.

With --last-iteration-extrinsic the builders append the final workers' --n-eff
after the CIP line, so pseudo_pipe's --internal-cip-neff-internal-last and
--internal-cip-neff-lower-bound must also reach the builder.
"""
import ast
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

CODE = Path(__file__).resolve().parents[1]
BIN = CODE / 'bin'
PSEUDO = BIN / 'util_RIFT_pseudo_pipe.py'

# 1000 final samples over --cip-explode-jobs-last (5).
DEFAULT = 200


def _build(tmp_path, builder, extra):
    lal = pytest.importorskip('lal')
    from RIFT import lalsimutils
    p = lalsimutils.ChooseWaveformParams()
    p.m1, p.m2 = 30 * lal.MSUN_SI, 20 * lal.MSUN_SI
    lalsimutils.ChooseWaveformParams_array_to_xml([p], fname=str(tmp_path/'input'))
    cip = '--no-plots --fit-method rf --parameter mc --parameter eta --n-eff 33 --n-output-samples 33'
    (tmp_path/'ile.args').write_text('X --n-eff 20 --time-marginalization --vectorized --gpu --force-xpy\n')
    (tmp_path/'cip.args').write_text('X '+cip+'\n')
    (tmp_path/'cip.list').write_text('1 {0}\n1 {0}\n'.format(cip))
    env = dict(os.environ, SINGULARITY_RIFT_IMAGE='/unused-image.sif',
               SINGULARITY_BASE_EXE_DIR='/usr/local/bin', OMP_NUM_THREADS='1')
    env['PATH'] = str(BIN)+os.pathsep+str(Path(sys.executable).parent)+os.pathsep+env.get('PATH', '')
    env['PYTHONPATH'] = str(CODE)+os.pathsep+env.get('PYTHONPATH', '')
    cmd = [sys.executable, str(BIN/('create_event_parameter_pipeline_'+builder)),
           '--working-directory', str(tmp_path), '--input-grid', str(tmp_path/'input.xml.gz'),
           '--ile-args', str(tmp_path/'ile.args'), '--cip-args', str(tmp_path/'cip.args'),
           '--cip-args-list', str(tmp_path/'cip.list'), '--n-iterations', '2',
           '--n-samples-per-job', '2',
           '--last-iteration-extrinsic', '--last-iteration-extrinsic-nsamples', '1000'] + extra
    proc = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90)
    assert proc.returncode == 0, proc.stdout+proc.stderr


def test_alternate_iteration_declares_the_options():
    # pseudo_pipe passes these to whichever builder it runs. On rift_O4c
    # AlternateIteration does not build a DAG from these inputs at all (undeclared
    # --cip-explode-jobs-dag and --last-iteration-extrinsic-batched-convert, and an
    # undefined unify_node_list), so check only that its parser declares them.
    tree = ast.parse((BIN/'create_event_parameter_pipeline_AlternateIteration').read_text())
    declared = {a.value for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, 'attr', None) == 'add_argument'
                for a in n.args if isinstance(a, ast.Constant)}
    assert {'--cip-n-eff-last', '--cip-n-eff-last-lower-bound'} <= declared


@pytest.mark.parametrize('extra,expected', [
    ([], None),                                                   # unset: the builder default
    (['--cip-n-eff-last', '700'], 700),
    (['--cip-n-eff-last-lower-bound', '300'], 300),               # floor lifts the default
    (['--cip-n-eff-last', '50', '--cip-n-eff-last-lower-bound', '100'], 100),
    (['--cip-n-eff-last', '700', '--cip-n-eff-last-lower-bound', '300'], 700),
])
def test_builder_final_worker_n_eff(tmp_path, extra, expected):
    _build(tmp_path, 'BasicIteration',
           ['--cip-explode-jobs', '4', '--cip-explode-jobs-last', '5'] + extra)
    sub = (tmp_path/'CIP_worker1.sub').read_text()
    args = next(l for l in sub.splitlines() if l.startswith('arguments'))
    n_eff = re.findall(r'--n-eff\s+(\S+)', args)[-1]     # CIP keeps the last value given
    assert float(n_eff) == (DEFAULT if expected is None else expected)


@pytest.mark.parametrize("builder", ["BasicIteration", "AlternateIteration"])
@pytest.mark.parametrize("option", ["--cip-n-eff-last", "--cip-n-eff-last-lower-bound"])
def test_builder_rejects_override_without_cip_args_list(tmp_path, builder, option):
    pytest.importorskip("lal")
    cip_args = tmp_path / "cip.args"
    cip_args.write_text("X --n-eff 33\n")
    env = dict(os.environ, PYTHONPATH=str(CODE) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.run(
        [sys.executable, str(BIN / ("create_event_parameter_pipeline_" + builder)),
         "--cip-args", str(cip_args), "--last-iteration-extrinsic", option, "700"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90,
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "require --cip-args-list" in proc.stderr


def _forwarding_block():
    """pseudo_pipe's module-level statements that add the two builder options."""
    nodes = [n for n in ast.parse(PSEUDO.read_text()).body if isinstance(n, ast.If)
             and 'internal_cip_neff_' in ast.unparse(n.test) and 'cmd' in ast.unparse(n)]
    assert len(nodes) == 2
    return compile(ast.Module(body=nodes, type_ignores=[]), str(PSEUDO), 'exec')


@pytest.mark.parametrize('last,bound,expected', [
    (None, None, []),
    (700, None, ['--cip-n-eff-last', '700']),
    (None, 300, ['--cip-n-eff-last-lower-bound', '300']),
])
def test_pseudo_pipe_forwards_only_what_is_set(last, bound, expected):
    scope = {'cmd': '', 'opts': SimpleNamespace(internal_cip_neff_internal_last=last,
                                                internal_cip_neff_lower_bound=bound)}
    exec(_forwarding_block(), scope)
    assert scope['cmd'].split() == expected
