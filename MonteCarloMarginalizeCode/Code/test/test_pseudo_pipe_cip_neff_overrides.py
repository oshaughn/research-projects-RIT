"""pseudo_pipe CIP --n-eff overrides: --internal-cip-neff-{internal,internal-last,lower-bound}."""
import ast
from pathlib import Path

import numpy as np
import pytest

PSEUDO = Path(__file__).resolve().parents[1] / "bin" / "util_RIFT_pseudo_pipe.py"
TREE = ast.parse(PSEUDO.read_text())


def _function():
    node = [n for n in TREE.body if isinstance(n, ast.FunctionDef)
            and n.name == "cip_n_eff_for_group"]
    assert len(node) == 1
    scope = {"np": np}
    exec(compile(ast.Module(body=node, type_ignores=[]), str(PSEUDO), "exec"), scope)
    return scope["cip_n_eff_for_group"]


n_eff = _function()


def test_unset_overrides_keep_the_historical_values():
    # internal: min(target/n_workers, cap/n_workers + 1); last: target/n_workers_last
    assert n_eff(False, 5000, 40, 40, 500) == 500 / 40 + 1
    assert n_eff(False, 5000, 2, 2, 500) == 251
    assert n_eff(True, 5000, 40, 10, 500) == 500


@pytest.mark.parametrize("is_last,kw,expected", [
    (False, dict(neff_internal=300), 300),
    (True, dict(neff_internal=300), 500),           # internal value does not touch the last group
    (True, dict(neff_internal_last=2000), 2000),
    (False, dict(neff_internal_last=2000), 13.5),   # last value does not touch internal groups
    (False, dict(neff_lower_bound=100), 100),       # floor lifts a small default
    (True, dict(neff_lower_bound=100), 500),        # floor leaves a larger default alone
    (False, dict(neff_internal=50, neff_lower_bound=100), 100),  # floor applies after the override
])
def test_overrides(is_last, kw, expected):
    assert n_eff(is_last, 5000, 40, 10, 500, **kw) == expected


def test_the_loop_passes_each_option_to_the_helper():
    call = [n for n in ast.walk(TREE) if isinstance(n, ast.Call)
            and getattr(n.func, "id", None) == "cip_n_eff_for_group"]
    assert len(call) == 1
    passed = {k.arg: k.value.attr for k in call[0].keywords}
    assert passed == {"neff_internal": "internal_cip_neff_internal",
                      "neff_internal_last": "internal_cip_neff_internal_last",
                      "neff_lower_bound": "internal_cip_neff_lower_bound"}


def test_the_options_default_to_unset():
    text = PSEUDO.read_text()
    for flag in ("--internal-cip-neff-internal\"", "--internal-cip-neff-internal-last\"",
                 "--internal-cip-neff-lower-bound\""):
        line = [l for l in text.splitlines() if flag in l and "add_argument" in l]
        assert len(line) == 1 and "default=None" in line[0]
