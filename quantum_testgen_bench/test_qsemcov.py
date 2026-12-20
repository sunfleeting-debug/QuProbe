"""Offline unit & integration regressions for Q-SemCov (0 API, tmp_path isolated)."""
from __future__ import annotations

import copy
import sys
import textwrap
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import exp2_run_store as store


def test_saturated_oracle_uses_counts_not_rounded_percentage():
    from qsemcov import saturated_oracle_focus
    full = dict(atomic_total=18, atomic_satisfied=18)
    for invalid in [{}, dict(full, error="timeout"), dict(atomic_total=0, atomic_satisfied=0),
                    dict(atomic_total=100000, atomic_satisfied=99999, qsemcov_pct=100)]:
        assert not saturated_oracle_focus(invalid, 1)
    for index in (1, 2):
        assert f"test_qsc_r{index}_" in saturated_oracle_focus(full, index)
import qsemcov
import run_exp2_eval as runner
from exp2_grading import grade_test_suite as real_grade


def _run_obs(tmp_path: Path, mod_name: str, mod_src: str, test_src: str) -> dict:
    mod_file = tmp_path / f"{mod_name}.py"
    mod_file.write_text(textwrap.dedent(mod_src), encoding="utf-8")
    return qsemcov.run_qsemcov(
        textwrap.dedent(test_src),
        mod_name,
        mod_file,
        Path(sys.executable),
        timeout_sec=60,
        extra_sys_path=[str(tmp_path)],
    )


def test_aic_hermitian_collapse_and_nonhermitian_active(tmp_path: Path):
    mod_src = """
        import numpy as np

        def apply_h(m):
            return m.H

        def apply_conj(a):
            return a.conj()
    """
    collapsed_suite = """
        import numpy as np
        import aic_mod

        def test_hermitian_and_real():
            h = np.asmatrix([[0, 1j], [-1j, 0]])
            np.testing.assert_array_equal(aic_mod.apply_h(h), h)
            r = np.array([1.0, 2.0])
            np.testing.assert_array_equal(aic_mod.apply_conj(r), r)
    """
    res_col = _run_obs(tmp_path, "aic_mod", mod_src, collapsed_suite)
    assert not res_col.get("error"), res_col
    by_op = {o["op"]: o for o in res_col["obligations"] if o["family"] == "AIC"}
    assert by_op[".H"]["status"] == "COLLAPSED"
    assert by_op["a.conj"]["status"] == "COLLAPSED"
    assert res_col["aic_collapsed"] == 2
    assert res_col["aic_satisfied"] == 0

    active_suite = """
        import numpy as np
        import aic_mod

        def test_nonhermitian_and_complex():
            m = np.asmatrix([[1.0, 1j], [0.0, 2.0]])
            assert not np.allclose(aic_mod.apply_h(m), m)
            c = np.array([1.0 + 2.0j, 3.0])
            assert not np.allclose(aic_mod.apply_conj(c), c)
    """
    res_sat = _run_obs(tmp_path, "aic_mod", mod_src, active_suite)
    assert not res_sat.get("error"), res_sat
    by_op2 = {o["op"]: o for o in res_sat["obligations"] if o["family"] == "AIC"}
    assert by_op2[".H"]["status"] == "SATISFIED"
    assert by_op2["a.conj"]["status"] == "SATISFIED"
    assert res_sat["aic_satisfied"] == 2


def test_aic_arbitrary_alias_bool_transpose_and_ring_scalar(tmp_path: Path):
    mod_src = """
        import numpy as np
        import numpy.linalg as my_custom_la

        class RingScalar:
            def __init__(self, re, im):
                self.re = re
                self.im = im
            def conj(self):
                return RingScalar(self.re, -self.im)
            def __complex__(self):
                return complex(self.re, self.im)

        def invert_mat(x):
            return my_custom_la.inv(x)

        def transpose_bool(mat):
            return np.transpose(mat)

        def conj_ring(z):
            return z.conj()
    """
    test_src = """
        import numpy as np
        import alias_ring_mod as m

        def test_all():
            # Non-self-inverse matrix via arbitrary alias `my_custom_la`
            res = m.invert_mat(np.array([[2.0, 0.0], [0.0, 4.0]]))
            np.testing.assert_allclose(res, np.diag([0.5, 0.25]))
            # Symmetric bool matrix -> COLLAPSED
            sym_b = np.array([[True, False], [False, True]], dtype=bool)
            assert m.transpose_bool(sym_b).shape == (2, 2)
            # Complex ring scalar -> SATISFIED via __complex__
            z = m.RingScalar(1.0, 2.0)
            assert complex(m.conj_ring(z)) == 1.0 - 2.0j
    """
    res = _run_obs(tmp_path, "alias_ring_mod", mod_src, test_src)
    assert not res.get("error"), res
    by_scope = {o["scope"]: o for o in res["obligations"] if o["family"] == "AIC"}
    assert by_scope["invert_mat"]["status"] == "SATISFIED"
    assert by_scope["transpose_bool"]["status"] == "COLLAPSED"
    assert by_scope["conj_ring"]["status"] == "SATISFIED"
    assert res["aic_unknown"] == 0


def test_aic_excludes_non_algebraic_hamiltonian_and_module_attrs(tmp_path: Path):
    mod_src = """
        import types
        import numpy as np

        FAKE_GATES = types.SimpleNamespace(H="HADAMARD_CONST")

        class BaseSolver:
            def __init__(self, ham):
                self.H = ham

        class ChildSolver(BaseSolver):
            def get_ham(self):
                return self.H

        class DirectSolver:
            def __init__(self, ham):
                self.H = ham
            def read_ham(self):
                return self.H

        def real_transpose(a):
            return a.T

        def read_gate_const():
            return FAKE_GATES.H
    """
    test_src = """
        import numpy as np
        import nonalg_mod as m

        def test_attrs():
            mat = np.array([[1.0, 2.0], [3.0, 4.0]])
            assert m.DirectSolver(mat).read_ham().shape == (2, 2)
            assert m.ChildSolver(mat).get_ham().shape == (2, 2)
            assert m.read_gate_const() == "HADAMARD_CONST"
            assert m.real_transpose(mat)[0, 1] == 3.0
    """
    res = _run_obs(tmp_path, "nonalg_mod", mod_src, test_src)
    assert not res.get("error"), res
    # Only `real_transpose`'s `a.T` should be counted in algebraic `aic_total`
    assert res["aic_total"] == 1
    assert res["aic_satisfied"] == 1
    assert res["aic_not_algebraic"] >= 2
    assert res["qsemcov_pct"] == 100.0


def test_tds_exact_dict_np_str_get_and_bulk_view(tmp_path: Path):
    mod_src = """
        DIRECT_TABLE = {"x": 1, "y": 2, "z": 3}
        BULK_TABLE = {"a": 10, "b": 20, "c": 30}

        def check_builtin_dict():
            return type(DIRECT_TABLE) is dict and type(BULK_TABLE) is dict

        def lookup_direct(k):
            assert "z" in DIRECT_TABLE  # membership alone must NOT count as read
            return DIRECT_TABLE[k]

        def lookup_get(k):
            return DIRECT_TABLE.get(k, -1)

        def iter_bulk():
            return sum(v for _, v in BULK_TABLE.items())
    """
    test_src = """
        import numpy as np
        import tds_mod as m

        def test_tables():
            assert m.check_builtin_dict()
            assert m.lookup_direct(np.str_("x")) == 1
            assert m.lookup_get("y") == 2
            assert m.lookup_get("missing") == -1
            assert m.iter_bulk() == 60
    """
    res = _run_obs(tmp_path, "tds_mod", mod_src, test_src)
    assert not res.get("error"), res
    tds = {o["lineno"]: o for o in res["obligations"] if o["family"] == "TDS"}
    direct = [o for o in tds.values() if "'x'" in o["keys"]][0]
    bulk = [o for o in tds.values() if "'a'" in o["keys"]][0]
    assert direct["hit_keys"] == ["'x'", "'y'"]
    assert direct["missed_keys"] == ["'z'"]
    assert direct["status"] == "NO_DIRECT_READ_FOR_SOME_KEYS"
    assert bulk["bulk_view_observed"] is True
    assert bulk["status"] == "BULK_VIEW_UNKNOWN"
    # Bulk-viewed table must not appear in `tds_starved` gaps
    assert len(res["gaps"]["tds_starved"]) == 1
    assert res["gaps"]["tds_starved"][0]["lineno"] == direct["lineno"]


def test_pcv_late_call_beyond_64_and_collapsed_case(tmp_path: Path):
    mod_src = """
        def phase_shift(x):
            return 1j * x

        def collapsed_phase(x):
            return 1j * x
    """
    test_src = """
        import pcv_mod as m

        def test_late_and_zero():
            for i in range(70):
                val = m.phase_shift(0.0 if i < 65 else 1.5)
                assert val == (0.0 if i < 65 else 1.5j)
            assert m.collapsed_phase(0.0) == 0.0
    """
    res = _run_obs(tmp_path, "pcv_mod", mod_src, test_src)
    assert not res.get("error"), res
    by_sc = {o["scope"]: o for o in res["obligations"] if o["family"] == "PCV"}
    assert by_sc["phase_shift"]["status"] == "SATISFIED"
    assert by_sc["phase_shift"]["max_imag"] == pytest.approx(1.5)
    assert by_sc["collapsed_phase"]["status"] == "COLLAPSED"
    assert by_sc["collapsed_phase"]["max_imag"] == 0.0


def test_fail_closed_on_failing_suite_and_unloaded_overlay(tmp_path: Path):
    mod_src = "def f(x):\n    return 1j * x\n"
    res_fail = _run_obs(tmp_path, "fc_mod", mod_src, "import fc_mod\ndef test_bad():\n    assert fc_mod.f(1) == 0\n")
    assert res_fail.get("error") == "incomplete measurement"
    assert res_fail.get("qsemcov_pct") is None

    res_unloaded = _run_obs(tmp_path, "fc_mod2", mod_src, "def test_no_import():\n    assert 1 + 1 == 2\n")
    assert res_unloaded.get("error") == "incomplete measurement"
    assert res_unloaded.get("overlay_loaded") is False
    assert res_unloaded.get("qsemcov_pct") is None


def test_shallow_oracle_ast_audit():
    sem = {
        "obligations": [
            {"family": "AIC", "scope": "weak_fn", "status": "SATISFIED"},
            {"family": "AIC", "scope": "strong_fn", "status": "SATISFIED"},
        ]
    }
    test_code = textwrap.dedent("""
        import numpy as np

        def test_weak():
            out = weak_fn(1 + 1j)
            assert out.shape == (2, 2)
            assert out is not None

        def test_strong():
            out = strong_fn(1 + 1j)
            np.testing.assert_allclose(out, np.eye(2))
    """)
    weak = qsemcov.audit_shallow_oracles_ast(test_code, sem)
    assert weak == ["weak_fn"]


def test_exp2_qsemcov_ladder_pipeline_and_freeze(tmp_path: Path, monkeypatch):
    src = tmp_path / "syn_qsc_target.py"
    src.write_text("import numpy as np\ndef op(x):\n    return np.conj(x)\n", encoding="utf-8")
    code = "import numpy as np\nfrom syn_qsc_target import op\n\ndef test_op():\n    assert np.allclose(op(1+2j), 1-2j)\n"

    mod = dict(
        module_import=src.stem,
        module_path=str(src),
        target_python=sys.executable,
        domain="quantum",
        framework="qiskit",
        exec_lines=3,
        branch_headers=0,
        frozen_mutants_quantum=1,
    )
    pool = [
        dict(
            mutant_id="m1",
            operator="QTM_CONJ_DAG_DROP",
            family="QUANTUM",
            lineno=3,
            equiv_risk="LOW",
            description="drop conj",
            mutated_source="import numpy as np\ndef op(x):\n    return x\n",
        )
    ]
    store.atomic_json(tmp_path / "exp2_manifest.json", {"quantum_modules": [mod]})
    store.atomic_json(tmp_path / "exp2_frozen_mutants.json", {src.stem: pool})

    def fake_base(m, *args):
        meta = {"total_tokens": 100, "api_calls": 1}
        return code, meta, dict(
            module_import=m["module_import"], base_code=code, base_test_names=["test_op"],
            accepted_snippets=[code], covered_lines=[2, 3], fp_cache={}, exc_cache={}, base_meta=meta,
        )

    def fake_p3(m, state, *args, **kw):
        return code, {
            **state["base_meta"],
            "p3_tokens": 50,
            "total_tokens": 150,
            "api_calls": 2,
            "p3_calls_used": 1,
            "qsemcov_initial_pct": 50.0,
            "qsemcov_final_pct": 100.0,
            "qsemcov_logs": [{"tag": "FINAL", "qsemcov_pct": 100.0, "error": ""}],
            "round_logs": [{"tag": "QSEMCOV_R1", "equiv_gate_status": "CLEAN", "equiv_gate_rejected": []}],
        }

    def good_eq(*args, **kwargs):
        counts = dict(triggered_tests=0, false_positive_tests=0, triggered_test_names=[], failing_tests=[])
        return dict(
            incomplete=False, total_triggered_checks=0, total_false_positives=0,
            per_transform={k: counts.copy() for k in runner.CONFIRMED_TRANSFORMS},
            uncertain_contract_audit=counts.copy(),
        )

    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(runner, "_collect_env_lock", lambda *a: {})
    monkeypatch.setattr(runner, "load_env", lambda *a: {})
    monkeypatch.setattr(runner, "grade_test_suite", real_grade)
    monkeypatch.setattr(runner, "evaluate_equiv_fp", good_eq)
    monkeypatch.setattr(runner, "_generate_base", fake_base)
    monkeypatch.setattr(runner, "run_p3_base_extra4", fake_p3)
    monkeypatch.setattr(runner, "run_p3_g2_clean_fresh", fake_p3)
    monkeypatch.setattr(runner, "run_p3_fixed_contract_eqgate", fake_p3)
    monkeypatch.setattr(runner, "run_p3_qsemcov", fake_p3)

    monkeypatch.setattr(
        sys, "argv",
        ["exp2", "--exp2-dir", str(tmp_path), "--runs-dir", str(tmp_path / "runs"),
         "--out-dir", str(tmp_path / "out"), "--mode", "qsemcov_ladder", "--workers", "2"],
    )
    runner.main()

    summary = store.read_json(tmp_path / "out" / "exp2_statistical_summary.json")
    assert summary["status"] == "complete"
    assert set(summary["methods"]) == set(runner.QSEMCOV_LADDER_ARMS)
    assert "G2_clean_fresh" in summary["paired_vs_qsemcov"]
    assert summary["qsemcov_telemetry"]["avg_qsemcov_initial_pct"] == 50.0
    assert summary["qsemcov_telemetry"]["avg_qsemcov_final_pct"] == 100.0
    freeze = store.read_json(tmp_path / "runs" / store.FREEZE)
    assert "qsemcov.py" in freeze["files"]
    assert (tmp_path / "out" / store.FINAL).is_file()
