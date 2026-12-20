from pathlib import Path
from full_suite_gate import candidate, refine, _passes

PY = Path(__file__).resolve().parents[1] / ".venv-quantum/Scripts/python.exe"
MOD = "qiskit.synthesis.permutation.permutation_full"
CODE = """
import numpy as np
from qiskit.quantum_info import Operator
from qiskit.synthesis.permutation.permutation_full import synth_permutation_basic

def check_standalone(circuit):
    actual = Operator(circuit).data
    assert np.allclose(actual, np.eye(4), atol=1e-9)

def test_identity():
    check_standalone(synth_permutation_basic([0,1]))

def test_exact_coordinate():
    assert np.allclose([1,0], [1,0])
"""

def test_discovery_limits_repair_to_standalone_calls():
    from full_suite_gate import discover_scopes
    src = CODE.replace("actual = Operator(circuit).data", "op = Operator(circuit)\n    assert op.data.shape == expected.shape")
    src = src.replace("check_standalone(circuit)", "check_standalone(circuit, expected)")
    src = src.replace("actual, np.eye(4)", "op.data, expected")
    src = src.replace("check_standalone(synth_permutation_basic([0,1]))",
                      "c = synth_permutation_basic([0,1])\n    check_standalone(c, np.eye(4))")
    api = ["synth_permutation_basic"]
    assert discover_scopes(src, MOD, api) == ["check_standalone"]
    assert not discover_scopes(src, MOD, [])
    assert not discover_scopes(src, MOD, ["basis"])
    assert not discover_scopes(src + "\ndef test_embed():\n    check_standalone(other(), np.eye(4))", MOD, api)
    assert not discover_scopes(src.replace("check_standalone(c,", "c.to_gate().control()\n    check_standalone(c,"), MOD, api)


def test_shared_comparator_specializes_only_standalone_call():
    code = """
import numpy as np
from qiskit.quantum_info import Operator
from qiskit.synthesis.permutation.permutation_full import synth_permutation_basic

def compare(circuit, expected, atol=1e-8):
    op = Operator(circuit)
    assert op.data.shape == expected.shape
    assert np.allclose(op.data, expected, atol=atol)

def test_standalone():
    c = synth_permutation_basic([1, 0])
    compare(c, np.eye(4)[[0, 2, 1, 3]])

def test_exact():
    from qiskit import QuantumCircuit
    compare(QuantumCircuit(2), np.eye(4))
"""
    out, audit = refine(code, MOD, PY, apis=["synth_permutation_basic"])
    assert audit["status"] == "repaired", audit
    assert [r["test"] for r in audit["specialized_calls"]] == ["test_standalone"]
    assert "compare(QuantumCircuit(2), np.eye(4))" in out
    assert not _passes(out.replace("compare(QuantumCircuit(2), np.eye(4))",
                                   "compare(QuantumCircuit(2), 1j * np.eye(4))"), PY)
    assert not _passes(out.replace("synth_permutation_basic([1, 0])",
                                   "synth_permutation_basic([0, 1])"), PY)


def test_fail_closed():
    assert candidate(CODE, []) == CODE
    assert candidate(CODE, ["test_identity"]) == CODE
    out = candidate(CODE, ["check_standalone"])
    assert "assert np.allclose([1,0], [1,0])" in out
    assert candidate(out, ["check_standalone"]) == out

def test_gate():
    new, report = refine(CODE, MOD, PY, ["check_standalone"])
    print(report)
    assert report["status"] == "repaired"
    assert new.count("def test_") == CODE.count("def test_")
    faulty = new.replace("check_standalone(synth_permutation_basic([0,1]))",
                         "c = synth_permutation_basic([0, 1]); c.z(0); check_standalone(c)")
    assert faulty != new and not _passes(faulty, PY)


def test_rewrite_preserves_source_outside_selected_call():
    code = CODE.replace("assert np.allclose(actual", "label = '相位'; assert np.allclose(actual")
    expected = code.replace("assert np.allclose(actual", "assert _quprobe_phase_close(actual")
    out = candidate(code, ["check_standalone"])
    assert out.startswith(expected + "\n")

def test_independent_scoring():
    from equiv_fp_eval import evaluate_equiv_fp
    for src, expected in [(CODE, 1), (candidate(CODE, ["check_standalone"]), 0)]:
        result = evaluate_equiv_fp(src, MOD, PY, transforms=["EQ_CIRCUIT_GLOBAL_PHASE"])
        assert not result["incomplete"], result
        assert result["total_triggered_checks"] == 1
        assert result["total_false_positives"] == expected


def test_independent_scoring_nonidentity_circuit():
    from equiv_fp_eval import evaluate_equiv_fp
    code = CODE.replace("np.eye(4)", "np.eye(4)[[0, 2, 1, 3]]").replace(
        "synth_permutation_basic([0,1])", "synth_permutation_basic([1,0])")
    repaired = candidate(code, ["check_standalone"])
    assert _passes(code, PY) and _passes(repaired, PY)
    for suite, false_positives in [(code, 1), (repaired, 0)]:
        result = evaluate_equiv_fp(suite, MOD, PY, transforms=["EQ_CIRCUIT_GLOBAL_PHASE"])
        assert not result["incomplete"], result
        assert result["total_triggered_checks"] == 1
        assert result["total_false_positives"] == false_positives
    wrong_permutation = repaired.replace("synth_permutation_basic([1,0])",
                                         "synth_permutation_basic([0,1])")
    assert not _passes(wrong_permutation, PY)


def test_full_gate_on_fourier_synthesis():
    from equiv_fp_eval import evaluate_equiv_fp
    module = "qiskit.synthesis.qft.qft_decompose_full"
    code = """
import numpy as np
from qiskit.quantum_info import Operator
from qiskit.synthesis.qft.qft_decompose_full import synth_qft_full

def test_standalone_fourier_transform():
    indices = np.arange(4)
    expected = np.exp(2j * np.pi * np.outer(indices, indices) / 4) / 2
    assert np.allclose(Operator(synth_qft_full(2)).data, expected, atol=1e-9)
"""
    repaired, audit = refine(code, module, PY, ["test_standalone_fourier_transform"])
    assert audit["status"] == "repaired", audit
    for suite, expected in [(code, 1), (repaired, 0)]:
        result = evaluate_equiv_fp(suite, module, PY, transforms=["EQ_CIRCUIT_GLOBAL_PHASE"])
        assert not result["incomplete"], result
        assert result["total_triggered_checks"] == 1
        assert result["total_false_positives"] == expected
    assert not _passes(repaired.replace("synth_qft_full(2)", "synth_qft_full(2, inverse=True)"), PY)

def test_oracle_keeps_relative_phase_scale_and_shape():
    import numpy as np
    from full_suite_gate import _HELPER
    namespace = {}
    exec(_HELPER, namespace)
    close = namespace["_quprobe_phase_close"]
    expected = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    assert close(np.exp(0.73j) * expected, expected)
    assert not close(1.1 * expected, expected)
    assert not close(np.diag([1, -1]) @ expected, expected)
    assert not close(expected.conj(), expected)
    assert not close(expected[:, 0], expected)
    assert not close(np.full_like(expected, np.nan), expected)


def test_shared_helper_and_untriggered_scope_are_preserved(monkeypatch):
    import full_suite_gate as gate
    code = CODE + "\ndef test_canonical():\n    check_standalone(synth_permutation_basic([0,1]))\n"
    monkeypatch.setattr(gate, "_passes", lambda *args: True)
    def fake(*args, **kwargs):
        return "", [{"name":"test_identity", "transform":"GLOBAL_PHASE_CIRCUIT"}], {"status":"REJECTED_SOME"}
    monkeypatch.setattr(gate, "filter_equiv_stable_tests", fake)
    unchanged, audit = refine(code, MOD, PY, ["check_standalone", "test_exact_coordinate"])
    assert unchanged == code and audit["status"] == "unchanged"


def test_trigger_loss_rolls_back(monkeypatch):
    import full_suite_gate as gate
    monkeypatch.setattr(gate, "_passes", lambda *args: True)
    def fake(src, *args, **kwargs):
        if "_quprobe_phase_close" in src:
            return "", [], {"status":"VERIFIED_CLEAN", "triggered_by_eq":{}}
        return "", [{"name":"test_identity","transform":"GLOBAL_PHASE_CIRCUIT"}], {
            "status":"REJECTED_SOME", "triggered_by_eq":{"GLOBAL_PHASE_CIRCUIT":["test_identity"]}}
    monkeypatch.setattr(gate, "filter_equiv_stable_tests", fake)
    unchanged, audit = refine(CODE, MOD, PY, ["check_standalone"])
    assert unchanged == CODE and audit["status"] == "unchanged"


def test_partial_repair_requires_strict_subset(monkeypatch):
    import full_suite_gate as gate
    monkeypatch.setattr(gate, "_passes", lambda *args: True)
    transform = "GLOBAL_PHASE_CIRCUIT"
    nodes = ["test_identity", "test_other", "test_new"]
    def check(src, *args, **kwargs):
        failed = remaining if "_quprobe_phase_close" in src else nodes[:2]
        rejected = [{"name": name, "transform": transform} for name in failed]
        return "", rejected, {"status": "REJECTED_SOME", "checks": {
            transform: {"triggered": nodes, "failed": failed, "rc": 1}}}
    monkeypatch.setattr(gate, "filter_equiv_stable_tests", check)
    for remaining, status in [(["test_other"], "partial_repair"), (["test_new"], "unchanged")]:
        output, audit = refine(CODE, MOD, PY, ["check_standalone"])
        assert audit["status"] == status
        assert (output == CODE) == (status == "unchanged")
