# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, sigmaz, sigmax, basis, settings
from qutip.measurement import measurement_statistics_observable

def test_measurement_statistics_observable_basic_s0_1():
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == len(projectors) == len(probabilities)
    assert values == [1.0]
    assert probabilities == [1.0]
    assert isinstance(projectors[0], Qobj)

def test_measurement_statistics_observable_explicit_tol_s0_2():
    state = basis(2, 1)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op, tol=1e-08)
    assert values == [-1.0]
    assert probabilities == [1.0]

def test_measurement_statistics_observable_degenerate_s0_3():
    state = basis(2, 0)
    op = Qobj(np.eye(2))
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 1
    assert values == [1.0]
    assert probabilities == [1.0]
    assert projectors[0] == Qobj(np.eye(2))

def test_measurement_statistics_observable_zero_probability_s0_4():
    state = basis(2, 0)
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert values == [1.0]
    assert probabilities == [1.0]

def test_measurement_statistics_observable_density_matrix_s0_5():
    state = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert values == [1.0]
    assert probabilities == [1.0]

def test_measurement_statistics_observable_non_hermitian_density_matrix_s0_6():
    state = Qobj(np.array([[0.5, 0.5j], [0.5j, 0.5]], dtype=complex))
    op = sigmax()
    with pytest.raises(TypeError, match='Not defined for non-hermitian'):
        measurement_statistics_observable(state, op)

def test_measurement_statistics_observable_complex_small_imag_s0_7():
    state = Qobj(np.array([[0.5, 0.5j], [-0.5j, 0.5]], dtype=complex))
    op = sigmax()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == 2
    assert all((abs(p - 0.5) < 1e-09 for p in probabilities))
    assert all((np.isreal(p) for p in probabilities))

def test_measurement_statistics_observable_verify_input_errors_s0_8():
    state = basis(2, 0)
    with pytest.raises(TypeError):
        measurement_statistics_observable(state, 'not a qobj')
    with pytest.raises(TypeError):
        measurement_statistics_observable('not a qobj', sigmaz())

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, basis, sigmax, sigmay, sigmaz, qeye, ket2dm
from qutip.measurement import measurement_statistics_povm

def test_povm_kets_branch_and_ket_state_s1_1():
    """Cover lines 173-174 (kets branch) and 185-186 (state.isket branch)."""
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert len(collapsed_states) == 2
    assert len(probabilities) == 2
    assert probabilities[0] == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(0.0)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None
    assert collapsed_states[0].overlap(basis(2, 0)) == pytest.approx(1.0)

def test_povm_operators_ket_state_s1_2():
    """Cover lines 176-179, 181-182 (identity passes) and 185-186 (ket branch)."""
    state = basis(2, 0)
    ops = [Qobj(np.array([[1, 0], [0, 0]])), Qobj(np.array([[0, 0], [0, 1]]))]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(0.0)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None

def test_povm_density_matrix_state_s1_3():
    """Cover lines 187-188 (else branch -> density matrix)."""
    state = ket2dm(basis(2, 0))
    ops = [Qobj(np.array([[1, 0], [0, 0]])), Qobj(np.array([[0, 0], [0, 1]]))]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(0.0)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None
    assert collapsed_states[0].isoper

def test_povm_operators_do_not_sum_to_identity_s1_4():
    """Cover lines 181-183 (identity check fails -> ValueError)."""
    state = basis(2, 0)
    ops = [Qobj(np.array([[1, 0], [0, 0]])), Qobj(np.array([[1, 0], [0, 0]]))]
    with pytest.raises(ValueError, match='measurement operators must sum to identity'):
        measurement_statistics_povm(state, ops)

def test_povm_kets_density_matrix_state_s1_5():
    """Cover kets branch (173-174) combined with density matrix state (187-188)."""
    state = ket2dm(basis(2, 0))
    ops = [basis(2, 0), basis(2, 1)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops)
    assert probabilities[0] == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(0.0)
    assert collapsed_states[0] is not None
    assert collapsed_states[1] is None
    assert collapsed_states[0].isoper

def test_povm_tol_parameter_ket_s1_6():
    """Cover the tol parameter path in the ket branch."""
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops, tol=1e-10)
    assert probabilities[0] == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(0.0)

def test_povm_tol_parameter_dm_s1_7():
    """Cover the tol parameter path in the density matrix branch."""
    state = ket2dm(basis(2, 0))
    ops = [basis(2, 0), basis(2, 1)]
    collapsed_states, probabilities = measurement_statistics_povm(state, ops, tol=1e-10)
    assert probabilities[0] == pytest.approx(1.0)
    assert probabilities[1] == pytest.approx(0.0)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.measurement import measure_observable

def test_measure_observable_ket_s2_1(monkeypatch):
    state = qutip.basis(2, 0)
    op = qutip.sigmaz()
    monkeypatch.setattr(np.random, 'choice', lambda *a, **k: 0)
    value, new_state = measure_observable(state, op)
    assert value == pytest.approx(1.0)
    assert new_state.isket
    assert new_state.shape == (2, 1)

def test_measure_observable_dm_s2_2(monkeypatch):
    state = qutip.ket2dm(qutip.basis(2, 1))
    op = qutip.sigmax()
    monkeypatch.setattr(np.random, 'choice', lambda *a, **k: 0)
    value, new_state = measure_observable(state, op)
    assert value == pytest.approx(-1.0)
    assert new_state.isoper
    assert new_state.shape == (2, 2)
    assert new_state.tr() == pytest.approx(1.0)

# === Segment 3 ===
import numpy as np
from qutip import Qobj, basis, sigmaz
from qutip.measurement import measurement_statistics, measurement_statistics_observable, measurement_statistics_povm

def _assert_results_equal(result, expected):
    assert len(result) == len(expected)
    for got, exp in zip(result, expected):
        if isinstance(got, Qobj) or isinstance(exp, Qobj):
            assert got == exp
        elif got is None or exp is None:
            assert got is exp
        elif isinstance(got, (list, tuple)):
            _assert_results_equal(got, exp)
        else:
            assert np.allclose(got, exp)

def test_measurement_statistics_observable_dispatch_s3_1():
    """Line 408-409: ops is a Qobj -> observable branch."""
    state = basis(2, 0)
    obs = sigmaz()
    result = measurement_statistics(state, obs)
    expected = measurement_statistics_observable(state, obs)
    _assert_results_equal(result, expected)

def test_measurement_statistics_povm_dispatch_s3_2():
    """Line 410-411: ops is iterable -> povm branch."""
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    result = measurement_statistics(state, ops)
    expected = measurement_statistics_povm(state, ops)
    _assert_results_equal(result, expected)

def test_measurement_statistics_observable_dispatch_with_tol_s3_3():
    """Observable branch with explicit tol argument."""
    state = basis(2, 0)
    obs = sigmaz()
    result = measurement_statistics(state, obs, tol=1e-08)
    expected = measurement_statistics_observable(state, obs, tol=1e-08)
    _assert_results_equal(result, expected)

def test_measurement_statistics_povm_dispatch_with_tol_s3_4():
    """POVM branch with explicit tol argument."""
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    result = measurement_statistics(state, ops, tol=1e-08)
    expected = measurement_statistics_povm(state, ops, tol=1e-08)
    _assert_results_equal(result, expected)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, sigmaz, sigmax, ket2dm
from qutip.measurement import measure, measure_observable, measure_povm

def test_measure_dispatches_observable_for_qobj_s4_1(monkeypatch):
    """When ops is a Qobj, measure() must dispatch to measure_observable."""
    state = basis(2, 0)
    op = sigmaz()
    calls = {}

    def fake_measure_observable(state, ops, tol):
        calls['args'] = (state, ops, tol)
        return ('observable_result', state)

    def fake_measure_povm(state, ops, tol):
        calls['povm_called'] = True
        return ('povm_result', state)
    monkeypatch.setattr(qutip.measurement, 'measure_observable', fake_measure_observable)
    monkeypatch.setattr(qutip.measurement, 'measure_povm', fake_measure_povm)
    result = measure(state, op, tol=1e-08)
    assert result == ('observable_result', state)
    assert 'povm_called' not in calls
    assert calls['args'][0] is state
    assert calls['args'][1] is op
    assert calls['args'][2] == 1e-08

def test_measure_dispatches_povm_for_iterable_s4_2(monkeypatch):
    """When ops is not a Qobj (iterable), measure() must dispatch to measure_povm."""
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    calls = {}

    def fake_measure_observable(state, ops, tol):
        calls['observable_called'] = True
        return ('observable_result', state)

    def fake_measure_povm(state, ops, tol):
        calls['args'] = (state, ops, tol)
        return ('povm_result', state)
    monkeypatch.setattr(qutip.measurement, 'measure_observable', fake_measure_observable)
    monkeypatch.setattr(qutip.measurement, 'measure_povm', fake_measure_povm)
    result = measure(state, ops, tol=1e-08)
    assert result == ('povm_result', state)
    assert 'observable_called' not in calls
    assert calls['args'][0] is state
    assert calls['args'][1] is ops
    assert calls['args'][2] == 1e-08

def test_measure_observable_branch_real_s4_3(monkeypatch):
    """End-to-end: measure() with a Qobj observable returns eigenvalue and state."""
    state = basis(2, 0)
    op = sigmaz()
    monkeypatch.setattr(np.random, 'choice', lambda *a, **k: 0)
    value, new_state = measure(state, op)
    assert value == pytest.approx(1.0)
    assert isinstance(new_state, Qobj)
    assert new_state.isket
    assert new_state == basis(2, 0)

def test_measure_povm_branch_real_s4_4(monkeypatch):
    """End-to-end: measure() with an iterable of ops returns index and state."""
    state = basis(2, 0)
    ops = [basis(2, 0), basis(2, 1)]
    monkeypatch.setattr(np.random, 'choice', lambda *a, **k: 0)
    index, new_state = measure(state, ops)
    assert index == 0
    assert isinstance(new_state, Qobj)
    assert new_state.isket
    assert new_state == basis(2, 0)

def test_measure_povm_branch_density_matrix_s4_5(monkeypatch):
    """measure() with iterable ops on a density matrix returns index and dm state."""
    state = ket2dm(basis(2, 1))
    ops = [basis(2, 0), basis(2, 1)]
    monkeypatch.setattr(np.random, 'choice', lambda *a, **k: 1)
    index, new_state = measure(state, ops)
    assert index == 1
    assert isinstance(new_state, Qobj)
    assert not new_state.isket
    assert new_state == ket2dm(basis(2, 1))

# === Segment 5 ===
import pytest
from qutip import Qobj, basis, sigmax, tensor, qeye

def test_verify_input_op_not_operator_s5_1():
    """Line 23: op is a Qobj but not an operator (e.g. a ket)."""
    from qutip.measurement import _verify_input
    op = basis(2, 0)
    state = basis(2, 0)
    assert not op.isoper
    with pytest.raises(ValueError, match='op must be all operators or all kets'):
        _verify_input(op, state)

def test_verify_input_ket_dims_incompatible_s5_2():
    """Line 28: state is a ket and op/state dims are incompatible."""
    from qutip.measurement import _verify_input
    op = tensor(sigmax(), qeye(2))
    state = basis(2, 0)
    assert state.isket
    assert op._dims.from_ != state._dims.to_
    with pytest.raises(ValueError, match='op and state dims should be compatible'):
        _verify_input(op, state)

def test_verify_input_oper_dims_mismatch_s5_3():
    """Line 32: state is an operator and op/state dims do not match."""
    from qutip.measurement import _verify_input
    op = tensor(sigmax(), qeye(2))
    state = sigmax()
    assert state.isoper
    assert op._dims != state._dims
    with pytest.raises(ValueError, match='op and state dims should match'):
        _verify_input(op, state)

def test_verify_input_state_not_ket_or_oper_s5_4():
    """Line 36: state is neither a ket nor a density matrix."""
    from qutip.measurement import _verify_input
    op = sigmax()
    state = basis(2, 0).dag()
    assert not state.isket
    assert not state.isoper
    with pytest.raises(ValueError, match='state must be a ket or a density matrix'):
        _verify_input(op, state)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, sigmaz, sigmax, basis
import qutip.measurement as measurement
from qutip.measurement import measurement_statistics_observable

def test_measurement_statistics_observable_complex_probability_s6_1(monkeypatch):

    def fake_expect(op, state):
        return np.complex128(0.5 + 0j)
    monkeypatch.setattr(measurement, 'expect', fake_expect)
    state = basis(2, 0).proj()
    op = sigmaz()
    values, projectors, probabilities = measurement_statistics_observable(state, op)
    assert len(values) == len(projectors) == len(probabilities) == 2
    for p in probabilities:
        assert not np.iscomplexobj(p)
        assert np.isreal(p)
    assert np.isclose(sum(probabilities), 1.0)
    assert np.allclose(sorted(values), [-1.0, 1.0])
    assert np.allclose(sorted(probabilities), [0.5, 0.5])

def test_measurement_statistics_observable_non_hermitian_raises_s6_2(monkeypatch):

    def fake_expect(op, state):
        return np.complex128(0.5 + 0.5j)
    monkeypatch.setattr(measurement, 'expect', fake_expect)
    state = basis(2, 0).proj()
    op = sigmaz()
    with pytest.raises(TypeError):
        measurement_statistics_observable(state, op)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip.measurement import _measurement_statistics_povm_dm

def test_measurement_statistics_povm_dm_complex_trace_raises_s7_1():
    """Non-hermitian density matrix -> complex trace with large imaginary part
    should raise TypeError (lines 126-127)."""
    rho = qutip.Qobj(np.array([[0.5 + 0.5j, 0.0], [0.0, 0.5]], dtype=complex))
    op = qutip.qeye(2)
    with pytest.raises(TypeError, match='Not defined for non-hermitian'):
        _measurement_statistics_povm_dm(rho, [op])

def test_measurement_statistics_povm_dm_complex_trace_real_part_s7_2():
    """Complex trace whose imaginary part is within tolerance should be
    converted to its real part (lines 126-128) and used normally."""
    rho = qutip.Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    op = qutip.qeye(2)
    orig_tr = qutip.Qobj.tr

    def fake_tr(self):
        val = orig_tr(self)
        return complex(np.real(val), 1e-15)
    qutip.Qobj.tr = fake_tr
    try:
        collapsed_states, probabilities = _measurement_statistics_povm_dm(rho, [op], tol=1e-10)
    finally:
        qutip.Qobj.tr = orig_tr
    assert len(probabilities) == 1
    assert probabilities[0] == pytest.approx(1.0)
    assert not np.iscomplexobj(probabilities[0])
    assert collapsed_states[0] is not None
    assert collapsed_states[0].tr() == pytest.approx(1.0)

def test_measurement_statistics_povm_dm_complex_trace_real_part_below_tol_s7_3():
    """Complex trace with imaginary part within tol, and probability below
    tol, should append None and 0.0 (covers the else branch after line 128)."""
    rho = qutip.Qobj(np.array([[0.0, 0.0], [0.0, 0.0]], dtype=complex))
    op = qutip.qeye(2)
    orig_tr = qutip.Qobj.tr

    def fake_tr(self):
        val = orig_tr(self)
        return complex(np.real(val), 1e-15)
    qutip.Qobj.tr = fake_tr
    try:
        collapsed_states, probabilities = _measurement_statistics_povm_dm(rho, [op], tol=1e-10)
    finally:
        qutip.Qobj.tr = orig_tr
    assert probabilities == [0.0]
    assert collapsed_states == [None]
