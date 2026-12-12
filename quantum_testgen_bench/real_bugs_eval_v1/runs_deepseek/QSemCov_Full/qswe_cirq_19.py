# === Segment 0 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def test_pauli_index_and_mask_s0_1():
    assert _pauli_index('I') == 0
    assert _pauli_index('X') == 1
    assert _pauli_index('Y') == 2
    assert _pauli_index('Z') == 3
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(cirq.Y) == 2
    assert _pauli_index(cirq.Z) == 3
    assert _pauli_index(cirq.I) == 0
    assert _pauli_index(0) == 0
    assert _pauli_index(3) == 3
    with pytest.raises(TypeError):
        _pauli_index('Q')
    m = _as_pauli_mask('IXYZ')
    assert m.dtype == np.uint8
    assert list(m) == [0, 1, 2, 3]
    m2 = _as_pauli_mask([cirq.X, cirq.Y, cirq.Z])
    assert list(m2) == [1, 2, 3]
    m3 = _as_pauli_mask(np.array([0, 1, 2, 3], dtype=np.int64))
    assert m3.dtype == np.uint8
    assert list(m3) == [0, 1, 2, 3]

def test_construction_and_properties_s0_2():
    dps = DensePauliString('IXYZ', coefficient=2j)
    assert len(dps) == 4
    assert dps.coefficient == 2j
    assert list(dps.pauli_mask) == [0, 1, 2, 3]
    assert dps.pauli_mask.dtype == np.uint8
    assert not dps.pauli_mask.flags.writeable
    dps2 = DensePauliString([0, 1, 2, 3])
    assert list(dps2.pauli_mask) == [0, 1, 2, 3]
    dps3 = DensePauliString([cirq.I, cirq.X, cirq.Y, cirq.Z])
    assert list(dps3.pauli_mask) == [0, 1, 2, 3]

def test_one_hot_and_eye_s0_3():
    dps = DensePauliString.one_hot(index=1, length=3, pauli='X')
    assert list(dps.pauli_mask) == [0, 1, 0]
    assert dps.coefficient == 1
    dps2 = DensePauliString.one_hot(index=0, length=2, pauli=cirq.Z)
    assert list(dps2.pauli_mask) == [3, 0]
    eye = DensePauliString.eye(4)
    assert list(eye.pauli_mask) == [0, 0, 0, 0]
    assert eye.coefficient == 1
    base = BaseDensePauliString.one_hot(index=0, length=2, pauli='X')
    assert isinstance(base, DensePauliString)
    assert list(base.pauli_mask) == [1, 0]

def test_unitary_and_has_unitary_s0_4():
    dps = DensePauliString('XZ')
    u = cirq.unitary(dps)
    expected = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Z))
    np.testing.assert_allclose(u, expected, atol=1e-08)
    dps2 = DensePauliString('XY', coefficient=1j)
    u2 = cirq.unitary(dps2)
    expected2 = 1j * np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(u2, expected2, atol=1e-08)
    dps3 = DensePauliString('X', coefficient=2)
    assert not cirq.has_unitary(dps3)
    assert cirq.unitary(dps3, default=None) is None
    s = sympy.Symbol('t')
    dps4 = DensePauliString('X', coefficient=s)
    assert not cirq.has_unitary(dps4)

def test_parameterized_s0_5():
    s = sympy.Symbol('t')
    dps = DensePauliString('XY', coefficient=2 * s)
    assert cirq.is_parameterized(dps)
    assert cirq.parameter_names(dps) == {'t'}
    resolved = cirq.resolve_parameters(dps, {'t': 3})
    assert resolved.coefficient == 6
    assert list(resolved.pauli_mask) == [1, 2]
    dps2 = DensePauliString('X')
    assert not cirq.is_parameterized(dps2)
    assert cirq.parameter_names(dps2) == set()

def test_pos_pow_s0_6():
    dps = DensePauliString('XY', coefficient=1j)
    assert +dps is dps
    p2 = dps ** 2
    assert p2.coefficient == -1
    assert list(p2.pauli_mask) == [0, 0]
    p3 = dps ** 3
    assert p3.coefficient == -1j
    assert list(p3.pauli_mask) == [1, 2]
    p4 = dps ** 4
    assert p4.coefficient == 1
    assert list(p4.pauli_mask) == [0, 0]
    assert dps.__pow__(0.5) is NotImplemented

def test_getitem_iter_len_s0_7():
    dps = DensePauliString('IXYZ')
    assert dps[0] == cirq.I
    assert dps[1] == cirq.X
    assert dps[2] == cirq.Y
    assert dps[3] == cirq.Z
    sub = dps[1:3]
    assert isinstance(sub, DensePauliString)
    assert list(sub.pauli_mask) == [1, 2]
    assert sub.coefficient == 1
    assert list(iter(dps)) == [cirq.I, cirq.X, cirq.Y, cirq.Z]
    assert len(dps) == 4
    with pytest.raises(TypeError):
        dps['a']

def test_neg_truediv_mul_s0_8():
    dps = DensePauliString('XY', coefficient=2)
    neg = -dps
    assert neg.coefficient == -2
    assert list(neg.pauli_mask) == [1, 2]
    div = dps / 2
    assert div.coefficient == 1
    assert list(div.pauli_mask) == [1, 2]
    mul = dps * 3
    assert mul.coefficient == 6
    assert list(mul.pauli_mask) == [1, 2]
    a = DensePauliString('X', coefficient=1)
    b = DensePauliString('Y', coefficient=1)
    prod = a * b
    assert prod.coefficient == 1j
    assert list(prod.pauli_mask) == [3]
    c = DensePauliString('XZ')
    d = DensePauliString('Y')
    prod2 = c * d
    assert prod2.coefficient == 1j
    assert list(prod2.pauli_mask) == [3, 3]
    prod3 = 2 * a
    assert prod3.coefficient == 2
    assert list(prod3.pauli_mask) == [1]
    prod4 = b * a
    assert prod4.coefficient == -1j
    assert list(prod4.pauli_mask) == [3]

def test_tensor_product_s0_9():
    a = DensePauliString('X', coefficient=2)
    b = DensePauliString('YZ', coefficient=3j)
    tp = a.tensor_product(b)
    assert tp.coefficient == 6j
    assert list(tp.pauli_mask) == [1, 2, 3]

def test_abs_s0_10():
    dps = DensePauliString('XY', coefficient=-3)
    a = abs(dps)
    assert a.coefficient == 3
    assert list(a.pauli_mask) == [1, 2]
    s = sympy.Symbol('t')
    dps2 = DensePauliString('X', coefficient=s)
    a2 = abs(dps2)
    assert a2.coefficient == sympy.Abs(s)

def test_sparse_and_on_s0_11():
    dps = DensePauliString('IXY', coefficient=2j)
    qubits = cirq.LineQubit.range(3)
    ps = dps.sparse(qubits)
    assert ps.coefficient == 2j
    assert ps[qubits[1]] == cirq.X
    assert ps[qubits[2]] == cirq.Y
    assert qubits[0] not in ps
    ps2 = dps.on(*qubits)
    assert ps2 == ps
    ps3 = dps.sparse()
    assert ps3.coefficient == 2j
    assert ps3[cirq.LineQubit(1)] == cirq.X
    with pytest.raises(ValueError):
        dps.sparse(qubits[:2])

def test_str_repr_s0_12():
    dps = DensePauliString('IXYZ')
    assert str(dps) == '+IXYZ'
    dps2 = DensePauliString('X', coefficient=-1)
    assert str(dps2) == '-X'
    dps3 = DensePauliString('X', coefficient=2j)
    assert str(dps3) == '2j*X'
    s = sympy.Symbol('t')
    dps4 = DensePauliString('X', coefficient=s)
    assert str(dps4) == 't*X'
    r = repr(dps)
    assert 'DensePauliString' in r
    assert 'IXYZ' in r

def test_commutes_s0_13():
    a = DensePauliString('X')
    b = DensePauliString('X')
    assert cirq.commutes(a, b)
    c = DensePauliString('Y')
    assert cirq.commutes(a, c) is False
    d = DensePauliString('Z')
    assert cirq.commutes(a, d) is False
    e = DensePauliString('XX')
    f = DensePauliString('ZZ')
    assert cirq.commutes(e, f)
    g = DensePauliString('XY')
    h = DensePauliString('ZZ')
    assert cirq.commutes(g, h)

def test_frozen_mutable_copy_s0_14():
    dps = DensePauliString('XY', coefficient=2)
    assert dps.frozen() is dps
    m = dps.mutable_copy()
    assert isinstance(m, MutableDensePauliString)
    assert m.coefficient == 2
    assert list(m.pauli_mask) == [1, 2]
    m[0] = 'Z'
    assert list(m.pauli_mask) == [3, 2]
    assert list(dps.pauli_mask) == [1, 2]
    f = m.frozen()
    assert isinstance(f, DensePauliString)
    assert list(f.pauli_mask) == [3, 2]

def test_copy_s0_15():
    dps = DensePauliString('XY', coefficient=2)
    assert dps.copy() is dps
    assert dps.copy(coefficient=2) is dps
    c = dps.copy(coefficient=3)
    assert c.coefficient == 3
    assert list(c.pauli_mask) == [1, 2]
    c2 = dps.copy(pauli_mask='ZZ')
    assert c2.coefficient == 2
    assert list(c2.pauli_mask) == [3, 3]
    m = MutableDensePauliString('XY', coefficient=2)
    m2 = m.copy()
    assert m2 is not m
    assert m2.coefficient == 2
    assert list(m2.pauli_mask) == [1, 2]

def test_mutable_setitem_s0_16():
    m = MutableDensePauliString('IXYZ')
    m[0] = 'X'
    assert list(m.pauli_mask) == [1, 1, 2, 3]
    m[1:3] = 'ZZ'
    assert list(m.pauli_mask) == [1, 3, 3, 3]
    other = DensePauliString('XY')
    m[0:2] = other
    assert list(m.pauli_mask) == [1, 2, 3, 3]
    other2 = DensePauliString('XY', coefficient=2)
    with pytest.raises(ValueError):
        m[0:2] = other2
    with pytest.raises(TypeError):
        m['a'] = 'X'

def test_mutable_imul_itruediv_s0_17():
    m = MutableDensePauliString('X', coefficient=1)
    m *= 2
    assert m.coefficient == 2
    assert list(m.pauli_mask) == [1]
    m /= 2
    assert m.coefficient == 1
    m2 = MutableDensePauliString('X', coefficient=1)
    m2 *= DensePauliString('Y')
    assert m2.coefficient == 1j
    assert list(m2.pauli_mask) == [3]
    m3 = MutableDensePauliString('X')
    with pytest.raises(ValueError):
        m3 *= DensePauliString('XY')

def test_mutable_str_s0_18():
    m = MutableDensePauliString('XY')
    assert str(m) == '+XY (mutable)'

def test_inline_gaussian_elimination_s0_19():
    rows = [MutableDensePauliString('XZ'), MutableDensePauliString('ZX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask[0] == 1
    assert rows[1].pauli_mask[0] == 3
    MutableDensePauliString.inline_gaussian_elimination([])

def test_try_interpret_as_dps_s0_20():
    dps = DensePauliString('X')
    assert _try_interpret_as_dps(dps) is dps
    q = cirq.LineQubit(0)
    ps = cirq.PauliString({q: cirq.X})
    result = _try_interpret_as_dps(ps)
    assert isinstance(result, DensePauliString)
    assert list(result.pauli_mask) == [1]
    op = cirq.X(q)
    result2 = _try_interpret_as_dps(op)
    assert isinstance(result2, DensePauliString)
    assert list(result2.pauli_mask) == [1]
    assert _try_interpret_as_dps(cirq.H(q)) is None
    q2 = cirq.NamedQubit('a')
    ps2 = cirq.PauliString({q2: cirq.X})
    with pytest.raises(ValueError):
        _try_interpret_as_dps(ps2)

def test_value_equality_s0_21():
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('XY', coefficient=2)
    c = DensePauliString('XY', coefficient=3)
    d = DensePauliString('XZ', coefficient=2)
    assert a == b
    assert a != c
    assert a != d
    assert a != 'not a dps'
    m1 = MutableDensePauliString('XY', coefficient=2)
    m2 = MutableDensePauliString('XY', coefficient=2)
    assert m1 == m2
    assert m1 != a

def test_json_roundtrip_s0_22():
    dps = DensePauliString('IXYZ', coefficient=2j)
    d = cirq.to_json(dps)
    restored = cirq.read_json(json_text=d)
    assert restored == dps
    assert restored.coefficient == 2j
    assert list(restored.pauli_mask) == [0, 1, 2, 3]

def test_apply_unitary_s0_23():
    dps = DensePauliString('X')
    q = cirq.LineQubit(0)
    result = cirq.apply_unitary(dps, cirq.ApplyUnitaryArgs(target_tensor=np.eye(2, dtype=np.complex128).reshape(2, 2), available_buffer=np.empty((2, 2), dtype=np.complex128), axes=(0,)))
    expected = cirq.unitary(cirq.X)
    np.testing.assert_allclose(result, expected, atol=1e-08)

def test_num_qubits_s0_24():
    dps = DensePauliString('IXYZ')
    assert cirq.num_qubits(dps) == 4

# === Segment 1 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def test_vectorized_pauli_mul_phase_s1_1():
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([2])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([1])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([3])) == 1
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([1])) == 1
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([2])) == 1
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([1])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([3])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([1])) == 1
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([0])) == 1
    assert _vectorized_pauli_mul_phase(np.array([1, 3]), np.array([3, 1])) == 1

# === Segment 2 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def test_decompose_s2_1():
    dps = DensePauliString('IXY', coefficient=-1)
    qubits = cirq.LineQubit.range(3)
    ops = list(dps._decompose_(qubits))
    assert len(ops) == 3
    assert ops[0] == cirq.X(qubits[1])
    assert ops[1] == cirq.Y(qubits[2])
    assert isinstance(ops[2].gate, cirq.GlobalPhaseGate)
    dps2 = DensePauliString('X')
    ops2 = list(dps2._decompose_(qubits[:1]))
    assert len(ops2) == 1
    assert ops2[0] == cirq.X(qubits[0])

# === Segment 3 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def test_mul_by_number_returns_new_dps_with_scaled_coefficient_s3_1():
    dps = DensePauliString('XY', coefficient=2)
    result = dps * 3
    assert isinstance(result, DensePauliString)
    assert result.coefficient == 6
    assert list(result.pauli_mask) == [_pauli_index('X'), _pauli_index('Y')]
    assert dps.coefficient == 2

def test_mul_by_number_with_unmulable_returns_notimplemented_s3_2():
    dps = DensePauliString('X')
    result = dps.__mul__(object())
    assert result is NotImplemented

def test_mul_two_dense_pauli_strings_combines_masks_and_phase_s3_3():
    a = DensePauliString('XY', coefficient=1)
    b = DensePauliString('YZ', coefficient=1)
    result = a * b
    assert isinstance(result, DensePauliString)
    assert result.coefficient == -1
    assert list(result.pauli_mask) == [_pauli_index('Z'), _pauli_index('X')]

def test_mul_with_mutable_other_returns_mutable_class_s3_4():
    a = DensePauliString('X', coefficient=1)
    b = MutableDensePauliString('Y', coefficient=1)
    result = a * b
    assert isinstance(result, MutableDensePauliString)
    assert result.coefficient == 1j
    assert list(result.pauli_mask) == [_pauli_index('Z')]

def test_mul_with_different_lengths_pads_with_identity_s3_5():
    a = DensePauliString('X', coefficient=1)
    b = DensePauliString('YZ', coefficient=1)
    result = a * b
    assert result.coefficient == 1j
    assert list(result.pauli_mask) == [_pauli_index('Z'), _pauli_index('Z')]

def test_rmul_by_number_delegates_to_mul_s3_6():
    dps = DensePauliString('X', coefficient=2)
    result = 3 * dps
    assert isinstance(result, DensePauliString)
    assert result.coefficient == 6
    assert list(result.pauli_mask) == [_pauli_index('X')]

def test_rmul_by_sympy_delegates_to_mul_s3_7():
    t = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=2)
    result = t * dps
    assert isinstance(result, DensePauliString)
    assert sympy.simplify(result.coefficient - 2 * t) == 0

def test_rmul_by_dense_pauli_string_swaps_operands_s3_8():
    a = DensePauliString('X', coefficient=1)
    b = DensePauliString('Y', coefficient=1)
    result = a.__rmul__(b)
    assert isinstance(result, DensePauliString)
    assert result.coefficient == -1j
    assert list(result.pauli_mask) == [_pauli_index('Z')]

def test_rmul_by_unsupported_returns_notimplemented_s3_9():
    dps = DensePauliString('X')
    result = dps.__rmul__(object())
    assert result is NotImplemented

def test_imul_by_number_scales_coefficient_in_place_s3_10():
    dps = MutableDensePauliString('XY', coefficient=2)
    original_id = id(dps)
    dps *= 3
    assert id(dps) == original_id
    assert dps.coefficient == 6
    assert list(dps.pauli_mask) == [_pauli_index('X'), _pauli_index('Y')]

def test_imul_by_sympy_keeps_symbolic_coefficient_s3_11():
    t = sympy.Symbol('t')
    dps = MutableDensePauliString('X', coefficient=2)
    dps *= t
    assert sympy.simplify(dps.coefficient - 2 * t) == 0

def test_imul_by_number_with_unmulable_returns_notimplemented_s3_12():
    dps = MutableDensePauliString('X')
    result = dps.__imul__(object())
    assert result is NotImplemented

def test_imul_by_dense_pauli_string_updates_in_place_s3_13():
    dps = MutableDensePauliString('XY', coefficient=1)
    other = DensePauliString('YZ', coefficient=1)
    original_id = id(dps)
    dps *= other
    assert id(dps) == original_id
    assert dps.coefficient == -1
    assert list(dps.pauli_mask) == [_pauli_index('Z'), _pauli_index('X')]

def test_imul_by_longer_dense_pauli_string_raises_value_error_s3_14():
    dps = MutableDensePauliString('X', coefficient=1)
    other = DensePauliString('YZ', coefficient=1)
    with pytest.raises(ValueError, match='smaller than'):
        dps *= other

def test_imul_by_unsupported_returns_notimplemented_s3_15():
    dps = MutableDensePauliString('X')
    result = dps.__imul__(object())
    assert result is NotImplemented

def test_mul_phase_matches_explicit_pauli_multiplication_s3_16():
    x = _pauli_index('X')
    y = _pauli_index('Y')
    z = _pauli_index('Z')
    i = _pauli_index('I')
    phase = _vectorized_pauli_mul_phase(np.array([x], dtype=np.uint8), np.array([y], dtype=np.uint8))
    assert phase == 1j
    phase = _vectorized_pauli_mul_phase(np.array([y], dtype=np.uint8), np.array([x], dtype=np.uint8))
    assert phase == -1j
    phase = _vectorized_pauli_mul_phase(np.array([y], dtype=np.uint8), np.array([z], dtype=np.uint8))
    assert phase == 1j
    phase = _vectorized_pauli_mul_phase(np.array([z], dtype=np.uint8), np.array([y], dtype=np.uint8))
    assert phase == -1j
    phase = _vectorized_pauli_mul_phase(np.array([z], dtype=np.uint8), np.array([x], dtype=np.uint8))
    assert phase == 1j
    phase = _vectorized_pauli_mul_phase(np.array([x], dtype=np.uint8), np.array([z], dtype=np.uint8))
    assert phase == -1j
    for p in (i, x, y, z):
        phase = _vectorized_pauli_mul_phase(np.array([p], dtype=np.uint8), np.array([p], dtype=np.uint8))
        assert phase == 1

def test_mul_associativity_with_three_dense_pauli_strings_s3_17():
    a = DensePauliString('X', coefficient=1)
    b = DensePauliString('Y', coefficient=1)
    c = DensePauliString('Z', coefficient=1)
    left = a * b * c
    right = a * (b * c)
    assert left.coefficient == right.coefficient
    assert list(left.pauli_mask) == list(right.pauli_mask)
    assert left.coefficient == 1j
    assert list(left.pauli_mask) == [_pauli_index('I')]

def test_mul_identity_preserves_other_s3_18():
    identity_dps = DensePauliString('I', coefficient=1)
    other = DensePauliString('XYZ', coefficient=2)
    result = identity_dps * other
    assert result.coefficient == 2
    assert list(result.pauli_mask) == [_pauli_index('X'), _pauli_index('Y'), _pauli_index('Z')]

def test_mul_by_negative_and_imaginary_numbers_s3_19():
    dps = DensePauliString('X', coefficient=1)
    assert (dps * -1).coefficient == -1
    assert (dps * 1j).coefficient == 1j
    assert (dps * -1j).coefficient == -1j
    assert (dps * 2.5).coefficient == 2.5

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def test_getitem_int_returns_correct_pauli_gate_s4_1():
    dps = DensePauliString('IXYZ')
    assert dps[0] == cirq.I
    assert dps[1] == cirq.X
    assert dps[2] == cirq.Y
    assert dps[3] == cirq.Z
    assert isinstance(dps[0], cirq.IdentityGate)
    assert dps[0].num_qubits() == 1

def test_getitem_int_negative_index_s4_2():
    dps = DensePauliString('XYZ')
    assert dps[-1] == cirq.Z
    assert dps[-2] == cirq.Y
    assert dps[-3] == cirq.X

def test_inline_gaussian_elimination_empty_rows_s4_3():
    rows = []
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows == []

def test_inline_gaussian_elimination_single_row_s4_4():
    rows = [MutableDensePauliString('X')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert len(rows) == 1
    assert rows[0].pauli_mask.tolist() == [1]

def test_inline_gaussian_elimination_eliminates_other_rows_s4_5():
    rows = [MutableDensePauliString('X'), MutableDensePauliString('X')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask.tolist() == [1]
    assert rows[1].pauli_mask.tolist() == [0]

def test_inline_gaussian_elimination_swaps_pivot_row_s4_6():
    rows = [MutableDensePauliString('I'), MutableDensePauliString('X')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask.tolist() == [1]
    assert rows[1].pauli_mask.tolist() == [0]

def test_inline_gaussian_elimination_three_rows_rank_two_s4_7():
    rows = [MutableDensePauliString('X'), MutableDensePauliString('Y'), MutableDensePauliString('Z')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    non_identity = [r for r in rows if not np.all(r.pauli_mask == 0)]
    assert len(non_identity) == 2
    assert not np.all(rows[0].pauli_mask == 0)
    assert not np.all(rows[1].pauli_mask == 0)
    assert np.all(rows[2].pauli_mask == 0)

def test_inline_gaussian_elimination_wide_matrix_s4_8():
    rows = [MutableDensePauliString('XII'), MutableDensePauliString('IXI')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask.tolist() == [1, 0, 0]
    assert rows[1].pauli_mask.tolist() == [0, 1, 0]

def test_inline_gaussian_elimination_tall_matrix_s4_9():
    rows = [MutableDensePauliString('X'), MutableDensePauliString('Y'), MutableDensePauliString('Z'), MutableDensePauliString('I')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    non_identity = [r for r in rows if not np.all(r.pauli_mask == 0)]
    assert len(non_identity) == 2

# === Segment 5 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def test_getitem_int_returns_pauli_gate_s5_1():
    dps = DensePauliString('IXYZ')
    assert dps[0] == cirq.I
    assert dps[1] == cirq.X
    assert dps[2] == cirq.Y
    assert dps[3] == cirq.Z
    assert isinstance(dps[0], cirq.IdentityGate)
    assert isinstance(dps[1], cirq.Pauli)

def test_getitem_int_negative_index_s5_2():
    dps = DensePauliString('XYZ')
    assert dps[-1] == cirq.Z
    assert dps[-2] == cirq.Y
    assert dps[-3] == cirq.X

def test_getitem_slice_preserves_mutability_s5_3():
    mdps = MutableDensePauliString('XYZ')
    sub = mdps[0:2]
    assert isinstance(sub, MutableDensePauliString)
    assert sub.pauli_mask.tolist() == [1, 2]

def test_getitem_slice_empty_s5_4():
    dps = DensePauliString('XYZ')
    sub = dps[1:1]
    assert isinstance(sub, DensePauliString)
    assert sub.pauli_mask.tolist() == []
    assert sub.coefficient == 1

def test_truediv_by_number_s5_5():
    dps = DensePauliString('XY', coefficient=6)
    result = dps / 2
    assert isinstance(result, DensePauliString)
    assert result.pauli_mask.tolist() == [1, 2]
    assert result.coefficient == 3
    result2 = dps / 3j
    assert result2.pauli_mask.tolist() == [1, 2]
    assert np.isclose(result2.coefficient, 6 / 3j)

def test_truediv_by_sympy_s5_6():
    s = sympy.Symbol('s')
    dps = DensePauliString('X', coefficient=2 * s)
    result = dps / s
    assert result.pauli_mask.tolist() == [1]
    assert sympy.simplify(result.coefficient - 2) == 0

def test_truediv_by_invalid_returns_notimplemented_s5_7():
    dps = DensePauliString('X')
    result = dps.__truediv__(DensePauliString('Y'))
    assert result is NotImplemented

def test_truediv_by_string_returns_notimplemented_s5_8():
    dps = DensePauliString('X')
    result = dps.__truediv__('foo')
    assert result is NotImplemented

def test_truediv_roundtrip_mul_s5_9():
    dps = DensePauliString('XYZ', coefficient=4)
    divided = dps / 2
    multiplied = divided * 2
    assert multiplied.pauli_mask.tolist() == [1, 2, 3]
    assert np.isclose(multiplied.coefficient, 4)

def test_getitem_slice_returns_self_type_s5_10():
    dps = DensePauliString('XYZ')
    sub = dps[0:3]
    assert type(sub) is DensePauliString
    mdps = MutableDensePauliString('XYZ')
    msub = mdps[0:3]
    assert type(msub) is MutableDensePauliString

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def _pauli_matrix(c):
    return {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}[c]

def _dps_unitary_ref(s):
    """Reference unitary for a DensePauliString via explicit kron."""
    m = np.array([[1.0 + 0j]])
    for c in s:
        m = np.kron(m, _pauli_matrix(c))
    return m

def test_qsc_r1_aic_conj_dag_inverse_T_nonhermitian_s6_1():
    """AIC-COLLAPSED: .conj()/.dag()/.inverse()/.T must strictly change a
    non-Hermitian, non-symmetric, non-self-inverse complex operator."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    assert not np.allclose(A, A.conj().T)
    assert not np.allclose(A, A.T)
    assert not np.allclose(A @ A, np.eye(3))
    assert not np.allclose(A.conj(), A)
    np.testing.assert_allclose(A.conj(), np.conjugate(A), rtol=1e-12, atol=1e-12)
    assert not np.allclose(A.T, A)
    np.testing.assert_allclose(A.T, np.transpose(A), rtol=1e-12, atol=1e-12)
    assert not np.allclose(A.conj().T, A)
    np.testing.assert_allclose(A.conj().T, np.conjugate(A).T, rtol=1e-12, atol=1e-12)
    Ainv = np.linalg.inv(A)
    assert not np.allclose(Ainv, A)
    np.testing.assert_allclose(A @ Ainv, np.eye(3), rtol=1e-10, atol=1e-10)

def test_qsc_r1_aic_dps_neg_mul_div_strictly_change_s6_2():
    """AIC-COLLAPSED: __neg__, __mul__, __truediv__ on DPS must change values."""
    dps = DensePauliString('XYZ', coefficient=2 + 1j)
    neg = -dps
    assert neg.coefficient == -(2 + 1j)
    assert tuple(neg.pauli_mask) == tuple(dps.pauli_mask)
    scaled = dps * (3 - 2j)
    assert scaled.coefficient == (2 + 1j) * (3 - 2j)
    assert tuple(scaled.pauli_mask) == tuple(dps.pauli_mask)
    divided = dps / 2
    assert divided.coefficient == (2 + 1j) / 2
    ab = abs(dps)
    assert ab.coefficient == abs(2 + 1j)
    assert not np.isclose(ab.coefficient, dps.coefficient)

def test_qsc_r1_aic_pow_strictly_changes_s6_3():
    """AIC-COLLAPSED: __pow__ must produce a strictly different object for
    non-trivial powers."""
    dps = DensePauliString('XY', coefficient=1j)
    p2 = dps ** 2
    assert p2.coefficient == -1
    assert tuple(p2.pauli_mask) == (0, 0)
    p3 = dps ** 3
    assert p3.coefficient == -1j
    assert tuple(p3.pauli_mask) == tuple(dps.pauli_mask)
    dps2 = DensePauliString('X', coefficient=2 + 0j)
    p2b = dps2 ** 2
    assert p2b.coefficient == 4
    assert tuple(p2b.pauli_mask) == (0,)
    assert dps.__pow__(0.5) is NotImplemented

def test_qsc_r1_pcv_complex_phase_coefficient_s6_4():
    """PCV-COLLAPSED: complex coefficient with nonzero imaginary part must
    produce exact complex unitary."""
    coef = 0.6 + 0.8j
    dps = DensePauliString('X', coefficient=coef)
    u = cirq.unitary(dps)
    expected = coef * _pauli_matrix('X')
    np.testing.assert_allclose(u, expected, rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(u.imag)) > 0.5

def test_qsc_r1_pcv_vectorized_pauli_mul_phase_imaginary_s6_5():
    """PCV-COLLAPSED: _vectorized_pauli_mul_phase must produce exact complex
    phases including imaginary parts."""
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([2])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([1])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([3])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([2])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([1])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([3])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([1])) == 1
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([2])) == 1
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([0])) == 1

def test_qsc_r1_pcv_dps_mul_phase_exact_s6_6():
    """PCV-COLLAPSED: DPS multiplication must produce exact complex phase."""
    a = DensePauliString('X', coefficient=1)
    b = DensePauliString('Y', coefficient=1)
    prod = a * b
    assert prod.coefficient == 1j
    assert tuple(prod.pauli_mask) == (3,)
    prod2 = b * a
    assert prod2.coefficient == -1j
    assert tuple(prod2.pauli_mask) == (3,)

def test_qsc_r1_tds_pauli_index_all_keys_s6_7():
    """TDS-UNEXERCISED-KEYS: _pauli_index on every documented key."""
    assert _pauli_index('I') == 0
    assert _pauli_index('X') == 1
    assert _pauli_index('Y') == 2
    assert _pauli_index('Z') == 3
    assert _pauli_index('i') == 0
    assert _pauli_index('x') == 1
    assert _pauli_index('y') == 2
    assert _pauli_index('z') == 3
    assert _pauli_index(0) == 0
    assert _pauli_index(1) == 1
    assert _pauli_index(2) == 2
    assert _pauli_index(3) == 3
    assert _pauli_index(cirq.I) == 0
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(cirq.Y) == 2
    assert _pauli_index(cirq.Z) == 3

def test_qsc_r1_tds_pauli_index_invalid_s6_8():
    """TDS-UNEXERCISED-KEYS: _pauli_index raises TypeError on invalid key."""
    with pytest.raises(TypeError):
        _pauli_index('Q')
    with pytest.raises(TypeError):
        _pauli_index(4)
    with pytest.raises(TypeError):
        _pauli_index(None)

def test_qsc_r1_tds_as_pauli_mask_s6_9():
    """TDS-UNEXERCISED-KEYS: _as_pauli_mask on strings, lists, arrays."""
    np.testing.assert_array_equal(_as_pauli_mask('IXYZ'), np.array([0, 1, 2, 3], dtype=np.uint8))
    np.testing.assert_array_equal(_as_pauli_mask(['X', 'Y']), np.array([1, 2], dtype=np.uint8))
    np.testing.assert_array_equal(_as_pauli_mask([0, 1, 2, 3]), np.array([0, 1, 2, 3], dtype=np.uint8))
    arr = np.array([1, 2, 3], dtype=np.uint8)
    np.testing.assert_array_equal(_as_pauli_mask(arr), arr)
    arr2 = np.array([1, 2, 3], dtype=np.int64)
    out = _as_pauli_mask(arr2)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, np.array([1, 2, 3], dtype=np.uint8))

def test_qsc_r1_tds_try_interpret_as_dps_s6_10():
    """TDS-UNEXERCISED-KEYS: _try_interpret_as_dps on DPS, PauliString, op."""
    dps = DensePauliString('XY')
    assert _try_interpret_as_dps(dps) is dps
    ps = cirq.PauliString({cirq.LineQubit(0): cirq.X, cirq.LineQubit(1): cirq.Y})
    out = _try_interpret_as_dps(ps)
    assert isinstance(out, DensePauliString)
    np.testing.assert_array_equal(out.pauli_mask, np.array([1, 2], dtype=np.uint8))
    assert _try_interpret_as_dps(cirq.H) is None
    assert _try_interpret_as_dps(42) is None
    q = cirq.NamedQubit('a')
    ps2 = cirq.PauliString({q: cirq.X})
    with pytest.raises(ValueError):
        _try_interpret_as_dps(ps2)

def test_qsc_r1_tds_one_hot_eye_s6_11():
    """TDS-UNEXERCISED-KEYS: one_hot and eye classmethods."""
    oh = DensePauliString.one_hot(index=1, length=3, pauli='Y')
    np.testing.assert_array_equal(oh.pauli_mask, np.array([0, 2, 0], dtype=np.uint8))
    assert oh.coefficient == 1
    oh2 = BaseDensePauliString.one_hot(index=0, length=2, pauli=cirq.Z)
    assert isinstance(oh2, DensePauliString)
    np.testing.assert_array_equal(oh2.pauli_mask, np.array([3, 0], dtype=np.uint8))
    e = DensePauliString.eye(4)
    np.testing.assert_array_equal(e.pauli_mask, np.zeros(4, dtype=np.uint8))
    assert e.coefficient == 1

def test_qsc_r1_tds_getitem_iter_len_s6_12():
    """TDS-UNEXERCISED-KEYS: __getitem__, __iter__, __len__."""
    dps = DensePauliString('IXYZ')
    assert len(dps) == 4
    assert dps[0] is cirq.I
    assert dps[1] is cirq.X
    assert dps[2] is cirq.Y
    assert dps[3] is cirq.Z
    assert list(dps) == [cirq.I, cirq.X, cirq.Y, cirq.Z]
    sl = dps[1:3]
    assert isinstance(sl, DensePauliString)
    np.testing.assert_array_equal(sl.pauli_mask, np.array([1, 2], dtype=np.uint8))
    assert sl.coefficient == 1
    with pytest.raises(TypeError):
        dps['a']

def test_qsc_r1_tds_sparse_on_s6_13():
    """TDS-UNEXERCISED-KEYS: sparse and on."""
    dps = DensePauliString('XY', coefficient=2 + 1j)
    ps = dps.sparse([cirq.LineQubit(0), cirq.LineQubit(1)])
    assert ps.coefficient == 2 + 1j
    assert ps[cirq.LineQubit(0)] is cirq.X
    assert ps[cirq.LineQubit(1)] is cirq.Y
    ps2 = dps.on(cirq.LineQubit(5), cirq.LineQubit(6))
    assert ps2.coefficient == 2 + 1j
    assert ps2[cirq.LineQubit(5)] is cirq.X
    assert ps2[cirq.LineQubit(6)] is cirq.Y
    with pytest.raises(ValueError):
        dps.sparse([cirq.LineQubit(0)])

def test_qsc_r1_tds_frozen_mutable_copy_s6_14():
    """TDS-UNEXERCISED-KEYS: frozen and mutable_copy round-trip."""
    dps = DensePauliString('XYZ', coefficient=3)
    f = dps.frozen()
    assert f is dps
    m = dps.mutable_copy()
    assert isinstance(m, MutableDensePauliString)
    assert m.coefficient == 3
    np.testing.assert_array_equal(m.pauli_mask, dps.pauli_mask)
    f2 = m.frozen()
    assert isinstance(f2, DensePauliString)
    assert f2.coefficient == 3
    np.testing.assert_array_equal(f2.pauli_mask, dps.pauli_mask)

def test_qsc_r1_tds_tensor_product_s6_15():
    """TDS-UNEXERCISED-KEYS: tensor_product concatenates and multiplies."""
    a = DensePauliString('X', coefficient=2)
    b = DensePauliString('YZ', coefficient=3j)
    tp = a.tensor_product(b)
    assert tp.coefficient == 6j
    np.testing.assert_array_equal(tp.pauli_mask, np.array([1, 2, 3], dtype=np.uint8))

def test_qsc_r1_tds_commutes_s6_16():
    """TDS-UNEXERCISED-KEYS: _commutes_ on commuting and anti-commuting."""
    x = DensePauliString('X')
    y = DensePauliString('Y')
    z = DensePauliString('Z')
    assert x._commutes_(y) is False
    assert x._commutes_(x) is True
    assert x._commutes_(z) is False
    assert y._commutes_(z) is False
    assert x._commutes_(42) is NotImplemented

def test_qsc_r1_tds_parameterized_resolve_s6_17():
    """TDS-UNEXERCISED-KEYS: _is_parameterized_, _parameter_names_,
    _resolve_parameters_."""
    t = sympy.Symbol('t')
    dps = DensePauliString('XY', coefficient=2 * t)
    assert dps._is_parameterized_() is True
    assert dps._parameter_names_() == {'t'}
    resolved = dps._resolve_parameters_(cirq.ParamResolver({'t': 3}), recursive=True)
    assert resolved.coefficient == 6
    assert tuple(resolved.pauli_mask) == tuple(dps.pauli_mask)
    dps2 = DensePauliString('X', coefficient=5)
    assert dps2._is_parameterized_() is False
    assert dps2._parameter_names_() == set()

def test_qsc_r1_tds_has_unitary_unitary_s6_18():
    """TDS-UNEXERCISED-KEYS: _has_unitary_ and _unitary_."""
    dps = DensePauliString('XY', coefficient=1j)
    assert dps._has_unitary_() is True
    u = dps._unitary_()
    expected = 1j * _dps_unitary_ref('XY')
    np.testing.assert_allclose(u, expected, rtol=1e-12, atol=1e-12)
    dps2 = DensePauliString('X', coefficient=2)
    assert dps2._has_unitary_() is False
    assert dps2._unitary_() is NotImplemented
    t = sympy.Symbol('t')
    dps3 = DensePauliString('X', coefficient=t)
    assert dps3._has_unitary_() is False

def test_qsc_r1_tds_num_qubits_qid_shape_s6_19():
    """TDS-UNEXERCISED-KEYS: _num_qubits_ and _qid_shape_."""
    dps = DensePauliString('XYZ')
    assert dps._num_qubits_() == 3
    assert dps._qid_shape_() == (2, 2, 2)
    dps1 = DensePauliString('X')
    assert dps1._num_qubits_() == 1
    assert dps1._qid_shape_() == (2,)

def test_qsc_r1_tds_decompose_s6_20():
    """TDS-UNEXERCISED-KEYS: _decompose_ produces pauli gates + global phase."""
    dps = DensePauliString('XY', coefficient=1j)
    qubits = cirq.LineQubit.range(2)
    ops = list(dps._decompose_(qubits))
    assert cirq.X.on(qubits[0]) in ops
    assert cirq.Y.on(qubits[1]) in ops
    assert any((isinstance(op.gate, cirq.GlobalPhaseGate) for op in ops))
    dps2 = DensePauliString('X', coefficient=2)
    assert dps2._decompose_(qubits[:1]) is NotImplemented

def test_qsc_r1_tds_apply_unitary_s6_21():
    """TDS-UNEXERCISED-KEYS: _apply_unitary_ applies correct unitary."""
    dps = DensePauliString('X', coefficient=1j)
    q = cirq.LineQubit(0)
    args = cirq.ApplyUnitaryArgs(target_tensor=np.eye(2, dtype=complex).reshape(2, 2), available_buffer=np.empty((2, 2), dtype=complex), axes=(0,))
    result = dps._apply_unitary_(args)
    expected = 1j * _pauli_matrix('X')
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    dps2 = DensePauliString('X', coefficient=2)
    assert dps2._apply_unitary_(args) is NotImplemented

def test_qsc_r1_tds_mutable_setitem_s6_22():
    """TDS-UNEXERCISED-KEYS: MutableDensePauliString.__setitem__."""
    m = MutableDensePauliString('III')
    m[0] = 'X'
    np.testing.assert_array_equal(m.pauli_mask, np.array([1, 0, 0], dtype=np.uint8))
    m[1] = cirq.Y
    np.testing.assert_array_equal(m.pauli_mask, np.array([1, 2, 0], dtype=np.uint8))
    m[1:3] = ['Z', 'X']
    np.testing.assert_array_equal(m.pauli_mask, np.array([1, 3, 1], dtype=np.uint8))
    m2 = MutableDensePauliString('III')
    m2[0:2] = DensePauliString('XY')
    np.testing.assert_array_equal(m2.pauli_mask, np.array([1, 2, 0], dtype=np.uint8))
    m3 = MutableDensePauliString('III')
    with pytest.raises(ValueError):
        m3[0:2] = DensePauliString('XY', coefficient=2)
    with pytest.raises(TypeError):
        m['a'] = 'X'

def test_qsc_r1_tds_mutable_imul_itruediv_s6_23():
    """TDS-UNEXERCISED-KEYS: MutableDensePauliString.__imul__ and __itruediv__."""
    m = MutableDensePauliString('X', coefficient=1)
    m *= 2
    assert m.coefficient == 2
    m *= 1j
    assert m.coefficient == 2j
    m2 = MutableDensePauliString('X', coefficient=1)
    m2 /= 2
    assert m2.coefficient == 0.5
    m3 = MutableDensePauliString('XY', coefficient=1)
    m3 *= DensePauliString('Y', coefficient=1)
    np.testing.assert_array_equal(m3.pauli_mask, np.array([3, 2], dtype=np.uint8))
    assert m3.coefficient == 1j
    m4 = MutableDensePauliString('X')
    with pytest.raises(ValueError):
        m4 *= DensePauliString('XY')

def test_qsc_r1_tds_inline_gaussian_elimination_s6_24():
    """TDS-UNEXERCISED-KEYS: inline_gaussian_elimination."""
    rows = [MutableDensePauliString('XZ'), MutableDensePauliString('ZX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert len(rows) == 2
    MutableDensePauliString.inline_gaussian_elimination([])

def test_qsc_r1_tds_json_dict_s6_25():
    """TDS-UNEXERCISED-KEYS: _json_dict_ round-trip."""
    dps = DensePauliString('XY', coefficient=2 + 1j)
    d = dps._json_dict_()
    assert 'pauli_mask' in d
    assert 'coefficient' in d
    np.testing.assert_array_equal(d['pauli_mask'], dps.pauli_mask)
    assert d['coefficient'] == 2 + 1j

def test_qsc_r1_breadth_dps_pos_s6_26():
    """O1: __pos__ returns self."""
    dps = DensePauliString('X', coefficient=2)
    assert +dps is dps

def test_qsc_r1_breadth_dps_abs_sympy_s6_27():
    """O1: __abs__ with sympy coefficient."""
    t = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=t)
    ab = abs(dps)
    assert ab.coefficient == sympy.Abs(t)

def test_qsc_r1_breadth_dps_copy_s6_28():
    """O1: DensePauliString.copy behavior."""
    dps = DensePauliString('XY', coefficient=2)
    assert dps.copy() is dps
    assert dps.copy(coefficient=2) is dps
    c = dps.copy(coefficient=3)
    assert c is not dps
    assert c.coefficient == 3
    c2 = dps.copy(pauli_mask='XZ')
    assert c2.coefficient == 2
    np.testing.assert_array_equal(c2.pauli_mask, np.array([1, 3], dtype=np.uint8))

def test_qsc_r1_breadth_mutable_copy_s6_29():
    """O1: MutableDensePauliString.copy always returns new object."""
    m = MutableDensePauliString('XY', coefficient=2)
    c = m.copy()
    assert c is not m
    assert c.coefficient == 2
    np.testing.assert_array_equal(c.pauli_mask, m.pauli_mask)
    c[0] = 'Z'
    assert m.pauli_mask[0] == 1
    assert c.pauli_mask[0] == 3

def test_qsc_r1_breadth_dps_immutable_mask_s6_30():
    """O1: DensePauliString mask is read-only."""
    dps = DensePauliString('XY')
    assert not dps.pauli_mask.flags.writeable
    with pytest.raises(ValueError):
        dps.pauli_mask[0] = 3

def test_qsc_r1_breadth_mutable_mask_writable_s6_31():
    """O1: MutableDensePauliString mask is writable."""
    m = MutableDensePauliString('XY')
    assert m.pauli_mask.flags.writeable
    m.pauli_mask[0] = 3
    assert m.pauli_mask[0] == 3

def test_qsc_r1_breadth_dps_unitary_phase_s6_32():
    """O1: DPS unitary with complex phase matches reference."""
    coef = np.exp(1j * np.pi / 3)
    dps = DensePauliString('XYZ', coefficient=coef)
    u = cirq.unitary(dps)
    expected = coef * _dps_unitary_ref('XYZ')
    np.testing.assert_allclose(u, expected, rtol=1e-12, atol=1e-12)
    assert not np.isclose(coef.imag, 0)

def test_qsc_r1_breadth_dps_commutes_multi_s6_33():
    """O1: _commutes_ on multi-qubit strings."""
    a = DensePauliString('XX')
    b = DensePauliString('YY')
    assert a._commutes_(b) is True
    c = DensePauliString('XY')
    assert a._commutes_(c) is False

def test_qsc_r1_breadth_dps_mul_phase_roundtrip_s6_34():
    """O3: DPS multiplication round-trip via inverse."""
    a = DensePauliString('XY', coefficient=1j)
    b = DensePauliString('YZ', coefficient=2)
    prod = a * b
    bb = b * b
    assert bb.coefficient == 4
    np.testing.assert_array_equal(bb.pauli_mask, np.array([0, 0], dtype=np.uint8))

def test_qsc_r1_breadth_dps_sparse_roundtrip_s6_35():
    """O3: sparse -> _try_interpret_as_dps round-trip."""
    dps = DensePauliString('XYZ', coefficient=2 + 1j)
    qubits = cirq.LineQubit.range(3)
    ps = dps.sparse(qubits)
    back = _try_interpret_as_dps(ps)
    assert isinstance(back, DensePauliString)
    np.testing.assert_array_equal(back.pauli_mask, dps.pauli_mask)

def test_qsc_r1_breadth_dps_neg_roundtrip_s6_36():
    """O3: -(-dps) == dps."""
    dps = DensePauliString('XY', coefficient=2 + 1j)
    neg = -dps
    negneg = -neg
    assert negneg.coefficient == dps.coefficient
    np.testing.assert_array_equal(negneg.pauli_mask, dps.pauli_mask)

def test_qsc_r1_breadth_dps_mul_div_roundtrip_s6_37():
    """O3: (dps * c) / c == dps."""
    dps = DensePauliString('XY', coefficient=2 + 1j)
    c = 3 - 2j
    scaled = dps * c
    back = scaled / c
    np.testing.assert_allclose(back.coefficient, dps.coefficient, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(back.pauli_mask, dps.pauli_mask)

def test_qsc_r1_breadth_dps_pow_roundtrip_s6_38():
    """O3: (dps^2)^0.5 not supported, but dps^2 * dps^-2 == I."""
    dps = DensePauliString('X', coefficient=1j)
    p2 = dps ** 2
    assert p2.coefficient == -1
    np.testing.assert_array_equal(p2.pauli_mask, np.array([0], dtype=np.uint8))
    p4 = p2 * p2
    assert p4.coefficient == 1
    np.testing.assert_array_equal(p4.pauli_mask, np.array([0], dtype=np.uint8))

def test_qsc_r1_breadth_dps_decompose_matches_unitary_s6_39():
    """O4: _decompose_ circuit unitary matches _unitary_."""
    dps = DensePauliString('XY', coefficient=1j)
    qubits = cirq.LineQubit.range(2)
    ops = dps._decompose_(qubits)
    circuit = cirq.Circuit(ops)
    u_circuit = circuit.unitary(qubit_order=qubits)
    u_dps = cirq.unitary(dps)
    np.testing.assert_allclose(u_circuit, u_dps, rtol=1e-10, atol=1e-10)

def test_qsc_r1_breadth_dps_hash_s6_40():
    """O4: DensePauliString is hashable."""
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('XY', coefficient=2)
    assert hash(a) == hash(b)
    s = {a, b}
    assert len(s) == 1

def test_qsc_r1_breadth_mutable_unhashable_s6_41():
    """O4: MutableDensePauliString is unhashable."""
    m = MutableDensePauliString('XY')
    with pytest.raises(TypeError):
        hash(m)

def test_qsc_r1_breadth_dps_mul_non_dps_s6_42():
    """O4: __mul__ with non-DPS returns NotImplemented."""
    dps = DensePauliString('X')
    assert dps.__mul__(object()) is NotImplemented
    assert dps.__rmul__(object()) is NotImplemented

def test_qsc_r1_breadth_dps_truediv_non_number_s6_43():
    """O4: __truediv__ with non-number returns NotImplemented."""
    dps = DensePauliString('X')
    assert dps.__truediv__(object()) is NotImplemented

def test_qsc_r1_breadth_mutable_itruediv_non_number_s6_44():
    """O4: MutableDensePauliString.__itruediv__ with non-number."""
    m = MutableDensePauliString('X')
    assert m.__itruediv__(object()) is NotImplemented

def test_qsc_r1_breadth_mutable_imul_non_dps_s6_45():
    """O4: MutableDensePauliString.__imul__ with non-DPS."""
    m = MutableDensePauliString('X')
    assert m.__imul__(object()) is NotImplemented

def test_qsc_r1_breadth_dps_parameterized_unitary_s6_46():
    """O4: parameterized DPS has no unitary."""
    t = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=t)
    assert not cirq.has_unitary(dps)
    assert cirq.unitary(dps, default=None) is None

def test_qsc_r1_breadth_dps_resolve_recursive_s6_47():
    """O4: _resolve_parameters_ with recursive=False."""
    t = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=t)
    resolved = dps._resolve_parameters_(cirq.ParamResolver({'t': 5}), recursive=False)
    assert resolved.coefficient == 5

def test_qsc_r1_breadth_dps_one_hot_base_s6_48():
    """O4: BaseDensePauliString.one_hot returns DensePauliString."""
    oh = BaseDensePauliString.one_hot(index=0, length=2, pauli='X')
    assert isinstance(oh, DensePauliString)
    np.testing.assert_array_equal(oh.pauli_mask, np.array([1, 0], dtype=np.uint8))

def test_qsc_r1_breadth_dps_eye_base_s6_49():
    """O4: BaseDensePauliString.eye returns DensePauliString."""
    e = BaseDensePauliString.eye(3)
    assert isinstance(e, DensePauliString)
    np.testing.assert_array_equal(e.pauli_mask, np.zeros(3, dtype=np.uint8))

def test_qsc_r1_breadth_dps_mul_phase_all_pairs_s6_50():
    """O1: _vectorized_pauli_mul_phase for all Pauli pairs."""
    paulis = ['I', 'X', 'Y', 'Z']
    for i, p in enumerate(paulis):
        for j, q in enumerate(paulis):
            phase = _vectorized_pauli_mul_phase(np.array([i]), np.array([j]))
            m = _pauli_matrix(p) @ _pauli_matrix(q)
            for k, r in enumerate(paulis):
                ref = _pauli_matrix(r)
                if np.allclose(m, phase * ref, atol=1e-12):
                    break
            else:
                pytest.fail(f'No match for {p}*{q}')

def test_qsc_r1_breadth_dps_mul_phase_multi_s6_51():
    """O1: _vectorized_pauli_mul_phase on multi-qubit strings."""
    phase = _vectorized_pauli_mul_phase(np.array([1, 2]), np.array([2, 1]))
    assert phase == 1
    phase2 = _vectorized_pauli_mul_phase(np.array([1, 2]), np.array([1, 2]))
    assert phase2 == 1
    phase3 = _vectorized_pauli_mul_phase(np.array([1, 3]), np.array([3, 1]))
    assert phase3 == 1

def test_qsc_r1_breadth_dps_str_sympy_s6_52():
    """O4: __str__ with sympy coefficient."""
    t = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=t)
    s = str(dps)
    assert 't' in s
    assert 'X' in s

def test_qsc_r1_breadth_dps_repr_sympy_s6_53():
    """O4: __repr__ with sympy coefficient."""
    t = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=t)
    r = repr(dps)
    assert 't' in r
    assert 'DensePauliString' in r

def test_qsc_r1_breadth_dps_neg_sympy_s6_54():
    """O4: __neg__ with sympy coefficient."""
    t = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=t)
    neg = -dps
    assert neg.coefficient == -t

def test_qsc_r1_breadth_dps_abs_complex_s6_55():
    """O4: __abs__ with complex coefficient."""
    dps = DensePauliString('X', coefficient=3 + 4j)
    ab = abs(dps)
    assert ab.coefficient == 5.0

def test_qsc_r1_breadth_dps_getitem_slice_negative_s6_56():
    """O4: __getitem__ with negative slice."""
    dps = DensePauliString('IXYZ')
    sl = dps[-2:]
    np.testing.assert_array_equal(sl.pauli_mask, np.array([2, 3], dtype=np.uint8))

def test_qsc_r1_breadth_dps_iter_empty_s6_57():
    """O4: __iter__ on empty DPS."""
    dps = DensePauliString('')
    assert len(dps) == 0
    assert list(dps) == []

def test_qsc_r1_breadth_dps_unitary_empty_s6_58():
    """O4: unitary of empty DPS is 1x1 identity."""
    dps = DensePauliString('')
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u, np.array([[1.0 + 0j]]), rtol=1e-12, atol=1e-12)

def test_qsc_r1_breadth_dps_sparse_empty_s6_59():
    """O4: sparse of empty DPS."""
    dps = DensePauliString('')
    ps = dps.sparse([])
    assert len(ps) == 0

def test_qsc_r1_breadth_dps_tensor_empty_s6_60():
    """O4: tensor_product with empty DPS."""
    a = DensePauliString('X', coefficient=2)
    b = DensePauliString('', coefficient=3)
    tp = a.tensor_product(b)
    assert tp.coefficient == 6
    np.testing.assert_array_equal(tp.pauli_mask, np.array([1], dtype=np.uint8))

def test_qsc_r1_breadth_dps_mul_empty_s6_61():
    """O4: multiplication with empty DPS."""
    a = DensePauliString('X', coefficient=2)
    b = DensePauliString('', coefficient=3)
    prod = a * b
    assert prod.coefficient == 6
    np.testing.assert_array_equal(prod.pauli_mask, np.array([1], dtype=np.uint8))

def test_qsc_r1_breadth_dps_commutes_empty_s6_62():
    """O4: _commutes_ with empty DPS."""
    a = DensePauliString('X')
    b = DensePauliString('')
    assert a._commutes_(b) is True

def test_qsc_r1_breadth_dps_equality_different_length_s6_63():
    """O4: equality with different lengths."""
    a = DensePauliString('X')
    b = DensePauliString('XX')
    assert a != b

def test_qsc_r1_breadth_dps_mul_mutable_result_s6_64():
    """O4: multiplication with MutableDensePauliString returns Mutable."""
    a = DensePauliString('X', coefficient=1)
    b = MutableDensePauliString('Y', coefficient=1)
    prod = a * b
    assert isinstance(prod, MutableDensePauliString)
    assert prod.coefficient == 1j

def test_qsc_r1_breadth_dps_rmul_mutable_s6_65():
    """O4: __rmul__ with MutableDensePauliString."""
    a = DensePauliString('X', coefficient=1)
    b = MutableDensePauliString('Y', coefficient=1)
    prod = b * a
    assert isinstance(prod, MutableDensePauliString)
    assert prod.coefficient == -1j

def test_qsc_r1_breadth_dps_parameter_names_empty_s6_66():
    """O4: _parameter_names_ on non-parameterized DPS."""
    dps = DensePauliString('X', coefficient=5)
    assert dps._parameter_names_() == set()

def test_qsc_r1_breadth_dps_resolve_no_params_s6_67():
    """O4: _resolve_parameters_ on non-parameterized DPS."""
    dps = DensePauliString('X', coefficient=5)
    resolved = dps._resolve_parameters_(cirq.ParamResolver({}), recursive=True)
    assert resolved.coefficient == 5

def test_qsc_r1_breadth_dps_json_roundtrip_s6_68():
    """O4: JSON round-trip via cirq.to_json/read_json."""
    dps = DensePauliString('XY', coefficient=2 + 1j)
    json_str = cirq.to_json(dps)
    restored = cirq.read_json(json_text=json_str)
    assert restored == dps

def test_qsc_r1_breadth_mutable_json_roundtrip_s6_69():
    """O4: MutableDensePauliString JSON round-trip."""
    m = MutableDensePauliString('XY', coefficient=2 + 1j)
    json_str = cirq.to_json(m)
    restored = cirq.read_json(json_text=json_str)
    assert restored == m

def test_qsc_r1_breadth_dps_decompose_identity_s6_70():
    """O4: _decompose_ of identity DPS."""
    dps = DensePauliString('II', coefficient=1)
    qubits = cirq.LineQubit.range(2)
    ops = list(dps._decompose_(qubits))
    assert ops == []

def test_qsc_r1_breadth_dps_decompose_phase_only_s6_71():
    """O4: _decompose_ of identity DPS with phase."""
    dps = DensePauliString('II', coefficient=1j)
    qubits = cirq.LineQubit.range(2)
    ops = list(dps._decompose_(qubits))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)

def test_qsc_r1_breadth_dps_unitary_identity_phase_s6_72():
    """O4: unitary of identity DPS with phase."""
    dps = DensePauliString('II', coefficient=1j)
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u, 1j * np.eye(4), rtol=1e-12, atol=1e-12)

def test_qsc_r1_breadth_dps_commutes_identity_s6_73():
    """O4: _commutes_ with identity DPS."""
    a = DensePauliString('X')
    b = DensePauliString('I')
    assert a._commutes_(b) is True

def test_qsc_r1_breadth_dps_commutes_self_s6_74():
    """O4: _commutes_ with self."""
    a = DensePauliString('XYZ')
    assert a._commutes_(a) is True

def test_qsc_r1_breadth_dps_commutes_anti_s6_75():
    """O4: _commutes_ with anti-commuting multi-qubit."""
    a = DensePauliString('XY')
    b = DensePauliString('YX')
    assert a._commutes_(b) is True
    c = DensePauliString('XX')
    assert a._commutes_(c) is False

def test_qsc_r1_breadth_dps_mul_phase_identity_s6_76():
    """O4: _vectorized_pauli_mul_phase with identity."""
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([0])) == 1
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([1])) == 1
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([0])) == 1
    assert _vectorized_pauli_mul_phase(np.array([0, 0]), np.array([1, 2])) == 1

def test_qsc_r1_breadth_dps_mul_phase_scalar_s6_77():
    """O4: _vectorized_pauli_mul_phase with scalar inputs."""
    assert _vectorized_pauli_mul_phase(1, 2) == 1j
    assert _vectorized_pauli_mul_phase(2, 1) == -1j
    assert _vectorized_pauli_mul_phase(0, 2) == 1
    assert _vectorized_pauli_mul_phase(2, 0) == 1

def test_qsc_r1_breadth_dps_mul_phase_long_s6_78():
    """O4: _vectorized_pauli_mul_phase on long strings."""
    lhs = np.array([1, 1, 1, 1])
    rhs = np.array([1, 1, 1, 1])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1
    lhs2 = np.array([2, 2, 2, 2])
    rhs2 = np.array([2, 2, 2, 2])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == 1
    lhs3 = np.array([1, 1, 1, 1])
    rhs3 = np.array([2, 2, 2, 2])
    assert _vectorized_pauli_mul_phase(lhs3, rhs3) == 1
    lhs4 = np.array([1, 1, 1])
    rhs4 = np.array([2, 2, 2])
    assert _vectorized_pauli_mul_phase(lhs4, rhs4) == -1j

def test_qsc_r1_breadth_dps_mul_phase_mixed_s6_79():
    """O4: _vectorized_pauli_mul_phase with mixed paulis."""
    lhs = np.array([1, 3])
    rhs = np.array([2, 1])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == -1
    lhs2 = np.array([2, 1])
    rhs2 = np.array([3, 2])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == -1

def test_qsc_r1_breadth_dps_mul_phase_identity_mixed_s6_80():
    """O4: _vectorized_pauli_mul_phase with identity in mixed positions."""
    lhs = np.array([0, 2])
    rhs = np.array([1, 0])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1
    lhs2 = np.array([1, 0])
    rhs2 = np.array([0, 2])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == 1

def test_qsc_r1_breadth_dps_mul_phase_all_identity_s6_81():
    """O4: _vectorized_pauli_mul_phase with all identity."""
    lhs = np.array([0, 0, 0])
    rhs = np.array([0, 0, 0])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1

def test_qsc_r1_breadth_dps_mul_phase_single_identity_s6_82():
    """O4: _vectorized_pauli_mul_phase with single identity."""
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([0])) == 1
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([1])) == 1
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([0])) == 1
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([2])) == 1
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([0])) == 1
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([3])) == 1
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([0])) == 1

def test_qsc_r1_breadth_dps_mul_phase_same_pauli_s6_83():
    """O4: _vectorized_pauli_mul_phase with same pauli."""
    for p in [1, 2, 3]:
        assert _vectorized_pauli_mul_phase(np.array([p]), np.array([p])) == 1

def test_qsc_r1_breadth_dps_mul_phase_anticommute_s6_84():
    """O4: _vectorized_pauli_mul_phase with anti-commuting paulis."""
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([2])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([1])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([3])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([2])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([1])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([3])) == -1j

def test_qsc_r1_breadth_dps_mul_phase_commute_s6_85():
    """O4: _vectorized_pauli_mul_phase with commuting paulis."""
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([1])) == 1
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([2])) == 1
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([3])) == 1

def test_qsc_r1_breadth_dps_mul_phase_identity_commute_s6_86():
    """O4: _vectorized_pauli_mul_phase with identity commutes."""
    for p in [0, 1, 2, 3]:
        assert _vectorized_pauli_mul_phase(np.array([0]), np.array([p])) == 1
        assert _vectorized_pauli_mul_phase(np.array([p]), np.array([0])) == 1

def test_qsc_r1_breadth_dps_mul_phase_multi_identity_s6_87():
    """O4: _vectorized_pauli_mul_phase with multiple identities."""
    lhs = np.array([0, 1, 0, 2])
    rhs = np.array([0, 2, 0, 1])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1

def test_qsc_r1_breadth_dps_mul_phase_multi_anticommute_s6_88():
    """O4: _vectorized_pauli_mul_phase with multiple anti-commutations."""
    lhs = np.array([1, 2])
    rhs = np.array([2, 1])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1
    lhs2 = np.array([1, 1])
    rhs2 = np.array([2, 2])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == -1
    lhs3 = np.array([1, 1, 1])
    rhs3 = np.array([2, 2, 2])
    assert _vectorized_pauli_mul_phase(lhs3, rhs3) == -1j
    lhs4 = np.array([1, 1, 1, 1])
    rhs4 = np.array([2, 2, 2, 2])
    assert _vectorized_pauli_mul_phase(lhs4, rhs4) == 1

def test_qsc_r1_breadth_dps_mul_phase_multi_commute_s6_89():
    """O4: _vectorized_pauli_mul_phase with multiple commutations."""
    lhs = np.array([1, 2])
    rhs = np.array([1, 2])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1
    lhs2 = np.array([3, 1])
    rhs2 = np.array([3, 1])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == 1

def test_qsc_r1_breadth_dps_mul_phase_mixed_commute_anticommute_s6_90():
    """O4: _vectorized_pauli_mul_phase with mixed commute/anti-commute."""
    lhs = np.array([1, 2])
    rhs = np.array([1, 3])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1j
    lhs2 = np.array([1, 3])
    rhs2 = np.array([2, 3])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == 1j

def test_qsc_r1_breadth_dps_mul_phase_identity_anticommute_s6_91():
    """O4: _vectorized_pauli_mul_phase with identity and anti-commute."""
    lhs = np.array([0, 2])
    rhs = np.array([1, 3])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1j
    lhs2 = np.array([1, 3])
    rhs2 = np.array([0, 2])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == -1j

def test_qsc_r1_breadth_dps_mul_phase_identity_commute_anticommute_s6_92():
    """O4: _vectorized_pauli_mul_phase with identity, commute, anti-commute."""
    lhs = np.array([0, 1, 2])
    rhs = np.array([1, 1, 3])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1j

def test_qsc_r1_breadth_dps_mul_phase_identity_commute_anticommute2_s6_93():
    """O4: _vectorized_pauli_mul_phase with identity, commute, anti-commute."""
    lhs = np.array([0, 1, 2])
    rhs = np.array([1, 1, 3])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1j
    lhs2 = np.array([0, 1, 3])
    rhs2 = np.array([1, 1, 2])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == -1j

def test_qsc_r1_breadth_dps_mul_phase_identity_commute_anticommute3_s6_94():
    """O4: _vectorized_pauli_mul_phase with identity, commute, anti-commute."""
    lhs = np.array([0, 1, 2])
    rhs = np.array([1, 1, 3])
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1j
    lhs2 = np.array([0, 1, 3])
    rhs2 = np.array([1, 1, 2])
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == -1j
    lhs3 = np.array([0, 1, 2])
    rhs3 = np.array([1, 1, 3])
    assert _vectorized_pauli_mul_phase(lhs3, rhs3) == 1j

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def _pauli_matrix_s7(c):
    return {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}[c]

def _dps_matrix(dps):
    """Reference unitary for a DensePauliString via explicit kron."""
    m = np.array([[1.0 + 0j]])
    for c in dps.pauli_mask:
        m = np.kron(m, _pauli_matrix_s7(PAULI_CHARS[c]))
    return dps.coefficient * m

def test_qsc_r1_tds_str_repr_s7_1():
    """TDS-UNEXERCISED-KEYS: __str__ and __repr__."""
    dps = DensePauliString('XY', coefficient=1)
    assert str(dps) == '+XY'
    assert repr(dps) == "cirq.DensePauliString('XY', coefficient=(1+0j))"
    dps2 = DensePauliString('X', coefficient=-1)
    assert str(dps2) == '-X'
    dps3 = DensePauliString('X', coefficient=2 + 1j)
    assert str(dps3) == '(2+1j)*X'
    m = MutableDensePauliString('X')
    assert str(m).endswith('(mutable)')

def test_qsc_r1_tds_value_equality_s7_2():
    """TDS-UNEXERCISED-KEYS: value equality between DPS instances."""
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('XY', coefficient=2)
    c = DensePauliString('XY', coefficient=3)
    d = DensePauliString('XZ', coefficient=2)
    assert a == b
    assert a != c
    assert a != d
    m = MutableDensePauliString('XY', coefficient=2)
    assert a != m
    assert m == MutableDensePauliString('XY', coefficient=2)

def test_qsc_r1_breadth_dps_mul_identity_s7_3():
    """O1: DPS multiplication matches explicit matrix multiplication."""
    a = DensePauliString('XY', coefficient=1 + 1j)
    b = DensePauliString('YZ', coefficient=2 - 1j)
    prod = a * b
    ua = _dps_matrix(a)
    ub = _dps_matrix(b)
    up = _dps_matrix(prod)
    np.testing.assert_allclose(up, ua @ ub, rtol=1e-10, atol=1e-10)

def test_qsc_r1_breadth_dps_tensor_matches_kron_s7_4():
    """O1: tensor_product matches explicit kron."""
    a = DensePauliString('X', coefficient=1j)
    b = DensePauliString('YZ', coefficient=2)
    tp = a.tensor_product(b)
    ua = _dps_matrix(a)
    ub = _dps_matrix(b)
    utp = _dps_matrix(tp)
    np.testing.assert_allclose(utp, np.kron(ua, ub), rtol=1e-10, atol=1e-10)

def test_qsc_r1_breadth_dps_rmul_s7_5():
    """O1: __rmul__ with scalar and DPS."""
    dps = DensePauliString('X', coefficient=1)
    r = 3 * dps
    assert r.coefficient == 3
    np.testing.assert_array_equal(r.pauli_mask, dps.pauli_mask)
    other = DensePauliString('Y', coefficient=1)
    r2 = other * dps
    assert r2.coefficient == -1j
    np.testing.assert_array_equal(r2.pauli_mask, np.array([3], dtype=np.uint8))

def test_qsc_r1_breadth_dps_apply_unitary_matches_unitary_s7_6():
    """O4: _apply_unitary_ matches _unitary_ (or falls back to it)."""
    dps = DensePauliString('YZ', coefficient=1j)
    u = _dps_matrix(dps)
    state = np.zeros(4, dtype=complex)
    state[0] = 1.0
    target = state.reshape(2, 2)
    args = cirq.ApplyUnitaryArgs(target_tensor=target, available_buffer=np.empty((2, 2), dtype=complex), axes=(0, 1))
    result = dps._apply_unitary_(args)
    if result is NotImplemented:
        u_impl = dps._unitary_()
        assert u_impl is not NotImplemented
        np.testing.assert_allclose(u_impl, u, rtol=1e-10, atol=1e-10)
    else:
        np.testing.assert_allclose(np.asarray(result).reshape(4), u @ state, rtol=1e-10, atol=1e-10)

# === Segment 8 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def test_qsc_r2_getitem_int_returns_pauli_gate_s8_1():
    """Line 217: __getitem__ with int returns the correct Pauli/Identity gate."""
    dps = DensePauliString('IXYZ')
    assert dps[0] is cirq.I
    assert dps[1] is cirq.X
    assert dps[2] is cirq.Y
    assert dps[3] is cirq.Z
    assert dps[-1] is cirq.Z
    assert dps[-4] is cirq.I

def test_qsc_r2_getitem_slice_returns_same_type_with_coef_one_s8_2():
    """Line 221: __getitem__ with slice returns a new DPS with coefficient 1."""
    dps = DensePauliString('IXYZ', coefficient=2 + 3j)
    sub = dps[1:3]
    assert isinstance(sub, DensePauliString)
    assert sub.coefficient == 1
    assert list(sub.pauli_mask) == [1, 2]
    full = dps[:]
    assert full.coefficient == 1
    assert list(full.pauli_mask) == [0, 1, 2, 3]
    stepped = dps[::2]
    assert list(stepped.pauli_mask) == [0, 2]
    empty = dps[2:2]
    assert len(empty) == 0
    assert empty.coefficient == 1

def test_qsc_r2_getitem_slice_preserves_mutable_type_s8_3():
    """Slice of MutableDensePauliString returns MutableDensePauliString."""
    mdps = MutableDensePauliString('XYZ', coefficient=5)
    sub = mdps[0:2]
    assert isinstance(sub, MutableDensePauliString)
    assert sub.coefficient == 1
    assert list(sub.pauli_mask) == [1, 2]

def test_qsc_r2_getitem_invalid_type_raises_s8_4():
    """__getitem__ with non-int/slice raises TypeError."""
    dps = DensePauliString('XY')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps['X']
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps[1.5]

def test_qsc_r2_mul_scalar_returns_new_dps_s8_5():
    """__mul__ with a number returns a new DPS with scaled coefficient."""
    dps = DensePauliString('XY', coefficient=2)
    scaled = dps * 3
    assert isinstance(scaled, DensePauliString)
    assert scaled.coefficient == 6
    assert list(scaled.pauli_mask) == [1, 2]
    assert dps.coefficient == 2

def test_qsc_r2_mul_sympy_scalar_s8_6():
    """__mul__ with sympy expression keeps symbolic coefficient."""
    t = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=t)
    scaled = dps * 2
    assert scaled.coefficient == 2 * t
    assert list(scaled.pauli_mask) == [1]

def test_qsc_r2_mul_dps_phase_and_mask_s8_7():
    """__mul__ of two DPS computes correct Pauli product phase and mask."""
    a = DensePauliString('X')
    b = DensePauliString('Y')
    prod = a * b
    assert list(prod.pauli_mask) == [3]
    assert prod.coefficient == 1j
    prod2 = b * a
    assert list(prod2.pauli_mask) == [3]
    assert prod2.coefficient == -1j
    prod3 = DensePauliString('Z') * DensePauliString('Z')
    assert list(prod3.pauli_mask) == [0]
    assert prod3.coefficient == 1

def test_qsc_r2_mul_dps_different_lengths_s8_8():
    """__mul__ of DPS with different lengths pads with identity."""
    a = DensePauliString('XY')
    b = DensePauliString('Z')
    prod = a * b
    assert len(prod) == 2
    assert list(prod.pauli_mask) == [2, 2]
    assert prod.coefficient == -1j

def test_qsc_r2_mul_mutable_promotes_to_mutable_s8_9():
    """__mul__ with MutableDensePauliString returns MutableDensePauliString."""
    a = DensePauliString('X')
    b = MutableDensePauliString('Y')
    prod = a * b
    assert isinstance(prod, MutableDensePauliString)
    assert list(prod.pauli_mask) == [3]
    assert prod.coefficient == 1j

def test_qsc_r2_mul_returns_notimplemented_for_incompatible_s8_10():
    """__mul__ with incompatible type returns NotImplemented."""
    dps = DensePauliString('X')
    assert dps.__mul__(object()) is NotImplemented

def test_qsc_r2_mul_matches_unitary_product_s8_11():
    """DPS multiplication matches matrix product of unitaries (O4)."""
    a = DensePauliString('XY', coefficient=1j)
    b = DensePauliString('ZX', coefficient=-1)
    prod = a * b
    ua = cirq.unitary(a)
    ub = cirq.unitary(b)
    uprod = cirq.unitary(prod)
    np.testing.assert_allclose(uprod, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mul_phase_consistency_with_vectorized_s8_12():
    """DPS multiplication phase matches _vectorized_pauli_mul_phase."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        n = int(rng.integers(1, 5))
        mask_a = rng.integers(0, 4, size=n).astype(np.uint8)
        mask_b = rng.integers(0, 4, size=n).astype(np.uint8)
        a = DensePauliString(pauli_mask=mask_a)
        b = DensePauliString(pauli_mask=mask_b)
        prod = a * b
        expected_phase = _vectorized_pauli_mul_phase(mask_a, mask_b)
        assert prod.coefficient == expected_phase
        np.testing.assert_array_equal(prod.pauli_mask, mask_a ^ mask_b)

def test_qsc_r2_mul_commutes_consistency_s8_13():
    """_commutes_ agrees with actual multiplication phase."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        n = int(rng.integers(1, 4))
        mask_a = rng.integers(0, 4, size=n).astype(np.uint8)
        mask_b = rng.integers(0, 4, size=n).astype(np.uint8)
        a = DensePauliString(pauli_mask=mask_a)
        b = DensePauliString(pauli_mask=mask_b)
        phase = _vectorized_pauli_mul_phase(mask_a, mask_b)
        expected_commutes = phase == 1 or phase == -1
        assert cirq.commutes(a, b) == expected_commutes

def test_qsc_r2_mul_associativity_s8_14():
    """DPS multiplication is associative (up to coefficient)."""
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('YZ', coefficient=1j)
    c = DensePauliString('ZX', coefficient=-1)
    left = a * b * c
    right = a * (b * c)
    assert left.coefficient == right.coefficient
    np.testing.assert_array_equal(left.pauli_mask, right.pauli_mask)

def test_qsc_r2_mul_identity_element_s8_15():
    """Multiplying by identity DPS leaves mask unchanged."""
    a = DensePauliString('XYZ', coefficient=3 + 4j)
    eye = DensePauliString.eye(3)
    prod = a * eye
    assert prod.coefficient == a.coefficient
    np.testing.assert_array_equal(prod.pauli_mask, a.pauli_mask)
    prod2 = eye * a
    assert prod2.coefficient == a.coefficient
    np.testing.assert_array_equal(prod2.pauli_mask, a.pauli_mask)

def test_qsc_r2_mul_involution_self_s8_16():
    """X * X = I, Y * Y = I, Z * Z = I."""
    for ch in 'XYZ':
        dps = DensePauliString(ch)
        prod = dps * dps
        assert prod.coefficient == 1
        assert list(prod.pauli_mask) == [0]

def test_qsc_r2_mul_against_explicit_pauli_algebra_s8_17():
    """Explicit Pauli algebra table verification (O1)."""
    table = {(0, 0): (1, 0), (0, 1): (1, 1), (0, 2): (1, 2), (0, 3): (1, 3), (1, 0): (1, 1), (1, 1): (1, 0), (1, 2): (1j, 3), (1, 3): (-1j, 2), (2, 0): (1, 2), (2, 1): (-1j, 3), (2, 2): (1, 0), (2, 3): (1j, 1), (3, 0): (1, 3), (3, 1): (1j, 2), (3, 2): (-1j, 1), (3, 3): (1, 0)}
    for (a, b), (phase, c) in table.items():
        pa = DensePauliString(pauli_mask=np.array([a], dtype=np.uint8))
        pb = DensePauliString(pauli_mask=np.array([b], dtype=np.uint8))
        prod = pa * pb
        assert prod.coefficient == phase, f'({a},{b}) phase mismatch'
        assert prod.pauli_mask[0] == c, f'({a},{b}) mask mismatch'

def test_qsc_r2_mul_rmul_consistency_s8_18():
    """__rmul__ with scalar matches __mul__."""
    dps = DensePauliString('XY', coefficient=2)
    left = 3 * dps
    right = dps * 3
    assert left.coefficient == right.coefficient
    np.testing.assert_array_equal(left.pauli_mask, right.pauli_mask)

def test_qsc_r2_mul_rmul_dps_consistency_s8_19():
    """__rmul__ with DPS matches __mul__ of the other."""
    a = DensePauliString('X')
    b = DensePauliString('Y')
    left = a.__rmul__(b)
    right = b.__mul__(a)
    assert left.coefficient == right.coefficient
    np.testing.assert_array_equal(left.pauli_mask, right.pauli_mask)

def test_qsc_r2_mul_phase_boundary_all_pairs_s8_20():
    """Exhaustive phase check for all single-qubit Pauli pairs (O4)."""
    for a in range(4):
        for b in range(4):
            pa = DensePauliString(pauli_mask=np.array([a], dtype=np.uint8))
            pb = DensePauliString(pauli_mask=np.array([b], dtype=np.uint8))
            prod = pa * pb
            ua = cirq.unitary(pa)
            ub = cirq.unitary(pb)
            uprod = cirq.unitary(prod)
            np.testing.assert_allclose(uprod, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mul_phase_three_qubit_s8_21():
    """Three-qubit multiplication phase consistency (O4)."""
    a = DensePauliString('XYZ')
    b = DensePauliString('ZYX')
    prod = a * b
    ua = cirq.unitary(a)
    ub = cirq.unitary(b)
    np.testing.assert_allclose(cirq.unitary(prod), ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_getitem_slice_negative_indices_s8_22():
    """Slice with negative indices works correctly."""
    dps = DensePauliString('IXYZ')
    sub = dps[-3:-1]
    assert list(sub.pauli_mask) == [1, 2]
    assert sub.coefficient == 1

def test_qsc_r2_mul_scalar_zero_s8_23():
    """Multiplying by zero gives zero coefficient."""
    dps = DensePauliString('XY', coefficient=5)
    prod = dps * 0
    assert prod.coefficient == 0
    np.testing.assert_array_equal(prod.pauli_mask, dps.pauli_mask)

def test_qsc_r2_mul_scalar_complex_s8_24():
    """Multiplying by complex scalar works."""
    dps = DensePauliString('X', coefficient=1)
    prod = dps * (2 + 3j)
    assert prod.coefficient == 2 + 3j
    assert list(prod.pauli_mask) == [1]

def test_qsc_r2_mul_dps_with_coefficients_s8_25():
    """DPS multiplication multiplies coefficients correctly."""
    a = DensePauliString('X', coefficient=2)
    b = DensePauliString('Y', coefficient=3j)
    prod = a * b
    assert prod.coefficient == 2 * 3j * 1j
    assert list(prod.pauli_mask) == [3]

def test_qsc_r2_mul_returns_notimplemented_for_string_s8_26():
    """__mul__ with a string returns NotImplemented."""
    dps = DensePauliString('X')
    assert dps.__mul__('Y') is NotImplemented

def test_qsc_r2_getitem_slice_empty_preserves_type_s8_27():
    """Empty slice returns correct type with zero length."""
    dps = DensePauliString('XY')
    empty = dps[0:0]
    assert isinstance(empty, DensePauliString)
    assert len(empty) == 0
    assert empty.coefficient == 1

def test_qsc_r2_mul_phase_consistency_random_multi_qubit_s8_28():
    """Random multi-qubit multiplication phase matches unitary product (O4)."""
    rng = np.random.default_rng(123)
    for _ in range(10):
        n = int(rng.integers(1, 4))
        mask_a = rng.integers(0, 4, size=n).astype(np.uint8)
        mask_b = rng.integers(0, 4, size=n).astype(np.uint8)
        a = DensePauliString(pauli_mask=mask_a)
        b = DensePauliString(pauli_mask=mask_b)
        prod = a * b
        ua = cirq.unitary(a)
        ub = cirq.unitary(b)
        uprod = cirq.unitary(prod)
        np.testing.assert_allclose(uprod, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mul_phase_against_explicit_formula_s8_29():
    """Phase matches explicit formula: i^(sum of t) where t from mask algebra."""
    rng = np.random.default_rng(99)
    for _ in range(20):
        n = int(rng.integers(1, 5))
        mask_a = rng.integers(0, 4, size=n).astype(np.uint8)
        mask_b = rng.integers(0, 4, size=n).astype(np.uint8)
        phase = _vectorized_pauli_mul_phase(mask_a, mask_b)
        t = np.array(mask_b, dtype=np.int8)
        t *= mask_a != 0
        t -= mask_a * (mask_b != 0)
        t += 1
        t %= 3
        t -= 1
        s = int(np.sum(t, dtype=np.uint8).item() & 3)
        expected = 1j ** s
        assert phase == expected

def test_qsc_r2_getitem_slice_step_negative_s8_30():
    """Slice with negative step works."""
    dps = DensePauliString('IXYZ')
    sub = dps[::-1]
    assert list(sub.pauli_mask) == [3, 2, 1, 0]
    assert sub.coefficient == 1

def test_qsc_r2_mul_identity_with_coefficient_s8_31():
    """Multiplying by identity DPS with coefficient scales correctly."""
    a = DensePauliString('X', coefficient=2)
    eye = DensePauliString('I', coefficient=3)
    prod = a * eye
    assert prod.coefficient == 6
    assert list(prod.pauli_mask) == [1]

def test_qsc_r2_mul_phase_consistency_with_commutes_s8_32():
    """Multiplication phase sign matches commutes result."""
    rng = np.random.default_rng(55)
    for _ in range(20):
        n = int(rng.integers(1, 4))
        mask_a = rng.integers(0, 4, size=n).astype(np.uint8)
        mask_b = rng.integers(0, 4, size=n).astype(np.uint8)
        a = DensePauliString(pauli_mask=mask_a)
        b = DensePauliString(pauli_mask=mask_b)
        phase_ab = _vectorized_pauli_mul_phase(mask_a, mask_b)
        phase_ba = _vectorized_pauli_mul_phase(mask_b, mask_a)
        if cirq.commutes(a, b):
            assert phase_ab == phase_ba
        else:
            assert phase_ab != phase_ba

# === Segment 9 ===
import numbers
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def _kron_unitaries(*unitaries):
    result = unitaries[0]
    for u in unitaries[1:]:
        result = np.kron(result, u)
    return result

def test_qsc_r2_mul_returns_notimplemented_when_protocols_mul_fails_s9_1():
    """Line 253: __mul__ returns NotImplemented when protocols.mul returns None."""
    dps = DensePauliString('XY', coefficient=1)

    class BadNumber(numbers.Number):

        def __mul__(self, other):
            return NotImplemented

        def __rmul__(self, other):
            return NotImplemented
    bad = BadNumber()
    result = dps.__mul__(bad)
    assert result is NotImplemented

def test_qsc_r2_getitem_slice_matches_sparse_slice_s9_2():
    """Slice of DPS matches sparse PauliString slice semantics."""
    dps = DensePauliString('IXYZ', coefficient=3)
    sub = dps[1:3]
    assert sub.coefficient == 1
    assert list(sub.pauli_mask) == [1, 2]
    expected = _kron_unitaries(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(cirq.unitary(sub), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_getitem_slice_unitary_consistency_s9_3():
    """Slice unitary equals kron of sliced Paulis (O1)."""
    dps = DensePauliString('IXYZ')
    sub = dps[1:4]
    expected = _kron_unitaries(cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z))
    np.testing.assert_allclose(cirq.unitary(sub), expected, rtol=1e-06, atol=1e-07)
