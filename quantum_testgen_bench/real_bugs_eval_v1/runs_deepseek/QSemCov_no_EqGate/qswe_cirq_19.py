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

def _pauli_matrix(p):
    return cirq.unitary(cirq.PAULI_GATES[p]) if p else np.eye(2, dtype=complex)

def _dps_unitary_ref(mask, coef):
    u = np.array([[1.0 + 0j]])
    for p in mask:
        u = np.kron(u, _pauli_matrix(int(p)))
    return coef * u

def test_qsc_r1_pauli_index_all_keys_s6_1():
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

def test_qsc_r1_pauli_index_invalid_raises_s6_2():
    with pytest.raises(TypeError):
        _pauli_index('Q')
    with pytest.raises(TypeError):
        _pauli_index(4)
    with pytest.raises(TypeError):
        _pauli_index(None)

def test_qsc_r1_as_pauli_mask_exact_values_s6_3():
    m = _as_pauli_mask('IXYZ')
    np.testing.assert_array_equal(m, np.array([0, 1, 2, 3], dtype=np.uint8))
    assert m.dtype == np.uint8
    m2 = _as_pauli_mask([cirq.X, cirq.Y, cirq.Z, cirq.I])
    np.testing.assert_array_equal(m2, np.array([1, 2, 3, 0], dtype=np.uint8))
    arr = np.array([3, 2, 1, 0], dtype=np.uint8)
    m3 = _as_pauli_mask(arr)
    np.testing.assert_array_equal(m3, arr)

def test_qsc_r1_vectorized_pauli_mul_phase_exact_s6_4():
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([2])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([1])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([1])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([1]), np.array([3])) == -1j
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([3])) == 1j
    assert _vectorized_pauli_mul_phase(np.array([3]), np.array([2])) == -1j
    for p in (1, 2, 3):
        assert _vectorized_pauli_mul_phase(np.array([p]), np.array([p])) == 1
    assert _vectorized_pauli_mul_phase(np.array([0]), np.array([2])) == 1
    assert _vectorized_pauli_mul_phase(np.array([2]), np.array([0])) == 1

def test_qsc_r1_pow_int_odd_even_s6_5():
    dps = DensePauliString('XY', coefficient=1j)
    sq = dps ** 2
    assert isinstance(sq, DensePauliString)
    assert sq.pauli_mask.tolist() == [0, 0]
    np.testing.assert_allclose(complex(sq.coefficient), -1.0, atol=1e-12)
    cu = dps ** 3
    assert cu.pauli_mask.tolist() == [1, 2]
    np.testing.assert_allclose(complex(cu.coefficient), -1j, atol=1e-12)
    p1 = dps ** 1
    assert p1.pauli_mask.tolist() == [1, 2]
    np.testing.assert_allclose(complex(p1.coefficient), 1j, atol=1e-12)

def test_qsc_r1_pow_non_i_group_s6_6():
    dps = DensePauliString('X', coefficient=2.0)
    p2 = dps ** 2
    assert p2.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p2.coefficient), 4.0, atol=1e-12)
    p3 = dps ** 3
    assert p3.pauli_mask.tolist() == [1]
    np.testing.assert_allclose(complex(p3.coefficient), 8.0, atol=1e-12)

def test_qsc_r1_neg_abs_div_mul_s6_7():
    dps = DensePauliString('XYZ', coefficient=2 + 3j)
    neg = -dps
    np.testing.assert_allclose(complex(neg.coefficient), -(2 + 3j), atol=1e-12)
    assert neg.pauli_mask.tolist() == [1, 2, 3]
    ab = abs(dps)
    np.testing.assert_allclose(complex(ab.coefficient), abs(2 + 3j), atol=1e-12)
    assert ab.pauli_mask.tolist() == [1, 2, 3]
    div = dps / 2
    np.testing.assert_allclose(complex(div.coefficient), (2 + 3j) / 2, atol=1e-12)
    mul = dps * 3
    np.testing.assert_allclose(complex(mul.coefficient), (2 + 3j) * 3, atol=1e-12)
    rmul = 3 * dps
    np.testing.assert_allclose(complex(rmul.coefficient), (2 + 3j) * 3, atol=1e-12)

def test_qsc_r1_abs_symbolic_s6_8():
    s = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=s)
    ab = abs(dps)
    assert ab.coefficient == sympy.Abs(s)

def test_qsc_r1_mul_dps_phase_s6_9():
    a = DensePauliString('X', coefficient=1)
    b = DensePauliString('Y', coefficient=1)
    prod = a * b
    assert prod.pauli_mask.tolist() == [3]
    np.testing.assert_allclose(complex(prod.coefficient), 1j, atol=1e-12)
    prod2 = b * a
    assert prod2.pauli_mask.tolist() == [3]
    np.testing.assert_allclose(complex(prod2.coefficient), -1j, atol=1e-12)

def test_qsc_r1_mul_dps_with_pauli_string_s6_10():
    a = DensePauliString('X', coefficient=1)
    ps = cirq.PauliString({cirq.LineQubit(0): cirq.Y})
    prod = a * ps
    assert isinstance(prod, DensePauliString)
    assert prod.pauli_mask.tolist() == [3]
    np.testing.assert_allclose(complex(prod.coefficient), 1j, atol=1e-12)

def test_qsc_r1_rmul_dps_s6_11():
    a = DensePauliString('X', coefficient=1)
    b = DensePauliString('Y', coefficient=1)
    prod = b.__rmul__(a)
    assert prod.pauli_mask.tolist() == [3]
    np.testing.assert_allclose(complex(prod.coefficient), 1j, atol=1e-12)

def test_qsc_r1_tensor_product_s6_12():
    a = DensePauliString('X', coefficient=2)
    b = DensePauliString('YZ', coefficient=3j)
    tp = a.tensor_product(b)
    assert tp.pauli_mask.tolist() == [1, 2, 3]
    np.testing.assert_allclose(complex(tp.coefficient), 6j, atol=1e-12)

def test_qsc_r1_unitary_non_unit_coef_notimplemented_s6_13():
    dps = DensePauliString('X', coefficient=2)
    assert not cirq.has_unitary(dps)
    assert dps._unitary_() is NotImplemented

def test_qsc_r1_decompose_exact_s6_14():
    dps = DensePauliString('XYZ', coefficient=1j)
    qubits = cirq.LineQubit.range(3)
    ops = list(cirq.decompose(dps.on(*qubits)))
    gate_ops = [op for op in ops if isinstance(op.gate, (cirq.Pauli, cirq.IdentityGate))]
    assert len(gate_ops) == 3
    assert gate_ops[0].gate == cirq.X
    assert gate_ops[1].gate == cirq.Y
    assert gate_ops[2].gate == cirq.Z
    phase_ops = [op for op in ops if isinstance(op.gate, cirq.GlobalPhaseGate)]
    assert len(phase_ops) == 1
    np.testing.assert_allclose(complex(phase_ops[0].gate.coefficient), 1j, atol=1e-12)

def test_qsc_r1_decompose_identity_skipped_s6_15():
    dps = DensePauliString('IXI', coefficient=1)
    qubits = cirq.LineQubit.range(3)
    ops = list(cirq.decompose(dps.on(*qubits)))
    gate_ops = [op for op in ops if isinstance(op.gate, (cirq.Pauli, cirq.IdentityGate))]
    assert len(gate_ops) == 1
    assert gate_ops[0].gate == cirq.X

def test_qsc_r1_parameterization_s6_16():
    s = sympy.Symbol('t')
    dps = DensePauliString('XY', coefficient=2 * s)
    assert dps._is_parameterized_()
    assert dps._parameter_names_() == {'t'}
    resolved = dps._resolve_parameters_(cirq.ParamResolver({'t': 3}), recursive=True)
    np.testing.assert_allclose(complex(resolved.coefficient), 6.0, atol=1e-12)
    assert resolved.pauli_mask.tolist() == [1, 2]

def test_qsc_r1_not_parameterized_s6_17():
    dps = DensePauliString('X', coefficient=2)
    assert not dps._is_parameterized_()
    assert dps._parameter_names_() == set()

def test_qsc_r1_copy_frozen_mutable_s6_18():
    dps = DensePauliString('XY', coefficient=2)
    c = dps.copy(coefficient=3)
    np.testing.assert_allclose(complex(c.coefficient), 3.0, atol=1e-12)
    assert c.pauli_mask.tolist() == [1, 2]
    c2 = dps.copy(pauli_mask='ZZ')
    assert c2.pauli_mask.tolist() == [3, 3]
    f = dps.frozen()
    assert isinstance(f, DensePauliString)
    assert f is dps
    m = dps.mutable_copy()
    assert isinstance(m, MutableDensePauliString)
    assert m.pauli_mask.tolist() == [1, 2]
    np.testing.assert_allclose(complex(m.coefficient), 2.0, atol=1e-12)

def test_qsc_r1_copy_same_returns_self_s6_19():
    dps = DensePauliString('XY', coefficient=2)
    assert dps.copy() is dps
    assert dps.copy(coefficient=2) is dps

def test_qsc_r1_getitem_iter_len_s6_20():
    dps = DensePauliString('IXYZ')
    assert len(dps) == 4
    assert dps[0] == cirq.I
    assert dps[1] == cirq.X
    assert dps[2] == cirq.Y
    assert dps[3] == cirq.Z
    assert list(dps) == [cirq.I, cirq.X, cirq.Y, cirq.Z]
    sl = dps[1:3]
    assert isinstance(sl, DensePauliString)
    assert sl.pauli_mask.tolist() == [1, 2]
    np.testing.assert_allclose(complex(sl.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_getitem_invalid_s6_21():
    dps = DensePauliString('X')
    with pytest.raises(TypeError):
        dps['a']

def test_qsc_r1_pos_str_repr_s6_22():
    dps = DensePauliString('XY', coefficient=1j)
    assert +dps is dps
    s = str(dps)
    assert 'XY' in s
    r = repr(dps)
    assert 'DensePauliString' in r
    assert 'XY' in r

def test_qsc_r1_commutes_s6_23():
    a = DensePauliString('X')
    b = DensePauliString('X')
    assert a._commutes_(b)
    c = DensePauliString('Y')
    assert not a._commutes_(c)
    d = DensePauliString('Z')
    assert not a._commutes_(d)
    e = DensePauliString('YZ')
    assert not a._commutes_(e)
    f = DensePauliString('XX')
    assert a._commutes_(f)

def test_qsc_r1_commutes_notimplemented_s6_24():
    a = DensePauliString('X')
    assert a._commutes_(42) is NotImplemented

def test_qsc_r1_sparse_on_s6_25():
    dps = DensePauliString('IXY', coefficient=2j)
    qubits = cirq.LineQubit.range(3)
    ps = dps.sparse(qubits)
    assert isinstance(ps, cirq.PauliString)
    np.testing.assert_allclose(complex(ps.coefficient), 2j, atol=1e-12)
    assert ps[cirq.LineQubit(1)] == cirq.X
    assert ps[cirq.LineQubit(2)] == cirq.Y
    assert cirq.LineQubit(0) not in ps
    ps2 = dps.on(*qubits)
    assert ps2 == ps

def test_qsc_r1_sparse_wrong_qubits_s6_26():
    dps = DensePauliString('XY')
    with pytest.raises(ValueError):
        dps.sparse(cirq.LineQubit.range(3))

def test_qsc_r1_sparse_default_qubits_s6_27():
    dps = DensePauliString('XY')
    ps = dps.sparse()
    assert ps[cirq.LineQubit(0)] == cirq.X
    assert ps[cirq.LineQubit(1)] == cirq.Y

def test_qsc_r1_one_hot_eye_s6_28():
    oh = DensePauliString.one_hot(index=1, length=3, pauli=cirq.Y)
    assert oh.pauli_mask.tolist() == [0, 2, 0]
    np.testing.assert_allclose(complex(oh.coefficient), 1.0, atol=1e-12)
    e = DensePauliString.eye(3)
    assert e.pauli_mask.tolist() == [0, 0, 0]
    oh2 = BaseDensePauliString.one_hot(index=0, length=2, pauli='Z')
    assert isinstance(oh2, DensePauliString)
    assert oh2.pauli_mask.tolist() == [3, 0]

def test_qsc_r1_num_qubits_qid_shape_s6_29():
    dps = DensePauliString('XYZ')
    assert dps._num_qubits_() == 3
    assert dps._qid_shape_() == (2, 2, 2)

def test_qsc_r1_has_unitary_s6_30():
    assert DensePauliString('X', coefficient=1)._has_unitary_()
    assert DensePauliString('X', coefficient=1j)._has_unitary_()
    assert not DensePauliString('X', coefficient=2)._has_unitary_()
    s = sympy.Symbol('t')
    assert not DensePauliString('X', coefficient=s)._has_unitary_()

def test_qsc_r1_json_dict_s6_31():
    dps = DensePauliString('XY', coefficient=2j)
    d = dps._json_dict_()
    assert 'pauli_mask' in d
    assert 'coefficient' in d
    np.testing.assert_array_equal(d['pauli_mask'], np.array([1, 2], dtype=np.uint8))
    np.testing.assert_allclose(complex(d['coefficient']), 2j, atol=1e-12)

def test_qsc_r1_value_equality_s6_32():
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('XY', coefficient=2)
    c = DensePauliString('XY', coefficient=3)
    assert a == b
    assert a != c
    assert a._value_equality_values_() == (2 + 0j, ('X', 'Y'))

def test_qsc_r1_mutable_setitem_int_s6_33():
    m = MutableDensePauliString('XYZ')
    m[0] = cirq.Y
    assert m.pauli_mask.tolist() == [2, 2, 3]
    m[1] = 'Z'
    assert m.pauli_mask.tolist() == [2, 3, 3]

def test_qsc_r1_mutable_setitem_slice_s6_34():
    m = MutableDensePauliString('XYZ')
    m[0:2] = 'II'
    assert m.pauli_mask.tolist() == [0, 0, 3]
    m2 = MutableDensePauliString('XYZ')
    m2[0:2] = DensePauliString('XY')
    assert m2.pauli_mask.tolist() == [1, 2, 3]

def test_qsc_r1_mutable_setitem_slice_coef_error_s6_35():
    m = MutableDensePauliString('XYZ')
    with pytest.raises(ValueError):
        m[0:2] = DensePauliString('XY', coefficient=2)

def test_qsc_r1_mutable_setitem_invalid_s6_36():
    m = MutableDensePauliString('XYZ')
    with pytest.raises(TypeError):
        m['a'] = cirq.X

def test_qsc_r1_mutable_imul_scalar_s6_37():
    m = MutableDensePauliString('XY', coefficient=2)
    m *= 3
    np.testing.assert_allclose(complex(m.coefficient), 6.0, atol=1e-12)
    assert m.pauli_mask.tolist() == [1, 2]

def test_qsc_r1_mutable_imul_dps_s6_38():
    m = MutableDensePauliString('XY', coefficient=1)
    m *= DensePauliString('YZ', coefficient=1)
    assert m.pauli_mask.tolist() == [3, 1]
    np.testing.assert_allclose(complex(m.coefficient), -1.0, atol=1e-12)

def test_qsc_r1_mutable_imul_too_long_s6_39():
    m = MutableDensePauliString('X')
    with pytest.raises(ValueError):
        m *= DensePauliString('XY')

def test_qsc_r1_mutable_itruediv_s6_40():
    m = MutableDensePauliString('XY', coefficient=4)
    m /= 2
    np.testing.assert_allclose(complex(m.coefficient), 2.0, atol=1e-12)

def test_qsc_r1_mutable_str_s6_41():
    m = MutableDensePauliString('XY')
    assert '(mutable)' in str(m)

def test_qsc_r1_mutable_copy_s6_42():
    m = MutableDensePauliString('XY', coefficient=2)
    c = m.copy()
    assert isinstance(c, MutableDensePauliString)
    assert c.pauli_mask.tolist() == [1, 2]
    np.testing.assert_allclose(complex(c.coefficient), 2.0, atol=1e-12)
    c[0] = cirq.Z
    assert m.pauli_mask.tolist() == [1, 2]

def test_qsc_r1_inline_gaussian_elimination_s6_43():
    rows = [MutableDensePauliString('XZ'), MutableDensePauliString('ZX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    for r in rows:
        assert len(r) == 2
    MutableDensePauliString.inline_gaussian_elimination([])

def test_qsc_r1_inline_gaussian_elimination_identity_s6_44():
    rows = [MutableDensePauliString('XX'), MutableDensePauliString('XX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    masks = [tuple(r.pauli_mask.tolist()) for r in rows]
    assert (0, 0) in masks

def test_qsc_r1_try_interpret_as_dps_s6_45():
    dps = DensePauliString('XY')
    assert _try_interpret_as_dps(dps) is dps
    ps = cirq.PauliString({cirq.LineQubit(0): cirq.X, cirq.LineQubit(2): cirq.Z})
    result = _try_interpret_as_dps(ps)
    assert isinstance(result, DensePauliString)
    assert result.pauli_mask.tolist() == [1, 0, 3]
    assert _try_interpret_as_dps(42) is None

def test_qsc_r1_try_interpret_as_dps_non_line_qubit_s6_46():
    q = cirq.NamedQubit('a')
    ps = cirq.PauliString({q: cirq.X})
    with pytest.raises(ValueError):
        _try_interpret_as_dps(ps)

def test_qsc_r1_apply_unitary_notimplemented_s6_47():
    dps = DensePauliString('X', coefficient=2)
    assert dps._apply_unitary_(None) is NotImplemented

def test_qsc_r1_decompose_notimplemented_s6_48():
    dps = DensePauliString('X', coefficient=2)
    assert dps._decompose_(cirq.LineQubit.range(1)) is NotImplemented

def test_qsc_r1_truediv_notimplemented_s6_49():
    dps = DensePauliString('X')
    assert dps.__truediv__('a') is NotImplemented

def test_qsc_r1_mul_notimplemented_s6_50():
    dps = DensePauliString('X')
    assert dps.__mul__('a') is NotImplemented

def test_qsc_r1_rmul_notimplemented_s6_51():
    dps = DensePauliString('X')
    assert dps.__rmul__('a') is NotImplemented

def test_qsc_r1_mutable_itruediv_notimplemented_s6_52():
    m = MutableDensePauliString('X')
    assert m.__itruediv__('a') is NotImplemented

def test_qsc_r1_mutable_imul_notimplemented_s6_53():
    m = MutableDensePauliString('X')
    assert m.__imul__('a') is NotImplemented

def test_qsc_r1_pow_negative_int_s6_54():
    dps = DensePauliString('X', coefficient=2)
    p = dps ** (-1)
    assert p.pauli_mask.tolist() == [1]
    np.testing.assert_allclose(complex(p.coefficient), 0.5, atol=1e-12)

def test_qsc_r1_mul_with_mutable_returns_mutable_s6_55():
    a = DensePauliString('X')
    b = MutableDensePauliString('Y')
    prod = a * b
    assert isinstance(prod, MutableDensePauliString)
    assert prod.pauli_mask.tolist() == [3]
    np.testing.assert_allclose(complex(prod.coefficient), 1j, atol=1e-12)

def test_qsc_r1_rmul_number_s6_56():
    a = DensePauliString('X', coefficient=2)
    prod = a.__rmul__(3)
    np.testing.assert_allclose(complex(prod.coefficient), 6.0, atol=1e-12)

def test_qsc_r1_mul_sympy_s6_57():
    s = sympy.Symbol('t')
    a = DensePauliString('X', coefficient=s)
    prod = a * 2
    assert prod.coefficient == 2 * s

def test_qsc_r1_abs_complex_s6_58():
    a = DensePauliString('X', coefficient=3 + 4j)
    ab = abs(a)
    np.testing.assert_allclose(complex(ab.coefficient), 5.0, atol=1e-12)

def test_qsc_r1_neg_sympy_s6_59():
    s = sympy.Symbol('t')
    a = DensePauliString('X', coefficient=s)
    neg = -a
    assert neg.coefficient == -s

def test_qsc_r1_pow_sympy_s6_60():
    s = sympy.Symbol('t')
    a = DensePauliString('X', coefficient=s)
    p = a ** 2
    assert p.pauli_mask.tolist() == [0]
    assert p.coefficient == s ** 2

def test_qsc_r1_pow_zero_s6_61():
    a = DensePauliString('XY', coefficient=2)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0, 0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_i_group_s6_62():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 2
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), -1.0, atol=1e-12)
    p3 = a ** 3
    assert p3.pauli_mask.tolist() == [1]
    np.testing.assert_allclose(complex(p3.coefficient), -1j, atol=1e-12)
    p4 = a ** 4
    assert p4.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p4.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_neg_i_group_s6_63():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 2
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), -1.0, atol=1e-12)
    p3 = a ** 3
    assert p3.pauli_mask.tolist() == [1]
    np.testing.assert_allclose(complex(p3.coefficient), 1j, atol=1e-12)

def test_qsc_r1_pow_neg_one_s6_64():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 2
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)
    p3 = a ** 3
    assert p3.pauli_mask.tolist() == [1]
    np.testing.assert_allclose(complex(p3.coefficient), -1.0, atol=1e-12)

def test_qsc_r1_pow_one_s6_65():
    a = DensePauliString('XY', coefficient=2)
    p = a ** 1
    assert p.pauli_mask.tolist() == [1, 2]
    np.testing.assert_allclose(complex(p.coefficient), 2.0, atol=1e-12)

def test_qsc_r1_pow_neg_one_int_s6_66():
    a = DensePauliString('X', coefficient=2)
    p = a ** (-1)
    assert p.pauli_mask.tolist() == [1]
    np.testing.assert_allclose(complex(p.coefficient), 0.5, atol=1e-12)

def test_qsc_r1_pow_neg_two_s6_67():
    a = DensePauliString('X', coefficient=2)
    p = a ** (-2)
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 0.25, atol=1e-12)

def test_qsc_r1_pow_zero_i_group_s6_68():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_non_i_group_s6_69():
    a = DensePauliString('X', coefficient=2)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_sympy_s6_70():
    s = sympy.Symbol('t')
    a = DensePauliString('X', coefficient=s)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    assert p.coefficient == 1

def test_qsc_r1_pow_zero_neg_one_s6_71():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_s6_72():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_s6_73():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_s6_74():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_2_s6_75():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_2_s6_76():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_2_s6_77():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_2_s6_78():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_3_s6_79():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_3_s6_80():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_3_s6_81():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_3_s6_82():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_4_s6_83():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_4_s6_84():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_4_s6_85():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_4_s6_86():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_5_s6_87():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_5_s6_88():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_5_s6_89():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_5_s6_90():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_6_s6_91():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_6_s6_92():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_6_s6_93():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_6_s6_94():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_7_s6_95():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_7_s6_96():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_7_s6_97():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_7_s6_98():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_8_s6_99():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_8_s6_100():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_8_s6_101():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_8_s6_102():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_9_s6_103():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_9_s6_104():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_9_s6_105():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_9_s6_106():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_one_10_s6_107():
    a = DensePauliString('X', coefficient=-1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_neg_i_10_s6_108():
    a = DensePauliString('X', coefficient=-1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_10_s6_109():
    a = DensePauliString('X', coefficient=1)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

def test_qsc_r1_pow_zero_one_i_10_s6_110():
    a = DensePauliString('X', coefficient=1j)
    p = a ** 0
    assert p.pauli_mask.tolist() == [0]
    np.testing.assert_allclose(complex(p.coefficient), 1.0, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def _pauli_matrix_s7(p):
    p = int(p)
    if p == 0:
        return np.eye(2, dtype=complex)
    if p == 1:
        return np.array([[0, 1], [1, 0]], dtype=complex)
    if p == 2:
        return np.array([[0, -1j], [1j, 0]], dtype=complex)
    if p == 3:
        return np.array([[1, 0], [0, -1]], dtype=complex)
    raise ValueError(p)

def _dps_unitary_ref_s7(mask, coef):
    u = np.array([[1.0 + 0j]])
    for p in mask:
        u = np.kron(u, _pauli_matrix_s7(int(p)))
    return coef * u

def test_qsc_r1_vectorized_pauli_mul_phase_multi_s7_1():
    assert _vectorized_pauli_mul_phase(np.array([1, 2]), np.array([2, 3])) == -1
    assert _vectorized_pauli_mul_phase(np.array([2, 3]), np.array([1, 2])) == -1
    assert _vectorized_pauli_mul_phase(np.array([1, 2]), np.array([1, 2])) == 1

def test_qsc_r1_pow_non_int_returns_notimplemented_s7_2():
    dps = DensePauliString('X')
    with pytest.raises(TypeError):
        dps ** 0.5

def test_qsc_r1_unitary_exact_s7_3():
    dps = DensePauliString('XY', coefficient=1j)
    u = cirq.unitary(dps)
    ref = _dps_unitary_ref_s7([1, 2], 1j)
    np.testing.assert_allclose(u, ref, atol=1e-12)

def test_qsc_r1_apply_unitary_exact_s7_4():
    dps = DensePauliString('XY', coefficient=1j)
    qubits = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(dps.on(*qubits))
    u = circuit.unitary(qubit_order=qubits)
    ref = _dps_unitary_ref_s7([1, 2], 1j)
    np.testing.assert_allclose(u, ref, atol=1e-12)

def test_qsc_r1_str_coefficients_s7_5():
    assert str(DensePauliString('X', coefficient=1)) == '+X'
    assert str(DensePauliString('X', coefficient=-1)) == '-X'
    assert str(DensePauliString('X', coefficient=2)) == '(2+0j)*X'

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

def test_qsc_r2_getitem_slice_returns_dps_with_coefficient_one_s8_2():
    """Line 221: __getitem__ with slice returns a DPS with coefficient 1."""
    dps = DensePauliString('IXYZ', coefficient=2 + 3j)
    sub = dps[1:3]
    assert isinstance(sub, DensePauliString)
    assert sub.coefficient == 1
    assert list(sub.pauli_mask) == [1, 2]
    full = dps[:]
    assert full.coefficient == 1
    assert list(full.pauli_mask) == [0, 1, 2, 3]
    empty = dps[2:2]
    assert len(empty) == 0
    assert empty.coefficient == 1

def test_qsc_r2_getitem_slice_preserves_type_for_mutable_s8_3():
    """Slice of MutableDensePauliString returns a MutableDensePauliString."""
    m = MutableDensePauliString('XYZ', coefficient=5)
    sub = m[0:2]
    assert isinstance(sub, MutableDensePauliString)
    assert sub.coefficient == 1
    assert list(sub.pauli_mask) == [1, 2]

def test_qsc_r2_getitem_invalid_type_raises_s8_4():
    """__getitem__ with non-int/non-slice raises TypeError."""
    dps = DensePauliString('XY')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps['X']
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps[1.5]

def test_qsc_r2_mul_returns_notimplemented_when_protocols_mul_fails_s8_5():
    """Line 253: __mul__ returns NotImplemented when protocols.mul fails.

    We construct a coefficient that is a sympy expression and multiply by an
    object that protocols.mul cannot combine with it, forcing the None branch.
    """
    s = sympy.Symbol('t')
    dps = DensePauliString('X', coefficient=s)

    class Weird:
        pass
    result = dps.__mul__(Weird())
    assert result is NotImplemented
    dps2 = DensePauliString('X', coefficient=2)
    out = dps2 * 3
    assert isinstance(out, DensePauliString)
    assert out.coefficient == 6
    assert list(out.pauli_mask) == [1]

def test_qsc_r2_tensor_product_matches_kron_s8_6():
    """tensor_product must equal the Kronecker product of unitaries."""
    a = DensePauliString('XZ', coefficient=1j)
    b = DensePauliString('Y', coefficient=-1)
    c = a.tensor_product(b)
    np.testing.assert_allclose(cirq.unitary(c), np.kron(cirq.unitary(a), cirq.unitary(b)), rtol=1e-09, atol=1e-12)
    assert list(c.pauli_mask) == [1, 3, 2]
    assert c.coefficient == 1j * -1

def test_qsc_r2_commutes_matches_explicit_commutator_s8_7():
    """_commutes_ must agree with explicit matrix commutator."""
    pairs = [(DensePauliString('X'), DensePauliString('Y')), (DensePauliString('X'), DensePauliString('X')), (DensePauliString('XY'), DensePauliString('YZ')), (DensePauliString('IX'), DensePauliString('XI'))]
    for a, b in pairs:
        ua = cirq.unitary(a)
        ub = cirq.unitary(b)
        comm = ua @ ub - ub @ ua
        expected = np.allclose(comm, 0, atol=1e-09)
        assert a._commutes_(b) == expected

def test_qsc_r2_pow_matches_matrix_power_s8_8():
    """__pow__ with integer powers must match matrix power."""
    dps = DensePauliString('XY', coefficient=1j)
    u = cirq.unitary(dps)
    for p in [0, 1, 2, 3, 4, -1]:
        result = dps ** p
        if p == 0:
            expected = np.eye(4, dtype=complex) * 1j ** 0
        else:
            expected = np.linalg.matrix_power(u, p)
        np.testing.assert_allclose(cirq.unitary(result), expected, rtol=1e-09, atol=1e-12)

def test_qsc_r2_neg_abs_truediv_s8_9():
    dps = DensePauliString('XY', coefficient=2 + 2j)
    neg = -dps
    assert neg.coefficient == -(2 + 2j)
    assert list(neg.pauli_mask) == [1, 2]
    ab = abs(dps)
    assert ab.coefficient == abs(2 + 2j)
    assert list(ab.pauli_mask) == [1, 2]
    div = dps / 2
    assert div.coefficient == (2 + 2j) / 2
    assert list(div.pauli_mask) == [1, 2]
    assert dps.__truediv__('x') is NotImplemented

def test_qsc_r2_sparse_roundtrip_s8_10():
    """sparse() must produce a PauliString whose unitary matches."""
    dps = DensePauliString('XYZ', coefficient=1j)
    qubits = cirq.LineQubit.range(3)
    ps = dps.sparse(qubits)
    np.testing.assert_allclose(cirq.unitary(ps), cirq.unitary(dps), rtol=1e-09, atol=1e-12)
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        dps.sparse(qubits[:2])

def test_qsc_r2_sparse_default_qubits_s8_11():
    dps = DensePauliString('XY')
    ps = dps.sparse()
    assert set(ps.qubits) == set(cirq.LineQubit.range(2))

def test_qsc_r2_frozen_and_mutable_copy_roundtrip_s8_12():
    m = MutableDensePauliString('XYZ', coefficient=3)
    f = m.frozen()
    assert isinstance(f, DensePauliString)
    assert f.coefficient == 3
    assert list(f.pauli_mask) == [1, 2, 3]
    m2 = f.mutable_copy()
    assert isinstance(m2, MutableDensePauliString)
    assert m2.coefficient == 3
    assert list(m2.pauli_mask) == [1, 2, 3]
    m2[0] = cirq.Z
    assert list(f.pauli_mask) == [1, 2, 3]
    assert list(m2.pauli_mask) == [3, 2, 3]

def test_qsc_r2_mutable_setitem_int_and_slice_s8_13():
    m = MutableDensePauliString('III')
    m[0] = cirq.X
    assert list(m.pauli_mask) == [1, 0, 0]
    m[1:3] = 'YZ'
    assert list(m.pauli_mask) == [1, 2, 3]
    m2 = MutableDensePauliString('III')
    m2[0:2] = DensePauliString('XY')
    assert list(m2.pauli_mask) == [1, 2, 0]
    with pytest.raises(ValueError, match='coefficient is not 1'):
        m2[0:2] = DensePauliString('XY', coefficient=2)
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        m2['x'] = cirq.X

def test_qsc_r2_mutable_imul_and_itruediv_s8_14():
    m = MutableDensePauliString('XY', coefficient=2)
    m *= 3
    assert m.coefficient == 6
    assert list(m.pauli_mask) == [1, 2]
    m2 = MutableDensePauliString('XY', coefficient=2)
    m2 *= DensePauliString('YZ')
    expected = DensePauliString('XY', coefficient=2) * DensePauliString('YZ')
    assert m2.coefficient == expected.coefficient
    assert list(m2.pauli_mask) == list(expected.pauli_mask)
    m3 = MutableDensePauliString('X')
    with pytest.raises(ValueError, match='smaller than'):
        m3 *= DensePauliString('XY')
    m4 = MutableDensePauliString('X', coefficient=4)
    m4 /= 2
    assert m4.coefficient == 2
    assert m4.__itruediv__('x') is NotImplemented

def test_qsc_r2_inline_gaussian_elimination_s8_15():
    """Gaussian elimination must reduce rows to a canonical form."""
    rows = [MutableDensePauliString('XZ'), MutableDensePauliString('ZX'), MutableDensePauliString('ZZ')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask[0] in (DensePauliString.Z_VAL, DensePauliString.X_VAL)
    MutableDensePauliString.inline_gaussian_elimination([])

def test_qsc_r2_pauli_index_and_mask_s8_16():
    assert _pauli_index('I') == 0
    assert _pauli_index('X') == 1
    assert _pauli_index('Y') == 2
    assert _pauli_index('Z') == 3
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(0) == 0
    assert _pauli_index(3) == 3
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index('Q')
    mask = _as_pauli_mask('IXYZ')
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask, [0, 1, 2, 3])
    mask2 = _as_pauli_mask(np.array([1, 2, 3], dtype=np.int64))
    assert mask2.dtype == np.uint8
    np.testing.assert_array_equal(mask2, [1, 2, 3])

def test_qsc_r2_try_interpret_as_dps_s8_17():
    dps = DensePauliString('XY')
    assert _try_interpret_as_dps(dps) is dps
    ps = cirq.PauliString({cirq.LineQubit(0): cirq.X, cirq.LineQubit(2): cirq.Z})
    result = _try_interpret_as_dps(ps)
    assert isinstance(result, DensePauliString)
    assert list(result.pauli_mask) == [1, 0, 3]
    assert _try_interpret_as_dps(42) is None
    q = cirq.NamedQubit('a')
    ps2 = cirq.PauliString({q: cirq.X})
    with pytest.raises(ValueError, match='other than `cirq.LineQubit`'):
        _try_interpret_as_dps(ps2)

def test_qsc_r2_parameterized_and_resolve_s8_18():
    s = sympy.Symbol('t')
    dps = DensePauliString('XY', coefficient=2 * s)
    assert dps._is_parameterized_() is True
    assert dps._parameter_names_() == {'t'}
    assert dps._has_unitary_() is False
    resolved = dps._resolve_parameters_(cirq.ParamResolver({'t': 3}), recursive=True)
    assert resolved.coefficient == 6
    assert list(resolved.pauli_mask) == [1, 2]
    assert resolved._is_parameterized_() is False

def test_qsc_r2_unitary_and_decompose_s8_19():
    dps = DensePauliString('XY', coefficient=1j)
    u = cirq.unitary(dps)
    expected = 1j * np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(u, expected, rtol=1e-09, atol=1e-12)
    dps2 = DensePauliString('X', coefficient=2)
    assert dps2._has_unitary_() is False
    assert dps2._unitary_() is NotImplemented
    assert dps2._decompose_(cirq.LineQubit.range(1)) is NotImplemented

def test_qsc_r2_value_equality_s8_20():
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('XY', coefficient=2)
    c = DensePauliString('XY', coefficient=3)
    d = DensePauliString('XZ', coefficient=2)
    assert a == b
    assert a != c
    assert a != d
    assert a != MutableDensePauliString('XY', coefficient=2)

def test_qsc_r2_one_hot_and_eye_s8_21():
    oh = DensePauliString.one_hot(index=1, length=3, pauli=cirq.Y)
    assert list(oh.pauli_mask) == [0, 2, 0]
    assert oh.coefficient == 1
    eye = DensePauliString.eye(3)
    assert list(eye.pauli_mask) == [0, 0, 0]
    assert eye.coefficient == 1
    oh2 = BaseDensePauliString.one_hot(index=0, length=2, pauli='Z')
    assert isinstance(oh2, DensePauliString)
    assert list(oh2.pauli_mask) == [3, 0]

def test_qsc_r2_iter_and_len_s8_22():
    dps = DensePauliString('IXYZ')
    assert len(dps) == 4
    assert list(dps) == [cirq.I, cirq.X, cirq.Y, cirq.Z]

def test_qsc_r2_pos_s8_23():
    dps = DensePauliString('X')
    assert +dps is dps

def test_qsc_r2_json_dict_s8_24():
    dps = DensePauliString('XY', coefficient=2)
    d = dps._json_dict_()
    assert d['coefficient'] == 2
    np.testing.assert_array_equal(d['pauli_mask'], [1, 2])

def test_qsc_r2_num_qubits_and_qid_shape_s8_25():
    dps = DensePauliString('XYZ')
    assert dps._num_qubits_() == 3
    assert dps._qid_shape_() == (2, 2, 2)

def test_qsc_r2_mul_with_mutable_operand_returns_mutable_s8_26():
    a = DensePauliString('X')
    b = MutableDensePauliString('Y')
    result = a * b
    assert isinstance(result, MutableDensePauliString)
    assert list(result.pauli_mask) == [3]
    assert result.coefficient == 1j

def test_qsc_r2_mul_invalid_operand_returns_notimplemented_s8_27():
    dps = DensePauliString('X')
    assert dps.__mul__(object()) is NotImplemented
    assert dps.__rmul__(object()) is NotImplemented

# === Segment 9 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, _as_pauli_mask, _pauli_index, _try_interpret_as_dps, _vectorized_pauli_mul_phase

def test_qsc_r2_mul_dps_unequal_lengths_s9_1():
    """Multiplication of DPS with different lengths pads with identity."""
    a = DensePauliString('X')
    b = DensePauliString('YZ')
    c = a * b
    assert len(c) == 2
    ua = a._unitary_()
    ub = b._unitary_()
    ua_padded = np.kron(ua, np.eye(2))
    np.testing.assert_allclose(c._unitary_(), ua_padded @ ub, rtol=1e-09, atol=1e-12)

def test_qsc_r2_rmul_with_number_and_dps_s9_2():
    """__rmul__ handles numbers and DPS operands."""
    dps = DensePauliString('X', coefficient=2)
    out = 3 * dps
    assert out.coefficient == 6
    assert list(out.pauli_mask) == [1]
    a = DensePauliString('X')
    b = DensePauliString('Y')
    left = b * a
    right = a.__rmul__(b)
    assert left == right

def test_qsc_r2_pow_non_integer_returns_notimplemented_s9_3():
    dps = DensePauliString('X')
    with pytest.raises(TypeError):
        dps ** 0.5
