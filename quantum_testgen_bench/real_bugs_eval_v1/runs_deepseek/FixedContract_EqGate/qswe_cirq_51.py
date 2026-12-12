# === Segment 0 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_pauli_chars_and_gates_consistency_s0_1():
    assert PAULI_CHARS == 'IXYZ'
    assert len(PAULI_GATES) == 4
    assert PAULI_GATES[0] is cirq.I
    assert PAULI_GATES[1] is cirq.X
    assert PAULI_GATES[2] is cirq.Y
    assert PAULI_GATES[3] is cirq.Z

def test_pauli_index_accepts_all_forms_s0_2():
    assert _pauli_index(cirq.I) == 0
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(cirq.Y) == 2
    assert _pauli_index(cirq.Z) == 3
    assert _pauli_index('I') == 0
    assert _pauli_index('x') == 1
    assert _pauli_index('Y') == 2
    assert _pauli_index('z') == 3
    assert _pauli_index(0) == 0
    assert _pauli_index(1) == 1
    assert _pauli_index(2) == 2
    assert _pauli_index(3) == 3

def test_pauli_index_rejects_invalid_s0_3():
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index('Q')
    with pytest.raises(TypeError):
        _pauli_index(4)
    with pytest.raises(TypeError):
        _pauli_index(None)

def test_as_pauli_mask_from_string_and_array_s0_4():
    m = _as_pauli_mask('IXYZ')
    assert m.dtype == np.uint8
    np.testing.assert_array_equal(m, np.array([0, 1, 2, 3], dtype=np.uint8))
    m2 = _as_pauli_mask([cirq.X, cirq.Y, cirq.Z])
    np.testing.assert_array_equal(m2, np.array([1, 2, 3], dtype=np.uint8))
    arr = np.array([3, 2, 1, 0], dtype=np.uint8)
    m3 = _as_pauli_mask(arr)
    np.testing.assert_array_equal(m3, arr)

def test_vectorized_pauli_mul_phase_scalar_and_array_s0_5():
    assert _vectorized_pauli_mul_phase(0, 1) == 1
    assert _vectorized_pauli_mul_phase(1, 0) == 1
    assert _vectorized_pauli_mul_phase(1, 1) == 1
    assert _vectorized_pauli_mul_phase(2, 2) == 1
    assert _vectorized_pauli_mul_phase(3, 3) == 1
    assert _vectorized_pauli_mul_phase(1, 2) == 1j
    assert _vectorized_pauli_mul_phase(2, 1) == -1j
    assert _vectorized_pauli_mul_phase(2, 3) == 1j
    assert _vectorized_pauli_mul_phase(3, 2) == -1j
    assert _vectorized_pauli_mul_phase(3, 1) == 1j
    assert _vectorized_pauli_mul_phase(1, 3) == -1j
    lhs = np.array([1, 1], dtype=np.uint8)
    rhs = np.array([2, 2], dtype=np.uint8)
    assert _vectorized_pauli_mul_phase(lhs, rhs) == -1

def test_dense_pauli_string_construction_and_properties_s0_6():
    dps = DensePauliString('IXYZ', coefficient=2j)
    assert len(dps) == 4
    assert dps.coefficient == 2j
    np.testing.assert_array_equal(dps.pauli_mask, np.array([0, 1, 2, 3], dtype=np.uint8))
    assert dps.pauli_mask.flags.writeable is False
    assert dps._num_qubits_() == 4

def test_mutable_dense_pauli_string_mask_is_writeable_s0_7():
    mdps = MutableDensePauliString('XYZ')
    assert mdps.pauli_mask.flags.writeable is True
    mdps.pauli_mask[0] = 0
    assert mdps.pauli_mask[0] == 0

def test_one_hot_and_eye_s0_8():
    dps = DensePauliString.one_hot(index=1, length=3, pauli=cirq.Y)
    np.testing.assert_array_equal(dps.pauli_mask, np.array([0, 2, 0], dtype=np.uint8))
    assert dps.coefficient == 1
    eye = DensePauliString.eye(4)
    np.testing.assert_array_equal(eye.pauli_mask, np.zeros(4, dtype=np.uint8))
    assert eye.coefficient == 1
    base = BaseDensePauliString.one_hot(index=0, length=2, pauli='Z')
    assert isinstance(base, DensePauliString)
    np.testing.assert_array_equal(base.pauli_mask, np.array([3, 0], dtype=np.uint8))
    mut = MutableDensePauliString.one_hot(index=0, length=2, pauli='Z')
    assert isinstance(mut, MutableDensePauliString)

def test_has_unitary_and_unitary_values_s0_9():
    dps = DensePauliString('XY', coefficient=1)
    assert dps._has_unitary_()
    u = cirq.unitary(dps)
    expected = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(u, expected, atol=1e-08)
    dps2 = DensePauliString('X', coefficient=2)
    assert not dps2._has_unitary_()
    assert cirq.unitary(dps2, default=None) is None
    s = sympy.Symbol('t')
    dps3 = DensePauliString('X', coefficient=s)
    assert not dps3._has_unitary_()

def test_decompose_returns_notimplemented_for_non_unitary_s0_10():
    dps = DensePauliString('X', coefficient=2)
    qubits = cirq.LineQubit.range(1)
    assert dps._decompose_(qubits) is NotImplemented

def test_parameterization_and_resolution_s0_11():
    s = sympy.Symbol('a')
    dps = DensePauliString('XY', coefficient=s)
    assert dps._is_parameterized_()
    assert dps._parameter_names_() == {'a'}
    resolved = cirq.resolve_parameters(dps, {'a': 2j})
    assert resolved.coefficient == 2j
    np.testing.assert_array_equal(resolved.pauli_mask, dps.pauli_mask)
    dps2 = DensePauliString('X', coefficient=1)
    assert not dps2._is_parameterized_()
    assert dps2._parameter_names_() == set()

def test_pos_neg_and_abs_s0_12():
    dps = DensePauliString('XY', coefficient=2j)
    assert +dps is dps
    neg = -dps
    assert neg.coefficient == -2j
    np.testing.assert_array_equal(neg.pauli_mask, dps.pauli_mask)
    ab = abs(dps)
    assert ab.coefficient == 2.0
    np.testing.assert_array_equal(ab.pauli_mask, dps.pauli_mask)
    s = sympy.Symbol('x')
    dps_s = DensePauliString('X', coefficient=s)
    ab_s = abs(dps_s)
    assert ab_s.coefficient == sympy.Abs(s)

def test_pow_integer_and_non_integer_s0_13():
    dps = DensePauliString('XY', coefficient=1j)
    p2 = dps ** 2
    assert p2.coefficient == -1
    np.testing.assert_array_equal(p2.pauli_mask, np.zeros(2, dtype=np.uint8))
    p1 = dps ** 1
    assert p1.coefficient == 1j
    np.testing.assert_array_equal(p1.pauli_mask, dps.pauli_mask)
    p3 = dps ** 3
    assert p3.coefficient == -1j
    np.testing.assert_array_equal(p3.pauli_mask, dps.pauli_mask)
    assert dps.__pow__(0.5) is NotImplemented
    dps2 = DensePauliString('X', coefficient=2)
    p = dps2 ** 3
    assert p.coefficient == 8
    np.testing.assert_array_equal(p.pauli_mask, dps2.pauli_mask)

def test_mul_dense_pauli_strings_s0_14():
    a = DensePauliString('XY')
    b = DensePauliString('YZ')
    c = a * b
    assert c.coefficient == -1
    np.testing.assert_array_equal(c.pauli_mask, np.array([3, 1], dtype=np.uint8))
    a2 = DensePauliString('X')
    b2 = DensePauliString('YZ')
    c2 = a2 * b2
    assert c2.coefficient == 1j
    np.testing.assert_array_equal(c2.pauli_mask, np.array([3, 3], dtype=np.uint8))
    m = MutableDensePauliString('X')
    d = DensePauliString('Y')
    prod = m * d
    assert isinstance(prod, MutableDensePauliString)

def test_mul_scalar_and_pauli_like_s0_15():
    dps = DensePauliString('XY', coefficient=2)
    scaled = dps * 3
    assert scaled.coefficient == 6
    np.testing.assert_array_equal(scaled.pauli_mask, dps.pauli_mask)
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    res = dps * op
    assert res.coefficient == 2
    np.testing.assert_array_equal(res.pauli_mask, np.array([0, 2], dtype=np.uint8))
    assert dps.__mul__('bad') is NotImplemented

def test_rmul_scalar_and_pauli_like_s0_16():
    dps = DensePauliString('XY', coefficient=2)
    scaled = 3 * dps
    assert scaled.coefficient == 6
    np.testing.assert_array_equal(scaled.pauli_mask, dps.pauli_mask)
    q = cirq.LineQubit(0)
    op = cirq.Y(q)
    res = op * dps
    assert res.coefficient == 2 * -1j
    np.testing.assert_array_equal(res.pauli_mask, np.array([3, 2], dtype=np.uint8))
    assert dps.__rmul__('bad') is NotImplemented

def test_tensor_product_s0_17():
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('Z', coefficient=3j)
    t = a.tensor_product(b)
    assert t.coefficient == 6j
    np.testing.assert_array_equal(t.pauli_mask, np.array([1, 2, 3], dtype=np.uint8))

def test_getitem_int_and_slice_s0_18():
    dps = DensePauliString('IXYZ', coefficient=2)
    assert dps[0] is cirq.I
    assert dps[1] is cirq.X
    assert dps[2] is cirq.Y
    assert dps[3] is cirq.Z
    sl = dps[1:3]
    assert isinstance(sl, DensePauliString)
    assert sl.coefficient == 1
    np.testing.assert_array_equal(sl.pauli_mask, np.array([1, 2], dtype=np.uint8))
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        _ = dps['bad']

def test_iter_and_len_s0_19():
    dps = DensePauliString('XYZ')
    assert list(dps) == [cirq.X, cirq.Y, cirq.Z]
    assert len(dps) == 3

def test_str_and_repr_s0_20():
    assert str(DensePauliString('IXYZ')) == '+IXYZ'
    assert str(DensePauliString('IXYZ', coefficient=-1)) == '-IXYZ'
    assert str(DensePauliString('X', coefficient=2j)) == '2j*X'
    s = sympy.Symbol('a')
    assert str(DensePauliString('X', coefficient=s)) == 'a*X'
    r = repr(DensePauliString('XY', coefficient=2j))
    assert r.startswith('cirq.DensePauliString(')
    assert "'XY'" in r
    assert 'coefficient=' in r
    assert str(MutableDensePauliString('X')).endswith('(mutable)')

def test_commutes_between_dense_pauli_strings_s0_21():
    a = DensePauliString('XX')
    b = DensePauliString('XX')
    assert cirq.commutes(a, b)
    c = DensePauliString('XY')
    d = DensePauliString('XZ')
    assert not cirq.commutes(c, d)
    e = DensePauliString('X')
    f = DensePauliString('XY')
    assert cirq.commutes(e, f)

def test_commutes_with_pauli_operation_s0_22():
    dps = DensePauliString('XY')
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    assert cirq.commutes(dps, cirq.X(q0))
    assert not cirq.commutes(dps, cirq.Y(q0))
    assert not cirq.commutes(dps, cirq.Z(q1))
    q = cirq.NamedQubit('a')
    with pytest.raises(ValueError, match='other than `cirq.LineQubit`'):
        cirq.commutes(dps, cirq.X(q))

def test_frozen_and_mutable_copy_s0_23():
    dps = DensePauliString('XY', coefficient=2)
    assert dps.frozen() is dps
    m = dps.mutable_copy()
    assert isinstance(m, MutableDensePauliString)
    assert m.coefficient == 2
    np.testing.assert_array_equal(m.pauli_mask, dps.pauli_mask)
    m.pauli_mask[0] = 0
    assert dps.pauli_mask[0] == 1
    f = m.frozen()
    assert isinstance(f, DensePauliString)
    assert f.coefficient == 2

def test_copy_semantics_s0_24():
    dps = DensePauliString('XY', coefficient=2)
    assert dps.copy() is dps
    assert dps.copy(coefficient=2) is dps
    c = dps.copy(coefficient=3)
    assert c is not dps
    assert c.coefficient == 3
    np.testing.assert_array_equal(c.pauli_mask, dps.pauli_mask)
    c2 = dps.copy(pauli_mask='ZZ')
    np.testing.assert_array_equal(c2.pauli_mask, np.array([3, 3], dtype=np.uint8))
    m = MutableDensePauliString('XY', coefficient=2)
    m2 = m.copy()
    assert m2 is not m
    assert m2.coefficient == 2
    np.testing.assert_array_equal(m2.pauli_mask, m.pauli_mask)

def test_mutable_setitem_int_and_slice_s0_25():
    m = MutableDensePauliString('XYZ')
    m[0] = cirq.I
    np.testing.assert_array_equal(m.pauli_mask, np.array([0, 2, 3], dtype=np.uint8))
    m[1:3] = 'XY'
    np.testing.assert_array_equal(m.pauli_mask, np.array([0, 1, 2], dtype=np.uint8))
    other = DensePauliString('ZZ')
    m[0:2] = other
    np.testing.assert_array_equal(m.pauli_mask, np.array([3, 3, 2], dtype=np.uint8))
    bad = DensePauliString('XX', coefficient=2)
    with pytest.raises(ValueError, match='coefficient is not 1'):
        m[0:2] = bad
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        m['bad'] = cirq.X

def test_mutable_imul_dense_pauli_string_s0_26():
    m = MutableDensePauliString('XY', coefficient=1)
    other = DensePauliString('YZ')
    m *= other
    assert m.coefficient == -1
    np.testing.assert_array_equal(m.pauli_mask, np.array([3, 1], dtype=np.uint8))
    m2 = MutableDensePauliString('X')
    with pytest.raises(ValueError, match='smaller than'):
        m2 *= DensePauliString('XY')

def test_mutable_imul_scalar_and_pauli_like_s0_27():
    m = MutableDensePauliString('XY', coefficient=2)
    m *= 3
    assert m.coefficient == 6
    q = cirq.LineQubit(0)
    m *= cirq.X(q)
    assert m.coefficient == 6
    np.testing.assert_array_equal(m.pauli_mask, np.array([0, 2], dtype=np.uint8))
    assert m.__imul__('bad') is NotImplemented

def test_mutable_itruediv_s0_28():
    m = MutableDensePauliString('XY', coefficient=4)
    m /= 2
    assert m.coefficient == 2
    np.testing.assert_array_equal(m.pauli_mask, np.array([1, 2], dtype=np.uint8))
    assert m.__itruediv__('bad') is NotImplemented

def test_inline_gaussian_elimination_empty_s0_29():
    rows = []
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows == []

def test_inline_gaussian_elimination_basic_s0_30():
    rows = [MutableDensePauliString('XX'), MutableDensePauliString('XY')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask[0] in (1, 3)
    assert rows[1].pauli_mask[0] == 0

def test_value_equality_s0_31():
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('XY', coefficient=2)
    c = DensePauliString('XY', coefficient=3)
    d = DensePauliString('XZ', coefficient=2)
    assert a == b
    assert a != c
    assert a != d
    m1 = MutableDensePauliString('XY', coefficient=2)
    m2 = MutableDensePauliString('XY', coefficient=2)
    assert m1 == m2
    m2[0] = cirq.Z
    assert m1 != m2
    assert a != m1

def test_json_roundtrip_s0_32():
    dps = DensePauliString('IXYZ', coefficient=2j)
    data = cirq.to_json(dps)
    restored = cirq.read_json(json_text=data)
    assert restored == dps
    np.testing.assert_array_equal(restored.pauli_mask, dps.pauli_mask)
    assert restored.coefficient == dps.coefficient

# === Segment 1 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_truediv_s1_1():
    dps = DensePauliString('XY', coefficient=2)
    d = dps / 2
    assert d.coefficient == 1
    np.testing.assert_array_equal(d.pauli_mask, dps.pauli_mask)
    s = sympy.Symbol('s')
    d2 = dps / s
    assert sympy.simplify(d2.coefficient - 2 / s) == 0
    assert dps.__truediv__('bad') is NotImplemented

# === Segment 2 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_sparse_default_qubits_and_values_s2_1():
    d = DensePauliString('IXYZ', coefficient=2j)
    ps = d.sparse()
    assert isinstance(ps, cirq.PauliString)
    assert ps.coefficient == 2j
    assert len(ps) == 3
    qs = sorted(ps.qubits, key=lambda q: q.x)
    assert qs == [cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3)]
    assert ps[cirq.LineQubit(1)] == cirq.X
    assert ps[cirq.LineQubit(2)] == cirq.Y
    assert ps[cirq.LineQubit(3)] == cirq.Z

def test_sparse_explicit_qubits_s2_2():
    d = DensePauliString('XYZ', coefficient=-1)
    qubits = [cirq.LineQubit(10), cirq.LineQubit(11), cirq.LineQubit(12)]
    ps = d.sparse(qubits)
    assert ps.coefficient == -1
    assert ps[cirq.LineQubit(10)] == cirq.X
    assert ps[cirq.LineQubit(11)] == cirq.Y
    assert ps[cirq.LineQubit(12)] == cirq.Z

def test_sparse_wrong_number_of_qubits_raises_s2_3():
    d = DensePauliString('XYZ')
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        d.sparse([cirq.LineQubit(0), cirq.LineQubit(1)])
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        d.sparse([cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3)])

def test_sparse_all_identity_s2_4():
    d = DensePauliString('III', coefficient=3)
    ps = d.sparse()
    assert ps.coefficient == 3
    assert len(ps) == 0

def test_sparse_matches_on_s2_5():
    d = DensePauliString('XZY', coefficient=1j)
    qubits = [cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2)]
    assert d.sparse(qubits) == d.on(*qubits)

def test_mul_dense_by_dense_phase_and_mask_s2_6():
    a = DensePauliString('XY')
    b = DensePauliString('YZ')
    c = a * b
    assert isinstance(c, DensePauliString)
    assert c.coefficient == -1
    assert list(c.pauli_mask) == [3, 1]

def test_mul_dense_by_mutable_returns_mutable_s2_7():
    a = DensePauliString('X')
    b = MutableDensePauliString('Y')
    c = a * b
    assert isinstance(c, MutableDensePauliString)
    assert c.coefficient == 1j
    assert list(c.pauli_mask) == [3]

def test_mul_dense_by_dense_different_lengths_s2_8():
    a = DensePauliString('X')
    b = DensePauliString('YZ')
    c = a * b
    assert c.coefficient == 1j
    assert list(c.pauli_mask) == [3, 3]

def test_mul_by_scalar_number_s2_9():
    a = DensePauliString('XY', coefficient=2)
    c = a * 3
    assert isinstance(c, DensePauliString)
    assert c.coefficient == 6
    assert list(c.pauli_mask) == [1, 2]

def test_mul_by_unsupported_returns_notimplemented_s2_10():
    a = DensePauliString('X')
    result = a.__mul__('not a pauli')
    assert result is NotImplemented

def test_getitem_returns_pauli_gates_s2_11():
    d = DensePauliString('IXYZ')
    assert d[0] == cirq.I
    assert d[1] == cirq.X
    assert d[2] == cirq.Y
    assert d[3] == cirq.Z

def test_getitem_negative_index_s2_12():
    d = DensePauliString('XYZ')
    assert d[-1] == cirq.Z
    assert d[-3] == cirq.X

def test_getitem_mutable_s2_13():
    d = MutableDensePauliString('XY')
    assert d[0] == cirq.X
    assert d[1] == cirq.Y

def test_getitem_out_of_range_raises_s2_14():
    d = DensePauliString('XY')
    with pytest.raises(IndexError):
        _ = d[5]

def test_sparse_roundtrip_with_on_s2_15():
    d = DensePauliString('IXYZ', coefficient=1j)
    qubits = cirq.LineQubit.range(4)
    ps = d.sparse(qubits)
    assert ps.coefficient == 1j
    assert ps[cirq.LineQubit(1)] == cirq.X
    assert ps[cirq.LineQubit(2)] == cirq.Y
    assert ps[cirq.LineQubit(3)] == cirq.Z
    assert cirq.LineQubit(0) not in ps.qubits

# === Segment 3 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_str_coefficient_one_s3_1():
    ps = DensePauliString('IXYZ', coefficient=1)
    assert str(ps) == '+IXYZ'

def test_str_coefficient_minus_one_s3_2():
    ps = DensePauliString('IXYZ', coefficient=-1)
    assert str(ps) == '-IXYZ'

def test_str_coefficient_complex_number_s3_3():
    ps = DensePauliString('XY', coefficient=2j)
    assert str(ps) == '2j*XY'

def test_str_coefficient_sympy_symbol_s3_4():
    a = sympy.Symbol('a')
    ps = DensePauliString('XY', coefficient=a)
    assert str(ps) == 'a*XY'

def test_str_coefficient_sympy_expression_s3_5():
    a = sympy.Symbol('a')
    expr = a + 1
    ps = DensePauliString('XY', coefficient=expr)
    assert str(ps) == f'({expr})*XY'

def test_str_coefficient_sympy_mul_expression_s3_6():
    a = sympy.Symbol('a')
    expr = 2 * a
    ps = DensePauliString('XY', coefficient=expr)
    assert str(ps) == f'({expr})*XY'

def test_str_empty_mask_s3_7():
    ps = DensePauliString('', coefficient=1)
    assert str(ps) == '+'

def test_str_all_identity_s3_8():
    ps = DensePauliString('IIII', coefficient=-1)
    assert str(ps) == '-IIII'

def test_mutable_setitem_int_s3_9():
    ps = MutableDensePauliString('IXYZ')
    ps[0] = cirq.X
    assert ps.pauli_mask[0] == 1
    ps[1] = cirq.Y
    assert ps.pauli_mask[1] == 2
    ps[2] = cirq.Z
    assert ps.pauli_mask[2] == 3
    ps[3] = cirq.I
    assert ps.pauli_mask[3] == 0

def test_mutable_setitem_int_string_s3_10():
    ps = MutableDensePauliString('IIII')
    ps[0] = 'X'
    assert ps.pauli_mask[0] == 1
    ps[1] = 'Y'
    assert ps.pauli_mask[1] == 2
    ps[2] = 'Z'
    assert ps.pauli_mask[2] == 3
    ps[3] = 'I'
    assert ps.pauli_mask[3] == 0

def test_mutable_setitem_int_numeric_s3_11():
    ps = MutableDensePauliString('IIII')
    ps[0] = 1
    assert ps.pauli_mask[0] == 1
    ps[1] = 2
    assert ps.pauli_mask[1] == 2
    ps[2] = 3
    assert ps.pauli_mask[2] == 3
    ps[3] = 0
    assert ps.pauli_mask[3] == 0

def test_mutable_setitem_slice_string_s3_12():
    ps = MutableDensePauliString('IIII')
    ps[0:2] = 'XY'
    assert list(ps.pauli_mask) == [1, 2, 0, 0]
    ps[2:4] = 'ZI'
    assert list(ps.pauli_mask) == [1, 2, 3, 0]

def test_mutable_setitem_slice_list_s3_13():
    ps = MutableDensePauliString('IIII')
    ps[0:2] = [cirq.X, cirq.Y]
    assert list(ps.pauli_mask) == [1, 2, 0, 0]
    ps[2:4] = [cirq.Z, cirq.I]
    assert list(ps.pauli_mask) == [1, 2, 3, 0]

def test_mutable_setitem_slice_numpy_s3_14():
    ps = MutableDensePauliString('IIII')
    ps[0:2] = np.array([1, 2], dtype=np.uint8)
    assert list(ps.pauli_mask) == [1, 2, 0, 0]
    ps[2:4] = np.array([3, 0], dtype=np.uint8)
    assert list(ps.pauli_mask) == [1, 2, 3, 0]

def test_mutable_setitem_slice_dense_pauli_string_s3_15():
    ps = MutableDensePauliString('IIII')
    other = DensePauliString('XY')
    ps[0:2] = other
    assert list(ps.pauli_mask) == [1, 2, 0, 0]
    other2 = DensePauliString('ZI')
    ps[2:4] = other2
    assert list(ps.pauli_mask) == [1, 2, 3, 0]

def test_mutable_setitem_slice_mutable_dense_pauli_string_s3_16():
    ps = MutableDensePauliString('IIII')
    other = MutableDensePauliString('XY')
    ps[0:2] = other
    assert list(ps.pauli_mask) == [1, 2, 0, 0]

def test_mutable_setitem_slice_full_s3_17():
    ps = MutableDensePauliString('IIII')
    ps[:] = 'XYZX'
    assert list(ps.pauli_mask) == [1, 2, 3, 1]

def test_mutable_setitem_slice_step_s3_18():
    ps = MutableDensePauliString('IIII')
    ps[::2] = 'XY'
    assert list(ps.pauli_mask) == [1, 0, 2, 0]

def test_mutable_setitem_slice_negative_s3_19():
    ps = MutableDensePauliString('IIII')
    ps[-2:] = 'XY'
    assert list(ps.pauli_mask) == [0, 0, 1, 2]

def test_mutable_setitem_slice_empty_s3_20():
    ps = MutableDensePauliString('IIII')
    ps[0:0] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_numeric_list_s3_21():
    ps = MutableDensePauliString('IIII')
    ps[0:2] = [1, 2]
    assert list(ps.pauli_mask) == [1, 2, 0, 0]

def test_mutable_setitem_slice_pauli_gate_like_s3_22():
    ps = MutableDensePauliString('IIII')
    ps[0:2] = [cirq.X, cirq.Y]
    assert list(ps.pauli_mask) == [1, 2, 0, 0]

def test_mutable_setitem_slice_returns_self_s3_23():
    ps = MutableDensePauliString('IIII')
    result = ps.__setitem__(slice(0, 2), 'XY')
    assert result is ps

def test_mutable_setitem_int_returns_self_s3_24():
    ps = MutableDensePauliString('IIII')
    result = ps.__setitem__(0, cirq.X)
    assert result is ps

def test_mutable_setitem_slice_invalid_length_s3_25():
    ps = MutableDensePauliString('IIII')
    with pytest.raises(ValueError):
        ps[0:2] = 'XYZ'

def test_mutable_setitem_slice_invalid_pauli_s3_26():
    ps = MutableDensePauliString('IIII')
    with pytest.raises(TypeError):
        ps[0:2] = 'XQ'

def test_mutable_setitem_int_invalid_pauli_s3_27():
    ps = MutableDensePauliString('IIII')
    with pytest.raises(TypeError):
        ps[0] = 'Q'

def test_mutable_setitem_slice_dense_pauli_string_wrong_length_s3_28():
    ps = MutableDensePauliString('IIII')
    other = DensePauliString('XYZ')
    with pytest.raises(ValueError):
        ps[0:2] = other

def test_mutable_setitem_slice_mutable_wrong_length_s3_29():
    ps = MutableDensePauliString('IIII')
    other = MutableDensePauliString('XYZ')
    with pytest.raises(ValueError):
        ps[0:2] = other

def test_mutable_setitem_slice_numpy_wrong_length_s3_30():
    ps = MutableDensePauliString('IIII')
    with pytest.raises(ValueError):
        ps[0:2] = np.array([1, 2, 3], dtype=np.uint8)

def test_mutable_setitem_slice_list_wrong_length_s3_31():
    ps = MutableDensePauliString('IIII')
    with pytest.raises(ValueError):
        ps[0:2] = [1, 2, 3]

def test_mutable_setitem_slice_string_wrong_length_s3_32():
    ps = MutableDensePauliString('IIII')
    with pytest.raises(ValueError):
        ps[0:2] = 'XYZ'

def test_mutable_setitem_slice_negative_step_s3_33():
    ps = MutableDensePauliString('IIII')
    ps[::-1] = 'XYZX'
    assert list(ps.pauli_mask) == [1, 3, 2, 1]

def test_mutable_setitem_slice_negative_step_partial_s3_34():
    ps = MutableDensePauliString('IIII')
    ps[3:0:-1] = 'XYZ'
    assert list(ps.pauli_mask) == [0, 3, 2, 1]

def test_mutable_setitem_slice_step_2_s3_35():
    ps = MutableDensePauliString('IIII')
    ps[1::2] = 'XY'
    assert list(ps.pauli_mask) == [0, 1, 0, 2]

def test_mutable_setitem_slice_step_3_s3_36():
    ps = MutableDensePauliString('IIIIII')
    ps[::3] = 'XY'
    assert list(ps.pauli_mask) == [1, 0, 0, 2, 0, 0]

def test_mutable_setitem_slice_step_negative_2_s3_37():
    ps = MutableDensePauliString('IIII')
    ps[::-2] = 'XY'
    assert list(ps.pauli_mask) == [0, 2, 0, 1]

def test_mutable_setitem_slice_step_negative_3_s3_38():
    ps = MutableDensePauliString('IIIIII')
    ps[::-3] = 'XY'
    assert list(ps.pauli_mask) == [0, 0, 2, 0, 0, 1]

def test_mutable_setitem_slice_step_negative_1_s3_39():
    ps = MutableDensePauliString('IIII')
    ps[::-1] = 'XYZX'
    assert list(ps.pauli_mask) == [1, 3, 2, 1]

def test_mutable_setitem_slice_step_negative_1_partial_s3_40():
    ps = MutableDensePauliString('IIII')
    ps[3:0:-1] = 'XYZ'
    assert list(ps.pauli_mask) == [0, 3, 2, 1]

def test_mutable_setitem_slice_step_negative_1_full_s3_41():
    ps = MutableDensePauliString('IIII')
    ps[::-1] = 'XYZX'
    assert list(ps.pauli_mask) == [1, 3, 2, 1]

def test_mutable_setitem_slice_step_negative_1_empty_s3_42():
    ps = MutableDensePauliString('IIII')
    ps[0:0:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_s3_43():
    ps = MutableDensePauliString('IIII')
    ps[3:2:-1] = 'X'
    assert list(ps.pauli_mask) == [0, 0, 0, 1]

def test_mutable_setitem_slice_step_negative_1_single_2_s3_44():
    ps = MutableDensePauliString('IIII')
    ps[2:1:-1] = 'X'
    assert list(ps.pauli_mask) == [0, 0, 1, 0]

def test_mutable_setitem_slice_step_negative_1_single_3_s3_45():
    ps = MutableDensePauliString('IIII')
    ps[1:0:-1] = 'X'
    assert list(ps.pauli_mask) == [0, 1, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_4_s3_46():
    ps = MutableDensePauliString('IIII')
    ps[0:-1:-1] = 'X'
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_5_s3_47():
    ps = MutableDensePauliString('IIII')
    ps[3:-1:-1] = 'X'
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_6_s3_48():
    ps = MutableDensePauliString('IIII')
    ps[3:0:-1] = 'XYZ'
    assert list(ps.pauli_mask) == [0, 3, 2, 1]

def test_mutable_setitem_slice_step_negative_1_single_7_s3_49():
    ps = MutableDensePauliString('IIII')
    ps[3:1:-1] = 'XY'
    assert list(ps.pauli_mask) == [0, 0, 2, 1]

def test_mutable_setitem_slice_step_negative_1_single_8_s3_50():
    ps = MutableDensePauliString('IIII')
    ps[3:2:-1] = 'X'
    assert list(ps.pauli_mask) == [0, 0, 0, 1]

def test_mutable_setitem_slice_step_negative_1_single_9_s3_51():
    ps = MutableDensePauliString('IIII')
    ps[3:3:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_10_s3_52():
    ps = MutableDensePauliString('IIII')
    ps[3:4:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_11_s3_53():
    ps = MutableDensePauliString('IIII')
    ps[3:5:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_12_s3_54():
    ps = MutableDensePauliString('IIII')
    ps[3:100:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_13_s3_55():
    ps = MutableDensePauliString('IIII')
    ps[3:-100:-1] = 'XYZX'
    assert list(ps.pauli_mask) == [1, 3, 2, 1]

def test_mutable_setitem_slice_step_negative_1_single_14_s3_56():
    ps = MutableDensePauliString('IIII')
    ps[100:-100:-1] = 'XYZX'
    assert list(ps.pauli_mask) == [1, 3, 2, 1]

def test_mutable_setitem_slice_step_negative_1_single_19_s3_57():
    ps = MutableDensePauliString('IIII')
    ps[100:4:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_20_s3_58():
    ps = MutableDensePauliString('IIII')
    ps[100:100:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_21_s3_59():
    ps = MutableDensePauliString('IIII')
    ps[100:101:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_22_s3_60():
    ps = MutableDensePauliString('IIII')
    ps[100:102:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_23_s3_61():
    ps = MutableDensePauliString('IIII')
    ps[100:103:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_24_s3_62():
    ps = MutableDensePauliString('IIII')
    ps[100:104:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_25_s3_63():
    ps = MutableDensePauliString('IIII')
    ps[100:105:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_26_s3_64():
    ps = MutableDensePauliString('IIII')
    ps[100:106:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_27_s3_65():
    ps = MutableDensePauliString('IIII')
    ps[100:107:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_28_s3_66():
    ps = MutableDensePauliString('IIII')
    ps[100:108:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_29_s3_67():
    ps = MutableDensePauliString('IIII')
    ps[100:109:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

def test_mutable_setitem_slice_step_negative_1_single_30_s3_68():
    ps = MutableDensePauliString('IIII')
    ps[100:110:-1] = ''
    assert list(ps.pauli_mask) == [0, 0, 0, 0]

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_fceg_r1_pauli_index_and_mask_contract_s4_1():
    assert _pauli_index(cirq.I) == 0
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(cirq.Y) == 2
    assert _pauli_index(cirq.Z) == 3
    assert _pauli_index('I') == 0
    assert _pauli_index('x') == 1
    assert _pauli_index('Y') == 2
    assert _pauli_index('z') == 3
    assert _pauli_index(0) == 0
    assert _pauli_index(1) == 1
    assert _pauli_index(2) == 2
    assert _pauli_index(3) == 3
    with pytest.raises(TypeError):
        _pauli_index('Q')
    with pytest.raises(TypeError):
        _pauli_index(4)
    m = _as_pauli_mask('IXYZ')
    np.testing.assert_array_equal(m, np.array([0, 1, 2, 3], dtype=np.uint8))
    assert m.dtype == np.uint8
    m2 = _as_pauli_mask([cirq.Z, cirq.I, cirq.Y])
    np.testing.assert_array_equal(m2, np.array([3, 0, 2], dtype=np.uint8))

def test_fceg_r1_vectorized_pauli_mul_phase_exact_s4_2():
    for p in range(4):
        assert _vectorized_pauli_mul_phase(0, p) == 1
        assert _vectorized_pauli_mul_phase(p, 0) == 1
    assert _vectorized_pauli_mul_phase(1, 2) == 1j
    assert _vectorized_pauli_mul_phase(2, 1) == -1j
    assert _vectorized_pauli_mul_phase(2, 3) == 1j
    assert _vectorized_pauli_mul_phase(3, 2) == -1j
    assert _vectorized_pauli_mul_phase(3, 1) == 1j
    assert _vectorized_pauli_mul_phase(1, 3) == -1j
    for p in range(1, 4):
        assert _vectorized_pauli_mul_phase(p, p) == 1
    lhs = np.array([1, 2, 3, 0, 1], dtype=np.uint8)
    rhs = np.array([2, 3, 1, 1, 1], dtype=np.uint8)
    vec = _vectorized_pauli_mul_phase(lhs, rhs)
    scalar = np.prod([_vectorized_pauli_mul_phase(int(a), int(b)) for a, b in zip(lhs, rhs)])
    np.testing.assert_allclose(vec, scalar, rtol=1e-12, atol=1e-12)

def test_fceg_r1_dense_pauli_string_unitary_matches_kron_s4_3():
    coef = 0.6 + 0.8j
    dps = cirq.DensePauliString('IXYZ', coefficient=coef)
    u = cirq.unitary(dps)
    ref = coef * np.kron(np.kron(np.eye(2), cirq.unitary(cirq.X)), np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Z)))
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)
    dps_conj = cirq.DensePauliString('IXYZ', coefficient=np.conj(coef))
    np.testing.assert_allclose(cirq.unitary(dps_conj), u.conj().T, rtol=1e-06, atol=1e-07)

def test_fceg_r1_dense_pauli_string_mul_phase_and_mask_s4_4():
    a = cirq.DensePauliString('X')
    b = cirq.DensePauliString('Y')
    prod = a * b
    assert prod.coefficient == 1j
    np.testing.assert_array_equal(prod.pauli_mask, np.array([3], dtype=np.uint8))
    prod2 = b * a
    assert prod2.coefficient == -1j
    np.testing.assert_array_equal(prod2.pauli_mask, np.array([3], dtype=np.uint8))
    ua = cirq.unitary(a)
    ub = cirq.unitary(b)
    np.testing.assert_allclose(cirq.unitary(prod), ua @ ub, rtol=1e-06, atol=1e-07)
    assert not cirq.commutes(a, b)
    t = cirq.DensePauliString('XY', coefficient=2j).tensor_product(cirq.DensePauliString('ZI', coefficient=3))
    np.testing.assert_array_equal(t.pauli_mask, np.array([1, 2, 3, 0], dtype=np.uint8))
    assert t.coefficient == 6j

def test_fceg_r1_dense_pauli_string_pow_and_neg_s4_5():
    dps = cirq.DensePauliString('Y', coefficient=1j)
    sq = dps ** 2
    np.testing.assert_array_equal(sq.pauli_mask, np.array([0], dtype=np.uint8))
    assert sq.coefficient == -1
    cu = dps ** 3
    np.testing.assert_array_equal(cu.pauli_mask, np.array([2], dtype=np.uint8))
    assert cu.coefficient == -1j
    qu = dps ** 4
    np.testing.assert_array_equal(qu.pauli_mask, np.array([0], dtype=np.uint8))
    assert qu.coefficient == 1
    neg = -dps
    np.testing.assert_array_equal(neg.pauli_mask, dps.pauli_mask)
    assert neg.coefficient == -1j
    ab = abs(cirq.DensePauliString('X', coefficient=3 - 4j))
    assert ab.coefficient == 5.0

def test_fceg_r1_commutes_and_attempt_value_to_pauli_index_s4_6():
    x = cirq.DensePauliString('X')
    y = cirq.DensePauliString('Y')
    z = cirq.DensePauliString('Z')
    assert not cirq.commutes(x, y)
    assert not cirq.commutes(x, z)
    assert cirq.commutes(x, x)
    assert cirq.commutes(x, cirq.DensePauliString('I'))
    op = cirq.X(cirq.LineQubit(2))
    split = _attempt_value_to_pauli_index(op)
    assert split == (1, 2)
    op_y = cirq.Y(cirq.LineQubit(0))
    assert _attempt_value_to_pauli_index(op_y) == (2, 0)
    assert _attempt_value_to_pauli_index(cirq.H(cirq.LineQubit(0))) is None
    dps = cirq.DensePauliString('X')
    res = dps * cirq.Y(cirq.LineQubit(0))
    np.testing.assert_array_equal(res.pauli_mask, np.array([3], dtype=np.uint8))
    assert res.coefficient == 1j

# === Segment 5 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_fceg_r2_pauli_index_boundary_and_exceptions_s5_1():
    assert _pauli_index(cirq.I) == 0
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(cirq.Y) == 2
    assert _pauli_index(cirq.Z) == 3
    assert _pauli_index('I') == 0
    assert _pauli_index('x') == 1
    assert _pauli_index('Y') == 2
    assert _pauli_index('z') == 3
    assert _pauli_index(0) == 0
    assert _pauli_index(1) == 1
    assert _pauli_index(2) == 2
    assert _pauli_index(3) == 3
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index('Q')
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index(4)

def test_fceg_r2_as_pauli_mask_differential_and_boundary_s5_2():
    from_str = _as_pauli_mask('IXYZ')
    from_list = _as_pauli_mask(['I', 'X', 'Y', 'Z'])
    from_ints = _as_pauli_mask([0, 1, 2, 3])
    from_arr = _as_pauli_mask(np.array([0, 1, 2, 3], dtype=np.uint8))
    np.testing.assert_array_equal(from_str, np.array([0, 1, 2, 3], dtype=np.uint8))
    np.testing.assert_array_equal(from_str, from_list)
    np.testing.assert_array_equal(from_str, from_ints)
    np.testing.assert_array_equal(from_str, from_arr)
    assert from_str.dtype == np.uint8
    empty = _as_pauli_mask('')
    assert empty.shape == (0,)
    assert empty.dtype == np.uint8

def test_fceg_r2_commutes_asymmetric_and_boundary_s5_3():
    x = DensePauliString('X')
    y = DensePauliString('Y')
    assert x._commutes_(y) is False
    assert y._commutes_(x) is False
    assert x._commutes_(DensePauliString('X')) is True
    i = DensePauliString('I')
    assert i._commutes_(x) is True
    assert x._commutes_(i) is True
    long_x = DensePauliString('XZ')
    short_y = DensePauliString('Y')
    assert long_x._commutes_(short_y) is False
    assert DensePauliString('ZI')._commutes_(DensePauliString('I')) is True
    assert x._commutes_(object()) is NotImplemented

def test_fceg_r2_pow_involution_and_boundary_s5_4():
    for s in ['X', 'Y', 'Z', 'XY', 'XYZ', 'IXYZ']:
        p = DensePauliString(s)
        p2 = p ** 2
        assert p2.coefficient == 1
        np.testing.assert_array_equal(p2.pauli_mask, np.zeros(len(s), dtype=np.uint8))
    p = DensePauliString('XYZ')
    p4 = p ** 4
    assert p4.coefficient == 1
    np.testing.assert_array_equal(p4.pauli_mask, np.zeros(3, dtype=np.uint8))
    p3 = p ** 3
    np.testing.assert_array_equal(p3.pauli_mask, p.pauli_mask)
    assert abs(p3.coefficient - p.coefficient) < 1e-09
    assert p.__pow__(0.5) is NotImplemented
    q = DensePauliString('X', coefficient=1j)
    q2 = q ** 2
    assert abs(q2.coefficient - -1) < 1e-09
    np.testing.assert_array_equal(q2.pauli_mask, np.zeros(1, dtype=np.uint8))

def test_fceg_r2_sparse_roundtrip_and_qubit_mismatch_s5_5():
    d = DensePauliString('XYZ', coefficient=1j)
    qubits = cirq.LineQubit.range(3)
    ps = d.sparse(qubits)
    np.testing.assert_allclose(cirq.unitary(ps), cirq.unitary(d), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        d.sparse(cirq.LineQubit.range(2))
    ps_default = d.sparse()
    assert set(ps_default.qubits) == set(qubits)
    assert abs(ps_default.coefficient - 1j) < 1e-09

def test_fceg_r2_attempt_value_to_pauli_index_and_exceptions_s5_6():
    op = cirq.X.on(cirq.LineQubit(2))
    result = _attempt_value_to_pauli_index(op)
    assert result == (1, 2)
    op_y = cirq.Y.on(cirq.LineQubit(0))
    assert _attempt_value_to_pauli_index(op_y) == (2, 0)
    assert _attempt_value_to_pauli_index(cirq.H.on(cirq.LineQubit(0))) is None
    q = cirq.NamedQubit('a')
    with pytest.raises(ValueError, match='other than `cirq.LineQubit`'):
        _attempt_value_to_pauli_index(cirq.X.on(q))
