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

def test_qsc_r1_aic_pow_non_self_inverse_s4_1():
    dps = DensePauliString('Z', coefficient=1j)
    u = cirq.unitary(dps)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(u, 1j * Z, rtol=1e-09, atol=1e-09)
    p2 = dps ** 2
    np.testing.assert_allclose(cirq.unitary(p2), -np.eye(2), rtol=1e-09, atol=1e-09)
    assert p2.pauli_mask.tolist() == [0]
    assert p2.coefficient == -1
    p3 = dps ** 3
    np.testing.assert_allclose(cirq.unitary(p3), -1j * Z, rtol=1e-09, atol=1e-09)
    assert p3.pauli_mask.tolist() == [3]
    assert p3.coefficient == -1j
    p4 = dps ** 4
    np.testing.assert_allclose(cirq.unitary(p4), np.eye(2), rtol=1e-09, atol=1e-09)
    assert p4.coefficient == 1

def test_qsc_r1_aic_mul_noncommuting_phase_s4_2():
    x = DensePauliString('X')
    y = DensePauliString('Y')
    xy = x * y
    yx = y * x
    assert xy.pauli_mask.tolist() == [3]
    assert yx.pauli_mask.tolist() == [3]
    assert xy.coefficient == 1j
    assert yx.coefficient == -1j
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(cirq.unitary(xy), 1j * Z, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(cirq.unitary(yx), -1j * Z, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(X @ Y, 1j * Z, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(Y @ X, -1j * Z, rtol=1e-09, atol=1e-09)

def test_qsc_r1_aic_neg_and_abs_complex_s4_3():
    dps = DensePauliString('XY', coefficient=3 + 4j)
    neg = -dps
    assert neg.coefficient == -(3 + 4j)
    assert neg.pauli_mask.tolist() == [1, 2]
    ab = abs(dps)
    assert ab.coefficient == 5.0
    assert ab.pauli_mask.tolist() == [1, 2]
    sym = DensePauliString('X', coefficient=sympy.Symbol('a'))
    ab_sym = abs(sym)
    assert ab_sym.coefficient == sympy.Abs(sympy.Symbol('a'))

def test_qsc_r1_pcv_vectorized_pauli_mul_phase_exact_s4_4():
    for p in range(4):
        assert _vectorized_pauli_mul_phase(0, p) == 1
        assert _vectorized_pauli_mul_phase(p, 0) == 1
    for p in (1, 2, 3):
        assert _vectorized_pauli_mul_phase(p, p) == 1
    assert _vectorized_pauli_mul_phase(1, 2) == 1j
    assert _vectorized_pauli_mul_phase(2, 1) == -1j
    assert _vectorized_pauli_mul_phase(2, 3) == 1j
    assert _vectorized_pauli_mul_phase(3, 2) == -1j
    assert _vectorized_pauli_mul_phase(3, 1) == 1j
    assert _vectorized_pauli_mul_phase(1, 3) == -1j
    lhs = np.array([1, 2, 3], dtype=np.uint8)
    rhs = np.array([2, 3, 1], dtype=np.uint8)
    assert _vectorized_pauli_mul_phase(lhs, rhs) == -1j
    lhs2 = np.array([0, 1, 0], dtype=np.uint8)
    rhs2 = np.array([1, 2, 3], dtype=np.uint8)
    assert _vectorized_pauli_mul_phase(lhs2, rhs2) == 1j

def test_qsc_r1_pcv_pauli_index_all_keys_s4_5():
    assert _pauli_index(cirq.I) == 0
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(cirq.Y) == 2
    assert _pauli_index(cirq.Z) == 3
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
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index('Q')
    with pytest.raises(TypeError):
        _pauli_index(4)

def test_qsc_r1_pcv_as_pauli_mask_exact_s4_6():
    m = _as_pauli_mask('IXYZ')
    assert m.dtype == np.uint8
    assert m.tolist() == [0, 1, 2, 3]
    m2 = _as_pauli_mask([cirq.X, cirq.Y, cirq.Z])
    assert m2.tolist() == [1, 2, 3]
    m3 = _as_pauli_mask(np.array([3, 2, 1, 0], dtype=np.uint8))
    assert m3.tolist() == [3, 2, 1, 0]
    m4 = _as_pauli_mask([0, 1, 2, 3])
    assert m4.tolist() == [0, 1, 2, 3]

def test_qsc_r1_pcv_complex_coefficient_unitary_s4_7():
    dps = DensePauliString('X', coefficient=0.6 + 0.8j)
    u = cirq.unitary(dps)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(u, (0.6 + 0.8j) * X, rtol=1e-09, atol=1e-09)
    assert cirq.has_unitary(dps)
    dps2 = DensePauliString('X', coefficient=2 + 0j)
    assert not cirq.has_unitary(dps2)
    assert cirq.unitary(dps2, default=None) is None

def test_qsc_r1_tds_one_hot_and_eye_s4_8():
    oh = DensePauliString.one_hot(index=1, length=3, pauli=cirq.Y)
    assert oh.pauli_mask.tolist() == [0, 2, 0]
    assert oh.coefficient == 1
    oh2 = BaseDensePauliString.one_hot(index=0, length=2, pauli='Z')
    assert isinstance(oh2, DensePauliString)
    assert oh2.pauli_mask.tolist() == [3, 0]
    e = DensePauliString.eye(4)
    assert e.pauli_mask.tolist() == [0, 0, 0, 0]
    assert e.coefficient == 1
    e2 = BaseDensePauliString.eye(2)
    assert isinstance(e2, DensePauliString)
    assert e2.pauli_mask.tolist() == [0, 0]

def test_qsc_r1_tds_getitem_int_and_slice_s4_9():
    dps = DensePauliString('IXYZ', coefficient=2j)
    assert dps[0] is cirq.I
    assert dps[1] is cirq.X
    assert dps[2] is cirq.Y
    assert dps[3] is cirq.Z
    sl = dps[1:3]
    assert isinstance(sl, DensePauliString)
    assert sl.pauli_mask.tolist() == [1, 2]
    assert sl.coefficient == 1
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps['a']

def test_qsc_r1_tds_iter_len_s4_10():
    dps = DensePauliString('XYZ')
    assert len(dps) == 3
    assert list(dps) == [cirq.X, cirq.Y, cirq.Z]

def test_qsc_r1_tds_sparse_and_on_s4_11():
    dps = DensePauliString('XYZ', coefficient=1j)
    qs = cirq.LineQubit.range(3)
    ps = dps.sparse(qs)
    assert ps.coefficient == 1j
    assert ps[qs[0]] is cirq.X
    assert ps[qs[1]] is cirq.Y
    assert ps[qs[2]] is cirq.Z
    ps2 = dps.on(*qs)
    assert ps2 == ps
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        dps.sparse(qs[:2])
    ps3 = dps.sparse()
    assert ps3.coefficient == 1j

def test_qsc_r1_tds_str_repr_s4_12():
    assert str(DensePauliString('XYZ')) == '+XYZ'
    assert str(DensePauliString('XYZ', coefficient=-1)) == '-XYZ'
    assert str(DensePauliString('XYZ', coefficient=2j)) == '2j*XYZ'
    assert str(DensePauliString('XYZ', coefficient=sympy.Symbol('a'))) == 'a*XYZ'
    r = repr(DensePauliString('XY', coefficient=1j))
    assert r == "cirq.DensePauliString('XY', coefficient=1j)"
    m = MutableDensePauliString('XY')
    assert str(m).endswith(' (mutable)')

def test_qsc_r1_tds_frozen_mutable_copy_s4_13():
    m = MutableDensePauliString('XYZ', coefficient=2j)
    f = m.frozen()
    assert isinstance(f, DensePauliString)
    assert f.pauli_mask.tolist() == [1, 2, 3]
    assert f.coefficient == 2j
    m2 = f.mutable_copy()
    assert isinstance(m2, MutableDensePauliString)
    assert m2.pauli_mask.tolist() == [1, 2, 3]
    assert m2.coefficient == 2j
    assert f.frozen() is f

def test_qsc_r1_tds_copy_semantics_s4_14():
    d = DensePauliString('XY', coefficient=2j)
    assert d.copy() is d
    assert d.copy(coefficient=2j) is d
    d2 = d.copy(coefficient=3j)
    assert d2 is not d
    assert d2.coefficient == 3j
    assert d2.pauli_mask.tolist() == [1, 2]
    d3 = d.copy(pauli_mask='ZI')
    assert d3.pauli_mask.tolist() == [3, 0]
    assert d3.coefficient == 2j
    m = MutableDensePauliString('XY', coefficient=2j)
    m2 = m.copy()
    assert m2 is not m
    assert m2.pauli_mask.tolist() == [1, 2]
    assert m2.coefficient == 2j

def test_qsc_r1_tds_commutes_s4_15():
    x = DensePauliString('X')
    y = DensePauliString('Y')
    z = DensePauliString('Z')
    i = DensePauliString('I')
    assert x._commutes_(x)
    assert x._commutes_(i)
    assert i._commutes_(x)
    assert not x._commutes_(y)
    assert not x._commutes_(z)
    assert y._commutes_(y)
    assert not y._commutes_(z)
    xx = DensePauliString('XX')
    yy = DensePauliString('YY')
    assert xx._commutes_(yy)
    xy = DensePauliString('XY')
    yx = DensePauliString('YX')
    assert xy._commutes_(yx)
    xz = DensePauliString('XZ')
    zx = DensePauliString('ZX')
    assert xz._commutes_(zx)
    zi = DensePauliString('ZI')
    assert not xy._commutes_(zi)
    q = cirq.LineQubit(0)
    assert x._commutes_(cirq.X(q))
    assert not x._commutes_(cirq.Y(q))
    assert x._commutes_(cirq.H(q)) is NotImplemented

def test_qsc_r1_tds_attempt_value_to_pauli_index_s4_16():
    q = cirq.LineQubit(2)
    res = _attempt_value_to_pauli_index(cirq.X(q))
    assert res == (1, 2)
    res2 = _attempt_value_to_pauli_index(cirq.Y(cirq.LineQubit(0)))
    assert res2 == (2, 0)
    res3 = _attempt_value_to_pauli_index(cirq.Z(cirq.LineQubit(5)))
    assert res3 == (3, 5)
    assert _attempt_value_to_pauli_index(cirq.H(q)) is None
    gq = cirq.GridQubit(0, 0)
    with pytest.raises(ValueError, match='other than `cirq.LineQubit`'):
        _attempt_value_to_pauli_index(cirq.X(gq))

def test_qsc_r1_tds_parameterized_and_resolve_s4_17():
    a = sympy.Symbol('a')
    dps = DensePauliString('XY', coefficient=a)
    assert dps._is_parameterized_()
    assert dps._parameter_names_() == {'a'}
    assert not cirq.has_unitary(dps)
    resolved = dps._resolve_parameters_(cirq.ParamResolver({'a': 2j}), recursive=False)
    assert resolved.coefficient == 2j
    assert resolved.pauli_mask.tolist() == [1, 2]
    d2 = DensePauliString('X', coefficient=1j)
    assert not d2._is_parameterized_()
    assert d2._parameter_names_() == set()

def test_qsc_r1_tds_num_qubits_qid_shape_s4_18():
    dps = DensePauliString('IXYZ')
    assert dps._num_qubits_() == 4
    assert dps._qid_shape_() == (2, 2, 2, 2)
    d2 = DensePauliString('X')
    assert d2._num_qubits_() == 1
    assert d2._qid_shape_() == (2,)

def test_qsc_r1_tds_json_dict_s4_19():
    dps = DensePauliString('XY', coefficient=2j)
    d = dps._json_dict_()
    assert 'pauli_mask' in d
    assert 'coefficient' in d
    assert d['coefficient'] == 2j
    assert list(d['pauli_mask']) == [1, 2]

def test_qsc_r1_tds_value_equality_s4_20():
    a = DensePauliString('XY', coefficient=2j)
    b = DensePauliString('XY', coefficient=2j)
    c = DensePauliString('XY', coefficient=3j)
    d = DensePauliString('XZ', coefficient=2j)
    assert a == b
    assert a != c
    assert a != d
    m1 = MutableDensePauliString('XY', coefficient=2j)
    m2 = MutableDensePauliString('XY', coefficient=2j)
    assert m1 == m2
    assert a != m1

def test_qsc_r1_shallow_unitary_exact_matrix_s4_21():
    dps = DensePauliString('XZ', coefficient=0.6 + 0.8j)
    u = cirq.unitary(dps)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (0.6 + 0.8j) * np.kron(X, Z)
    np.testing.assert_allclose(u, expected, rtol=1e-09, atol=1e-09)
    assert np.max(np.abs(u.imag)) > 0.5

def test_qsc_r1_shallow_mutable_setitem_int_s4_22():
    m = MutableDensePauliString('III')
    m[1] = cirq.X
    assert m.pauli_mask.tolist() == [0, 1, 0]
    m[2] = 'Z'
    assert m.pauli_mask.tolist() == [0, 1, 3]
    m[0] = 2
    assert m.pauli_mask.tolist() == [2, 1, 3]
    with pytest.raises(TypeError):
        m['a'] = cirq.X

def test_qsc_r1_shallow_mutable_setitem_slice_s4_23():
    m = MutableDensePauliString('IIII')
    m[1:3] = 'XY'
    assert m.pauli_mask.tolist() == [0, 1, 2, 0]
    m[0:2] = [3, 3]
    assert m.pauli_mask.tolist() == [3, 3, 2, 0]
    other = DensePauliString('XY')
    m[2:4] = other
    assert m.pauli_mask.tolist() == [3, 3, 1, 2]
    bad = DensePauliString('XY', coefficient=2j)
    with pytest.raises(ValueError, match='coefficient is not 1'):
        m[0:2] = bad

def test_qsc_r1_shallow_mutable_itruediv_s4_24():
    m = MutableDensePauliString('X', coefficient=6)
    m /= 3
    assert m.coefficient == 2
    assert m.pauli_mask.tolist() == [1]
    assert m.__itruediv__(object()) is NotImplemented

def test_qsc_r1_shallow_inline_gaussian_elimination_s4_25():
    rows = [MutableDensePauliString('XZ'), MutableDensePauliString('ZX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    masks = [r.pauli_mask.tolist() for r in rows]
    assert masks[0][0] in (1, 3)
    assert masks[1][1] in (1, 3)
    MutableDensePauliString.inline_gaussian_elimination([])

def test_qsc_r1_shallow_inline_gaussian_elimination_commuting_s4_26():
    rows = [MutableDensePauliString('XX'), MutableDensePauliString('ZZ')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    masks = [r.pauli_mask.tolist() for r in rows]
    assert masks[0][0] in (1, 3)
    assert masks[1][1] in (1, 3)

def test_qsc_r2_pauli_chars_and_gates_s4_27():
    assert PAULI_CHARS == 'IXYZ'
    assert PAULI_GATES[0] is cirq.I
    assert PAULI_GATES[1] is cirq.X
    assert PAULI_GATES[2] is cirq.Y
    assert PAULI_GATES[3] is cirq.Z

def test_qsc_r2_class_constants_s4_28():
    assert BaseDensePauliString.I_VAL == 0
    assert BaseDensePauliString.X_VAL == 1
    assert BaseDensePauliString.Y_VAL == 2
    assert BaseDensePauliString.Z_VAL == 3

def test_qsc_r2_immutable_mask_not_writeable_s4_29():
    d = DensePauliString('XY')
    assert not d.pauli_mask.flags.writeable
    m = MutableDensePauliString('XY')
    assert m.pauli_mask.flags.writeable

def test_qsc_r2_pos_operator_s4_30():
    d = DensePauliString('XY', coefficient=2j)
    assert +d is d

def test_qsc_r2_pow_non_integer_returns_notimplemented_s4_31():
    d = DensePauliString('X')
    assert d.__pow__(0.5) is NotImplemented

def test_qsc_r2_pow_general_coefficient_s4_32():
    d = DensePauliString('X', coefficient=2)
    p = d ** 2
    assert p.coefficient == 4
    assert p.pauli_mask.tolist() == [0]
    p3 = d ** 3
    assert p3.coefficient == 8
    assert p3.pauli_mask.tolist() == [1]

def test_qsc_r2_mul_different_lengths_s4_33():
    a = DensePauliString('XY')
    b = DensePauliString('Z')
    r = a * b
    assert r.pauli_mask.tolist() == [2, 2]
    assert r.coefficient == -1j
    r2 = b * a
    assert r2.pauli_mask.tolist() == [2, 2]
    assert r2.coefficient == 1j

def test_qsc_r2_mul_mutable_promotes_s4_34():
    a = DensePauliString('X')
    b = MutableDensePauliString('Y')
    r = a * b
    assert isinstance(r, MutableDensePauliString)
    assert r.pauli_mask.tolist() == [3]
    assert r.coefficient == 1j

def test_qsc_r2_rmul_scalar_s4_35():
    d = DensePauliString('X', coefficient=2)
    r = 3 * d
    assert r.coefficient == 6
    assert r.pauli_mask.tolist() == [1]

def test_qsc_r2_rmul_pauli_op_s4_36():
    q = cirq.LineQubit(0)
    d = DensePauliString('XI')
    r = cirq.Y(q) * d
    assert r.pauli_mask.tolist() == [3, 0]
    assert r.coefficient == -1j

def test_qsc_r2_rmul_invalid_s4_37():
    d = DensePauliString('X')
    assert d.__rmul__(object()) is NotImplemented

def test_qsc_r2_commutes_multi_qubit_partial_s4_38():
    a = DensePauliString('XY')
    b = DensePauliString('X')
    assert a._commutes_(b)
    c = DensePauliString('Y')
    assert not a._commutes_(c)

def test_qsc_r2_unitary_round_trip_via_sparse_s4_39():
    dps = DensePauliString('XYZ', coefficient=0.6 + 0.8j)
    qs = cirq.LineQubit.range(3)
    ps = dps.sparse(qs)
    u_dps = cirq.unitary(dps)
    u_ps = cirq.unitary(ps)
    np.testing.assert_allclose(u_dps, u_ps, rtol=1e-09, atol=1e-09)

def test_qsc_r2_mutable_imul_self_s4_40():
    m = MutableDensePauliString('XY', coefficient=1)
    m *= m.copy()
    assert m.pauli_mask.tolist() == [0, 0]
    assert m.coefficient == 1

def test_qsc_r2_mutable_copy_independent_s4_41():
    m = MutableDensePauliString('XY', coefficient=1)
    m2 = m.copy()
    m2[0] = cirq.Z
    assert m.pauli_mask.tolist() == [1, 2]
    assert m2.pauli_mask.tolist() == [3, 2]

def test_qsc_r2_frozen_independent_s4_42():
    m = MutableDensePauliString('XY', coefficient=1)
    f = m.frozen()
    m[0] = cirq.Z
    assert f.pauli_mask.tolist() == [1, 2]

def test_qsc_r2_str_sympy_coefficient_s4_43():
    a = sympy.Symbol('a')
    d = DensePauliString('XY', coefficient=a)
    assert str(d) == 'a*XY'

def test_qsc_r2_repr_mutable_s4_44():
    m = MutableDensePauliString('XY', coefficient=2j)
    r = repr(m)
    assert r.startswith('cirq.MutableDensePauliString')
    assert "'XY'" in r
    assert '2j' in r

def test_qsc_r2_one_hot_base_class_s4_45():
    r = BaseDensePauliString.one_hot(index=0, length=3, pauli=cirq.X)
    assert isinstance(r, DensePauliString)
    assert r.pauli_mask.tolist() == [1, 0, 0]

def test_qsc_r2_eye_base_class_s4_46():
    r = BaseDensePauliString.eye(3)
    assert isinstance(r, DensePauliString)
    assert r.pauli_mask.tolist() == [0, 0, 0]

def test_qsc_r2_has_unitary_parameterized_s4_47():
    a = sympy.Symbol('a')
    d = DensePauliString('X', coefficient=a)
    assert not d._has_unitary_()
    assert d._unitary_() is NotImplemented

def test_qsc_r2_unitary_non_unit_coefficient_s4_48():
    d = DensePauliString('X', coefficient=2)
    assert d._unitary_() is NotImplemented

def test_qsc_r2_commutes_returns_notimplemented_s4_49():
    d = DensePauliString('X')
    assert d._commutes_(object()) is NotImplemented

def test_qsc_r2_attempt_value_non_line_qubit_s4_50():
    gq = cirq.GridQubit(0, 0)
    with pytest.raises(ValueError, match='other than `cirq.LineQubit`'):
        _attempt_value_to_pauli_index(cirq.X(gq))

def test_qsc_r2_vectorized_phase_identity_arrays_s4_51():
    lhs = np.array([0, 0, 0], dtype=np.uint8)
    rhs = np.array([1, 2, 3], dtype=np.uint8)
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1
    assert _vectorized_pauli_mul_phase(rhs, lhs) == 1

def test_qsc_r2_vectorized_phase_all_same_s4_52():
    for p in (1, 2, 3):
        lhs = np.array([p, p, p], dtype=np.uint8)
        rhs = np.array([p, p, p], dtype=np.uint8)
        assert _vectorized_pauli_mul_phase(lhs, rhs) == 1

def test_qsc_r2_mul_returns_notimplemented_s4_53():
    d = DensePauliString('X')
    assert d.__mul__(object()) is NotImplemented

def test_qsc_r2_tensor_product_different_lengths_s4_54():
    a = DensePauliString('X', coefficient=2)
    b = DensePauliString('YZ', coefficient=3j)
    r = a.tensor_product(b)
    assert r.pauli_mask.tolist() == [1, 2, 3]
    assert r.coefficient == 6j

def test_qsc_r2_sparse_default_qubits_s4_55():
    d = DensePauliString('XY', coefficient=1j)
    ps = d.sparse()
    assert ps.coefficient == 1j
    assert len(ps.qubits) == 2

def test_qsc_r2_on_returns_pauli_string_s4_56():
    d = DensePauliString('XY', coefficient=1j)
    qs = cirq.LineQubit.range(2)
    ps = d.on(*qs)
    assert isinstance(ps, cirq.PauliString)
    assert ps.coefficient == 1j

def test_qsc_r2_mutable_setitem_slice_from_dps_coef_one_s4_57():
    m = MutableDensePauliString('IIII')
    other = DensePauliString('XY')
    m[1:3] = other
    assert m.pauli_mask.tolist() == [0, 1, 2, 0]

def test_qsc_r2_mutable_setitem_slice_from_ndarray_s4_58():
    m = MutableDensePauliString('IIII')
    m[0:2] = np.array([1, 2], dtype=np.uint8)
    assert m.pauli_mask.tolist() == [1, 2, 0, 0]

def test_qsc_r2_mutable_setitem_slice_from_list_s4_59():
    m = MutableDensePauliString('IIII')
    m[2:4] = [cirq.X, cirq.Y]
    assert m.pauli_mask.tolist() == [0, 0, 1, 2]

def test_qsc_r2_inline_gaussian_elimination_three_rows_s4_60():
    rows = [MutableDensePauliString('XII'), MutableDensePauliString('IXI'), MutableDensePauliString('IIX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    masks = [r.pauli_mask.tolist() for r in rows]
    assert all((len(m) == 3 for m in masks))

def test_qsc_r2_inline_gaussian_elimination_duplicate_s4_61():
    rows = [MutableDensePauliString('XX'), MutableDensePauliString('XX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    masks = [r.pauli_mask.tolist() for r in rows]
    assert masks[0][0] in (1, 3)

def test_qsc_r2_commutes_atol_parameter_s4_62():
    x = DensePauliString('X')
    y = DensePauliString('Y')
    assert not x._commutes_(y, atol=1e-08)
    assert x._commutes_(x, atol=1e-08)

def test_qsc_r2_mul_pauli_op_phase_s4_63():
    q = cirq.LineQubit(0)
    d = DensePauliString('Y')
    r = d * cirq.X(q)
    assert r.pauli_mask.tolist() == [3]
    assert r.coefficient == -1j
    r2 = d * cirq.Z(q)
    assert r2.pauli_mask.tolist() == [1]
    assert r2.coefficient == 1j

def test_qsc_r2_rmul_pauli_op_phase_s4_64():
    q = cirq.LineQubit(0)
    d = DensePauliString('Y')
    r = cirq.X(q) * d
    assert r.pauli_mask.tolist() == [3]
    assert r.coefficient == 1j
    r2 = cirq.Z(q) * d
    assert r2.pauli_mask.tolist() == [1]
    assert r2.coefficient == -1j

def test_qsc_r2_immutable_mask_copy_s4_65():
    arr = np.array([1, 2, 3], dtype=np.uint8)
    d = DensePauliString(pauli_mask=arr)
    arr[0] = 0
    assert d.pauli_mask.tolist() == [1, 2, 3]

def test_qsc_r2_mutable_mask_not_copied_s4_66():
    arr = np.array([1, 2, 3], dtype=np.uint8)
    m = MutableDensePauliString(pauli_mask=arr)
    arr[0] = 0
    assert m.pauli_mask.tolist() == [0, 2, 3]

def test_qsc_r2_coefficient_complex_conversion_s4_67():
    d = DensePauliString('X', coefficient=2)
    assert isinstance(d.coefficient, complex)
    assert d.coefficient == 2 + 0j
    a = sympy.Symbol('a')
    d2 = DensePauliString('X', coefficient=a)
    assert isinstance(d2.coefficient, sympy.Expr)

def test_qsc_r2_neg_preserves_type_s4_68():
    d = DensePauliString('X')
    assert isinstance(-d, DensePauliString)
    m = MutableDensePauliString('X')
    assert isinstance(-m, MutableDensePauliString)

def test_qsc_r2_abs_preserves_type_s4_69():
    d = DensePauliString('X', coefficient=3 + 4j)
    assert isinstance(abs(d), DensePauliString)
    m = MutableDensePauliString('X', coefficient=3 + 4j)
    assert isinstance(abs(m), MutableDensePauliString)

def test_qsc_r2_pow_preserves_type_s4_70():
    d = DensePauliString('X')
    assert isinstance(d ** 2, DensePauliString)
    m = MutableDensePauliString('X')
    assert isinstance(m ** 2, MutableDensePauliString)

def test_qsc_r2_tensor_product_preserves_type_s4_71():
    d = DensePauliString('X')
    r = d.tensor_product(DensePauliString('Y'))
    assert isinstance(r, DensePauliString)
    m = MutableDensePauliString('X')
    r2 = m.tensor_product(DensePauliString('Y'))
    assert isinstance(r2, MutableDensePauliString)

def test_qsc_r2_getitem_slice_preserves_type_s4_72():
    d = DensePauliString('XYZ')
    assert isinstance(d[0:2], DensePauliString)
    m = MutableDensePauliString('XYZ')
    assert isinstance(m[0:2], MutableDensePauliString)

def test_qsc_r2_mul_preserves_type_s4_73():
    d = DensePauliString('X')
    r = d * DensePauliString('Y')
    assert isinstance(r, DensePauliString)
    m = MutableDensePauliString('X')
    r2 = m * DensePauliString('Y')
    assert isinstance(r2, MutableDensePauliString)

def test_qsc_r2_rmul_preserves_type_s4_74():
    d = DensePauliString('X')
    r = 2 * d
    assert isinstance(r, DensePauliString)
    m = MutableDensePauliString('X')
    r2 = 2 * m
    assert isinstance(r2, MutableDensePauliString)

def test_qsc_r2_commutes_phase_minus_one_s4_75():
    a = DensePauliString('XZ')
    b = DensePauliString('ZX')
    assert a._commutes_(b)

def test_qsc_r2_commutes_phase_i_s4_76():
    a = DensePauliString('XY')
    b = DensePauliString('ZI')
    assert not a._commutes_(b)

def test_qsc_r2_unitary_identity_s4_77():
    d = DensePauliString('II')
    u = cirq.unitary(d)
    np.testing.assert_allclose(u, np.eye(4), rtol=1e-09, atol=1e-09)

def test_qsc_r2_unitary_single_pauli_s4_78():
    for char, gate in zip('XYZ', [cirq.X, cirq.Y, cirq.Z]):
        d = DensePauliString(char)
        u = cirq.unitary(d)
        np.testing.assert_allclose(u, cirq.unitary(gate), rtol=1e-09, atol=1e-09)

def test_qsc_r2_unitary_negative_coefficient_s4_79():
    d = DensePauliString('X', coefficient=-1)
    u = cirq.unitary(d)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(u, -X, rtol=1e-09, atol=1e-09)

def test_qsc_r2_unitary_imaginary_coefficient_s4_80():
    d = DensePauliString('Y', coefficient=1j)
    u = cirq.unitary(d)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    np.testing.assert_allclose(u, 1j * Y, rtol=1e-09, atol=1e-09)

def test_qsc_r2_mutable_imul_phase_exact_s4_81():
    m = MutableDensePauliString('X', coefficient=1)
    m *= DensePauliString('Y')
    assert m.pauli_mask.tolist() == [3]
    assert m.coefficient == 1j
    m2 = MutableDensePauliString('Y', coefficient=1)
    m2 *= DensePauliString('X')
    assert m2.pauli_mask.tolist() == [3]
    assert m2.coefficient == -1j

def test_qsc_r2_mutable_imul_pauli_op_phase_s4_82():
    q = cirq.LineQubit(0)
    m = MutableDensePauliString('X')
    m *= cirq.Y(q)
    assert m.pauli_mask.tolist() == [3]
    assert m.coefficient == 1j

def test_qsc_r2_mutable_itruediv_exact_s4_83():
    m = MutableDensePauliString('X', coefficient=1j)
    m /= 1j
    assert m.coefficient == 1
    assert m.pauli_mask.tolist() == [1]

def test_qsc_r2_mutable_setitem_returns_self_s4_84():
    m = MutableDensePauliString('II')
    assert m.__setitem__(0, cirq.X) is m
    assert m.__setitem__(slice(0, 1), 'Y') is m

def test_qsc_r2_mutable_imul_returns_self_s4_85():
    m = MutableDensePauliString('X')
    assert m.__imul__(2) is m
    assert m.__imul__(DensePauliString('Y')) is m

def test_qsc_r2_mutable_itruediv_returns_self_s4_86():
    m = MutableDensePauliString('X', coefficient=2)
    assert m.__itruediv__(2) is m

def test_qsc_r2_immutable_mask_readonly_s4_87():
    d = DensePauliString('XY')
    with pytest.raises(ValueError):
        d.pauli_mask[0] = 3

def test_qsc_r2_mutable_mask_writeable_s4_88():
    m = MutableDensePauliString('XY')
    m.pauli_mask[0] = 3
    assert m.pauli_mask.tolist() == [3, 2]

def test_qsc_r2_equality_with_different_lengths_s4_89():
    a = DensePauliString('X')
    b = DensePauliString('XX')
    assert a != b

def test_qsc_r2_equality_with_different_coefficients_s4_90():
    a = DensePauliString('X', coefficient=1)
    b = DensePauliString('X', coefficient=2)
    assert a != b

def test_qsc_r2_equality_sympy_s4_91():
    a = sympy.Symbol('a')
    d1 = DensePauliString('X', coefficient=a)
    d2 = DensePauliString('X', coefficient=a)
    d3 = DensePauliString('X', coefficient=sympy.Symbol('b'))
    assert d1 == d2
    assert d1 != d3

def test_qsc_r2_str_negative_one_s4_92():
    d = DensePauliString('X', coefficient=-1)
    assert str(d) == '-X'

def test_qsc_r2_str_positive_one_s4_93():
    d = DensePauliString('X', coefficient=1)
    assert str(d) == '+X'

def test_qsc_r2_str_complex_s4_94():
    d = DensePauliString('X', coefficient=1j)
    assert str(d) == '1j*X'

def test_qsc_r2_repr_round_trip_s4_95():
    d = DensePauliString('XY', coefficient=1j)
    r = repr(d)
    d2 = eval(r)
    assert d == d2

def test_qsc_r2_mutable_repr_round_trip_s4_96():
    m = MutableDensePauliString('XY', coefficient=2j)
    r = repr(m)
    m2 = eval(r)
    assert m == m2

def test_qsc_r2_json_dict_round_trip_s4_97():
    d = DensePauliString('XYZ', coefficient=0.6 + 0.8j)
    jd = d._json_dict_()
    assert jd['coefficient'] == 0.6 + 0.8j
    assert list(jd['pauli_mask']) == [1, 2, 3]

def test_qsc_r2_decompose_identity_s4_98():
    d = DensePauliString('II')
    ops = list(d._decompose_([cirq.LineQubit(0), cirq.LineQubit(1)]))
    assert ops == []

def test_qsc_r2_decompose_single_pauli_s4_99():
    d = DensePauliString('X')
    q = cirq.LineQubit(0)
    ops = list(d._decompose_([q]))
    assert ops == [cirq.X(q)]

def test_qsc_r2_parameter_names_multiple_s4_100():
    a, b = sympy.symbols('a b')
    d = DensePauliString('X', coefficient=a * b)
    assert d._parameter_names_() == {'a', 'b'}

def test_qsc_r2_resolve_parameters_recursive_s4_101():
    a, b = sympy.symbols('a b')
    d = DensePauliString('X', coefficient=a)
    resolver = cirq.ParamResolver({'a': b, 'b': 2j})
    resolved = d._resolve_parameters_(resolver, recursive=True)
    assert resolved.coefficient == 2j

def test_qsc_r2_has_unitary_unit_complex_s4_102():
    d = DensePauliString('X', coefficient=0.6 + 0.8j)
    assert d._has_unitary_()
    assert cirq.has_unitary(d)

def test_qsc_r2_has_unitary_non_unit_s4_103():
    d = DensePauliString('X', coefficient=0.5)
    assert not d._has_unitary_()
    assert not cirq.has_unitary(d)

def test_qsc_r2_unitary_returns_notimplemented_s4_104():
    d = DensePauliString('X', coefficient=2)
    assert d._unitary_() is NotImplemented

def test_qsc_r2_apply_unitary_returns_notimplemented_s4_105():
    d = DensePauliString('X', coefficient=2)
    assert d._apply_unitary_(None) is NotImplemented

def test_qsc_r2_decompose_returns_notimplemented_s4_106():
    d = DensePauliString('X', coefficient=2)
    assert d._decompose_([cirq.LineQubit(0)]) is NotImplemented

def test_qsc_r2_num_qubits_zero_s4_107():
    d = DensePauliString('')
    assert d._num_qubits_() == 0
    assert len(d) == 0

def test_qsc_r2_unitary_empty_s4_108():
    d = DensePauliString('')
    u = cirq.unitary(d)
    np.testing.assert_allclose(u, np.eye(1), rtol=1e-09, atol=1e-09)

def test_qsc_r2_sparse_empty_s4_109():
    d = DensePauliString('')
    ps = d.sparse([])
    assert len(ps.qubits) == 0

def test_qsc_r2_tensor_product_empty_s4_110():
    a = DensePauliString('X')
    b = DensePauliString('')
    r = a.tensor_product(b)
    assert r.pauli_mask.tolist() == [1]
    assert r.coefficient == 1

def test_qsc_r2_mul_empty_s4_111():
    a = DensePauliString('X')
    b = DensePauliString('')
    r = a * b
    assert r.pauli_mask.tolist() == [1]
    assert r.coefficient == 1

def test_qsc_r2_commutes_empty_s4_112():
    a = DensePauliString('X')
    b = DensePauliString('')
    assert a._commutes_(b)

def test_qsc_r2_getitem_negative_index_s4_113():
    d = DensePauliString('XYZ')
    assert d[-1] is cirq.Z
    assert d[-2] is cirq.Y
    assert d[-3] is cirq.X

def test_qsc_r2_getitem_negative_slice_s4_114():
    d = DensePauliString('XYZ')
    sl = d[-2:]
    assert sl.pauli_mask.tolist() == [2, 3]

def test_qsc_r2_mutable_setitem_negative_index_s4_115():
    m = MutableDensePauliString('III')
    m[-1] = cirq.X
    assert m.pauli_mask.tolist() == [0, 0, 1]

def test_qsc_r2_mutable_setitem_negative_slice_s4_116():
    m = MutableDensePauliString('IIII')
    m[-2:] = 'XY'
    assert m.pauli_mask.tolist() == [0, 0, 1, 2]

# === Segment 5 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_qsc_r2_getitem_int_returns_pauli_gate_s5_1():
    """Line 217: __getitem__ with int returns the correct Pauli/Identity gate."""
    dps = DensePauliString('IXYZ')
    assert dps[0] is cirq.I
    assert dps[1] is cirq.X
    assert dps[2] is cirq.Y
    assert dps[3] is cirq.Z
    for i, ch in enumerate('IXYZ'):
        assert dps[i] is PAULI_GATES[PAULI_CHARS.index(ch)]

def test_qsc_r2_getitem_slice_returns_same_type_with_unit_coefficient_s5_2():
    """Line 221: __getitem__ with slice returns same type, coefficient=1."""
    dps = DensePauliString('IXYZ', coefficient=2j)
    sub = dps[1:3]
    assert isinstance(sub, DensePauliString)
    assert sub.coefficient == 1
    assert list(sub.pauli_mask) == [1, 2]
    full = dps[:]
    assert isinstance(full, DensePauliString)
    assert full.coefficient == 1
    assert list(full.pauli_mask) == [0, 1, 2, 3]
    m = MutableDensePauliString('XYZ', coefficient=3)
    msub = m[0:2]
    assert isinstance(msub, MutableDensePauliString)
    assert msub.coefficient == 1
    assert list(msub.pauli_mask) == [1, 2]

def test_qsc_r2_getitem_invalid_type_raises_s5_3():
    dps = DensePauliString('IX')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps['x']
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps[1.5]

def test_qsc_r2_mul_with_number_returns_new_string_s5_4():
    """Line 268: __mul__ with a number returns a new DensePauliString."""
    dps = DensePauliString('XY', coefficient=2)
    res = dps * 3
    assert isinstance(res, DensePauliString)
    assert res.coefficient == 6
    assert list(res.pauli_mask) == [1, 2]
    assert dps.coefficient == 2
    a = sympy.Symbol('a')
    dps2 = DensePauliString('Z', coefficient=a)
    res2 = dps2 * 2
    assert res2.coefficient == 2 * a
    assert list(res2.pauli_mask) == [3]
    m = MutableDensePauliString('X', coefficient=1)
    res3 = m * 5
    assert isinstance(res3, MutableDensePauliString)
    assert res3.coefficient == 5

def test_qsc_r2_mul_with_number_notimplemented_path_s5_5():
    """Line 268: __mul__ returns NotImplemented when protocols.mul fails."""
    a = sympy.Symbol('a')
    dps = DensePauliString('X', coefficient=a)
    res = dps.__mul__(object())
    assert res is NotImplemented

def test_qsc_r2_mul_mutable_promotes_result_type_s5_6():
    a = DensePauliString('X')
    b = MutableDensePauliString('Y')
    prod = a * b
    assert isinstance(prod, MutableDensePauliString)
    assert prod.coefficient == 1j
    assert list(prod.pauli_mask) == [3]

def test_qsc_r2_mul_pauli_gate_operation_s5_7():
    """__mul__ with a Pauli operation (SingleQubitPauliStringGateOperation)."""
    dps = DensePauliString('IX', coefficient=1)
    op = cirq.X.on(cirq.LineQubit(1))
    res = dps * op
    assert list(res.pauli_mask) == [0, 0]
    assert res.coefficient == 1

def test_qsc_r2_mul_returns_notimplemented_for_unknown_s5_8():
    dps = DensePauliString('X')
    assert dps.__mul__(object()) is NotImplemented

def test_qsc_r2_commutes_phase_plus_minus_s5_9():
    a = DensePauliString('X')
    b = DensePauliString('X')
    assert a._commutes_(b) is True
    c = DensePauliString('Y')
    assert a._commutes_(c) is False
    assert DensePauliString('Z')._commutes_(DensePauliString('X')) is False
    assert DensePauliString('I')._commutes_(DensePauliString('X')) is True

def test_qsc_r2_commutes_returns_notimplemented_s5_10():
    dps = DensePauliString('X')
    assert dps._commutes_(object()) is NotImplemented

def test_qsc_r2_pow_integer_cycles_phases_s5_11():
    dps = DensePauliString('X', coefficient=1j)
    sq = dps ** 2
    assert sq.coefficient == -1
    assert list(sq.pauli_mask) == [0]
    fourth = dps ** 4
    assert fourth.coefficient == 1
    assert list(fourth.pauli_mask) == [0]
    cube = dps ** 3
    assert cube.coefficient == -1j
    assert list(cube.pauli_mask) == [1]

def test_qsc_r2_pow_non_integer_returns_notimplemented_s5_12():
    dps = DensePauliString('X')
    assert dps.__pow__(0.5) is NotImplemented

def test_qsc_r2_truediv_number_s5_13():
    dps = DensePauliString('X', coefficient=4)
    res = dps / 2
    assert res.coefficient == 2
    assert list(res.pauli_mask) == [1]
    assert dps.__truediv__(object()) is NotImplemented

def test_qsc_r2_neg_and_abs_s5_14():
    dps = DensePauliString('XY', coefficient=2j)
    neg = -dps
    assert neg.coefficient == -2j
    assert list(neg.pauli_mask) == [1, 2]
    ab = abs(dps)
    assert ab.coefficient == 2
    assert list(ab.pauli_mask) == [1, 2]

def test_qsc_r2_sparse_wrong_qubit_count_raises_s5_15():
    dps = DensePauliString('XY')
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        dps.sparse([cirq.LineQubit(0)])

def test_qsc_r2_frozen_and_mutable_copy_s5_16():
    m = MutableDensePauliString('XY', coefficient=3)
    f = m.frozen()
    assert isinstance(f, DensePauliString)
    assert f.coefficient == 3
    assert list(f.pauli_mask) == [1, 2]
    d = DensePauliString('X')
    assert d.frozen() is d
    mc = d.mutable_copy()
    assert isinstance(mc, MutableDensePauliString)
    assert list(mc.pauli_mask) == [1]
    mc[0] = cirq.Z
    assert list(d.pauli_mask) == [1]

def test_qsc_r2_copy_semantics_s5_17():
    d = DensePauliString('XY', coefficient=2)
    assert d.copy() is d
    assert d.copy(coefficient=2) is d
    d2 = d.copy(coefficient=3)
    assert d2 is not d
    assert d2.coefficient == 3
    d3 = d.copy(pauli_mask='ZZ')
    assert list(d3.pauli_mask) == [3, 3]
    assert d3.coefficient == 2

def test_qsc_r2_mutable_setitem_int_and_slice_s5_18():
    m = MutableDensePauliString('IXYZ')
    m[0] = cirq.Z
    assert list(m.pauli_mask) == [3, 1, 2, 3]
    m[1:3] = 'XY'
    assert list(m.pauli_mask) == [3, 1, 2, 3]
    m[0:2] = DensePauliString('ZZ')
    assert list(m.pauli_mask) == [3, 3, 2, 3]
    with pytest.raises(ValueError, match='coefficient is not 1'):
        m[0:2] = DensePauliString('XX', coefficient=2)
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        m['x'] = cirq.X

def test_qsc_r2_mutable_itruediv_s5_19():
    m = MutableDensePauliString('X', coefficient=4)
    m /= 2
    assert m.coefficient == 2
    assert m.__itruediv__(object()) is NotImplemented

def test_qsc_r2_mutable_str_has_suffix_s5_20():
    m = MutableDensePauliString('X')
    assert str(m).endswith(' (mutable)')

def test_qsc_r2_inline_gaussian_elimination_s5_21():
    rows = [MutableDensePauliString('XZ'), MutableDensePauliString('ZX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert len(rows) == 2
    MutableDensePauliString.inline_gaussian_elimination([])

def test_qsc_r2_unitary_and_has_unitary_s5_22():
    dps = DensePauliString('XY', coefficient=1j)
    assert dps._has_unitary_() is True
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    dps2 = DensePauliString('X', coefficient=2)
    assert dps2._has_unitary_() is False
    assert dps2._unitary_() is NotImplemented
    a = sympy.Symbol('a')
    dps3 = DensePauliString('X', coefficient=a)
    assert dps3._has_unitary_() is False

def test_qsc_r2_decompose_and_apply_unitary_s5_23():
    dps = DensePauliString('XY', coefficient=1j)
    qubits = cirq.LineQubit.range(2)
    ops = list(dps._decompose_(qubits))
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops))
    assert any((isinstance(op.gate, cirq.YPowGate) for op in ops))
    dps2 = DensePauliString('X', coefficient=2)
    assert dps2._decompose_(qubits) is NotImplemented

def test_qsc_r2_parameterized_protocols_s5_24():
    a = sympy.Symbol('a')
    dps = DensePauliString('XY', coefficient=a)
    assert dps._is_parameterized_() is True
    assert dps._parameter_names_() == {'a'}
    resolved = dps._resolve_parameters_(cirq.ParamResolver({'a': 2j}), recursive=False)
    assert resolved.coefficient == 2j
    assert list(resolved.pauli_mask) == [1, 2]

def test_qsc_r2_str_and_repr_s5_25():
    dps = DensePauliString('XY', coefficient=1)
    assert str(dps) == '+XY'
    assert str(DensePauliString('XY', coefficient=-1)) == '-XY'
    assert str(DensePauliString('XY', coefficient=2j)) == '2j*XY'
    r = repr(dps)
    assert 'DensePauliString' in r
    assert 'XY' in r

def test_qsc_r2_one_hot_and_eye_s5_26():
    oh = DensePauliString.one_hot(index=1, length=3, pauli=cirq.Y)
    assert list(oh.pauli_mask) == [0, 2, 0]
    eye = DensePauliString.eye(3)
    assert list(eye.pauli_mask) == [0, 0, 0]
    oh2 = BaseDensePauliString.one_hot(index=0, length=2, pauli='X')
    assert isinstance(oh2, DensePauliString)
    assert list(oh2.pauli_mask) == [1, 0]

def test_qsc_r2_pauli_index_and_mask_helpers_s5_27():
    assert _pauli_index(cirq.I) == 0
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(cirq.Y) == 2
    assert _pauli_index(cirq.Z) == 3
    assert _pauli_index('x') == 1
    assert _pauli_index(2) == 2
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index('Q')
    mask = _as_pauli_mask('IXYZ')
    assert list(mask) == [0, 1, 2, 3]
    assert mask.dtype == np.uint8

def test_qsc_r2_vectorized_pauli_mul_phase_s5_28():
    assert _vectorized_pauli_mul_phase(1, 2) == 1j
    assert _vectorized_pauli_mul_phase(2, 1) == -1j
    assert _vectorized_pauli_mul_phase(1, 1) == 1
    assert _vectorized_pauli_mul_phase(0, 1) == 1
    lhs = np.array([1, 2], dtype=np.uint8)
    rhs = np.array([2, 1], dtype=np.uint8)
    assert _vectorized_pauli_mul_phase(lhs, rhs) == 1

def test_qsc_r2_attempt_value_to_pauli_index_s5_29():
    op = cirq.X.on(cirq.LineQubit(2))
    res = _attempt_value_to_pauli_index(op)
    assert res == (1, 2)
    assert _attempt_value_to_pauli_index(cirq.H.on(cirq.LineQubit(0))) is None

def test_qsc_r2_value_equality_s5_30():
    a = DensePauliString('XY', coefficient=2)
    b = DensePauliString('XY', coefficient=2)
    c = DensePauliString('XY', coefficient=3)
    assert a == b
    assert a != c
    m1 = MutableDensePauliString('XY', coefficient=2)
    m2 = MutableDensePauliString('XY', coefficient=2)
    assert m1 == m2

def test_qsc_r2_num_qubits_and_qid_shape_s5_31():
    dps = DensePauliString('IXYZ')
    assert cirq.num_qubits(dps) == 4
    assert cirq.qid_shape(dps) == (2, 2, 2, 2)

def test_qsc_r2_iter_and_len_s5_32():
    dps = DensePauliString('IXYZ')
    assert len(dps) == 4
    gates = list(dps)
    assert gates == [cirq.I, cirq.X, cirq.Y, cirq.Z]

def test_qsc_r2_pos_returns_self_s5_33():
    dps = DensePauliString('X')
    assert +dps is dps

def test_qsc_r2_json_dict_roundtrip_s5_34():
    dps = DensePauliString('XY', coefficient=2j)
    d = dps._json_dict_()
    assert 'pauli_mask' in d
    assert 'coefficient' in d
    assert d['coefficient'] == 2j

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def _dps_unitary(dps):
    """Get unitary of a DensePauliString via its PauliString operator."""
    return cirq.unitary(dps.to_operator())

def test_qsc_r2_rmul_number_and_pauli_s6_1():
    dps = DensePauliString('XY', coefficient=2)
    res = dps * 3
    assert res.coefficient == 6
    assert list(res.pauli_mask) == [1, 2]
    res2 = DensePauliString('Z') * DensePauliString('X')
    assert res2.coefficient == 1j
    assert list(res2.pauli_mask) == [2]

def test_qsc_r2_commutes_with_pauli_operation_s6_2():
    dps = DensePauliString('XY')
    assert dps._commutes_(DensePauliString('XI')) is True
    assert dps._commutes_(DensePauliString('YI')) is False
    assert dps._commutes_(DensePauliString('IZ')) is False
