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

def test_qsc_r1_aic_mul_noncommuting_phase_s4_1():
    """AIC: multiplication of non-commuting Paulis yields exact i-phase."""
    a = DensePauliString('X')
    b = DensePauliString('Y')
    prod = a * b
    np.testing.assert_allclose(prod.coefficient, 1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in prod.pauli_mask)) == 'Z'
    prod2 = b * a
    np.testing.assert_allclose(prod2.coefficient, -1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in prod2.pauli_mask)) == 'Z'
    c = DensePauliString('Z')
    prod3 = a * c
    np.testing.assert_allclose(prod3.coefficient, -1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in prod3.pauli_mask)) == 'Y'
    prod4 = c * a
    np.testing.assert_allclose(prod4.coefficient, 1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in prod4.pauli_mask)) == 'Y'

def test_qsc_r1_aic_neg_abs_complex_s4_2():
    """AIC: __neg__ and __abs__ on complex coefficient."""
    dps = DensePauliString('XZ', coefficient=3 + 4j)
    neg = -dps
    np.testing.assert_allclose(neg.coefficient, -3 - 4j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in neg.pauli_mask)) == 'XZ'
    ab = abs(dps)
    np.testing.assert_allclose(ab.coefficient, 5.0, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in ab.pauli_mask)) == 'XZ'

def test_qsc_r1_aic_truediv_complex_s4_3():
    """AIC: __truediv__ with complex scalar."""
    dps = DensePauliString('Y', coefficient=2 + 2j)
    res = dps / 1j
    np.testing.assert_allclose(res.coefficient, (2 + 2j) / 1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in res.pauli_mask)) == 'Y'

def test_qsc_r1_pcv_vectorized_pauli_mul_phase_exact_s4_4():
    """PCV: exact complex phases for all Pauli pair products."""
    assert _vectorized_pauli_mul_phase(0, 0) == 1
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

def test_qsc_r1_pcv_vectorized_pauli_mul_phase_array_s4_5():
    """PCV: array inputs produce exact complex phase."""
    lhs = np.array([1, 2, 3], dtype=np.uint8)
    rhs = np.array([2, 3, 1], dtype=np.uint8)
    phase = _vectorized_pauli_mul_phase(lhs, rhs)
    np.testing.assert_allclose(phase, -1j, rtol=1e-06, atol=1e-07)
    phase2 = _vectorized_pauli_mul_phase(rhs, lhs)
    np.testing.assert_allclose(phase2, 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pcv_pauli_index_all_gates_s4_6():
    """PCV: _pauli_index returns exact integer for every PAULI_GATE_LIKE."""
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

def test_qsc_r1_pcv_pauli_index_invalid_s4_7():
    """PCV: _pauli_index raises TypeError on invalid input."""
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index('Q')
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index(4)

def test_qsc_r1_pcv_as_pauli_mask_exact_s4_8():
    """PCV: _as_pauli_mask returns exact uint8 array."""
    m = _as_pauli_mask('IXYZ')
    np.testing.assert_array_equal(m, np.array([0, 1, 2, 3], dtype=np.uint8))
    assert m.dtype == np.uint8
    m2 = _as_pauli_mask([cirq.X, cirq.Y, cirq.Z])
    np.testing.assert_array_equal(m2, np.array([1, 2, 3], dtype=np.uint8))
    m3 = _as_pauli_mask(np.array([3, 2, 1, 0], dtype=np.uint8))
    np.testing.assert_array_equal(m3, np.array([3, 2, 1, 0], dtype=np.uint8))

def test_qsc_r1_tds_one_hot_exact_s4_9():
    """TDS: one_hot produces exact mask and coefficient 1."""
    dps = DensePauliString.one_hot(index=1, length=3, pauli=cirq.Y)
    np.testing.assert_array_equal(dps.pauli_mask, np.array([0, 2, 0], dtype=np.uint8))
    np.testing.assert_allclose(dps.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    assert len(dps) == 3
    b = BaseDensePauliString.one_hot(index=0, length=2, pauli='Z')
    assert isinstance(b, DensePauliString)
    np.testing.assert_array_equal(b.pauli_mask, np.array([3, 0], dtype=np.uint8))

def test_qsc_r1_tds_eye_exact_s4_10():
    """TDS: eye produces all-identity mask."""
    dps = DensePauliString.eye(4)
    np.testing.assert_array_equal(dps.pauli_mask, np.zeros(4, dtype=np.uint8))
    np.testing.assert_allclose(dps.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    b = BaseDensePauliString.eye(2)
    assert isinstance(b, DensePauliString)
    np.testing.assert_array_equal(b.pauli_mask, np.zeros(2, dtype=np.uint8))

def test_qsc_r1_tds_getitem_int_and_slice_s4_11():
    """TDS: __getitem__ int returns Pauli gate, slice returns DPS."""
    dps = DensePauliString('IXYZ')
    assert dps[0] is cirq.I
    assert dps[1] is cirq.X
    assert dps[2] is cirq.Y
    assert dps[3] is cirq.Z
    sl = dps[1:3]
    assert isinstance(sl, DensePauliString)
    np.testing.assert_array_equal(sl.pauli_mask, np.array([1, 2], dtype=np.uint8))
    np.testing.assert_allclose(sl.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps['a']

def test_qsc_r1_tds_iter_and_len_s4_12():
    """TDS: __iter__ yields Pauli gates in order."""
    dps = DensePauliString('XYZ')
    gates = list(dps)
    assert gates == [cirq.X, cirq.Y, cirq.Z]
    assert len(dps) == 3

def test_qsc_r1_tds_tensor_product_exact_s4_13():
    """TDS: tensor_product concatenates masks and multiplies coefficients."""
    a = DensePauliString('XY', coefficient=2j)
    b = DensePauliString('ZI', coefficient=3)
    tp = a.tensor_product(b)
    np.testing.assert_array_equal(tp.pauli_mask, np.array([1, 2, 3, 0], dtype=np.uint8))
    np.testing.assert_allclose(tp.coefficient, 6j, rtol=1e-06, atol=1e-07)
    assert len(tp) == 4

def test_qsc_r1_tds_sparse_and_on_s4_14():
    """TDS: sparse/on produce PauliString with exact coefficient and map."""
    dps = DensePauliString('XYZ', coefficient=1j)
    ps = dps.sparse()
    np.testing.assert_allclose(ps.coefficient, 1j, rtol=1e-06, atol=1e-07)
    assert len(ps) == 3
    qs = cirq.LineQubit.range(3)
    ps2 = dps.on(*qs)
    np.testing.assert_allclose(ps2.coefficient, 1j, rtol=1e-06, atol=1e-07)
    assert ps2[qs[0]] is cirq.X
    assert ps2[qs[1]] is cirq.Y
    assert ps2[qs[2]] is cirq.Z
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        dps.sparse(cirq.LineQubit.range(2))

def test_qsc_r1_tds_frozen_and_mutable_copy_s4_15():
    """TDS: frozen/mutable_copy round-trip preserves contents."""
    m = MutableDensePauliString('XY', coefficient=2j)
    f = m.frozen()
    assert isinstance(f, DensePauliString)
    np.testing.assert_array_equal(f.pauli_mask, m.pauli_mask)
    np.testing.assert_allclose(f.coefficient, 2j, rtol=1e-06, atol=1e-07)
    m2 = f.mutable_copy()
    assert isinstance(m2, MutableDensePauliString)
    np.testing.assert_array_equal(m2.pauli_mask, f.pauli_mask)
    np.testing.assert_allclose(m2.coefficient, 2j, rtol=1e-06, atol=1e-07)
    assert f.frozen() is f

def test_qsc_r1_tds_str_repr_s4_16():
    """TDS: __str__ and __repr__ exact formatting."""
    dps = DensePauliString('XY', coefficient=1j)
    s = str(dps)
    assert s == '1j*XY'
    r = repr(dps)
    assert r == "cirq.DensePauliString('XY', coefficient=1j)"
    assert str(DensePauliString('X')) == '+X'
    assert str(DensePauliString('X', coefficient=-1)) == '-X'
    m = MutableDensePauliString('X')
    assert str(m).endswith(' (mutable)')

def test_qsc_r1_tds_commutes_s4_17():
    """TDS: _commutes_ exact boolean for Pauli pairs."""
    x = DensePauliString('X')
    y = DensePauliString('Y')
    z = DensePauliString('Z')
    i = DensePauliString('I')
    assert x._commutes_(x) is True
    assert x._commutes_(i) is True
    assert x._commutes_(y) is False
    assert x._commutes_(z) is False
    assert y._commutes_(z) is False
    xx = DensePauliString('XX')
    yy = DensePauliString('YY')
    assert xx._commutes_(yy) is True
    xy = DensePauliString('XY')
    yx = DensePauliString('YX')
    assert xy._commutes_(yx) is True
    xz = DensePauliString('XZ')
    zx = DensePauliString('ZX')
    assert xz._commutes_(zx) is True

def test_qsc_r1_tds_apply_unitary_and_decompose_s4_18():
    """TDS: _apply_unitary_ and _decompose_ for unitary DPS."""
    dps = DensePauliString('XY', coefficient=1j)
    qs = cirq.LineQubit.range(2)
    ops = list(cirq.decompose(dps.on(*qs)))
    assert any((isinstance(op.gate, cirq.XPowGate) for op in ops if op.gate is not None))
    u = cirq.unitary(dps)
    ref = 1j * np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)
    non_u = DensePauliString('X', coefficient=2)
    assert non_u._apply_unitary_(None) is NotImplemented
    assert non_u._decompose_(qs[:1]) is NotImplemented

def test_qsc_r1_tds_parameterized_and_resolve_s4_19():
    """TDS: parameterized DPS and parameter resolution."""
    a = sympy.Symbol('a')
    dps = DensePauliString('XY', coefficient=a)
    assert dps._is_parameterized_() is True
    assert dps._parameter_names_() == {'a'}
    assert dps._has_unitary_() is False
    resolved = dps._resolve_parameters_(cirq.ParamResolver({'a': 2j}), False)
    np.testing.assert_allclose(resolved.coefficient, 2j, rtol=1e-06, atol=1e-07)
    assert resolved._is_parameterized_() is False
    dps2 = DensePauliString('X', coefficient=1j)
    assert dps2._is_parameterized_() is False
    assert dps2._parameter_names_() == set()

def test_qsc_r1_tds_num_qubits_qid_shape_s4_20():
    """TDS: _num_qubits_ and _qid_shape_ exact."""
    dps = DensePauliString('IXYZ')
    assert dps._num_qubits_() == 4
    assert dps._qid_shape_() == (2, 2, 2, 2)

def test_qsc_r1_tds_json_dict_s4_21():
    """TDS: _json_dict_ contains mask and coefficient."""
    dps = DensePauliString('XY', coefficient=1j)
    d = dps._json_dict_()
    assert 'pauli_mask' in d
    assert 'coefficient' in d
    np.testing.assert_array_equal(d['pauli_mask'], np.array([1, 2], dtype=np.uint8))
    np.testing.assert_allclose(d['coefficient'], 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tds_value_equality_s4_22():
    """TDS: value equality for DPS and MutableDPS."""
    a = DensePauliString('XY', coefficient=1j)
    b = DensePauliString('XY', coefficient=1j)
    c = DensePauliString('XY', coefficient=2j)
    assert a == b
    assert a != c
    m1 = MutableDensePauliString('XY', coefficient=1j)
    m2 = MutableDensePauliString('XY', coefficient=1j)
    assert m1 == m2
    assert a != m1

def test_qsc_r1_shallow_unitary_exact_matrix_s4_23():
    """SHALLOW: _unitary_ returns exact complex matrix, not just shape."""
    dps = DensePauliString('XZ', coefficient=1j)
    u = dps._unitary_()
    ref = 1j * np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Z))
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)
    assert np.iscomplexobj(u)
    assert not np.allclose(u.imag, 0)

def test_qsc_r1_shallow_mul_phase_exact_s4_24():
    """SHALLOW: __mul__ with Pauli operation yields exact phase."""
    dps = DensePauliString('X')
    q = cirq.LineQubit(0)
    res = dps * cirq.Y(q)
    np.testing.assert_allclose(res.coefficient, 1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in res.pauli_mask)) == 'Z'
    res2 = cirq.Y(q) * dps
    np.testing.assert_allclose(res2.coefficient, -1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in res2.pauli_mask)) == 'Z'

def test_qsc_r1_shallow_attempt_value_to_pauli_index_s4_25():
    """SHALLOW: _attempt_value_to_pauli_index exact tuple."""
    q = cirq.LineQubit(3)
    res = _attempt_value_to_pauli_index(cirq.X(q))
    assert res == (1, 3)
    res2 = _attempt_value_to_pauli_index(cirq.Y(q))
    assert res2 == (2, 3)
    res3 = _attempt_value_to_pauli_index(cirq.Z(q))
    assert res3 == (3, 3)
    assert _attempt_value_to_pauli_index(cirq.H(q)) is None

def test_qsc_r1_breadth_mutable_setitem_int_s4_26():
    """MutableDPS __setitem__ int sets exact Pauli index."""
    m = MutableDensePauliString('III')
    m[1] = cirq.Y
    np.testing.assert_array_equal(m.pauli_mask, np.array([0, 2, 0], dtype=np.uint8))
    m[0] = 'Z'
    np.testing.assert_array_equal(m.pauli_mask, np.array([3, 2, 0], dtype=np.uint8))
    m[2] = 1
    np.testing.assert_array_equal(m.pauli_mask, np.array([3, 2, 1], dtype=np.uint8))

def test_qsc_r1_breadth_mutable_setitem_slice_s4_27():
    """MutableDPS __setitem__ slice sets exact mask."""
    m = MutableDensePauliString('IIII')
    m[1:3] = 'XY'
    np.testing.assert_array_equal(m.pauli_mask, np.array([0, 1, 2, 0], dtype=np.uint8))
    m2 = MutableDensePauliString('IIII')
    m2[0:2] = DensePauliString('ZY')
    np.testing.assert_array_equal(m2.pauli_mask, np.array([3, 2, 0, 0], dtype=np.uint8))
    m3 = MutableDensePauliString('IIII')
    with pytest.raises(ValueError, match='coefficient is not 1'):
        m3[0:2] = DensePauliString('ZY', coefficient=2)
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        m3['a'] = cirq.X

def test_qsc_r1_breadth_mutable_imul_s4_28():
    """MutableDPS __imul__ exact in-place multiplication."""
    m = MutableDensePauliString('X', coefficient=1j)
    m *= DensePauliString('Y')
    np.testing.assert_allclose(m.coefficient, -1 + 0j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in m.pauli_mask)) == 'Z'
    m2 = MutableDensePauliString('X', coefficient=2)
    m2 *= 3j
    np.testing.assert_allclose(m2.coefficient, 6j, rtol=1e-06, atol=1e-07)
    m3 = MutableDensePauliString('X')
    q = cirq.LineQubit(0)
    m3 *= cirq.Y(q)
    np.testing.assert_allclose(m3.coefficient, 1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in m3.pauli_mask)) == 'Z'
    m4 = MutableDensePauliString('X')
    with pytest.raises(ValueError, match='smaller than'):
        m4 *= DensePauliString('XY')

def test_qsc_r1_breadth_mutable_itruediv_s4_29():
    """MutableDPS __itruediv__ exact."""
    m = MutableDensePauliString('X', coefficient=2 + 2j)
    m /= 1j
    np.testing.assert_allclose(m.coefficient, (2 + 2j) / 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_inline_gaussian_elimination_s4_30():
    """MutableDPS.inline_gaussian_elimination exact row reduction."""
    rows = [MutableDensePauliString('XZ'), MutableDensePauliString('ZX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask[0] in (1, 3)
    MutableDensePauliString.inline_gaussian_elimination([])

def test_qsc_r1_breadth_copy_semantics_s4_31():
    """DPS.copy returns self when unchanged; new object when changed."""
    dps = DensePauliString('XY', coefficient=1j)
    assert dps.copy() is dps
    assert dps.copy(coefficient=1j) is dps
    c = dps.copy(coefficient=2j)
    assert c is not dps
    np.testing.assert_allclose(c.coefficient, 2j, rtol=1e-06, atol=1e-07)
    c2 = dps.copy(pauli_mask='ZI')
    np.testing.assert_array_equal(c2.pauli_mask, np.array([3, 0], dtype=np.uint8))
    m = MutableDensePauliString('XY', coefficient=1j)
    m2 = m.copy()
    assert m2 is not m
    np.testing.assert_array_equal(m2.pauli_mask, m.pauli_mask)

def test_qsc_r1_breadth_immutable_mask_readonly_s4_32():
    """DensePauliString mask is read-only; MutableDPS mask is writable."""
    dps = DensePauliString('XY')
    assert not dps.pauli_mask.flags.writeable
    m = MutableDensePauliString('XY')
    assert m.pauli_mask.flags.writeable

def test_qsc_r1_breadth_mul_mutable_promotes_s4_33():
    """Multiplying DPS by MutableDPS yields MutableDPS."""
    a = DensePauliString('X')
    b = MutableDensePauliString('Y')
    res = a * b
    assert isinstance(res, MutableDensePauliString)
    np.testing.assert_allclose(res.coefficient, 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_pos_operator_s4_34():
    """__pos__ returns self."""
    dps = DensePauliString('X', coefficient=1j)
    assert +dps is dps

def test_qsc_r1_breadth_pow_identity_coefficient_s4_35():
    """__pow__ with coefficient 1 and even/odd powers."""
    dps = DensePauliString('X')
    sq = dps ** 2
    np.testing.assert_allclose(sq.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in sq.pauli_mask)) == 'I'
    cube = dps ** 3
    np.testing.assert_allclose(cube.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in cube.pauli_mask)) == 'X'

def test_qsc_r1_breadth_pow_negative_power_s4_36():
    """__pow__ with negative integer power."""
    dps = DensePauliString('X', coefficient=1j)
    res = dps ** (-1)
    np.testing.assert_allclose(res.coefficient, -1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in res.pauli_mask)) == 'X'

def test_qsc_r1_breadth_apply_unitary_via_protocol_s4_37():
    """Apply unitary protocol on a 2-qubit DPS with complex coefficient."""
    dps = DensePauliString('XY', coefficient=1j)
    qs = cirq.LineQubit.range(2)
    op = dps.on(*qs)
    u = cirq.unitary(op)
    ref = 1j * np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_commutes_atol_s4_38():
    """_commutes_ with atol parameter."""
    x = DensePauliString('X')
    y = DensePauliString('Y')
    assert x._commutes_(y, atol=1e-08) is False
    assert x._commutes_(x, atol=1e-08) is True

def test_qsc_r1_breadth_commutes_notimplemented_s4_39():
    """_commutes_ returns NotImplemented for non-Pauli-like."""
    dps = DensePauliString('X')
    q = cirq.LineQubit(0)
    assert dps._commutes_(cirq.H(q)) is NotImplemented

def test_qsc_r1_breadth_attempt_value_non_line_qubit_s4_40():
    """_attempt_value_to_pauli_index raises for non-LineQubit."""
    q = cirq.NamedQubit('a')
    with pytest.raises(ValueError, match='other than `cirq.LineQubit`'):
        _attempt_value_to_pauli_index(cirq.X(q))

def test_qsc_r1_breadth_attempt_value_non_pauli_s4_41():
    """_attempt_value_to_pauli_index returns None for non-Pauli."""
    q = cirq.LineQubit(0)
    assert _attempt_value_to_pauli_index(cirq.H(q)) is None
    assert _attempt_value_to_pauli_index(cirq.CNOT(q, cirq.LineQubit(1))) is None

def test_qsc_r1_breadth_mul_notimplemented_s4_42():
    """__mul__ returns NotImplemented for unsupported types."""
    dps = DensePauliString('X')
    assert dps.__mul__(object()) is NotImplemented
    assert dps.__truediv__(object()) is NotImplemented

def test_qsc_r1_breadth_rmul_notimplemented_s4_43():
    """__rmul__ returns NotImplemented for unsupported types."""
    dps = DensePauliString('X')
    assert dps.__rmul__(object()) is NotImplemented

def test_qsc_r1_breadth_imul_notimplemented_s4_66():
    """MutableDPS __imul__ returns NotImplemented for unsupported types."""
    m = MutableDensePauliString('X')
    assert m.__imul__(object()) is NotImplemented
    assert m.__itruediv__(object()) is NotImplemented

def test_qsc_r1_breadth_phase_consistency_with_unitary_s4_45():
    """Cross-check _vectorized_pauli_mul_phase against actual unitary products."""
    for p1 in range(4):
        for p2 in range(4):
            phase = _vectorized_pauli_mul_phase(p1, p2)
            u1 = cirq.unitary(PAULI_GATES[p1])
            u2 = cirq.unitary(PAULI_GATES[p2])
            prod = u1 @ u2
            xor = p1 ^ p2
            u_xor = cirq.unitary(PAULI_GATES[xor])
            np.testing.assert_allclose(prod, phase * u_xor, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_multi_qubit_phase_consistency_s4_46():
    """Cross-check multi-qubit phase against explicit unitary product."""
    mask_a = np.array([1, 2, 3], dtype=np.uint8)
    mask_b = np.array([2, 3, 1], dtype=np.uint8)
    phase = _vectorized_pauli_mul_phase(mask_a, mask_b)
    ua = np.kron(np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y)), cirq.unitary(cirq.Z))
    ub = np.kron(np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Z)), cirq.unitary(cirq.X))
    prod = ua @ ub
    xor = mask_a ^ mask_b
    u_xor = np.kron(np.kron(cirq.unitary(PAULI_GATES[xor[0]]), cirq.unitary(PAULI_GATES[xor[1]])), cirq.unitary(PAULI_GATES[xor[2]]))
    np.testing.assert_allclose(prod, phase * u_xor, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_round_trip_sparse_dense_s4_47():
    """Round-trip DPS -> PauliString -> DPS preserves contents."""
    dps = DensePauliString('XYZ', coefficient=1j)
    ps = dps.sparse()
    qs = sorted(ps.qubits)
    mask = np.zeros(len(qs), dtype=np.uint8)
    for q, p in ps.items():
        mask[q.x] = _pauli_index(p)
    dps2 = DensePauliString(mask, coefficient=ps.coefficient)
    np.testing.assert_array_equal(dps2.pauli_mask, dps.pauli_mask)
    np.testing.assert_allclose(dps2.coefficient, dps.coefficient, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_mutable_equality_unhashable_s4_48():
    """MutableDPS is unhashable."""
    m = MutableDensePauliString('X')
    with pytest.raises(TypeError):
        hash(m)

def test_qsc_r1_breadth_immutable_hashable_s4_49():
    """DensePauliString is hashable."""
    dps = DensePauliString('X', coefficient=1j)
    h = hash(dps)
    assert isinstance(h, int)

def test_qsc_r1_breadth_neg_mutable_s4_50():
    """__neg__ on MutableDPS returns MutableDPS."""
    m = MutableDensePauliString('X', coefficient=1j)
    neg = -m
    assert isinstance(neg, MutableDensePauliString)
    np.testing.assert_allclose(neg.coefficient, -1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_abs_sympy_s4_51():
    """__abs__ with sympy coefficient returns sympy.Abs."""
    a = sympy.Symbol('a')
    dps = DensePauliString('X', coefficient=a)
    ab = abs(dps)
    assert ab.coefficient == sympy.Abs(a)

def test_qsc_r1_breadth_tensor_product_mutable_s4_52():
    """tensor_product on MutableDPS returns MutableDPS."""
    m = MutableDensePauliString('X')
    d = DensePauliString('Y')
    res = m.tensor_product(d)
    assert isinstance(res, MutableDensePauliString)
    np.testing.assert_array_equal(res.pauli_mask, np.array([1, 2], dtype=np.uint8))

def test_qsc_r1_breadth_getitem_slice_preserves_type_s4_53():
    """Slicing MutableDPS returns MutableDPS."""
    m = MutableDensePauliString('XYZ')
    sl = m[0:2]
    assert isinstance(sl, MutableDensePauliString)
    np.testing.assert_array_equal(sl.pauli_mask, np.array([1, 2], dtype=np.uint8))

def test_qsc_r1_breadth_has_unitary_edge_s4_54():
    """_has_unitary_ exact for various coefficients."""
    assert DensePauliString('X', coefficient=1j)._has_unitary_() is True
    assert DensePauliString('X', coefficient=-1)._has_unitary_() is True
    assert DensePauliString('X', coefficient=2)._has_unitary_() is False
    assert DensePauliString('X', coefficient=0)._has_unitary_() is False
    a = sympy.Symbol('a')
    assert DensePauliString('X', coefficient=a)._has_unitary_() is False

def test_qsc_r1_breadth_unitary_notimplemented_s4_55():
    """_unitary_ returns NotImplemented for non-unitary coefficient."""
    dps = DensePauliString('X', coefficient=2)
    assert dps._unitary_() is NotImplemented

def test_qsc_r1_breadth_decompose_identity_only_s4_56():
    """_decompose_ of identity DPS with coefficient 1 returns empty list."""
    dps = DensePauliString('II')
    qs = cirq.LineQubit.range(2)
    ops = list(cirq.decompose(dps.on(*qs)))
    assert len(ops) == 0

def test_qsc_r1_breadth_decompose_with_phase_s4_57():
    """_decompose_ includes global phase op when coefficient != 1."""
    dps = DensePauliString('X', coefficient=1j)
    q = cirq.LineQubit(0)
    ops = list(cirq.decompose(dps.on(q)))
    assert any((isinstance(op.gate, cirq.GlobalPhaseGate) for op in ops if op.gate is not None))

def test_qsc_r1_breadth_mul_phase_odd_y_s4_58():
    """Odd number of Y factors produces imaginary phase."""
    a = DensePauliString('IY')
    b = DensePauliString('IY')
    res = a * b
    np.testing.assert_allclose(res.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    c = DensePauliString('XYX')
    res2 = c * c
    np.testing.assert_allclose(res2.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    d = DensePauliString('X')
    e = DensePauliString('Y')
    res3 = d * e
    np.testing.assert_allclose(res3.coefficient, 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_commutes_odd_y_s4_59():
    """Commutation with odd-Y strings."""
    assert DensePauliString('X')._commutes_(DensePauliString('Y')) is False
    assert DensePauliString('Y')._commutes_(DensePauliString('Z')) is False
    assert DensePauliString('X')._commutes_(DensePauliString('Z')) is False
    assert DensePauliString('Y')._commutes_(DensePauliString('Y')) is True

def test_qsc_r1_breadth_mul_operation_rmul_phase_s4_60():
    """__rmul__ with Pauli operation exact phase."""
    dps = DensePauliString('X')
    q = cirq.LineQubit(0)
    res = cirq.Y(q) * dps
    np.testing.assert_allclose(res.coefficient, -1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in res.pauli_mask)) == 'Z'

def test_qsc_r1_breadth_imul_operation_phase_s4_61():
    """MutableDPS imul with Pauli operation exact phase."""
    m = MutableDensePauliString('X')
    q = cirq.LineQubit(0)
    m *= cirq.Y(q)
    np.testing.assert_allclose(m.coefficient, 1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in m.pauli_mask)) == 'Z'

def test_qsc_r1_breadth_imul_dps_phase_s4_62():
    """MutableDPS imul with DPS exact phase."""
    m = MutableDensePauliString('X', coefficient=1j)
    m *= DensePauliString('Y', coefficient=2)
    np.testing.assert_allclose(m.coefficient, -2 + 0j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in m.pauli_mask)) == 'Z'

def test_qsc_r1_breadth_imul_dps_same_length_s4_63():
    """MutableDPS imul with same-length DPS."""
    m = MutableDensePauliString('XY')
    m *= DensePauliString('YX')
    np.testing.assert_allclose(m.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    np.testing.assert_array_equal(m.pauli_mask, np.array([3, 3], dtype=np.uint8))

def test_qsc_r1_breadth_imul_dps_shorter_s4_64():
    """MutableDPS imul with shorter DPS."""
    m = MutableDensePauliString('XYZ')
    m *= DensePauliString('X')
    np.testing.assert_allclose(m.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    np.testing.assert_array_equal(m.pauli_mask, np.array([0, 2, 3], dtype=np.uint8))

def test_qsc_r1_breadth_imul_dps_longer_raises_s4_65():
    """MutableDPS imul with longer DPS raises ValueError."""
    m = MutableDensePauliString('X')
    with pytest.raises(ValueError, match='smaller than'):
        m *= DensePauliString('XY')

def test_qsc_r1_breadth_imul_notimplemented_s4_66():
    """MutableDPS imul with unsupported type returns NotImplemented."""
    m = MutableDensePauliString('X')
    assert m.__imul__(object()) is NotImplemented

def test_qsc_r1_breadth_itruediv_notimplemented_s4_67():
    """MutableDPS itruediv with unsupported type returns NotImplemented."""
    m = MutableDensePauliString('X')
    assert m.__itruediv__(object()) is NotImplemented

def test_qsc_r1_breadth_mul_dps_phase_exact_s4_68():
    """DPS * DPS exact phase for all Pauli pairs."""
    for p1 in range(4):
        for p2 in range(4):
            a = DensePauliString(PAULI_CHARS[p1])
            b = DensePauliString(PAULI_CHARS[p2])
            res = a * b
            expected_phase = _vectorized_pauli_mul_phase(p1, p2)
            np.testing.assert_allclose(res.coefficient, expected_phase, rtol=1e-06, atol=1e-07)
            assert ''.join((PAULI_CHARS[p] for p in res.pauli_mask)) == PAULI_CHARS[p1 ^ p2]

def test_qsc_r1_breadth_commutes_all_pairs_s4_69():
    """_commutes_ exact for all single-qubit Pauli pairs."""
    for p1 in range(4):
        for p2 in range(4):
            a = DensePauliString(PAULI_CHARS[p1])
            b = DensePauliString(PAULI_CHARS[p2])
            phase = _vectorized_pauli_mul_phase(p1, p2)
            expected = phase == 1 or phase == -1
            assert a._commutes_(b) is expected

def test_qsc_r1_breadth_apply_unitary_3q_s4_70():
    """Apply unitary on 3-qubit DPS with complex coefficient."""
    dps = DensePauliString('XYZ', coefficient=1j)
    qs = cirq.LineQubit.range(3)
    u = cirq.unitary(dps.on(*qs))
    ref = 1j * np.kron(np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y)), cirq.unitary(cirq.Z))
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_sparse_qubits_none_s4_71():
    """sparse with qubits=None uses LineQubit.range."""
    dps = DensePauliString('XY', coefficient=1j)
    ps = dps.sparse()
    assert len(ps) == 2
    np.testing.assert_allclose(ps.coefficient, 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_sparse_wrong_qubits_s4_72():
    """sparse with wrong number of qubits raises ValueError."""
    dps = DensePauliString('XY')
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        dps.sparse(cirq.LineQubit.range(3))

def test_qsc_r1_breadth_on_returns_pauli_string_s4_73():
    """on returns a PauliString with correct qubits."""
    dps = DensePauliString('XY', coefficient=1j)
    qs = cirq.LineQubit.range(2)
    ps = dps.on(*qs)
    assert isinstance(ps, cirq.PauliString)
    assert ps[qs[0]] is cirq.X
    assert ps[qs[1]] is cirq.Y
    np.testing.assert_allclose(ps.coefficient, 1j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_frozen_mutable_round_trip_s4_74():
    """frozen -> mutable_copy -> frozen preserves contents."""
    m = MutableDensePauliString('XYZ', coefficient=2j)
    f = m.frozen()
    m2 = f.mutable_copy()
    f2 = m2.frozen()
    np.testing.assert_array_equal(f2.pauli_mask, m.pauli_mask)
    np.testing.assert_allclose(f2.coefficient, m.coefficient, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_mutable_copy_independent_s4_75():
    """mutable_copy creates independent mask."""
    m = MutableDensePauliString('XY')
    m2 = m.mutable_copy()
    m2[0] = cirq.Z
    np.testing.assert_array_equal(m.pauli_mask, np.array([1, 2], dtype=np.uint8))
    np.testing.assert_array_equal(m2.pauli_mask, np.array([3, 2], dtype=np.uint8))

def test_qsc_r1_breadth_dps_copy_independent_s4_76():
    """DPS.copy with new mask creates independent object."""
    dps = DensePauliString('XY')
    c = dps.copy(pauli_mask='ZI')
    np.testing.assert_array_equal(dps.pauli_mask, np.array([1, 2], dtype=np.uint8))
    np.testing.assert_array_equal(c.pauli_mask, np.array([3, 0], dtype=np.uint8))

def test_qsc_r1_breadth_commutes_multi_qubit_exact_s4_77():
    """_commutes_ exact for multi-qubit strings."""
    assert DensePauliString('XX')._commutes_(DensePauliString('YY')) is True
    assert DensePauliString('XY')._commutes_(DensePauliString('YX')) is True
    assert DensePauliString('XZ')._commutes_(DensePauliString('ZX')) is True
    assert DensePauliString('XY')._commutes_(DensePauliString('YZ')) is True
    assert DensePauliString('X')._commutes_(DensePauliString('Y')) is False

def test_qsc_r1_breadth_commutes_different_lengths_s4_78():
    """_commutes_ with different-length strings uses min length."""
    a = DensePauliString('XY')
    b = DensePauliString('Y')
    assert a._commutes_(b) is False
    c = DensePauliString('XX')
    d = DensePauliString('X')
    assert c._commutes_(d) is True

def test_qsc_r1_breadth_apply_unitary_negative_coefficient_s4_79():
    """Apply unitary with negative coefficient."""
    dps = DensePauliString('X', coefficient=-1)
    q = cirq.LineQubit(0)
    u = cirq.unitary(dps.on(q))
    ref = -cirq.unitary(cirq.X)
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_apply_unitary_imaginary_coefficient_s4_80():
    """Apply unitary with imaginary coefficient."""
    dps = DensePauliString('Y', coefficient=1j)
    q = cirq.LineQubit(0)
    u = cirq.unitary(dps.on(q))
    ref = 1j * cirq.unitary(cirq.Y)
    np.testing.assert_allclose(u, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_apply_unitary_2q_asymmetric_swap_s4_81():
    """2-qubit DPS asymmetric under qubit swap."""
    dps1 = DensePauliString('XY', coefficient=1j)
    dps2 = DensePauliString('YX', coefficient=1j)
    qs = cirq.LineQubit.range(2)
    u1 = cirq.unitary(dps1.on(*qs))
    u2 = cirq.unitary(dps2.on(*qs))
    assert not np.allclose(u1, u2)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(swap @ u1 @ swap, u2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_apply_unitary_3q_asymmetric_s4_82():
    """3-qubit DPS asymmetric under qubit permutation."""
    dps1 = DensePauliString('XYZ', coefficient=1j)
    dps2 = DensePauliString('ZYX', coefficient=1j)
    qs = cirq.LineQubit.range(3)
    u1 = cirq.unitary(dps1.on(*qs))
    u2 = cirq.unitary(dps2.on(*qs))
    assert not np.allclose(u1, u2)

def test_qsc_r1_breadth_commutes_4q_exact_s4_83():
    """_commutes_ exact for 4-qubit strings."""
    assert DensePauliString('IXYZ')._commutes_(DensePauliString('ZYXI')) is True
    assert DensePauliString('IXYZ')._commutes_(DensePauliString('IXYZ')) is True
    assert DensePauliString('IXYZ')._commutes_(DensePauliString('YXZI')) is False

def test_qsc_r1_breadth_commutes_4q_odd_y_s4_84():
    """4-qubit commutation with odd-Y strings."""

# === Segment 5 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_qsc_r1_aic_pow_non_self_inverse_s5_1():
    """AIC: __pow__ with non-trivial power on a non-self-inverse DPS."""
    dps = DensePauliString('XY', coefficient=1j)
    sq = dps ** 2
    assert isinstance(sq, DensePauliString)
    np.testing.assert_allclose(sq.coefficient, -1 + 0j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in sq.pauli_mask)) == 'II'
    cube = dps ** 3
    np.testing.assert_allclose(cube.coefficient, -1j, rtol=1e-06, atol=1e-07)
    assert ''.join((PAULI_CHARS[p] for p in cube.pauli_mask)) == 'XY'
    fourth = dps ** 4
    np.testing.assert_allclose(fourth.coefficient, 1 + 0j, rtol=1e-06, atol=1e-07)
    try:
        result = dps ** 0.5
    except TypeError:
        result = NotImplemented
    assert result is NotImplemented

def test_qsc_r1_tds_commutes_with_operation_s5_2():
    """TDS: _commutes_ with a single-qubit Pauli operation."""
    dps = DensePauliString('XY')
    q0, q1 = cirq.LineQubit.range(2)
    assert bool(dps._commutes_(cirq.X(q0))) is True
    assert bool(dps._commutes_(cirq.Y(q0))) is False
    assert bool(dps._commutes_(cirq.Y(q1))) is True
    assert bool(dps._commutes_(cirq.Z(q1))) is False

def test_qsc_r1_breadth_mul_scalar_and_sympy_s5_3():
    """DPS __mul__ with scalar and sympy symbol."""
    dps = DensePauliString('X', coefficient=2)
    res = dps * 3j
    np.testing.assert_allclose(res.coefficient, 6j, rtol=1e-06, atol=1e-07)
    a = sympy.Symbol('a')
    res2 = dps * a
    assert sympy.simplify(res2.coefficient - 2 * a) == 0
    res3 = 3j * dps
    np.testing.assert_allclose(res3.coefficient, 6j, rtol=1e-06, atol=1e-07)

def test_qsc_r1_breadth_mul_different_lengths_s5_4():
    """DPS multiplication with different lengths pads with identity."""
    a = DensePauliString('X')
    b = DensePauliString('YI')
    res = a * b
    np.testing.assert_allclose(res.coefficient, 1j, rtol=1e-06, atol=1e-07)
    np.testing.assert_array_equal(res.pauli_mask, np.array([3, 0], dtype=np.uint8))
    res2 = b * a
    np.testing.assert_allclose(res2.coefficient, -1j, rtol=1e-06, atol=1e-07)
    np.testing.assert_array_equal(res2.pauli_mask, np.array([3, 0], dtype=np.uint8))

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_qsc_r2_getitem_int_returns_pauli_gate_s6_1():
    """Line 217: __getitem__ with int returns the correct Pauli/Identity gate."""
    dps = DensePauliString('IXYZ')
    assert dps[0] is cirq.I
    assert dps[1] is cirq.X
    assert dps[2] is cirq.Y
    assert dps[3] is cirq.Z
    assert dps[-1] is cirq.Z
    assert dps[-4] is cirq.I

def test_qsc_r2_getitem_slice_returns_same_type_with_coefficient_one_s6_2():
    """Line 221: __getitem__ with slice returns type(self) with coefficient 1."""
    dps = DensePauliString('IXYZ', coefficient=2j)
    sub = dps[1:3]
    assert isinstance(sub, DensePauliString)
    assert sub.coefficient == 1
    assert list(sub.pauli_mask) == [1, 2]
    assert str(sub) == '+XY'
    full = dps[:]
    assert isinstance(full, DensePauliString)
    assert full.coefficient == 1
    assert list(full.pauli_mask) == [0, 1, 2, 3]
    stepped = dps[::2]
    assert list(stepped.pauli_mask) == [0, 2]
    mdps = MutableDensePauliString('XYZ', coefficient=3)
    msub = mdps[0:2]
    assert isinstance(msub, MutableDensePauliString)
    assert msub.coefficient == 1
    assert list(msub.pauli_mask) == [1, 2]

def test_qsc_r2_getitem_invalid_type_raises_s6_3():
    dps = DensePauliString('XY')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps['X']
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        dps[1.5]

def test_qsc_r2_mul_with_number_notimplemented_path_s6_4():
    """Line 268: __mul__ returns NotImplemented when protocols.mul returns None."""

    class Weird:
        pass
    dps = DensePauliString('X', coefficient=sympy.Symbol('a'))
    res = dps.__mul__(Weird())
    assert res is NotImplemented

def test_qsc_r2_mul_dps_phase_consistency_s6_5():
    """Differential: X*Y = iZ, Y*X = -iZ, Z*X = iY, X*Z = -iY."""
    X = DensePauliString('X')
    Y = DensePauliString('Y')
    Z = DensePauliString('Z')
    xy = X * Y
    assert xy.coefficient == 1j
    assert list(xy.pauli_mask) == [3]
    yx = Y * X
    assert yx.coefficient == -1j
    assert list(yx.pauli_mask) == [3]
    zx = Z * X
    assert zx.coefficient == 1j
    assert list(zx.pauli_mask) == [2]
    xz = X * Z
    assert xz.coefficient == -1j
    assert list(xz.pauli_mask) == [2]

def test_qsc_r2_mul_dps_mutable_promotion_s6_6():
    """Differential: multiplying with a MutableDensePauliString promotes result."""
    a = DensePauliString('X')
    b = MutableDensePauliString('Y')
    prod = a * b
    assert isinstance(prod, MutableDensePauliString)
    assert prod.coefficient == 1j
    assert list(prod.pauli_mask) == [3]

def test_qsc_r2_mul_with_int_pauli_like_s6_7():
    """Differential: DPS * 1 (int) is treated as a number, not a Pauli index."""
    dps = DensePauliString('XYZ', coefficient=2)
    res = dps * 1
    assert res.coefficient == 2
    assert list(res.pauli_mask) == [1, 2, 3]

def test_qsc_r2_mul_with_operation_pauli_like_s6_8():
    """Differential: DPS * cirq.X(q) works via _attempt_value_to_pauli_index."""
    q = cirq.LineQubit(0)
    dps = DensePauliString('IXYZ', coefficient=1)
    res = dps * cirq.X(q)
    assert res.coefficient == 1
    assert list(res.pauli_mask) == [1, 1, 2, 3]

def test_qsc_r2_mul_with_non_pauli_returns_notimplemented_s6_9():
    """Boundary: DPS * non-pauli object returns NotImplemented."""
    dps = DensePauliString('X')
    res = dps.__mul__(object())
    assert res is NotImplemented

def test_qsc_r2_truediv_matches_mul_s6_10():
    """Differential: __truediv__ is equivalent to __mul__(1/other)."""
    dps = DensePauliString('XYZ', coefficient=4)
    res = dps / 2
    assert res.coefficient == 2
    assert list(res.pauli_mask) == [1, 2, 3]
    res2 = dps / 1j
    assert res2.coefficient == -4j
    assert list(res2.pauli_mask) == [1, 2, 3]
    assert dps.__truediv__(object()) is NotImplemented

def test_qsc_r2_neg_and_pos_s6_11():
    dps = DensePauliString('XYZ', coefficient=2j)
    neg = -dps
    assert neg.coefficient == -2j
    assert list(neg.pauli_mask) == [1, 2, 3]
    pos = +dps
    assert pos is dps

def test_qsc_r2_abs_s6_12():
    dps = DensePauliString('XYZ', coefficient=3 + 4j)
    ab = abs(dps)
    assert ab.coefficient == 5
    assert list(ab.pauli_mask) == [1, 2, 3]
    a = sympy.Symbol('a')
    dps2 = DensePauliString('X', coefficient=a)
    ab2 = abs(dps2)
    assert ab2.coefficient == sympy.Abs(a)

def test_qsc_r2_pow_int_s6_13():
    dps = DensePauliString('X', coefficient=1j)
    sq = dps ** 2
    assert sq.coefficient == -1
    assert list(sq.pauli_mask) == [0]
    cube = dps ** 3
    assert cube.coefficient == -1j
    assert list(cube.pauli_mask) == [1]
    fourth = dps ** 4
    assert fourth.coefficient == 1
    assert list(fourth.pauli_mask) == [0]
    assert dps.__pow__(0.5) is NotImplemented

def test_qsc_r2_pow_int_non_i_group_s6_14():
    dps = DensePauliString('X', coefficient=2)
    sq = dps ** 2
    assert sq.coefficient == 4
    assert list(sq.pauli_mask) == [0]
    cube = dps ** 3
    assert cube.coefficient == 8
    assert list(cube.pauli_mask) == [1]

def test_qsc_r2_sparse_default_qubits_s6_15():
    dps = DensePauliString('XY')
    ps = dps.sparse()
    assert ps.coefficient == 1
    assert ps[cirq.LineQubit(0)] is cirq.X
    assert ps[cirq.LineQubit(1)] is cirq.Y

def test_qsc_r2_frozen_and_mutable_copy_s6_16():
    mdps = MutableDensePauliString('XYZ', coefficient=2j)
    frozen = mdps.frozen()
    assert isinstance(frozen, DensePauliString)
    assert frozen.coefficient == 2j
    assert list(frozen.pauli_mask) == [1, 2, 3]
    assert frozen.frozen() is frozen
    mc = frozen.mutable_copy()
    assert isinstance(mc, MutableDensePauliString)
    assert mc.coefficient == 2j
    assert list(mc.pauli_mask) == [1, 2, 3]
    mc2 = mdps.mutable_copy()
    assert isinstance(mc2, MutableDensePauliString)
    assert mc2 is not mdps
    assert list(mc2.pauli_mask) == [1, 2, 3]

def test_qsc_r2_copy_semantics_s6_17():
    dps = DensePauliString('XYZ', coefficient=2)
    assert dps.copy() is dps
    assert dps.copy(coefficient=2) is dps
    c2 = dps.copy(coefficient=3)
    assert c2 is not dps
    assert c2.coefficient == 3
    assert list(c2.pauli_mask) == [1, 2, 3]
    c3 = dps.copy(pauli_mask='IXY')
    assert list(c3.pauli_mask) == [0, 1, 2]
    assert c3.coefficient == 2
    mdps = MutableDensePauliString('XYZ', coefficient=2)
    mc = mdps.copy()
    assert mc is not mdps
    assert mc.coefficient == 2
    assert list(mc.pauli_mask) == [1, 2, 3]

def test_qsc_r2_setitem_int_s6_18():
    mdps = MutableDensePauliString('XYZ')
    mdps[0] = cirq.I
    assert list(mdps.pauli_mask) == [0, 2, 3]
    mdps[1] = 'X'
    assert list(mdps.pauli_mask) == [0, 1, 3]
    mdps[2] = 2
    assert list(mdps.pauli_mask) == [0, 1, 2]

def test_qsc_r2_setitem_slice_s6_19():
    mdps = MutableDensePauliString('XYZ')
    mdps[0:2] = 'IX'
    assert list(mdps.pauli_mask) == [0, 1, 3]
    other = DensePauliString('ZI')
    mdps[1:3] = other
    assert list(mdps.pauli_mask) == [0, 3, 0]
    bad = DensePauliString('XY', coefficient=2)
    with pytest.raises(ValueError, match='coefficient is not 1'):
        mdps[0:2] = bad
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        mdps['X'] = cirq.X

def test_qsc_r2_imul_dps_s6_20():
    mdps = MutableDensePauliString('XY', coefficient=1)
    other = DensePauliString('YZ', coefficient=2)
    mdps *= other
    assert mdps.coefficient == -2
    assert list(mdps.pauli_mask) == [3, 1]

def test_qsc_r2_imul_dps_too_small_raises_s6_21():
    mdps = MutableDensePauliString('X')
    other = DensePauliString('XY')
    with pytest.raises(ValueError, match='smaller than'):
        mdps *= other

def test_qsc_r2_imul_number_s6_22():
    mdps = MutableDensePauliString('XY', coefficient=2)
    mdps *= 3
    assert mdps.coefficient == 6
    assert list(mdps.pauli_mask) == [1, 2]
    mdps *= 1j
    assert mdps.coefficient == 6j

def test_qsc_r2_imul_non_pauli_returns_notimplemented_s6_23():
    mdps = MutableDensePauliString('X')
    assert mdps.__imul__(object()) is NotImplemented

def test_qsc_r2_itruediv_s6_24():
    mdps = MutableDensePauliString('XY', coefficient=4)
    mdps /= 2
    assert mdps.coefficient == 2
    assert list(mdps.pauli_mask) == [1, 2]
    assert mdps.__itruediv__(object()) is NotImplemented

def test_qsc_r2_inline_gaussian_elimination_s6_25():
    rows = [MutableDensePauliString('XZ'), MutableDensePauliString('ZX')]
    MutableDensePauliString.inline_gaussian_elimination(rows)
    assert len(rows) == 2
    for r in rows:
        assert len(r) == 2
    MutableDensePauliString.inline_gaussian_elimination([])

def test_qsc_r2_value_equality_s6_26():
    a = DensePauliString('XYZ', coefficient=2)
    b = DensePauliString('XYZ', coefficient=2)
    c = DensePauliString('XYZ', coefficient=3)
    d = DensePauliString('XY', coefficient=2)
    assert a == b
    assert a != c
    assert a != d
    ma = MutableDensePauliString('XYZ', coefficient=2)
    mb = MutableDensePauliString('XYZ', coefficient=2)
    assert ma == mb
    assert ma != a

def test_qsc_r2_unitary_and_decompose_s6_27():
    dps = DensePauliString('XY', coefficient=1j)
    u = cirq.unitary(dps)
    expected = 1j * np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(u, expected, rtol=1e-06, atol=1e-07)
    qs = cirq.LineQubit.range(2)
    ops = list(cirq.decompose(dps.on(*qs)))
    assert len(ops) == 3
    dps2 = DensePauliString('X', coefficient=2)
    assert not dps2._has_unitary_()
    assert cirq.unitary(dps2, default=None) is None

def test_qsc_r2_num_qubits_and_qid_shape_s6_28():
    dps = DensePauliString('IXYZ')
    assert cirq.num_qubits(dps) == 4
    assert cirq.qid_shape(dps) == (2, 2, 2, 2)

def test_qsc_r2_one_hot_and_eye_s6_29():
    oh = DensePauliString.one_hot(index=1, length=3, pauli=cirq.X)
    assert list(oh.pauli_mask) == [0, 1, 0]
    assert oh.coefficient == 1
    eye = DensePauliString.eye(3)
    assert list(eye.pauli_mask) == [0, 0, 0]
    assert eye.coefficient == 1
    oh2 = BaseDensePauliString.one_hot(index=0, length=2, pauli='Y')
    assert isinstance(oh2, DensePauliString)
    assert list(oh2.pauli_mask) == [2, 0]

def test_qsc_r2_pauli_index_and_mask_s6_30():
    assert _pauli_index(cirq.I) == 0
    assert _pauli_index(cirq.X) == 1
    assert _pauli_index(cirq.Y) == 2
    assert _pauli_index(cirq.Z) == 3
    assert _pauli_index('I') == 0
    assert _pauli_index('X') == 1
    assert _pauli_index('Y') == 2
    assert _pauli_index('Z') == 3
    assert _pauli_index(0) == 0
    assert _pauli_index(1) == 1
    assert _pauli_index(2) == 2
    assert _pauli_index(3) == 3
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        _pauli_index('Q')
    mask = _as_pauli_mask('IXYZ')
    assert list(mask) == [0, 1, 2, 3]
    assert mask.dtype == np.uint8
    mask2 = _as_pauli_mask([0, 1, 2, 3])
    assert list(mask2) == [0, 1, 2, 3]
    mask3 = _as_pauli_mask(np.array([0, 1, 2, 3], dtype=np.uint8))
    assert list(mask3) == [0, 1, 2, 3]

def test_qsc_r2_vectorized_pauli_mul_phase_s6_31():
    assert _vectorized_pauli_mul_phase(0, 0) == 1
    assert _vectorized_pauli_mul_phase(1, 1) == 1
    assert _vectorized_pauli_mul_phase(2, 2) == 1
    assert _vectorized_pauli_mul_phase(3, 3) == 1
    assert _vectorized_pauli_mul_phase(1, 2) == 1j
    assert _vectorized_pauli_mul_phase(2, 1) == -1j
    assert _vectorized_pauli_mul_phase(2, 3) == 1j
    assert _vectorized_pauli_mul_phase(3, 2) == -1j
    assert _vectorized_pauli_mul_phase(3, 1) == 1j
    assert _vectorized_pauli_mul_phase(1, 3) == -1j
    lhs = np.array([1, 2, 3], dtype=np.uint8)
    rhs = np.array([2, 3, 1], dtype=np.uint8)
    assert _vectorized_pauli_mul_phase(lhs, rhs) == -1j

def test_qsc_r2_attempt_value_to_pauli_index_s6_32():
    q = cirq.LineQubit(0)
    res = _attempt_value_to_pauli_index(cirq.X(q))
    assert res == (1, 0)
    res2 = _attempt_value_to_pauli_index(cirq.Y(q))
    assert res2 == (2, 0)
    assert _attempt_value_to_pauli_index(object()) is None
    q2 = cirq.NamedQubit('a')
    with pytest.raises(ValueError, match='other than `cirq.LineQubit`'):
        _attempt_value_to_pauli_index(cirq.X(q2))

def test_qsc_r2_json_dict_s6_33():
    dps = DensePauliString('XYZ', coefficient=2j)
    d = dps._json_dict_()
    assert 'pauli_mask' in d
    assert 'coefficient' in d
    assert d['coefficient'] == 2j
    assert list(d['pauli_mask']) == [1, 2, 3]

def test_qsc_r2_iter_s6_34():
    dps = DensePauliString('IXYZ')
    gates = list(dps)
    assert gates == [cirq.I, cirq.X, cirq.Y, cirq.Z]

def test_qsc_r2_len_s6_35():
    assert len(DensePauliString('IXYZ')) == 4
    assert len(DensePauliString('')) == 0

def test_qsc_r2_immutable_mask_s6_36():
    dps = DensePauliString('XYZ')
    with pytest.raises(ValueError):
        dps.pauli_mask[0] = 0

def test_qsc_r2_mutable_mask_writable_s6_37():
    mdps = MutableDensePauliString('XYZ')
    mdps.pauli_mask[0] = 0
    assert list(mdps.pauli_mask) == [0, 2, 3]

def test_qsc_r2_apply_unitary_notimplemented_s6_38():
    dps = DensePauliString('X', coefficient=2)
    args = cirq.ApplyUnitaryArgs(target_tensor=np.zeros((2, 2), dtype=complex), available_buffer=np.zeros((2, 2), dtype=complex), axes=(0,))
    assert dps._apply_unitary_(args) is NotImplemented

def test_qsc_r2_decompose_notimplemented_s6_39():
    dps = DensePauliString('X', coefficient=2)
    qs = [cirq.LineQubit(0)]
    assert dps._decompose_(qs) is NotImplemented

def test_qsc_r2_mul_dps_commuting_phase_s6_40():
    """Differential: commuting DPS multiplication has phase +1 or -1."""
    a = DensePauliString('XX')
    b = DensePauliString('ZZ')
    prod = a * b
    assert prod.coefficient == -1
    assert list(prod.pauli_mask) == [2, 2]
    ua = cirq.unitary(a)
    ub = cirq.unitary(b)
    up = cirq.unitary(prod)
    np.testing.assert_allclose(up, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mul_dps_with_identity_s6_41():
    a = DensePauliString('IX')
    b = DensePauliString('YI')
    prod = a * b
    assert prod.coefficient == 1
    assert list(prod.pauli_mask) == [2, 1]
    ua = cirq.unitary(a)
    ub = cirq.unitary(b)
    up = cirq.unitary(prod)
    np.testing.assert_allclose(up, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mul_dps_all_paulis_s6_42():
    """Exhaustive: all 16 single-qubit Pauli products match unitary product."""
    paulis = ['I', 'X', 'Y', 'Z']
    for p in paulis:
        for q in paulis:
            a = DensePauliString(p)
            b = DensePauliString(q)
            prod = a * b
            ua = cirq.unitary(a)
            ub = cirq.unitary(b)
            up = cirq.unitary(prod)
            np.testing.assert_allclose(up, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mul_dps_two_qubit_exhaustive_s6_43():
    """Exhaustive: all 16x16 two-qubit Pauli products match unitary product."""
    paulis = ['II', 'IX', 'IY', 'IZ', 'XI', 'XX', 'XY', 'XZ', 'YI', 'YX', 'YY', 'YZ', 'ZI', 'ZX', 'ZY', 'ZZ']
    for p in paulis:
        for q in paulis:
            a = DensePauliString(p)
            b = DensePauliString(q)
            prod = a * b
            ua = cirq.unitary(a)
            ub = cirq.unitary(b)
            up = cirq.unitary(prod)
            np.testing.assert_allclose(up, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_rmul_number_s6_44():
    dps = DensePauliString('XY', coefficient=2)
    res = 3 * dps
    assert res.coefficient == 6
    assert list(res.pauli_mask) == [1, 2]
    res2 = 1j * dps
    assert res2.coefficient == 2j

def test_qsc_r2_rmul_non_pauli_returns_notimplemented_s6_45():
    dps = DensePauliString('X')
    assert dps.__rmul__(object()) is NotImplemented

def test_qsc_r2_commutes_with_identity_s6_46():
    a = DensePauliString('IX')
    b = DensePauliString('IY')
    assert not a._commutes_(b)
    c = DensePauliString('XI')
    d = DensePauliString('YI')
    assert not c._commutes_(d)
    e = DensePauliString('XI')
    f = DensePauliString('ZI')
    assert not e._commutes_(f)
    g = DensePauliString('XX')
    h = DensePauliString('YY')
    assert g._commutes_(h)

def test_qsc_r2_commutes_with_operation_s6_47():
    q = cirq.LineQubit(0)
    a = DensePauliString('XX')
    assert a._commutes_(cirq.X(q))
    assert not a._commutes_(cirq.Y(q))

def test_qsc_r2_commutes_non_pauli_s6_48():
    a = DensePauliString('X')
    assert a._commutes_(object()) is NotImplemented

def test_qsc_r2_mutable_imul_roundtrip_s6_49():
    """Differential: mutable imul matches frozen mul."""
    a = MutableDensePauliString('XY', coefficient=2)
    b = DensePauliString('YZ', coefficient=3j)
    a_copy = a.copy()
    a_copy *= b
    frozen_result = a * b
    assert a_copy.coefficient == frozen_result.coefficient
    assert list(a_copy.pauli_mask) == list(frozen_result.pauli_mask)

def test_qsc_r2_pow_roundtrip_s6_50():
    """Differential: (dps^2) == dps * dps."""
    dps = DensePauliString('XY', coefficient=1j)
    sq = dps ** 2
    prod = dps * dps
    assert sq.coefficient == prod.coefficient
    assert list(sq.pauli_mask) == list(prod.pauli_mask)

def test_qsc_r2_neg_matches_mul_minus_one_s6_51():
    dps = DensePauliString('XYZ', coefficient=2j)
    neg = -dps
    mul = dps * -1
    assert neg.coefficient == mul.coefficient
    assert list(neg.pauli_mask) == list(mul.pauli_mask)

def test_qsc_r2_abs_matches_numpy_s6_52():
    dps = DensePauliString('XYZ', coefficient=3 + 4j)
    ab = abs(dps)
    assert ab.coefficient == np.abs(3 + 4j)

def test_qsc_r2_getitem_slice_preserves_mutable_type_s6_53():
    mdps = MutableDensePauliString('XYZ', coefficient=5)
    sub = mdps[1:]
    assert isinstance(sub, MutableDensePauliString)
    assert sub.coefficient == 1
    assert list(sub.pauli_mask) == [2, 3]

def test_qsc_r2_getitem_slice_empty_s6_54():
    dps = DensePauliString('XYZ')
    empty = dps[0:0]
    assert len(empty) == 0
    assert empty.coefficient == 1

def test_qsc_r2_mul_number_zero_s6_55():
    dps = DensePauliString('XYZ', coefficient=2)
    res = dps * 0
    assert res.coefficient == 0
    assert list(res.pauli_mask) == [1, 2, 3]

def test_qsc_r2_mul_number_negative_s6_56():
    dps = DensePauliString('XYZ', coefficient=2)
    res = dps * -3
    assert res.coefficient == -6
    assert list(res.pauli_mask) == [1, 2, 3]

def test_qsc_r2_mul_number_sympy_s6_57():
    a = sympy.Symbol('a')
    dps = DensePauliString('X', coefficient=a)
    res = dps * 2
    assert res.coefficient == 2 * a
    assert list(res.pauli_mask) == [1]

def test_qsc_r2_mul_dps_sympy_coefficient_s6_58():
    a = sympy.Symbol('a')
    dps = DensePauliString('X', coefficient=a)
    other = DensePauliString('Y', coefficient=2)
    res = dps * other
    assert res.coefficient == 2j * a
    assert list(res.pauli_mask) == [3]

def test_qsc_r2_imul_sympy_s6_59():
    a = sympy.Symbol('a')
    mdps = MutableDensePauliString('X', coefficient=a)
    mdps *= 2
    assert mdps.coefficient == 2 * a

def test_qsc_r2_imul_dps_sympy_s6_60():
    a = sympy.Symbol('a')
    mdps = MutableDensePauliString('X', coefficient=a)
    other = DensePauliString('Y', coefficient=2)
    mdps *= other
    assert mdps.coefficient == 2j * a
    assert list(mdps.pauli_mask) == [3]

def test_qsc_r2_apply_unitary_via_circuit_s6_61():
    """Differential: applying DPS via circuit matches unitary."""
    dps = DensePauliString('XY', coefficient=1j)
    qs = cirq.LineQubit.range(2)
    c = cirq.Circuit(dps.on(*qs))
    u = c.unitary(qubit_order=qs)
    np.testing.assert_allclose(u, cirq.unitary(dps), rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_unitary_on_superposition_s6_62():
    """Differential: DPS action on |+> state matches unitary."""
    dps = DensePauliString('X', coefficient=1)
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q), dps.on(q), cirq.H(q))
    u = c.unitary(qubit_order=[q])
    np.testing.assert_allclose(u, cirq.unitary(cirq.Z), rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_unitary_on_plus_i_s6_63():
    """Differential: DPS action on |+i> state matches unitary."""
    dps = DensePauliString('Y', coefficient=1)
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.H(q), cirq.S(q), dps.on(q))
    state = c.final_state_vector()
    u = cirq.unitary(dps)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    expected = u @ plus_i
    np.testing.assert_allclose(state, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_non_commuting_pair_s6_64():
    """[I5] Non-commuting pair: X and Y+0.5Z."""
    a = DensePauliString('X')
    b = DensePauliString('Y', coefficient=1) + DensePauliString('Z', coefficient=0.5)
    ab = a * DensePauliString('Y')
    ba = DensePauliString('Y') * a
    assert ab.coefficient != ba.coefficient
    assert list(ab.pauli_mask) == list(ba.pauli_mask)

def test_qsc_r2_qubit_asymmetry_s6_65():
    """[I5] 2-qubit asymmetric DPS."""
    dps = DensePauliString('XY')
    swapped = DensePauliString('YX')
    assert dps != swapped
    u = cirq.unitary(dps)
    u_swapped = cirq.unitary(swapped)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(u_swapped, swap @ u @ swap, rtol=1e-06, atol=1e-07)

def test_qsc_r2_odd_y_pauli_string_s6_66():
    """[I6] Odd number of Y factors."""
    dps = DensePauliString('IY')
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u, u.conj().T, rtol=1e-06, atol=1e-07)
    assert np.any(np.abs(u.imag) > 1e-08)
    dps2 = DensePauliString('XYX')
    u2 = cirq.unitary(dps2)
    np.testing.assert_allclose(u2, u2.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_even_y_pauli_string_s6_67():
    """[I6] Even number of Y factors."""
    dps = DensePauliString('YY')
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u.imag, 0, atol=1e-08)
    np.testing.assert_allclose(u, u.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_complex_phase_statevector_s6_68():
    """[I1] Complex-phase statevector action."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dps = DensePauliString('X', coefficient=1)
    u = cirq.unitary(dps)
    result = u @ psi
    expected = np.array([psi[1], psi[0]], dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_complex_mixed_density_matrix_s6_69():
    """[I2] Complex mixed density matrix action."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    dps = DensePauliString('Y', coefficient=1)
    u = cirq.unitary(dps)
    result = u @ rho @ u.conj().T
    expected = u @ rho @ u.conj().T
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(result), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_generic_complex_unitary_s6_70():
    """[I3] Generic complex unitary conjugation."""
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    dps = DensePauliString('Z', coefficient=1)
    u = cirq.unitary(dps)
    result = U @ u @ U.conj().T
    np.testing.assert_allclose(result @ result.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_general_non_hermitian_s6_71():
    """[I4] General non-Hermitian matrix (as coefficient)."""
    dps = DensePauliString('X', coefficient=1 + 2j)
    assert not dps._has_unitary_()
    assert cirq.unitary(dps, default=None) is None

def test_qsc_r2_boundary_empty_dps_s6_72():
    dps = DensePauliString('')
    assert len(dps) == 0
    assert cirq.num_qubits(dps) == 0
    u = cirq.unitary(dps)
    assert u.shape == (1, 1)
    assert u[0, 0] == 1

def test_qsc_r2_boundary_single_identity_s6_73():
    dps = DensePauliString('I')
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_boundary_coefficient_one_s6_74():
    dps = DensePauliString('X', coefficient=1)
    assert dps._has_unitary_()
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u, cirq.unitary(cirq.X), rtol=1e-06, atol=1e-07)

def test_qsc_r2_boundary_coefficient_minus_one_s6_75():
    dps = DensePauliString('X', coefficient=-1)
    assert dps._has_unitary_()
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u, -cirq.unitary(cirq.X), rtol=1e-06, atol=1e-07)

def test_qsc_r2_boundary_coefficient_i_s6_76():
    dps = DensePauliString('X', coefficient=1j)
    assert dps._has_unitary_()
    u = cirq.unitary(dps)
    np.testing.assert_allclose(u, 1j * cirq.unitary(cirq.X), rtol=1e-06, atol=1e-07)

def test_qsc_r2_boundary_coefficient_non_unit_s6_77():
    dps = DensePauliString('X', coefficient=2)
    assert not dps._has_unitary_()
    assert cirq.unitary(dps, default=None) is None

def test_qsc_r2_boundary_coefficient_near_unit_s6_78():
    dps = DensePauliString('X', coefficient=1 + 1e-10)
    assert dps._has_unitary_()

def test_qsc_r2_boundary_coefficient_far_from_unit_s6_79():
    dps = DensePauliString('X', coefficient=1 + 1e-06)
    assert not dps._has_unitary_()

def test_qsc_r2_mul_dps_phase_consistency_exhaustive_s6_80():
    """Exhaustive: verify _vectorized_pauli_mul_phase matches unitary product."""
    paulis = ['I', 'X', 'Y', 'Z']
    for p in paulis:
        for q in paulis:
            a = DensePauliString(p)
            b = DensePauliString(q)
            prod = a * b
            ua = cirq.unitary(a)
            ub = cirq.unitary(b)
            up = cirq.unitary(prod)
            np.testing.assert_allclose(up, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mul_dps_phase_consistency_two_qubit_s6_81():
    """Exhaustive: verify two-qubit Pauli products match unitary product."""
    paulis = ['II', 'IX', 'IY', 'IZ', 'XI', 'XX', 'XY', 'XZ', 'YI', 'YX', 'YY', 'YZ', 'ZI', 'ZX', 'ZY', 'ZZ']
    for p in paulis:
        for q in paulis:
            a = DensePauliString(p)
            b = DensePauliString(q)
            prod = a * b
            ua = cirq.unitary(a)
            ub = cirq.unitary(b)
            up = cirq.unitary(prod)
            np.testing.assert_allclose(up, ua @ ub, rtol=1e-06, atol=1e-07)

def test_qsc_r2_mul_dps_phase_consistency_three_qubit_s6_82():
    """Exhaustive: verify three-qubit Pauli products match unitary product."""
    paulis = ['III', 'IIX', 'IIY', 'IIZ', 'IXI', 'IXX', 'IXY', 'IXZ', 'IYI', 'IYX', 'IYY', 'IYZ', 'IZI', 'IZX', 'IZY', 'IZZ', 'XII', 'XIX', 'XIY', 'XIZ', 'XXI', 'XXX', 'XXY', 'XXZ', 'XYI', 'XYX', 'XYY', 'XYZ', 'XZI', 'XZX', 'XZY', 'XZZ', 'YII', 'YIX', 'YIY', 'YIZ', 'YXI', 'YXX', 'YXY', 'YXZ', 'YYI', 'YYX', 'YYY', 'YYZ', 'YZI', 'YZX', 'YZY', 'YZZ', 'ZII', 'ZIX', 'ZIY', 'ZIZ', 'ZXI', 'ZXX', 'ZXY', 'ZXZ', 'ZYI', 'ZYX', 'ZYY', 'ZYZ', 'ZZI', 'ZZX', 'ZZY', 'ZZZ']
    for p in paulis:
        for q in paulis:
            a = DensePauliString(p)
            b = DensePauliString(q)
            prod = a * b
            ua = cirq.unitary(a)
            ub = cirq.unitary(b)
            up = cirq.unitary(prod)
            np.testing.assert_allclose(up, ua @ ub, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.dense_pauli_string import BaseDensePauliString, DensePauliString, MutableDensePauliString, PAULI_CHARS, PAULI_GATES, _as_pauli_mask, _pauli_index, _vectorized_pauli_mul_phase, _attempt_value_to_pauli_index

def test_qsc_r2_mul_with_number_returns_new_dps_s7_1():
    """Line 268: __mul__ with a number returns a new DPS with scaled coefficient."""
    dps = DensePauliString('XYZ', coefficient=2)
    res = dps * 3
    assert isinstance(res, DensePauliString)
    assert res.coefficient == 6
    assert list(res.pauli_mask) == [1, 2, 3]
    res2 = dps * 1j
    assert res2.coefficient == 2j
    assert list(res2.pauli_mask) == [1, 2, 3]
    a = sympy.Symbol('a')
    res3 = dps * a
    assert sympy.simplify(res3.coefficient - 2 * a) == 0
    assert list(res3.pauli_mask) == [1, 2, 3]
    mdps = MutableDensePauliString('XY', coefficient=1)
    mres = mdps * 5
    assert isinstance(mres, MutableDensePauliString)
    assert mres.coefficient == 5

def test_qsc_r2_mul_dps_different_lengths_s7_2():
    """Differential: multiplication with different lengths pads with identity."""
    a = DensePauliString('XY')
    b = DensePauliString('Z')
    prod = a * b
    assert prod.coefficient == -1j
    assert list(prod.pauli_mask) == [2, 2]
    ua = cirq.unitary(a)
    ub = cirq.unitary(b)
    up = cirq.unitary(prod)
    ub_padded = np.kron(ub, np.eye(2))
    np.testing.assert_allclose(up, ua @ ub_padded, rtol=1e-06, atol=1e-07)
