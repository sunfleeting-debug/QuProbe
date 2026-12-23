# === Segment 0 ===
import numpy as np
import pytest
import cirq

def test_inline_gaussian_elimination_empty_s0_1():
    rows = []
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows == []

def test_inline_gaussian_elimination_single_row_s0_2():
    row = cirq.MutableDensePauliString('X')
    rows = [row]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert len(rows) == 1
    assert rows[0] == cirq.MutableDensePauliString('X')

def test_inline_gaussian_elimination_identity_row_s0_3():
    row = cirq.MutableDensePauliString('I')
    rows = [row]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert len(rows) == 1
    assert rows[0] == cirq.MutableDensePauliString('I')

def test_inline_gaussian_elimination_eliminates_other_rows_s0_4():
    r0 = cirq.MutableDensePauliString('XI')
    r1 = cirq.MutableDensePauliString('XI')
    rows = [r0, r1]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    masks = sorted((tuple(r.pauli_mask.tolist()) for r in rows))
    assert masks == [(0, 0), (1, 0)]

def test_inline_gaussian_elimination_swaps_rows_s0_5():
    r0 = cirq.MutableDensePauliString('IX')
    r1 = cirq.MutableDensePauliString('XI')
    rows = [r0, r1]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask[0] == cirq.DensePauliString.X_VAL
    assert rows[1].pauli_mask[0] == cirq.DensePauliString.I_VAL

def test_inline_gaussian_elimination_z_pivot_s0_6():
    r0 = cirq.MutableDensePauliString('ZI')
    r1 = cirq.MutableDensePauliString('ZI')
    rows = [r0, r1]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    masks = sorted((tuple(r.pauli_mask.tolist()) for r in rows))
    assert masks == [(0, 0), (3, 0)]

def test_inline_gaussian_elimination_y_pivot_s0_7():
    r0 = cirq.MutableDensePauliString('YI')
    r1 = cirq.MutableDensePauliString('YI')
    rows = [r0, r1]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    masks = sorted((tuple(r.pauli_mask.tolist()) for r in rows))
    assert masks == [(0, 0), (2, 0)]

def test_inline_gaussian_elimination_multi_column_s0_8():
    r0 = cirq.MutableDensePauliString('XX')
    r1 = cirq.MutableDensePauliString('XI')
    r2 = cirq.MutableDensePauliString('IX')
    rows = [r0, r1, r2]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    col0_non_identity = sum((1 for r in rows if r.pauli_mask[0] != 0))
    assert col0_non_identity <= 1

def test_inline_gaussian_elimination_identity_then_pivot_s0_9():
    r0 = cirq.MutableDensePauliString('I')
    r1 = cirq.MutableDensePauliString('X')
    rows = [r0, r1]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[0].pauli_mask[0] == cirq.DensePauliString.X_VAL
    assert rows[1].pauli_mask[0] == cirq.DensePauliString.I_VAL

def test_inline_gaussian_elimination_no_pivot_continue_s0_10():
    r0 = cirq.MutableDensePauliString('II')
    r1 = cirq.MutableDensePauliString('II')
    rows = [r0, r1]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert all((r.pauli_mask[0] == 0 for r in rows))

# === Segment 1 ===
import numpy as np
import sympy
import cirq

def test_mul_with_number_and_sympy_s1_1():
    dps = cirq.DensePauliString('XY', coefficient=2)
    result = dps * 3
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == 6
    assert np.array_equal(result.pauli_mask, dps.pauli_mask)
    a = sympy.Symbol('a')
    result2 = dps * a
    assert isinstance(result2, cirq.DensePauliString)
    assert sympy.simplify(result2.coefficient - 2 * a) == 0
    assert np.array_equal(result2.pauli_mask, dps.pauli_mask)

def test_mul_with_number_returns_notimplemented_s1_2(monkeypatch):
    dps = cirq.DensePauliString('XY', coefficient=2)
    monkeypatch.setattr(cirq.protocols, 'mul', lambda *args, **kwargs: None)
    result = dps.__mul__(3)
    assert result is NotImplemented

def test_mul_with_dense_pauli_string_s1_3():
    a = cirq.DensePauliString('XY', coefficient=2)
    b = cirq.DensePauliString('ZX', coefficient=3)
    result = a * b
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == -6
    assert np.array_equal(result.pauli_mask, np.array([2, 3], dtype=np.uint8))

def test_mul_with_mutable_dense_pauli_string_s1_4():
    a = cirq.DensePauliString('XY', coefficient=2)
    b = cirq.MutableDensePauliString('ZX', coefficient=3)
    result = a * b
    assert isinstance(result, cirq.MutableDensePauliString)
    assert result.coefficient == -6
    assert np.array_equal(result.pauli_mask, np.array([2, 3], dtype=np.uint8))

def test_mul_with_different_lengths_s1_5():
    a = cirq.DensePauliString('XY', coefficient=2)
    b = cirq.DensePauliString('ZXI', coefficient=3)
    result = a * b
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == -6
    assert np.array_equal(result.pauli_mask, np.array([2, 3, 0], dtype=np.uint8))

def test_mul_with_pauli_string_operation_s1_6():
    a = cirq.DensePauliString('XY', coefficient=2)
    b = cirq.PauliString({cirq.LineQubit(0): cirq.Z, cirq.LineQubit(1): cirq.X}, coefficient=3)
    result = a * b
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == -2
    assert np.array_equal(result.pauli_mask, np.array([2, 3], dtype=np.uint8))

def test_mul_with_non_dps_returns_notimplemented_s1_7():
    a = cirq.DensePauliString('XY', coefficient=2)
    result = a.__mul__('not a dps')
    assert result is NotImplemented

# === Segment 2 ===
import numbers
import numpy as np
import pytest
import sympy
import cirq

def test_imul_with_number_and_sympy_s2_1():
    dps = cirq.MutableDensePauliString('XY')
    result = dps.__imul__(2)
    assert result is dps
    assert dps.coefficient == 2
    assert str(dps) == '(2+0j)*XY (mutable)'
    t = sympy.Symbol('t')
    dps2 = cirq.MutableDensePauliString('XY')
    result2 = dps2.__imul__(t)
    assert result2 is dps2
    assert dps2.coefficient == t
    dps3 = cirq.MutableDensePauliString('XY', coefficient=t)
    result3 = dps3.__imul__(3)
    assert result3 is dps3
    assert dps3.coefficient == 3 * t
    dps4 = cirq.MutableDensePauliString('XY', coefficient=1j)
    result4 = dps4.__imul__(1j)
    assert result4 is dps4
    assert dps4.coefficient == -1

def test_imul_with_number_returns_notimplemented_s2_2():

    class WeirdNumber(numbers.Number):

        def __mul__(self, other):
            return NotImplemented

        def __rmul__(self, other):
            return NotImplemented
    dps = cirq.MutableDensePauliString('XY')
    weird = WeirdNumber()
    result = dps.__imul__(weird)
    assert result is NotImplemented
    assert dps.coefficient == 1

def test_imul_with_larger_dps_raises_s2_3():
    dps = cirq.MutableDensePauliString('XY')
    other = cirq.DensePauliString('XYZ')
    with pytest.raises(ValueError, match='smaller than'):
        dps.__imul__(other)

def test_imul_with_dps_s2_4():
    dps = cirq.MutableDensePauliString('XY')
    other = cirq.DensePauliString('XZ')
    result = dps.__imul__(other)
    assert result is dps
    assert str(dps) == '1j*IX (mutable)'

def test_imul_with_invalid_returns_notimplemented_s2_5():
    dps = cirq.MutableDensePauliString('XY')
    result = dps.__imul__('not a dps')
    assert result is NotImplemented
    assert str(dps) == '+XY (mutable)'

# === Segment 3 ===
import numpy as np
import pytest
import cirq

def test_setitem_int_s3_1():
    m = cirq.MutableDensePauliString('IIII')
    result = m.__setitem__(0, 'X')
    assert result is m
    assert m.pauli_mask[0] == cirq.DensePauliString.X_VAL
    assert str(m) == '+XIII (mutable)'
    m[1] = cirq.Y
    assert m.pauli_mask[1] == cirq.DensePauliString.Y_VAL
    m[2] = 3
    assert m.pauli_mask[2] == cirq.DensePauliString.Z_VAL
    m[3] = 'i'
    assert m.pauli_mask[3] == cirq.DensePauliString.I_VAL

def test_setitem_slice_from_dps_s3_2():
    m = cirq.MutableDensePauliString('IIII')
    dps = cirq.DensePauliString('XY')
    result = m.__setitem__(slice(0, 2), dps)
    assert result is m
    assert m.pauli_mask[0] == cirq.DensePauliString.X_VAL
    assert m.pauli_mask[1] == cirq.DensePauliString.Y_VAL
    assert m.pauli_mask[2] == cirq.DensePauliString.I_VAL
    assert m.pauli_mask[3] == cirq.DensePauliString.I_VAL

def test_setitem_slice_from_dps_with_nonunit_coefficient_raises_s3_3():
    m = cirq.MutableDensePauliString('IIII')
    dps = cirq.DensePauliString('XY', coefficient=2)
    with pytest.raises(ValueError, match='coefficient is not 1'):
        m[0:2] = dps
    assert np.array_equal(m.pauli_mask, np.array([0, 0, 0, 0], dtype=np.uint8))

def test_setitem_slice_from_iterable_s3_4():
    m = cirq.MutableDensePauliString('IIII')
    result = m.__setitem__(slice(1, 3), ['Z', 'X'])
    assert result is m
    assert m.pauli_mask[0] == cirq.DensePauliString.I_VAL
    assert m.pauli_mask[1] == cirq.DensePauliString.Z_VAL
    assert m.pauli_mask[2] == cirq.DensePauliString.X_VAL
    assert m.pauli_mask[3] == cirq.DensePauliString.I_VAL

def test_setitem_slice_from_numpy_array_s3_5():
    m = cirq.MutableDensePauliString('IIII')
    arr = np.array([1, 2], dtype=np.uint8)
    result = m.__setitem__(slice(2, 4), arr)
    assert result is m
    assert m.pauli_mask[2] == cirq.DensePauliString.X_VAL
    assert m.pauli_mask[3] == cirq.DensePauliString.Y_VAL

def test_setitem_invalid_key_type_raises_s3_6():
    m = cirq.MutableDensePauliString('IIII')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        m['not a key'] = 'X'
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        m[1.5] = 'X'
    assert np.array_equal(m.pauli_mask, np.array([0, 0, 0, 0], dtype=np.uint8))

# === Segment 4 ===
import numbers
import sympy
import cirq

def test_str_negative_coefficient_s4_1():
    dps = cirq.DensePauliString('XY', coefficient=-1)
    assert str(dps) == '-XY'

def test_str_complex_coefficient_s4_2():
    dps = cirq.DensePauliString('XY', coefficient=1j)
    assert str(dps) == '1j*XY'

def test_str_symbol_coefficient_s4_3():
    s = sympy.Symbol('a')
    dps = cirq.DensePauliString('XY', coefficient=s)
    assert str(dps) == 'a*XY'

def test_str_non_complex_coefficient_s4_4():

    class WeirdCoef:

        def __str__(self):
            return 'weird'

        def __complex__(self):
            return 1 + 0j
    dps = cirq.DensePauliString('XY')
    dps._coefficient = WeirdCoef()
    assert not isinstance(dps._coefficient, (numbers.Complex, sympy.Symbol))
    assert str(dps) == '(weird)*XY'

def test_str_mutable_negative_and_non_complex_s4_5():
    mdps = cirq.MutableDensePauliString('XY', coefficient=-1)
    assert str(mdps) == '-XY (mutable)'
    mdps2 = cirq.MutableDensePauliString('XY')
    mdps2._coefficient = object()
    assert str(mdps2).endswith('*XY (mutable)')

# === Segment 5 ===
import numpy as np
import sympy
import cirq

def test_pow_int_even_returns_eye_times_coef_s5_1():
    dps = cirq.DensePauliString('XY', coefficient=1j)
    result = dps ** 2
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == -1
    assert np.array_equal(result.pauli_mask, np.array([0, 0], dtype=np.uint8))
    assert result == cirq.DensePauliString('II', coefficient=-1)

def test_pow_int_odd_returns_same_mask_with_new_coef_s5_2():
    dps = cirq.DensePauliString('XY', coefficient=1j)
    result = dps ** 3
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == -1j
    assert np.array_equal(result.pauli_mask, dps.pauli_mask)
    assert result == cirq.DensePauliString('XY', coefficient=-1j)

def test_pow_int_non_i_group_coefficient_s5_3():
    dps = cirq.DensePauliString('XY', coefficient=2)
    result = dps ** 2
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == 4
    assert np.array_equal(result.pauli_mask, np.array([0, 0], dtype=np.uint8))
    result_odd = dps ** 3
    assert result_odd.coefficient == 8
    assert np.array_equal(result_odd.pauli_mask, dps.pauli_mask)

def test_pow_int_negative_power_s5_4():
    dps = cirq.DensePauliString('XY', coefficient=1j)
    result = dps ** (-1)
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == -1j
    assert np.array_equal(result.pauli_mask, dps.pauli_mask)

def test_pow_non_int_returns_not_implemented_s5_5():
    dps = cirq.DensePauliString('XY')
    assert dps.__pow__(0.5) is NotImplemented

def test_pow_mutable_dense_pauli_string_s5_6():
    mdps = cirq.MutableDensePauliString('XY', coefficient=1j)
    result = mdps ** 2
    assert isinstance(result, cirq.MutableDensePauliString)
    assert result.coefficient == -1
    assert np.array_equal(result.pauli_mask, np.array([0, 0], dtype=np.uint8))
    result_odd = mdps ** 3
    assert isinstance(result_odd, cirq.MutableDensePauliString)
    assert result_odd.coefficient == -1j
    assert np.array_equal(result_odd.pauli_mask, mdps.pauli_mask)

def test_pow_symbolic_coefficient_s5_7():
    t = sympy.Symbol('t')
    dps = cirq.DensePauliString('XY', coefficient=t)
    result = dps ** 2
    assert isinstance(result, cirq.DensePauliString)
    assert result.coefficient == t ** 2
    assert np.array_equal(result.pauli_mask, np.array([0, 0], dtype=np.uint8))
    result_odd = dps ** 3
    assert result_odd.coefficient == t ** 3
    assert np.array_equal(result_odd.pauli_mask, dps.pauli_mask)

# === Segment 6 ===
import pytest
import cirq

def test_sparse_default_qubits_s6_1():
    dps = cirq.DensePauliString('XIZY')
    ps = dps.sparse()
    assert isinstance(ps, cirq.PauliString)
    assert ps.coefficient == 1
    assert dict(ps.items()) == {cirq.LineQubit(0): cirq.X, cirq.LineQubit(2): cirq.Z, cirq.LineQubit(3): cirq.Y}
    assert len(ps) == 3

def test_sparse_default_qubits_with_coefficient_s6_2():
    dps = cirq.DensePauliString('XX', coefficient=3)
    ps = dps.sparse()
    assert ps.coefficient == 3
    assert dict(ps.items()) == {cirq.LineQubit(0): cirq.X, cirq.LineQubit(1): cirq.X}

def test_sparse_explicit_qubits_s6_3():
    q0, q1, q2 = cirq.LineQubit.range(3)
    dps = cirq.DensePauliString('XIZ')
    ps = dps.sparse([q0, q1, q2])
    assert dict(ps.items()) == {q0: cirq.X, q2: cirq.Z}
    assert ps.coefficient == 1

def test_sparse_wrong_number_of_qubits_raises_s6_4():
    dps = cirq.DensePauliString('XIZ')
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        dps.sparse([cirq.LineQubit(0), cirq.LineQubit(1)])

def test_sparse_wrong_number_of_qubits_too_many_raises_s6_5():
    dps = cirq.DensePauliString('XI')
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        dps.sparse(cirq.LineQubit.range(3))

def test_on_calls_sparse_s6_6():
    q0, q1 = cirq.LineQubit.range(2)
    dps = cirq.DensePauliString('XY')
    ps = dps.on(q0, q1)
    assert ps == dps.sparse([q0, q1])
    assert dict(ps.items()) == {q0: cirq.X, q1: cirq.Y}

def test_sparse_all_identity_s6_7():
    dps = cirq.DensePauliString('III')
    ps = dps.sparse()
    assert dict(ps.items()) == {}
    assert ps.coefficient == 1

def test_sparse_mutable_dense_pauli_string_s6_8():
    mdps = cirq.MutableDensePauliString('XIZ')
    ps = mdps.sparse()
    assert dict(ps.items()) == {cirq.LineQubit(0): cirq.X, cirq.LineQubit(2): cirq.Z}

# === Segment 7 ===
import numpy as np
import pytest
import cirq

def test_dense_pauli_string_getitem_int_s7_1():
    dps = cirq.DensePauliString('IXYZ')
    assert dps[0] == cirq.I
    assert dps[1] == cirq.X
    assert dps[2] == cirq.Y
    assert dps[3] == cirq.Z
    assert dps[-1] == cirq.Z

def test_dense_pauli_string_getitem_slice_s7_2():
    dps = cirq.DensePauliString('IXYZ')
    sliced = dps[1:3]
    assert isinstance(sliced, cirq.DensePauliString)
    assert sliced == cirq.DensePauliString('XY')
    assert sliced.coefficient == 1
    sliced2 = dps[::2]
    assert sliced2 == cirq.DensePauliString('IY')
    empty = dps[2:2]
    assert empty == cirq.DensePauliString('')

def test_dense_pauli_string_getitem_slice_preserves_type_s7_3():
    dps = cirq.DensePauliString('XYZ')
    sliced = dps[0:2]
    assert type(sliced) is cirq.DensePauliString

def test_mutable_dense_pauli_string_getitem_int_s7_4():
    mdps = cirq.MutableDensePauliString('IXYZ')
    assert mdps[0] == cirq.I
    assert mdps[1] == cirq.X
    assert mdps[2] == cirq.Y
    assert mdps[3] == cirq.Z

def test_mutable_dense_pauli_string_getitem_slice_s7_5():
    mdps = cirq.MutableDensePauliString('IXYZ')
    sliced = mdps[1:3]
    assert isinstance(sliced, cirq.MutableDensePauliString)
    assert sliced == cirq.MutableDensePauliString('XY')

def test_dense_pauli_string_getitem_invalid_type_raises_s7_6():
    dps = cirq.DensePauliString('XYZ')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        _ = dps['a']
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        _ = dps[1.5]
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        _ = dps[0, 1]

def test_mutable_dense_pauli_string_getitem_invalid_type_raises_s7_7():
    mdps = cirq.MutableDensePauliString('XYZ')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        _ = mdps['a']
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        _ = mdps[1.5]

# === Segment 8 ===
import numbers
import numpy as np
import pytest
import sympy
import cirq

def test_rmul_with_number_and_sympy_s8_1():
    dps = cirq.DensePauliString('XY', coefficient=2)
    result = 3 * dps
    assert isinstance(result, cirq.DensePauliString)
    assert result == cirq.DensePauliString('XY', coefficient=6)
    t = sympy.Symbol('t')
    result_sym = t * dps
    assert isinstance(result_sym, cirq.DensePauliString)
    assert sympy.simplify(result_sym.coefficient - 2 * t) == 0
    assert tuple(result_sym.pauli_mask) == tuple(dps.pauli_mask)

def test_rmul_with_dense_pauli_string_s8_2():
    dps1 = cirq.DensePauliString('XY', coefficient=2)
    dps2 = cirq.DensePauliString('ZX', coefficient=3)
    result = dps1.__rmul__(dps2)
    assert isinstance(result, cirq.DensePauliString)
    assert result == cirq.DensePauliString('YZ', coefficient=-6)

def test_rmul_with_mutable_dense_pauli_string_s8_3():
    dps = cirq.DensePauliString('XY', coefficient=2)
    mdps = cirq.MutableDensePauliString('ZX', coefficient=3)
    result = dps.__rmul__(mdps)
    assert isinstance(result, cirq.MutableDensePauliString)
    assert result == cirq.MutableDensePauliString('YZ', coefficient=-6)

def test_rmul_with_pauli_string_operation_s8_4():
    dps = cirq.DensePauliString('XY', coefficient=2)
    q0, q1 = cirq.LineQubit.range(2)
    ps = cirq.X(q0) * cirq.Z(q1)
    result = dps.__rmul__(ps)
    assert isinstance(result, cirq.DensePauliString)
    assert result == cirq.DensePauliString('IX', coefficient=-2j)

def test_rmul_with_non_interpretable_returns_not_implemented_s8_5():
    dps = cirq.DensePauliString('XY')
    result = dps.__rmul__('not a pauli string')
    assert result is NotImplemented
    result2 = dps.__rmul__(object())
    assert result2 is NotImplemented

def test_rmul_with_pauli_string_on_non_line_qubit_raises_s8_6():
    dps = cirq.DensePauliString('XY')
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    ps = cirq.X(q0) * cirq.Z(q1)
    with pytest.raises(ValueError, match='LineQubit'):
        dps.__rmul__(ps)

# === Segment 9 ===
import numpy as np
import pytest
import cirq

def test_dense_pauli_string_frozen_returns_self_s9_1():
    dps = cirq.DensePauliString('XYZ')
    frozen = dps.frozen()
    assert frozen is dps
    assert isinstance(frozen, cirq.DensePauliString)
    assert frozen == dps

def test_dense_pauli_string_copy_returns_self_when_unchanged_s9_2():
    dps = cirq.DensePauliString('XYZ', coefficient=2)
    copied = dps.copy()
    assert copied is dps
    copied2 = dps.copy(coefficient=2)
    assert copied2 is dps
    copied3 = dps.copy(coefficient=2 + 0j)
    assert copied3 is dps

def test_dense_pauli_string_copy_creates_new_when_coefficient_changes_s9_3():
    dps = cirq.DensePauliString('XYZ', coefficient=2)
    copied = dps.copy(coefficient=3)
    assert copied is not dps
    assert isinstance(copied, cirq.DensePauliString)
    assert copied.coefficient == 3
    assert np.array_equal(copied.pauli_mask, dps.pauli_mask)
    assert dps.coefficient == 2

def test_dense_pauli_string_copy_creates_new_when_pauli_mask_changes_s9_4():
    dps = cirq.DensePauliString('XYZ', coefficient=2)
    copied = dps.copy(pauli_mask='IXY')
    assert copied is not dps
    assert isinstance(copied, cirq.DensePauliString)
    assert copied.coefficient == 2
    assert np.array_equal(copied.pauli_mask, cirq.DensePauliString('IXY').pauli_mask)
    assert np.array_equal(dps.pauli_mask, cirq.DensePauliString('XYZ').pauli_mask)

def test_dense_pauli_string_copy_creates_new_when_both_change_s9_5():
    dps = cirq.DensePauliString('XYZ', coefficient=2)
    copied = dps.copy(coefficient=5, pauli_mask='ZZZ')
    assert copied is not dps
    assert isinstance(copied, cirq.DensePauliString)
    assert copied.coefficient == 5
    assert np.array_equal(copied.pauli_mask, cirq.DensePauliString('ZZZ').pauli_mask)
    assert dps.coefficient == 2
    assert np.array_equal(dps.pauli_mask, cirq.DensePauliString('XYZ').pauli_mask)

# === Segment 10 ===
import numbers
import numpy as np
import pytest
import sympy
import cirq

def test_truediv_with_number_s10_1():
    dps = cirq.DensePauliString('XY', coefficient=2)
    result = dps / 2
    assert isinstance(result, cirq.DensePauliString)
    assert result == cirq.DensePauliString('XY', coefficient=1)
    assert result.coefficient == 1

def test_truediv_with_sympy_s10_2():
    dps = cirq.DensePauliString('XY', coefficient=2)
    s = sympy.Symbol('s')
    result = dps / s
    assert isinstance(result, cirq.DensePauliString)
    assert sympy.simplify(result.coefficient - 2 / s) == 0
    assert result.pauli_mask.tolist() == dps.pauli_mask.tolist()

def test_truediv_with_non_number_returns_not_implemented_s10_3():
    dps = cirq.DensePauliString('XY')
    result = dps.__truediv__('not a number')
    assert result is NotImplemented

def test_truediv_with_non_number_raises_type_error_s10_4():
    dps = cirq.DensePauliString('XY')
    with pytest.raises(TypeError):
        _ = dps / 'not a number'

def test_truediv_with_mutable_dense_pauli_string_s10_5():
    mdps = cirq.MutableDensePauliString('XY', coefficient=4)
    result = mdps / 2
    assert isinstance(result, cirq.MutableDensePauliString)
    assert result.coefficient == 2
    assert result.pauli_mask.tolist() == mdps.pauli_mask.tolist()

# === Segment 11 ===
import numbers
import numpy as np
import pytest
import sympy
import cirq

def test_mutable_dense_pauli_string_itruediv_number_s11_1():
    dps = cirq.MutableDensePauliString('XY', coefficient=2)
    result = dps.__itruediv__(2)
    assert result is dps
    assert np.isclose(dps.coefficient, 1)
    assert str(dps) == '+XY (mutable)'

def test_mutable_dense_pauli_string_itruediv_sympy_s11_2():
    t = sympy.Symbol('t')
    dps = cirq.MutableDensePauliString('XY', coefficient=t)
    result = dps.__itruediv__(2)
    assert result is dps
    assert sympy.simplify(dps.coefficient - t / 2) == 0

def test_mutable_dense_pauli_string_itruediv_not_implemented_s11_3():
    dps = cirq.MutableDensePauliString('XY')
    other = cirq.MutableDensePauliString('ZZ')
    result = dps.__itruediv__(other)
    assert result is NotImplemented
    assert str(dps) == '+XY (mutable)'
    assert np.isclose(dps.coefficient, 1)

def test_mutable_dense_pauli_string_itruediv_unsupported_object_s11_4():
    dps = cirq.MutableDensePauliString('XY')
    result = dps.__itruediv__('not a number')
    assert result is NotImplemented
    assert str(dps) == '+XY (mutable)'
