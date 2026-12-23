# === Segment 0 ===
import numpy as np
import pytest
import sympy
import cirq

def test_dense_pauli_string_init_from_string_s0_1_s0_1_s0_1_s0_1():
    dps = cirq.DensePauliString('XIZY')
    assert len(dps) == 4
    assert list(dps.pauli_mask) == [1, 0, 3, 2]
    assert dps.coefficient == 1

def test_dense_pauli_string_init_from_iterable_of_gates_s0_2_s0_2_s0_2_s0_2():
    dps = cirq.DensePauliString([cirq.X, cirq.I, cirq.Z, cirq.Y])
    assert list(dps.pauli_mask) == [1, 0, 3, 2]

def test_dense_pauli_string_init_from_iterable_of_ints_s0_3_s0_3_s0_3_s0_3():
    dps = cirq.DensePauliString([1, 0, 3, 2])
    assert list(dps.pauli_mask) == [1, 0, 3, 2]

def test_dense_pauli_string_init_with_coefficient_s0_4_s0_4_s0_4_s0_4():
    dps = cirq.DensePauliString('XY', coefficient=2j)
    assert dps.coefficient == 2j

def test_dense_pauli_string_init_with_symbolic_coefficient_s0_5_s0_5_s0_5_s0_5():
    s = sympy.Symbol('a')
    dps = cirq.DensePauliString('XY', coefficient=s)
    assert dps.coefficient == s

def test_dense_pauli_string_pauli_mask_is_readonly_s0_6_s0_6_s0_6_s0_6():
    dps = cirq.DensePauliString('XY')
    with pytest.raises(ValueError):
        dps.pauli_mask[0] = 3

def test_dense_pauli_string_one_hot_s0_7_s0_7_s0_7_s0_7():
    dps = cirq.DensePauliString.one_hot(index=1, length=4, pauli=cirq.Z)
    assert list(dps.pauli_mask) == [0, 3, 0, 0]

def test_dense_pauli_string_eye_s0_8_s0_8_s0_8_s0_8():
    dps = cirq.DensePauliString.eye(3)
    assert list(dps.pauli_mask) == [0, 0, 0]
    assert dps.coefficient == 1

def test_dense_pauli_string_num_qubits_s0_9_s0_9_s0_9_s0_9():
    dps = cirq.DensePauliString('XYZ')
    assert cirq.num_qubits(dps) == 3

def test_dense_pauli_string_has_unitary_s0_10_s0_10_s0_10_s0_10():
    assert cirq.has_unitary(cirq.DensePauliString('XY'))
    assert not cirq.has_unitary(cirq.DensePauliString('XY', coefficient=2))
    assert not cirq.has_unitary(cirq.DensePauliString('XY', coefficient=sympy.Symbol('a')))

def test_dense_pauli_string_unitary_s0_11_s0_11_s0_11_s0_11():
    dps = cirq.DensePauliString('XY')
    expected = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(cirq.unitary(dps), expected)

def test_dense_pauli_string_unitary_with_phase_s0_12_s0_12_s0_12_s0_12():
    dps = cirq.DensePauliString('X', coefficient=1j)
    np.testing.assert_allclose(cirq.unitary(dps), 1j * cirq.unitary(cirq.X))

def test_dense_pauli_string_decompose_s0_13_s0_13_s0_13_s0_13():
    dps = cirq.DensePauliString('XIZ')
    qubits = cirq.LineQubit.range(3)
    ops = list(cirq.decompose_once(dps(*qubits)))
    assert ops == [cirq.X(qubits[0]), cirq.Z(qubits[2])]

def test_dense_pauli_string_decompose_with_phase_s0_14_s0_14_s0_14_s0_14():
    dps = cirq.DensePauliString('X', coefficient=-1)
    q = cirq.LineQubit(0)
    ops = list(cirq.decompose_once(dps(q)))
    assert ops == [cirq.global_phase_operation(-1), cirq.X(q)]

def test_dense_pauli_string_is_parameterized_s0_15_s0_15_s0_15_s0_15():
    assert not cirq.is_parameterized(cirq.DensePauliString('XY'))
    assert cirq.is_parameterized(cirq.DensePauliString('XY', coefficient=sympy.Symbol('a')))

def test_dense_pauli_string_parameter_names_s0_16_s0_16_s0_16_s0_16():
    s = sympy.Symbol('a')
    dps = cirq.DensePauliString('XY', coefficient=s)
    assert cirq.parameter_names(dps) == {'a'}

def test_dense_pauli_string_resolve_parameters_s0_17_s0_17_s0_17_s0_17():
    s = sympy.Symbol('a')
    dps = cirq.DensePauliString('XY', coefficient=s)
    resolved = cirq.resolve_parameters(dps, {'a': 2})
    assert resolved.coefficient == 2
    assert list(resolved.pauli_mask) == [1, 2]

def test_dense_pauli_string_pos_s0_18_s0_18_s0_18_s0_18():
    dps = cirq.DensePauliString('XY')
    assert +dps is dps

def test_dense_pauli_string_neg_s0_19_s0_19_s0_19_s0_19():
    dps = cirq.DensePauliString('XY')
    neg = -dps
    assert neg.coefficient == -1
    assert list(neg.pauli_mask) == [1, 2]

def test_dense_pauli_string_abs_s0_20_s0_20_s0_20_s0_20():
    dps = cirq.DensePauliString('XY', coefficient=-2)
    assert abs(dps).coefficient == 2

def test_dense_pauli_string_abs_symbolic_s0_21_s0_21_s0_21_s0_21():
    s = sympy.Symbol('a')
    dps = cirq.DensePauliString('XY', coefficient=s)
    assert abs(dps).coefficient == sympy.Abs(s)

def test_dense_pauli_string_pow_even_s0_22_s0_22_s0_22_s0_22():
    dps = cirq.DensePauliString('XY')
    squared = dps ** 2
    assert list(squared.pauli_mask) == [0, 0]
    assert squared.coefficient == 1

def test_dense_pauli_string_pow_odd_s0_23_s0_23_s0_23_s0_23():
    dps = cirq.DensePauliString('XY')
    cubed = dps ** 3
    assert list(cubed.pauli_mask) == [1, 2]
    assert cubed.coefficient == 1

def test_dense_pauli_string_pow_with_phase_s0_24_s0_24_s0_24_s0_24():
    dps = cirq.DensePauliString('X', coefficient=1j)
    squared = dps ** 2
    assert squared.coefficient == -1

def test_dense_pauli_string_pow_non_int_returns_notimplemented_s0_25_s0_25_s0_25_s0_25():
    dps = cirq.DensePauliString('XY')
    assert dps.__pow__(0.5) is NotImplemented

def test_dense_pauli_string_getitem_int_s0_26_s0_26_s0_26_s0_26():
    dps = cirq.DensePauliString('XIZ')
    assert dps[0] == cirq.X
    assert dps[1] == cirq.I
    assert dps[2] == cirq.Z

def test_dense_pauli_string_getitem_slice_s0_27_s0_27_s0_27_s0_27():
    dps = cirq.DensePauliString('XIZY')
    sub = dps[1:3]
    assert list(sub.pauli_mask) == [0, 3]
    assert sub.coefficient == 1

def test_dense_pauli_string_getitem_invalid_type_s0_28_s0_28_s0_28_s0_28():
    dps = cirq.DensePauliString('XY')
    with pytest.raises(TypeError):
        _ = dps['a']

def test_dense_pauli_string_iter_s0_29_s0_29_s0_29_s0_29():
    dps = cirq.DensePauliString('XIZ')
    assert list(dps) == [cirq.X, cirq.I, cirq.Z]

def test_dense_pauli_string_mul_scalar_s0_30_s0_30_s0_30_s0_30():
    dps = cirq.DensePauliString('XY')
    result = dps * 2
    assert result.coefficient == 2
    assert list(result.pauli_mask) == [1, 2]

def test_dense_pauli_string_rmul_scalar_s0_31_s0_31_s0_31_s0_31():
    dps = cirq.DensePauliString('XY')
    result = 2 * dps
    assert result.coefficient == 2

def test_dense_pauli_string_truediv_scalar_s0_32_s0_32_s0_32_s0_32():
    dps = cirq.DensePauliString('XY', coefficient=4)
    result = dps / 2
    assert result.coefficient == 2

def test_dense_pauli_string_mul_dense_pauli_string_s0_33_s0_33_s0_33_s0_33():
    a = cirq.DensePauliString('XY')
    b = cirq.DensePauliString('ZX')
    result = a * b
    assert list(result.pauli_mask) == [2, 3]
    assert result.coefficient == -1

def test_dense_pauli_string_mul_different_lengths_s0_34_s0_34_s0_34_s0_34():
    a = cirq.DensePauliString('XY')
    b = cirq.DensePauliString('Z')
    result = a * b
    assert len(result) == 2
    assert list(result.pauli_mask) == [2, 2]

def test_dense_pauli_string_mul_pauli_operation_s0_35_s0_35_s0_35_s0_35():
    dps = cirq.DensePauliString('XY')
    q = cirq.LineQubit(0)
    result = dps * cirq.Z(q)
    assert list(result.pauli_mask) == [2, 2]

def test_dense_pauli_string_rmul_pauli_operation_s0_36_s0_36_s0_36_s0_36():
    dps = cirq.DensePauliString('XY')
    q = cirq.LineQubit(0)
    result = cirq.Z(q) * dps
    assert list(result.pauli_mask) == [2, 2]

def test_dense_pauli_string_tensor_product_s0_37_s0_37_s0_37_s0_37():
    a = cirq.DensePauliString('XY', coefficient=2)
    b = cirq.DensePauliString('Z', coefficient=3)
    result = a.tensor_product(b)
    assert list(result.pauli_mask) == [1, 2, 3]
    assert result.coefficient == 6

def test_dense_pauli_string_on_s0_38_s0_38_s0_38_s0_38():
    dps = cirq.DensePauliString('XIZ')
    qubits = cirq.LineQubit.range(3)
    ps = dps.on(*qubits)
    assert isinstance(ps, cirq.PauliString)
    assert ps.coefficient == 1
    assert ps[qubits[0]] == cirq.X
    assert ps[qubits[2]] == cirq.Z

def test_dense_pauli_string_sparse_default_qubits_s0_39_s0_39_s0_39_s0_39():
    dps = cirq.DensePauliString('XIZ')
    ps = dps.sparse()
    assert isinstance(ps, cirq.PauliString)
    assert len(ps) == 2

def test_dense_pauli_string_sparse_wrong_qubit_count_s0_40_s0_40_s0_40_s0_40():
    dps = cirq.DensePauliString('XIZ')
    with pytest.raises(ValueError):
        dps.sparse(cirq.LineQubit.range(2))

def test_dense_pauli_string_str_s0_41_s0_41_s0_41_s0_41():
    assert str(cirq.DensePauliString('XIZ')) == '+XIZ'
    assert str(cirq.DensePauliString('XIZ', coefficient=-1)) == '-XIZ'
    assert str(cirq.DensePauliString('XIZ', coefficient=2)) == '(2+0j)*XIZ'

def test_dense_pauli_string_repr_s0_42_s0_42_s0_42_s0_42():
    dps = cirq.DensePauliString('XIZ', coefficient=2)
    assert repr(dps) == "cirq.DensePauliString('XIZ', coefficient=(2+0j))"

def test_dense_pauli_string_equality_s0_43_s0_43_s0_43_s0_43():
    a = cirq.DensePauliString('XY')
    b = cirq.DensePauliString('XY')
    c = cirq.DensePauliString('XZ')
    assert a == b
    assert a != c

def test_dense_pauli_string_commutes_with_dense_pauli_string_s0_44_s0_44_s0_44_s0_44():
    a = cirq.DensePauliString('XX')
    b = cirq.DensePauliString('ZZ')
    assert cirq.commutes(a, b)
    c = cirq.DensePauliString('XZ')
    assert not cirq.commutes(a, c)

def test_dense_pauli_string_commutes_with_pauli_operation_s0_45_s0_45_s0_45_s0_45():
    dps = cirq.DensePauliString('XX')
    q = cirq.LineQubit(0)
    assert cirq.commutes(dps, cirq.X(q))
    assert not cirq.commutes(dps, cirq.Z(q))

def test_dense_pauli_string_frozen_s0_46_s0_46_s0_46_s0_46():
    dps = cirq.DensePauliString('XY')
    assert dps.frozen() is dps

def test_dense_pauli_string_mutable_copy_s0_47_s0_47_s0_47_s0_47():
    dps = cirq.DensePauliString('XY')
    m = dps.mutable_copy()
    assert isinstance(m, cirq.MutableDensePauliString)
    assert list(m.pauli_mask) == [1, 2]
    m[0] = cirq.Z
    assert list(dps.pauli_mask) == [1, 2]

def test_dense_pauli_string_copy_s0_48_s0_48_s0_48_s0_48():
    dps = cirq.DensePauliString('XY')
    assert dps.copy() is dps
    assert dps.copy(coefficient=2).coefficient == 2
    assert list(dps.copy(pauli_mask='ZZ').pauli_mask) == [3, 3]

def test_mutable_dense_pauli_string_init_s0_49_s0_49_s0_49_s0_49():
    m = cirq.MutableDensePauliString('XY')
    assert list(m.pauli_mask) == [1, 2]

def test_mutable_dense_pauli_string_setitem_int_s0_50_s0_50_s0_50_s0_50():
    m = cirq.MutableDensePauliString('XY')
    m[0] = cirq.Z
    assert list(m.pauli_mask) == [3, 2]

def test_mutable_dense_pauli_string_setitem_slice_s0_51_s0_51_s0_51_s0_51():
    m = cirq.MutableDensePauliString('XYXY')
    m[1:3] = 'ZZ'
    assert list(m.pauli_mask) == [1, 3, 3, 2]

def test_mutable_dense_pauli_string_setitem_slice_from_dps_s0_52_s0_52_s0_52_s0_52():
    m = cirq.MutableDensePauliString('XYXY')
    m[1:3] = cirq.DensePauliString('ZZ')
    assert list(m.pauli_mask) == [1, 3, 3, 2]

def test_mutable_dense_pauli_string_setitem_slice_from_dps_with_coefficient_s0_53_s0_53_s0_53_s0_53():
    m = cirq.MutableDensePauliString('XYXY')
    with pytest.raises(ValueError):
        m[1:3] = cirq.DensePauliString('ZZ', coefficient=2)

def test_mutable_dense_pauli_string_setitem_invalid_type_s0_54_s0_54_s0_54_s0_54():
    m = cirq.MutableDensePauliString('XY')
    with pytest.raises(TypeError):
        m['a'] = cirq.X

def test_mutable_dense_pauli_string_imul_scalar_s0_55_s0_55_s0_55_s0_55():
    m = cirq.MutableDensePauliString('XY')
    m *= 2
    assert m.coefficient == 2

def test_mutable_dense_pauli_string_imul_dense_pauli_string_s0_56_s0_56_s0_56_s0_56():
    m = cirq.MutableDensePauliString('XY')
    m *= cirq.DensePauliString('ZX')
    assert list(m.pauli_mask) == [2, 3]
    assert m.coefficient == -1

def test_mutable_dense_pauli_string_imul_too_long_s0_57_s0_57_s0_57_s0_57():
    m = cirq.MutableDensePauliString('X')
    with pytest.raises(ValueError):
        m *= cirq.DensePauliString('XY')

def test_mutable_dense_pauli_string_imul_pauli_operation_s0_58_s0_58_s0_58_s0_58():
    m = cirq.MutableDensePauliString('XY')
    q = cirq.LineQubit(0)
    m *= cirq.Z(q)
    assert list(m.pauli_mask) == [2, 2]

def test_mutable_dense_pauli_string_itruediv_s0_59_s0_59_s0_59_s0_59():
    m = cirq.MutableDensePauliString('XY', coefficient=4)
    m /= 2
    assert m.coefficient == 2

def test_mutable_dense_pauli_string_copy_s0_60_s0_60_s0_60_s0_60():
    m = cirq.MutableDensePauliString('XY')
    c = m.copy()
    assert c is not m
    assert list(c.pauli_mask) == [1, 2]
    c[0] = cirq.Z
    assert list(m.pauli_mask) == [1, 2]

def test_mutable_dense_pauli_string_str_s0_61_s0_61_s0_61_s0_61():
    m = cirq.MutableDensePauliString('XY')
    assert str(m) == '+XY (mutable)'

def test_mutable_dense_pauli_string_equality_s0_62_s0_62_s0_62_s0_62():
    a = cirq.MutableDensePauliString('XY')
    b = cirq.MutableDensePauliString('XY')
    assert a == b

def test_mutable_dense_pauli_string_inline_gaussian_elimination_s0_63_s0_63_s0_63_s0_63():
    rows = [cirq.MutableDensePauliString('XZ'), cirq.MutableDensePauliString('ZX')]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert len(rows) == 2

def test_mutable_dense_pauli_string_inline_gaussian_elimination_empty_s0_64_s0_64_s0_64_s0_64():
    rows = []
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows == []

def test_dense_pauli_string_json_roundtrip_s0_65_s0_65_s0_65_s0_65():
    dps = cirq.DensePauliString('XIZ', coefficient=2)
    json_str = cirq.to_json(dps)
    restored = cirq.read_json(json_text=json_str)
    assert restored == dps

def test_dense_pauli_string_apply_unitary_s0_66_s0_66_s0_66_s0_66():
    dps = cirq.DensePauliString('XY')
    args = cirq.ApplyUnitaryArgs(target_tensor=np.eye(4, dtype=np.complex128).reshape(2, 2, 2, 2), available_buffer=np.empty((2, 2, 2, 2), dtype=np.complex128), axes=[0, 1])
    result = cirq.apply_unitary(dps, args)
    expected = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(result.reshape(4, 4), expected)
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops import dense_pauli_string as dps

def test_one_hot_and_eye_on_base_class_return_frozen_s1_1_s0_67_s0_67_s0_67():
    one = dps.BaseDensePauliString.one_hot(index=1, length=3, pauli='X')
    assert isinstance(one, cirq.DensePauliString)
    assert str(one) == '+IXI'
    eye = dps.BaseDensePauliString.eye(4)
    assert isinstance(eye, cirq.DensePauliString)
    assert str(eye) == '+IIII'

def test_one_hot_invalid_pauli_raises_type_error_s1_2_s0_68_s0_68_s0_68():
    with pytest.raises(TypeError, match='Expected a cirq.PAULI_GATE_LIKE'):
        dps.DensePauliString.one_hot(index=0, length=2, pauli='Q')

def test_constructor_invalid_pauli_mask_raises_s1_3_s0_69_s0_69_s0_69():
    with pytest.raises(TypeError):
        cirq.DensePauliString('IXQZ')

def test_constructor_accepts_numpy_mask_and_copies_for_immutable_s1_4_s0_70_s0_70_s0_70():
    mask = np.array([1, 2, 3], dtype=np.uint8)
    d = cirq.DensePauliString(mask)
    mask[0] = 0
    assert d.pauli_mask[0] == 1
    assert not d.pauli_mask.flags.writeable

def test_mutable_mask_is_writeable_s1_5_s0_71_s0_71_s0_71():
    m = cirq.MutableDensePauliString('XYZ')
    assert m.pauli_mask.flags.writeable

def test_coefficient_sympy_preserved_s1_6_s0_72_s0_72_s0_72():
    s = sympy.Symbol('a')
    d = cirq.DensePauliString('XY', coefficient=s)
    assert d.coefficient is s
    assert d._is_parameterized_()
    assert d._parameter_names_() == {'a'}

def test_has_unitary_false_for_parameterized_and_nonunit_coefficient_s1_7_s0_73_s0_73_s0_73():
    s = sympy.Symbol('a')
    assert not cirq.DensePauliString('X', coefficient=s)._has_unitary_()
    assert not cirq.DensePauliString('X', coefficient=2)._has_unitary_()
    assert cirq.DensePauliString('X', coefficient=1j)._has_unitary_()

def test_unitary_returns_not_implemented_when_no_unitary_s1_8_s0_74_s0_74_s0_74():
    d = cirq.DensePauliString('X', coefficient=2)
    assert d._unitary_() is NotImplemented

def test_apply_unitary_returns_not_implemented_when_no_unitary_s1_9_s0_75_s0_75_s0_75():
    d = cirq.DensePauliString('X', coefficient=2)
    assert d._apply_unitary_(None) is NotImplemented

def test_decompose_returns_not_implemented_when_no_unitary_s1_10_s0_76_s0_76_s0_76():
    d = cirq.DensePauliString('X', coefficient=2)
    assert d._decompose_([cirq.LineQubit(0)]) is NotImplemented

def test_decompose_includes_global_phase_when_coefficient_not_one_s1_11_s0_77_s0_77_s0_77():
    q = cirq.LineQubit.range(2)
    d = cirq.DensePauliString('XI', coefficient=1j)
    ops = list(d._decompose_(q))
    assert len(ops) == 2
    assert isinstance(ops[-1], cirq.GateOperation)
    assert isinstance(ops[-1].gate, cirq.GlobalPhaseGate)

def test_pos_returns_self_s1_12_s0_78_s0_78_s0_78():
    d = cirq.DensePauliString('XY')
    assert +d is d

def test_pow_non_integer_returns_not_implemented_s1_13_s0_79_s0_79_s0_79():
    d = cirq.DensePauliString('XY')
    assert d.__pow__(0.5) is NotImplemented

def test_pow_even_integer_returns_eye_with_coefficient_s1_14_s0_80_s0_80_s0_80():
    d = cirq.DensePauliString('XY', coefficient=1j)
    r = d ** 2
    assert str(r.pauli_mask.tolist()) == str([0, 0])
    assert r.coefficient == -1

def test_pow_odd_integer_keeps_mask_s1_15_s0_81_s0_81_s0_81():
    d = cirq.DensePauliString('XY', coefficient=1j)
    r = d ** 3
    assert r.pauli_mask.tolist() == [1, 2]
    assert r.coefficient == -1j

def test_pow_non_i_group_coefficient_uses_power_s1_16_s0_82_s0_82_s0_82():
    d = cirq.DensePauliString('X', coefficient=2)
    r = d ** 2
    assert r.coefficient == 4

def test_getitem_invalid_type_raises_s1_17_s0_83_s0_83_s0_83():
    d = cirq.DensePauliString('XY')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        _ = d['a']

def test_getitem_slice_resets_coefficient_to_one_s1_18_s0_84_s0_84_s0_84():
    d = cirq.DensePauliString('XYZ', coefficient=5)
    s = d[1:]
    assert s.coefficient == 1
    assert s.pauli_mask.tolist() == [2, 3]

def test_iter_yields_pauli_gates_s1_19_s0_85_s0_85_s0_85():
    d = cirq.DensePauliString('IXZ')
    assert list(d) == [cirq.I, cirq.X, cirq.Z]

def test_neg_flips_coefficient_s1_20_s0_86_s0_86_s0_86():
    d = cirq.DensePauliString('XY', coefficient=2)
    n = -d
    assert n.coefficient == -2
    assert n.pauli_mask.tolist() == [1, 2]

def test_truediv_by_number_s1_21_s0_87_s0_87_s0_87():
    d = cirq.DensePauliString('X', coefficient=4)
    r = d / 2
    assert r.coefficient == 2

def test_truediv_by_non_number_returns_not_implemented_s1_22_s0_88_s0_88_s0_88():
    d = cirq.DensePauliString('X')
    assert d.__truediv__('a') is NotImplemented

def test_mul_with_mutable_returns_mutable_s1_23_s0_89_s0_89_s0_89():
    d = cirq.DensePauliString('X')
    m = cirq.MutableDensePauliString('Y')
    r = d * m
    assert isinstance(r, cirq.MutableDensePauliString)

def test_mul_with_different_lengths_pads_with_identity_s1_24_s0_90_s0_90_s0_90():
    a = cirq.DensePauliString('X')
    b = cirq.DensePauliString('YI')
    r = a * b
    assert r.pauli_mask.tolist() == [3, 0]
    assert r.coefficient == 1j

def test_mul_by_number_returns_new_string_s1_25_s0_91_s0_91_s0_91():
    d = cirq.DensePauliString('XY', coefficient=2)
    r = d * 3
    assert r.coefficient == 6
    assert r.pauli_mask.tolist() == [1, 2]

def test_mul_by_unsupported_returns_not_implemented_s1_26_s0_92_s0_92_s0_92():
    d = cirq.DensePauliString('X')
    assert d.__mul__('not-a-pauli') is NotImplemented

def test_mul_by_pauli_operation_updates_mask_and_phase_s1_27_s0_93_s0_93_s0_93():
    d = cirq.DensePauliString('XY')
    r = d * cirq.X(cirq.LineQubit(0))
    assert r.pauli_mask.tolist() == [0, 2]
    assert r.coefficient == 1

def test_rmul_by_number_s1_28_s0_94_s0_94_s0_94():
    d = cirq.DensePauliString('X', coefficient=2)
    r = 3 * d
    assert r.coefficient == 6

def test_rmul_by_pauli_operation_s1_29_s0_95_s0_95_s0_95():
    d = cirq.DensePauliString('XY')
    r = cirq.Y(cirq.LineQubit(1)) * d
    assert r.pauli_mask.tolist() == [1, 0]
    assert r.coefficient == 1

def test_rmul_unsupported_returns_not_implemented_s1_30_s0_96_s0_96_s0_96():
    d = cirq.DensePauliString('X')
    assert d.__rmul__('nope') is NotImplemented

def test_tensor_product_concatenates_and_multiplies_coefficients_s1_31_s0_97_s0_97_s0_97():
    a = cirq.DensePauliString('X', coefficient=2)
    b = cirq.DensePauliString('YZ', coefficient=3)
    r = a.tensor_product(b)
    assert r.pauli_mask.tolist() == [1, 2, 3]
    assert r.coefficient == 6

def test_abs_with_numeric_coefficient_s1_32_s0_98_s0_98_s0_98():
    d = cirq.DensePauliString('X', coefficient=-3)
    r = abs(d)
    assert r.coefficient == 3

def test_abs_with_sympy_coefficient_s1_33_s0_99_s0_99_s0_99():
    s = sympy.Symbol('a')
    d = cirq.DensePauliString('X', coefficient=s)
    r = abs(d)
    assert r.coefficient == sympy.Abs(s)

def test_sparse_wrong_qubit_count_raises_s1_34_s0_100_s0_100_s0_100():
    d = cirq.DensePauliString('XY')
    with pytest.raises(ValueError, match='Wrong number of qubits'):
        d.sparse([cirq.LineQubit(0)])

def test_sparse_default_qubits_s1_35_s0_101_s0_101_s0_101():
    d = cirq.DensePauliString('XI')
    ps = d.sparse()
    assert set(ps.qubits) == {cirq.LineQubit(0)}

def test_on_returns_pauli_string_s1_36_s0_102_s0_102_s0_102():
    d = cirq.DensePauliString('XY')
    q = cirq.LineQubit.range(2)
    ps = d.on(*q)
    assert isinstance(ps, cirq.PauliString)
    assert ps.coefficient == 1

def test_str_variants_s1_37_s0_103_s0_103_s0_103():
    assert str(cirq.DensePauliString('XY')) == '+XY'
    assert str(cirq.DensePauliString('XY', coefficient=-1)) == '-XY'
    assert str(cirq.DensePauliString('XY', coefficient=2)) == '(2+0j)*XY'
    assert str(cirq.DensePauliString('XY', coefficient=sympy.Symbol('a'))) == 'a*XY'

def test_repr_roundtrip_s1_38_s0_104_s0_104_s0_104():
    d = cirq.DensePauliString('XY', coefficient=1j)
    r = eval(repr(d), {'cirq': cirq})
    assert r == d

def test_commutes_with_pauli_operation_s1_39_s0_105_s0_105_s0_105():
    d = cirq.DensePauliString('XX')
    assert d._commutes_(cirq.X(cirq.LineQubit(0)))
    assert not d._commutes_(cirq.Z(cirq.LineQubit(0)))

def test_commutes_unsupported_returns_not_implemented_s1_40_s0_106_s0_106_s0_106():
    d = cirq.DensePauliString('X')
    assert d._commutes_('nope') is NotImplemented

def test_frozen_returns_self_for_dense_s1_41_s0_107_s0_107_s0_107():
    d = cirq.DensePauliString('XY')
    assert d.frozen() is d

def test_frozen_from_mutable_returns_dense_s1_42_s0_108_s0_108_s0_108():
    m = cirq.MutableDensePauliString('XY')
    f = m.frozen()
    assert isinstance(f, cirq.DensePauliString)
    assert f.pauli_mask.tolist() == [1, 2]

def test_mutable_copy_is_independent_s1_55_s0_121_s0_121_s0_121():
    d = cirq.DensePauliString('XY')
    m = d.mutable_copy()
    m[0] = 'Z'
    assert d.pauli_mask.tolist() == [1, 2]
    assert m.pauli_mask.tolist() == [3, 2]

def test_dense_copy_returns_self_when_unchanged_s1_44_s0_110_s0_110_s0_110():
    d = cirq.DensePauliString('XY', coefficient=2)
    assert d.copy() is d
    assert d.copy(coefficient=2) is d

def test_dense_copy_with_new_coefficient_s1_45_s0_111_s0_111_s0_111():
    d = cirq.DensePauliString('XY', coefficient=2)
    c = d.copy(coefficient=3)
    assert c is not d
    assert c.coefficient == 3

def test_dense_copy_with_new_mask_s1_46_s0_112_s0_112_s0_112():
    d = cirq.DensePauliString('XY')
    c = d.copy(pauli_mask='ZZ')
    assert c.pauli_mask.tolist() == [3, 3]

def test_mutable_setitem_int_s1_47_s0_113_s0_113_s0_113():
    m = cirq.MutableDensePauliString('XY')
    m[0] = 'Z'
    assert m.pauli_mask.tolist() == [3, 2]

def test_mutable_setitem_invalid_key_raises_s1_48_s0_114_s0_114_s0_114():
    m = cirq.MutableDensePauliString('XY')
    with pytest.raises(TypeError, match='indices must be integers or slices'):
        m['a'] = 'X'

def test_mutable_itruediv_by_number_s1_49_s0_115_s0_115_s0_115():
    m = cirq.MutableDensePauliString('X', coefficient=4)
    m /= 2
    assert m.coefficient == 2

def test_mutable_itruediv_unsupported_returns_not_implemented_s1_50_s0_116_s0_116_s0_116():
    m = cirq.MutableDensePauliString('X')
    assert m.__itruediv__('a') is NotImplemented

def test_mutable_imul_with_larger_other_raises_s1_51_s0_117_s0_117_s0_117():
    m = cirq.MutableDensePauliString('X')
    other = cirq.DensePauliString('XY')
    with pytest.raises(ValueError, match='smaller than'):
        m *= other

def test_mutable_imul_with_number_s1_52_s0_118_s0_118_s0_118():
    m = cirq.MutableDensePauliString('X', coefficient=2)
    m *= 3
    assert m.coefficient == 6

def test_mutable_imul_with_pauli_operation_s1_53_s0_119_s0_119_s0_119():
    m = cirq.MutableDensePauliString('XY')
    m *= cirq.X(cirq.LineQubit(0))
    assert m.pauli_mask.tolist() == [0, 2]

def test_mutable_imul_unsupported_returns_not_implemented_s1_54_s0_120_s0_120_s0_120():
    m = cirq.MutableDensePauliString('X')
    assert m.__imul__('nope') is NotImplemented

def test_mutable_copy_is_independent_s1_55_s0_121_s0_121_s0_121():
    m = cirq.MutableDensePauliString('XY')
    c = m.copy()
    c[0] = 'Z'
    assert m.pauli_mask.tolist() == [1, 2]
    assert c.pauli_mask.tolist() == [3, 2]

def test_mutable_str_has_suffix_s1_56_s0_122_s0_122_s0_122():
    m = cirq.MutableDensePauliString('XY')
    assert str(m).endswith(' (mutable)')

def test_mutable_equality_s1_57_s0_123_s0_123_s0_123():
    a = cirq.MutableDensePauliString('XY')
    b = cirq.MutableDensePauliString('XY')
    assert a == b
    b[0] = 'Z'
    assert a != b

def test_inline_gaussian_elimination_empty_rows_s1_58_s0_124_s0_124_s0_124():
    rows = []
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows == []

def test_inline_gaussian_elimination_reduces_rows_s1_59_s0_125_s0_125_s0_125():
    rows = [cirq.MutableDensePauliString('XX'), cirq.MutableDensePauliString('XI')]
    cirq.MutableDensePauliString.inline_gaussian_elimination(rows)
    assert rows[1].pauli_mask[0] == 0

def test_attempt_value_to_pauli_index_non_line_qubit_raises_s1_60_s0_126_s0_126_s0_126():
    q = cirq.GridQubit(0, 0)
    with pytest.raises(ValueError, match='other than `cirq.LineQubit`'):
        dps._attempt_value_to_pauli_index(cirq.X(q))

def test_attempt_value_to_pauli_index_returns_none_for_non_pauli_s1_61_s0_127_s0_127_s0_127():
    assert dps._attempt_value_to_pauli_index(cirq.H(cirq.LineQubit(0))) is None

def test_vectorized_pauli_mul_phase_scalar_s1_62_s0_128_s0_128_s0_128():
    assert dps._vectorized_pauli_mul_phase(1, 1) == 1
    assert dps._vectorized_pauli_mul_phase(1, 2) == 1j
    assert dps._vectorized_pauli_mul_phase(2, 1) == -1j
    assert dps._vectorized_pauli_mul_phase(0, 3) == 1

def test_json_dict_contains_expected_keys_s1_63_s0_129_s0_129_s0_129():
    d = cirq.DensePauliString('XY', coefficient=2)
    j = d._json_dict_()
    assert 'pauli_mask' in j
    assert 'coefficient' in j

def test_resolve_parameters_returns_copy_s1_64_s0_130_s0_130_s0_130():
    s = sympy.Symbol('a')
    d = cirq.DensePauliString('XY', coefficient=s)
    r = d._resolve_parameters_(cirq.ParamResolver({'a': 2}), recursive=True)
    assert r.coefficient == 2
    assert r.pauli_mask.tolist() == [1, 2]
import cirq

def test_mutable_imul_with_dense_pauli_string_phase_order_s1_1_s0_131_s0_131():
    m = cirq.MutableDensePauliString('X')
    other = cirq.DensePauliString('Y')
    m *= other
    assert m.coefficient == 1j
    assert m.pauli_mask.tolist() == [3]
import cirq

def test_mutable_setitem_slice_from_dense_pauli_string_preserves_order_s1_1_s0_132():
    m = cirq.MutableDensePauliString('II')
    value = cirq.DensePauliString('XZ')
    m[:] = value
    assert m.pauli_mask.tolist() == [1, 3]

# === Segment 1 ===
import cirq

def test_rmul_pauli_phase_argument_order_s1_1():
    d = cirq.DensePauliString('Y')
    result = cirq.X(cirq.LineQubit(0)) * d
    assert result.coefficient == 1j
    assert result.pauli_mask.tolist() == [3]
    d2 = cirq.DensePauliString('X')
    result2 = cirq.Y(cirq.LineQubit(0)) * d2
    assert result2.coefficient == -1j
    assert result2.pauli_mask.tolist() == [3]
