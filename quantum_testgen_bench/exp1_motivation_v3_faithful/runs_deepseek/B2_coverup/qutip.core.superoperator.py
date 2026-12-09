# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core import superoperator

def test_unstack_columns_type_error_non_data_s0_1():
    with pytest.raises(TypeError) as exc:
        superoperator.unstack_columns([1, 2, 3, 4])
    assert 'is not data-layer type' in str(exc.value)

def test_unstack_columns_type_error_not_single_column_data_s0_2():
    mat = _data.Dense(np.arange(4, dtype=complex).reshape(2, 2))
    with pytest.raises(TypeError) as exc:
        superoperator.unstack_columns(mat)
    assert 'is not a single column' in str(exc.value)

def test_unstack_columns_type_error_not_single_column_ndarray_2d_s0_3():
    arr = np.arange(4, dtype=complex).reshape(2, 2)
    with pytest.raises(TypeError) as exc:
        superoperator.unstack_columns(arr)
    assert 'is not a single column' in str(exc.value)

def test_unstack_columns_type_error_not_single_column_ndarray_gt2d_s0_4():
    arr = np.arange(8, dtype=complex).reshape(2, 2, 2)
    with pytest.raises(TypeError) as exc:
        superoperator.unstack_columns(arr)
    assert 'is not a single column' in str(exc.value)

def test_unstack_columns_value_error_not_square_s0_5():
    arr = np.arange(3, dtype=complex).reshape(3, 1)
    with pytest.raises(ValueError) as exc:
        superoperator.unstack_columns(arr)
    assert 'cannot be made square' in str(exc.value)

def test_unstack_columns_ndarray_square_default_shape_s0_6():
    arr = np.arange(4, dtype=complex).reshape(4, 1)
    out = superoperator.unstack_columns(arr)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, arr.reshape((2, 2), order='F'))

def test_unstack_columns_ndarray_explicit_shape_s0_7():
    arr = np.arange(6, dtype=complex).reshape(6, 1)
    out = superoperator.unstack_columns(arr, shape=(2, 3))
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out, arr.reshape((2, 3), order='F'))

def test_unstack_columns_data_default_shape_s0_8():
    arr = np.arange(4, dtype=complex).reshape(4, 1)
    vec = _data.Dense(arr)
    out = superoperator.unstack_columns(vec)
    assert isinstance(out, _data.Data)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out.to_array(), arr.reshape((2, 2), order='F'))

def test_unstack_columns_data_explicit_shape_s0_9():
    arr = np.arange(6, dtype=complex).reshape(6, 1)
    vec = _data.Dense(arr)
    out = superoperator.unstack_columns(vec, shape=(2, 3))
    assert isinstance(out, _data.Data)
    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out.to_array(), arr.reshape((2, 3), order='F'))

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo
from qutip.core.superoperator import lindblad_dissipator

def test_lindblad_dissipator_data_only_with_qobjevo_raises_s1_1():
    a = QobjEvo([Qobj(np.eye(2))])
    with pytest.raises(ValueError):
        lindblad_dissipator(a, data_only=True)

def test_lindblad_dissipator_data_only_with_qobjevo_b_raises_s1_2():
    a = Qobj(np.eye(2))
    b = QobjEvo([Qobj(np.eye(2))])
    with pytest.raises(ValueError):
        lindblad_dissipator(a, b, data_only=True)

def test_lindblad_dissipator_b_none_defaults_to_a_s1_3():
    a = Qobj(np.array([[0, 1], [0, 0]]))
    D = lindblad_dissipator(a)
    expected = a * a.dag() - 0.5 * (a.dag() * a) - 0.5 * (a.dag() * a)
    from qutip.core.superoperator import spre, spost, santicommutator
    expected = spre(a) * spost(a.dag()) - 0.5 * santicommutator(a.dag() * a)
    assert D == expected

def test_lindblad_dissipator_chi_branch_s1_4():
    a = Qobj(np.array([[0, 1], [0, 0]]))
    b = Qobj(np.array([[0, 0], [1, 0]]))
    chi = 0.5
    D = lindblad_dissipator(a, b, chi=chi)
    from qutip.core.superoperator import spre, spost, santicommutator
    expected = spre(a) * spost(b.dag()) * np.exp(1j * chi) - 0.5 * santicommutator(a.dag() * b)
    assert D == expected

def test_lindblad_dissipator_data_only_returns_data_s1_5():
    a = Qobj(np.array([[0, 1], [0, 0]]))
    D = lindblad_dissipator(a, data_only=True)
    assert not isinstance(D, Qobj)
    from qutip.core.superoperator import spre, spost, santicommutator
    expected = spre(a) * spost(a.dag()) - 0.5 * santicommutator(a.dag() * a)
    assert D == expected.data

def test_lindblad_dissipator_qobjevo_compress_s1_6():
    a = QobjEvo([Qobj(np.array([[0, 1], [0, 0]]))])
    D = lindblad_dissipator(a)
    assert isinstance(D, QobjEvo)
    assert D(0) is not None

# === Segment 2 ===
import numpy as np
import pytest
from qutip.core import Qobj
from qutip.core.superoperator import vector_to_operator, operator_to_vector

def test_vector_to_operator_roundtrip_s2_1():
    """Lines 282-283: valid operator-ket in super format is converted back."""
    op = Qobj(np.array([[1.0, 3.0], [2.0, 4.0]]), dims=[[2], [2]])
    vec = operator_to_vector(op)
    assert vec.isoperket
    assert vec.superrep == 'super'
    out = vector_to_operator(vec)
    assert out.type == 'oper'
    assert out.dims == [[2], [2]]
    assert np.allclose(out.full(), op.full())

def test_vector_to_operator_not_operket_raises_s2_2():
    """Line 278-279: non operator-ket input raises TypeError."""
    op = Qobj(np.eye(2), dims=[[2], [2]])
    assert not op.isoperket
    with pytest.raises(TypeError, match='only defined for operator-kets'):
        vector_to_operator(op)

def test_vector_to_operator_wrong_superrep_raises_s2_3():
    """Line 280-281: operator-ket not in 'super' format raises TypeError."""
    op = Qobj(np.array([[1.0, 3.0], [2.0, 4.0]]), dims=[[2], [2]])
    vec = operator_to_vector(op)
    assert vec.isoperket
    vec.superrep = 'choi'
    assert vec.superrep != 'super'
    with pytest.raises(TypeError, match='only defined for operator-kets in super format'):
        vector_to_operator(vec)

# === Segment 3 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.superoperator import stack_columns

def test_stack_columns_raises_typeerror_for_non_data_layer_s3_1():
    with pytest.raises(TypeError) as excinfo:
        stack_columns([1, 2, 3])
    assert 'is not data-layer type' in str(excinfo.value)

def test_stack_columns_ndarray_ravels_fortran_order_s3_2():
    matrix = np.arange(6).reshape(2, 3)
    result = stack_columns(matrix)
    expected = matrix.ravel('F')[:, None]
    assert isinstance(result, np.ndarray)
    assert result.shape == (6, 1)
    assert np.array_equal(result, expected)

def test_stack_columns_data_layer_uses_column_stack_s3_3():
    matrix = _data.create(np.arange(6).reshape(2, 3))
    result = stack_columns(matrix)
    expected = _data.column_stack(matrix)
    assert isinstance(result, _data.Data)
    assert np.array_equal(result.to_array(), expected.to_array())

# === Segment 4 ===
import pytest
import qutip
from qutip.core import superoperator

def test_spre_raises_typeerror_for_non_operator_s4_1():
    ket = qutip.basis(2, 0)
    assert not ket.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        superoperator.spre(ket)

def test_spre_raises_typeerror_for_bra_s4_2():
    bra = qutip.basis(2, 0).dag()
    assert not bra.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        superoperator.spre(bra)

def test_spre_valid_operator_returns_superoperator_s4_3():
    op = qutip.sigmax()
    result = superoperator.spre(op)
    assert result.issuper
    assert result.superrep == 'super'
    assert result.dims == [op.dims, op.dims]

# === Segment 5 ===
import pytest
from qutip.core.superoperator import unstacked_index, stacked_index

def test_unstacked_index_returns_row_col_pair_s5_1():
    row, col = unstacked_index(3, 5)
    assert row == 2
    assert col == 1

def test_unstacked_index_first_element_s5_2():
    row, col = unstacked_index(4, 0)
    assert (row, col) == (0, 0)

def test_unstacked_index_roundtrip_with_stacked_index_s5_3():
    size = 5
    for index in range(size * size):
        row, col = unstacked_index(size, index)
        assert stacked_index(size, row, col) == index

def test_unstacked_index_roundtrip_rectangular_size_s5_4():
    size = 7
    for index in range(size * size):
        row, col = unstacked_index(size, index)
        assert 0 <= row < size
        assert 0 <= col < size
        assert stacked_index(size, row, col) == index

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip.core import superoperator

def test_scommutator_executes_line_476_s6_1():
    """Calling scommutator on a Qobj must execute its body (line 476)."""
    A = qutip.sigmax()
    result = superoperator.scommutator(A)
    expected = superoperator.spre(A) - superoperator.spost(A)
    assert result == expected
    assert result.type == 'super'

def test_scommutator_matches_commutator_action_s6_2():
    """scommutator(A) applied to a vectorized rho equals [A, rho]."""
    A = qutip.sigmaz()
    rho = qutip.sigmax()
    sup = superoperator.scommutator(A)
    vec_rho = superoperator.operator_to_vector(rho)
    out = sup * vec_rho
    expected = superoperator.operator_to_vector(A * rho - rho * A)
    assert out == expected

def test_scommutator_raises_on_non_qobj_s6_3():
    """scommutator must reject non-quantum-object inputs."""
    with pytest.raises(TypeError):
        superoperator.scommutator(1.0)

def test_scommutator_raises_on_non_operator_s6_4():
    """scommutator must reject Qobjs that are not operators."""
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        superoperator.scommutator(ket)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip.core import data as _data
from qutip.core.dimensions import Compound, Dimensions, Space, SuperSpace
from qutip.core.superoperator import _to_tensor_of_super, reshuffle

def _make_super_qobj(dims):
    """Build a Qobj with the given dims and matching data shape."""
    dims_obj = Dimensions(dims)
    shape = dims_obj.shape
    data = _data.create(np.zeros(shape, dtype=complex))
    return qutip.Qobj(data, dims=dims_obj)

def test_to_tensor_of_super_not_super_raises_s7_1():
    dims = Dimensions(Space(2), Space(2))
    q_oper = _make_super_qobj(dims)
    assert not q_oper._dims[0].issuper
    with pytest.raises(TypeError, match='Reshuffling is only supported'):
        _to_tensor_of_super(q_oper)

def test_to_tensor_of_super_compound_simple_space_s7_2():
    ss1 = SuperSpace(Dimensions(Space(2), Space(2)))
    ss2 = SuperSpace(Dimensions(Space(3), Space(3)))
    comp = Compound(ss1, ss2)
    dims = Dimensions(comp, comp)
    q_oper = _make_super_qobj(dims)
    assert isinstance(q_oper._dims[0], Compound)
    result = _to_tensor_of_super(q_oper)
    assert result is not None
    assert result.shape == q_oper.shape

def test_to_tensor_of_super_compound_compound_space_s7_3():
    inner = Compound(Space(2), Space(3))
    ss = SuperSpace(Dimensions(inner, inner))
    ss2 = SuperSpace(Dimensions(Space(2), Space(2)))
    comp = Compound(ss, ss2)
    dims = Dimensions(comp, comp)
    q_oper = _make_super_qobj(dims)
    assert isinstance(q_oper._dims[0], Compound)
    result = _to_tensor_of_super(q_oper)
    assert result is not None
    assert result.shape == q_oper.shape

def test_to_tensor_of_super_compound_non_superspace_raises_s7_4():
    ss = SuperSpace(Dimensions(Space(2), Space(2)))
    plain = Space(3)
    comp_plain = Compound(Space(2), Space(3))
    ss_bad = SuperSpace(Dimensions(Space(2), Space(2)))
    comp = Compound(ss_bad, ss_bad)
    dims = Dimensions(comp, comp)
    q_oper = _make_super_qobj(dims)
    object.__setattr__(comp, 'spaces', (ss_bad, Space(2)))
    with pytest.raises(TypeError, match='Reshuffling is only supported for square'):
        _to_tensor_of_super(q_oper)

def test_to_tensor_of_super_compound_nonsquare_raises_s7_5():
    nonsquare = Dimensions(Space(2), Space(3))
    ss = SuperSpace(nonsquare)
    ss2 = SuperSpace(Dimensions(Space(2), Space(2)))
    comp = Compound(ss, ss2)
    dims = Dimensions(comp, comp)
    q_oper = _make_super_qobj(dims)
    assert not comp.spaces[0].oper.issquare
    with pytest.raises(TypeError, match='Reshuffling is only supported for square'):
        _to_tensor_of_super(q_oper)

def test_to_tensor_of_super_compound_nonstandard_space_raises_s7_6():
    inner_super = SuperSpace(Dimensions(Space(2), Space(2)))
    weird_dims = Dimensions(inner_super, inner_super)
    ss = SuperSpace(weird_dims)
    ss2 = SuperSpace(Dimensions(Space(2), Space(2)))
    comp = Compound(ss, ss2)
    dims = Dimensions(comp, comp)
    q_oper = _make_super_qobj(dims)
    space_dims = comp.spaces[0].oper.to_
    assert not isinstance(space_dims, Space) or isinstance(space_dims, SuperSpace)
    assert not isinstance(space_dims, Compound)
    with pytest.raises(NotImplementedError, match='non standard space'):
        _to_tensor_of_super(q_oper)

def test_to_tensor_of_super_superspace_compound_oper_s7_7():
    inner = Compound(Space(2), Space(3))
    ss = SuperSpace(Dimensions(inner, inner))
    dims = Dimensions(ss, ss)
    q_oper = _make_super_qobj(dims)
    assert isinstance(q_oper._dims[0], SuperSpace)
    assert isinstance(q_oper._dims[0].oper.to_, Compound)
    result = _to_tensor_of_super(q_oper)
    assert result is not None
    assert result.shape == q_oper.shape

def test_to_tensor_of_super_superspace_simple_oper_returns_same_s7_8():
    ss = SuperSpace(Dimensions(Space(2), Space(2)))
    dims = Dimensions(ss, ss)
    q_oper = _make_super_qobj(dims)
    assert isinstance(q_oper._dims[0], SuperSpace)
    assert not isinstance(q_oper._dims[0].oper.to_, Compound)
    result = _to_tensor_of_super(q_oper)
    assert result is q_oper

def test_reshuffle_operator_ket_simple_s7_9():
    ss = SuperSpace(Dimensions(Space(2), Space(2)))
    dims = Dimensions(Space(1), ss)
    shape = dims.shape
    data = _data.create(np.zeros(shape, dtype=complex))
    q_oper = qutip.Qobj(data, dims=dims)
    assert q_oper.type == 'operator-ket'
    result = reshuffle(q_oper)
    assert result is not None
    assert result.shape == q_oper.shape

# === Segment 8 ===
import numpy as np
import pytest
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo
from qutip.core import data as _data
from qutip.core.superoperator import liouvillian, lindblad_dissipator
import qutip

def _make_qobjevo():
    return QobjEvo([qutip.sigmaz()])

def test_liouvillian_data_only_with_qobjevo_raises_s8_1():
    H = _make_qobjevo()
    with pytest.raises(ValueError):
        liouvillian(H, data_only=True)

def test_liouvillian_data_only_with_qobjevo_cops_raises_s8_2():
    H = qutip.sigmaz()
    c_ops = [_make_qobjevo()]
    with pytest.raises(ValueError):
        liouvillian(H, c_ops, data_only=True)

def test_liouvillian_single_cop_not_list_s8_3():
    H = qutip.sigmaz()
    c_op = qutip.sigmam()
    L = liouvillian(H, c_op)
    assert isinstance(L, Qobj)
    assert L.dims == [[[2], [2]], [[2], [2]]]
    assert L.superrep == 'super'

def test_liouvillian_chi_length_mismatch_raises_s8_4():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmam(), qutip.sigmap()]
    with pytest.raises(ValueError):
        liouvillian(H, c_ops, chi=[0.1])

def test_liouvillian_no_h_no_cops_raises_s8_5():
    with pytest.raises(ValueError):
        liouvillian()

def test_liouvillian_no_h_with_cops_s8_6():
    c_ops = [qutip.sigmam()]
    L = liouvillian(None, c_ops)
    expected = lindblad_dissipator(c_ops[0])
    assert isinstance(L, Qobj)
    assert (L - expected).norm() < 1e-12

def test_liouvillian_no_h_with_cops_data_only_s8_7():
    c_ops = [qutip.sigmam()]
    data = liouvillian(None, c_ops, data_only=True)
    expected = lindblad_dissipator(c_ops[0]).data
    assert isinstance(data, _data.Data)
    assert _data.norm.frobenius(_data.sub(data, expected)) < 1e-12

def test_liouvillian_invalid_hamiltonian_type_raises_s8_8():
    H = qutip.sigmaz() * qutip.sigmaz()
    H = qutip.tensor(qutip.sigmaz(), qutip.sigmaz())
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        liouvillian(ket)

def test_liouvillian_with_qobjevo_hamiltonian_s8_9():
    H = _make_qobjevo()
    c_ops = [qutip.sigmam()]
    L = liouvillian(H, c_ops)
    assert isinstance(L, QobjEvo)

def test_liouvillian_with_qobjevo_cops_s8_10():
    H = qutip.sigmaz()
    c_ops = [_make_qobjevo()]
    L = liouvillian(H, c_ops)
    assert isinstance(L, QobjEvo)

def test_liouvillian_data_only_plain_s8_11():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    data = liouvillian(H, c_ops, data_only=True)
    assert isinstance(data, _data.Data)
    L = liouvillian(H, c_ops)
    assert _data.norm.frobenius(_data.sub(data, L.data)) < 1e-12

def test_liouvillian_chi_plain_s8_12():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    L0 = liouvillian(H, c_ops, chi=[0.0])
    L1 = liouvillian(H, c_ops, chi=[0.5])
    assert isinstance(L1, Qobj)
    assert (L1 - L0).norm() > 1e-12

# === Segment 9 ===
import pytest
from qutip.core import superoperator
from qutip.core.qobj import Qobj

def test_operator_to_vector_raises_on_super_type_s9_1():
    """Line 252: passing an object already in super representation raises TypeError."""
    op = Qobj([[1, 0], [0, 1]], dims=[[2], [2]])
    super_op = superoperator.spre(op)
    assert super_op.type == 'super'
    with pytest.raises(TypeError, match='Cannot convert object already'):
        superoperator.operator_to_vector(super_op)

def test_operator_to_vector_raises_on_operator_ket_s9_2():
    """Line 252: passing an 'operator-ket' raises TypeError."""
    op = Qobj([[1, 0], [0, 1]], dims=[[2], [2]])
    op_ket = superoperator.operator_to_vector(op)
    assert op_ket.type == 'operator-ket'
    with pytest.raises(TypeError, match='Cannot convert object already'):
        superoperator.operator_to_vector(op_ket)

def test_operator_to_vector_raises_on_operator_bra_s9_3():
    """Line 252: passing an 'operator-bra' raises TypeError."""
    op = Qobj([[1, 0], [0, 1]], dims=[[2], [2]])
    op_ket = superoperator.operator_to_vector(op)
    op_bra = op_ket.dag()
    assert op_bra.type == 'operator-bra'
    with pytest.raises(TypeError, match='Cannot convert object already'):
        superoperator.operator_to_vector(op_bra)

# === Segment 10 ===
import pytest
from qutip.core import superoperator

def test_spost_raises_typeerror_for_non_operator_s10_1():
    """Line 378: spost must raise TypeError when A is not an operator."""
    from qutip.core.qobj import Qobj
    from qutip.core import data as _data
    ket = Qobj(_data.Dense([[1], [0], [0]]), dims=[[3], [1]])
    assert not ket.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        superoperator.spost(ket)

def test_spost_returns_superoperator_for_operator_s10_2():
    """Postcondition check: spost on a valid operator returns a superoperator."""
    from qutip.core.qobj import Qobj
    from qutip.core import data as _data
    op = Qobj(_data.Dense([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), dims=[[3], [3]])
    assert op.isoper
    result = superoperator.spost(op)
    assert result.superrep == 'super'
    assert result.dims == [op.dims, op.dims]

# === Segment 11 ===
import pytest
from qutip.core.qobj import Qobj
from qutip.core.superoperator import reshuffle

def test_reshuffle_raises_typeerror_for_invalid_type_s11_1():
    """Line 591: reshuffle must raise TypeError for unsupported Qobj types."""
    ket = Qobj([[1], [0]], dims=[[2], [1]])
    assert ket.type == 'ket'
    with pytest.raises(TypeError) as excinfo:
        reshuffle(ket)
    assert "Reshuffling is only supported on type='super'" in str(excinfo.value)
    assert "or type='operator-ket'." in str(excinfo.value)

def test_reshuffle_raises_typeerror_for_bra_s11_2():
    """Line 591: also triggered for a bra Qobj."""
    bra = Qobj([[1, 0]], dims=[[1], [2]])
    assert bra.type == 'bra'
    with pytest.raises(TypeError):
        reshuffle(bra)
