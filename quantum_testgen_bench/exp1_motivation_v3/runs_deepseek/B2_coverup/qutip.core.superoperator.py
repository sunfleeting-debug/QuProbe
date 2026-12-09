# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.core.superoperator import liouvillian, lindblad_dissipator
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo

def _make_qobj(dims, data):
    return Qobj(data, dims=dims)

def test_liouvillian_data_only_with_qobjevo_raises_s0_1():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    H_evo = QobjEvo(H)
    with pytest.raises(ValueError, match='Cannot return the data object'):
        liouvillian(H_evo, c_ops, data_only=True)
    with pytest.raises(ValueError, match='Cannot return the data object'):
        liouvillian(H, [QobjEvo(c_ops[0])], data_only=True)

def test_liouvillian_c_ops_normalization_s0_2():
    H = qutip.sigmaz()
    L = liouvillian(H, None)
    assert isinstance(L, Qobj)
    L2 = liouvillian(H, qutip.sigmam())
    assert isinstance(L2, Qobj)
    with pytest.raises(ValueError, match='chi must be a list'):
        liouvillian(H, [qutip.sigmam()], chi=[0.1, 0.2])

def test_liouvillian_no_hamiltonian_s0_3():
    with pytest.raises(ValueError, match='need an Hamiltonian'):
        liouvillian(None, [])
    c_ops = [qutip.sigmam(), qutip.sigmap()]
    L = liouvillian(None, c_ops)
    expected = sum((lindblad_dissipator(c) for c in c_ops))
    assert L == expected
    Ld = liouvillian(None, c_ops, data_only=True)
    assert Ld == expected.data

def test_liouvillian_invalid_hamiltonian_type_s0_4():
    H = qutip.tensor(qutip.sigmaz(), qutip.qeye(2))
    H_super = qutip.spre(H)
    with pytest.raises(TypeError, match='Invalid type for Hamiltonian'):
        liouvillian(H_super, [])

def test_liouvillian_qobjevo_path_s0_5():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmam()]
    H_evo = QobjEvo(H)
    L = liouvillian(H_evo, c_ops)
    assert isinstance(L, QobjEvo)
    L2 = liouvillian(H, [QobjEvo(c_ops[0])])
    assert isinstance(L2, QobjEvo)

def test_liouvillian_data_path_s0_6():
    H = qutip.sigmaz()
    c_ops = [qutip.sigmam(), qutip.sigmap()]
    L = liouvillian(H, c_ops)
    assert isinstance(L, Qobj)
    assert L.superrep == 'super'
    Ld = liouvillian(H, c_ops, data_only=True)
    assert Ld == L.data
    L_chi = liouvillian(H, c_ops, chi=[0.1, 0.2])
    assert isinstance(L_chi, Qobj)
    L_noc = liouvillian(H, [])
    assert isinstance(L_noc, Qobj)
    L_noc_d = liouvillian(H, [], data_only=True)
    assert L_noc_d == L_noc.data

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.superoperator import unstack_columns

def test_unstack_columns_rejects_non_data_layer_type_s1_1():
    with pytest.raises(TypeError) as excinfo:
        unstack_columns([1, 2, 3, 4])
    assert 'is not data-layer type' in str(excinfo.value)

def test_unstack_columns_rejects_data_with_multiple_columns_s1_2():
    mat = _data.create(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(TypeError) as excinfo:
        unstack_columns(mat)
    assert 'input is not a single column' in str(excinfo.value)

def test_unstack_columns_rejects_2d_ndarray_with_multiple_columns_s1_3():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(TypeError) as excinfo:
        unstack_columns(arr)
    assert 'input is not a single column' in str(excinfo.value)

def test_unstack_columns_rejects_ndarray_with_ndim_greater_than_2_s1_4():
    arr = np.zeros((2, 1, 2))
    with pytest.raises(TypeError) as excinfo:
        unstack_columns(arr)
    assert 'input is not a single column' in str(excinfo.value)

def test_unstack_columns_raises_when_no_shape_and_not_square_s1_5():
    arr = np.arange(3, dtype=float).reshape(3, 1)
    with pytest.raises(ValueError) as excinfo:
        unstack_columns(arr)
    assert 'input cannot be made square' in str(excinfo.value)

def test_unstack_columns_ndarray_infers_square_shape_s1_6():
    arr = np.arange(4, dtype=float).reshape(4, 1)
    out = unstack_columns(arr)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out, np.array([[0.0, 2.0], [1.0, 3.0]]))

def test_unstack_columns_ndarray_explicit_shape_s1_7():
    arr = np.arange(6, dtype=float).reshape(6, 1)
    out = unstack_columns(arr, shape=(2, 3))
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out, np.array([[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]))

def test_unstack_columns_data_infers_square_shape_s1_8():
    arr = np.arange(4, dtype=float).reshape(4, 1)
    vec = _data.create(arr)
    out = unstack_columns(vec)
    assert isinstance(out, _data.Data)
    assert out.shape == (2, 2)
    np.testing.assert_array_equal(out.to_array(), np.array([[0.0, 2.0], [1.0, 3.0]]))

def test_unstack_columns_data_explicit_shape_s1_9():
    arr = np.arange(6, dtype=float).reshape(6, 1)
    vec = _data.create(arr)
    out = unstack_columns(vec, shape=(2, 3))
    assert isinstance(out, _data.Data)
    assert out.shape == (2, 3)
    np.testing.assert_array_equal(out.to_array(), np.array([[0.0, 2.0, 4.0], [1.0, 3.0, 5.0]]))

# === Segment 2 ===
import numpy as np
import pytest
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo
from qutip.core.superoperator import sprepost, spre, spost
from qutip.core import data as _data
from qutip.core.dimensions import Dimensions, SuperSpace, Space

def test_sprepost_qobj_basic_s2_1():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    B = Qobj(np.array([[5.0, 6.0], [7.0, 8.0]]))
    result = sprepost(A, B)
    assert isinstance(result, Qobj)
    expected_data = np.kron(B.full().T, A.full())
    np.testing.assert_allclose(result.full(), expected_data)
    assert result.dims[0] == [B.dims[1], A.dims[0]]
    assert result.dims[1] == [B.dims[0], A.dims[1]]
    assert result.isherm == (A.isherm and B.isherm)

def test_sprepost_qobjevo_branch_s2_2():
    A = Qobj(np.array([[1.0, 0.0], [0.0, 1.0]]))
    B = QobjEvo(Qobj(np.array([[0.0, 1.0], [1.0, 0.0]])))
    result = sprepost(A, B)
    assert isinstance(result, QobjEvo)
    expected = spre(A) * spost(B)
    assert isinstance(expected, QobjEvo)
    t = 0.0
    np.testing.assert_allclose(result(t).full(), expected(t).full())

def test_sprepost_qobjevo_first_arg_s2_3():
    A = QobjEvo(Qobj(np.array([[1.0, 0.0], [0.0, 1.0]])))
    B = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    result = sprepost(A, B)
    assert isinstance(result, QobjEvo)
    expected = spre(A) * spost(B)
    t = 0.0
    np.testing.assert_allclose(result(t).full(), expected(t).full())

def test_sprepost_hermitian_flag_s2_4():
    A = Qobj(np.array([[1.0, 0.0], [0.0, 1.0]]), isherm=True)
    B = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]), isherm=True)
    result = sprepost(A, B)
    assert result.isherm is True
    A2 = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]), isherm=False)
    B2 = Qobj(np.array([[5.0, 6.0], [7.0, 8.0]]), isherm=False)
    result2 = sprepost(A2, B2)
    assert result2.isherm is False

def test_sprepost_dims_compound_s2_5():
    A = Qobj(np.eye(4), dims=[[2, 2], [2, 2]])
    B = Qobj(np.eye(4), dims=[[2, 2], [2, 2]])
    result = sprepost(A, B)
    assert result.dims[0] == [B.dims[1], A.dims[0]]
    assert result.dims[1] == [B.dims[0], A.dims[1]]
    assert result.shape == (16, 16)

# === Segment 3 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.superoperator import stack_columns

def test_stack_columns_ndarray_s3_1():
    matrix = np.arange(6).reshape(2, 3)
    result = stack_columns(matrix)
    expected = matrix.ravel('F')[:, None]
    assert isinstance(result, np.ndarray)
    assert result.shape == (6, 1)
    assert np.array_equal(result, expected)

def test_stack_columns_data_layer_s3_2():
    matrix = _data.Dense(np.arange(6).reshape(2, 3))
    result = stack_columns(matrix)
    expected = _data.column_stack(matrix)
    assert isinstance(result, _data.Data)
    assert result.shape == (6, 1)
    assert np.array_equal(result.to_array(), expected.to_array())

def test_stack_columns_invalid_type_raises_s3_3():
    with pytest.raises(TypeError) as excinfo:
        stack_columns([[1, 2], [3, 4]])
    assert 'is not data-layer type' in str(excinfo.value)

# === Segment 4 ===
import pytest
import numpy as np
import qutip
from qutip.core.superoperator import spost

def test_spost_raises_typeerror_for_ket_s4_1():
    ket = qutip.basis(2, 0)
    assert not ket.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        spost(ket)

def test_spost_raises_typeerror_for_bra_s4_2():
    bra = qutip.basis(2, 0).dag()
    assert not bra.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        spost(bra)

def test_spost_raises_typeerror_for_superoperator_s4_3():
    sup = qutip.spre(qutip.sigmaz())
    assert not sup.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        spost(sup)

def test_spost_returns_superoperator_for_square_operator_s4_4():
    A = qutip.sigmaz()
    assert A.isoper
    result = spost(A)
    assert result.superrep == 'super'
    B = qutip.sigmax()
    vec_B = qutip.operator_to_vector(B)
    expected = qutip.operator_to_vector(B * A)
    assert (result * vec_B - expected).norm() < 1e-12

# === Segment 5 ===
import pytest
import numpy as np
import qutip
from qutip.core.superoperator import spre

def test_spre_raises_typeerror_for_ket_s5_1():
    ket = qutip.basis(2, 0)
    assert not ket.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        spre(ket)

def test_spre_raises_typeerror_for_bra_s5_2():
    bra = qutip.basis(2, 0).dag()
    assert not bra.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        spre(bra)

def test_spre_raises_typeerror_for_superoperator_s5_3():
    sup = qutip.spre(qutip.sigmax())
    assert not sup.isoper
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        spre(sup)

def test_spre_returns_superoperator_for_square_operator_s5_4():
    A = qutip.sigmax()
    result = spre(A)
    assert result.type == 'super'
    assert result.superrep == 'super'
    assert result.dims == [[[2], [2]], [[2], [2]]]
    rho = qutip.rand_dm(2, seed=1)
    lhs = result * qutip.operator_to_vector(rho)
    rhs = qutip.operator_to_vector(A * rho)
    assert (lhs - rhs).norm() < 1e-12

# === Segment 6 ===
import pytest
from qutip.core.superoperator import unstacked_index

def test_unstacked_index_basic_s6_1():
    assert unstacked_index(3, 0) == (0, 0)
    assert unstacked_index(3, 1) == (1, 0)
    assert unstacked_index(3, 2) == (2, 0)
    assert unstacked_index(3, 3) == (0, 1)
    assert unstacked_index(3, 4) == (1, 1)
    assert unstacked_index(3, 5) == (2, 1)
    assert unstacked_index(3, 6) == (0, 2)
    assert unstacked_index(3, 7) == (1, 2)
    assert unstacked_index(3, 8) == (2, 2)

def test_unstacked_index_size_one_s6_2():
    assert unstacked_index(1, 0) == (0, 0)
    assert unstacked_index(1, 1) == (0, 1)
    assert unstacked_index(1, 5) == (0, 5)
    assert unstacked_index(1, 100) == (0, 100)

def test_unstacked_index_large_s6_3():
    assert unstacked_index(10, 99) == (9, 9)
    assert unstacked_index(10, 100) == (0, 10)
    assert unstacked_index(10, 123) == (3, 12)

def test_unstacked_index_returns_tuple_s6_4():
    result = unstacked_index(4, 7)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result == (3, 1)

def test_unstacked_index_roundtrip_s6_5():
    from qutip.core.superoperator import stacked_index
    for size in (1, 2, 3, 5, 10):
        for row in range(size):
            for col in range(size):
                idx = stacked_index(size, row, col)
                assert unstacked_index(size, idx) == (row, col)

# === Segment 7 ===
import numpy as np
import pytest
from qutip.core.qobj import Qobj
from qutip.core.superoperator import scommutator, spre, spost

def test_scommutator_returns_spre_minus_spost_s7_1():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    result = scommutator(A)
    expected = spre(A) - spost(A)
    assert isinstance(result, Qobj)
    assert result.dims == expected.dims
    assert np.allclose(result.full(), expected.full())

def test_scommutator_matches_commutator_action_s7_2():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    rho = Qobj(np.array([[0.5, 0.1], [0.2, 0.7]], dtype=complex))
    sup = scommutator(A)
    from qutip.core.superoperator import operator_to_vector, vector_to_operator
    vec = operator_to_vector(rho)
    out = vector_to_operator(sup * vec)
    expected = A * rho - rho * A
    assert np.allclose(out.full(), expected.full())

def test_scommutator_identity_is_zero_s7_3():
    A = Qobj(np.eye(3, dtype=complex))
    result = scommutator(A)
    assert np.allclose(result.full(), 0.0)

def test_scommutator_hermitian_operator_s7_4():
    A = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex))
    result = scommutator(A)
    expected = spre(A) - spost(A)
    assert np.allclose(result.full(), expected.full())

# === Segment 8 ===
import pytest
import numpy as np
from qutip.core.superoperator import _map_over_compound_operators
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo

def test_map_over_compound_operators_raises_type_error_for_non_qobj_s8_1():
    """Line 30: raise TypeError when input is neither QobjEvo nor Qobj."""

    @_map_over_compound_operators
    def identity_map(q):
        return q
    with pytest.raises(TypeError, match='expected a quantum object'):
        identity_map(42)
    with pytest.raises(TypeError, match='expected a quantum object'):
        identity_map('not a quantum object')
    with pytest.raises(TypeError, match='expected a quantum object'):
        identity_map(None)
    with pytest.raises(TypeError, match='expected a quantum object'):
        identity_map([1, 2, 3])

def test_map_over_compound_operators_passes_qobj_through_s8_2():
    """Line 31: a Qobj is passed directly to f."""

    @_map_over_compound_operators
    def identity_map(q):
        return q
    q = Qobj(np.eye(2))
    result = identity_map(q)
    assert result is q

def test_map_over_compound_operators_applies_to_qobjevo_s8_3():
    """Line 28: a QobjEvo is mapped via linear_map."""

    @_map_over_compound_operators
    def identity_map(q):
        return q
    q = Qobj(np.eye(2))
    evo = QobjEvo(q)
    result = identity_map(evo)
    assert isinstance(result, QobjEvo)
    assert np.allclose(result(0).full(), evo(0).full())

# === Segment 9 ===
import numpy as np
import pytest
import qutip
from qutip.core.superoperator import lindblad_dissipator
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo

def test_lindblad_dissipator_data_only_with_qobjevo_raises_s9_1():
    a = QobjEvo(qutip.sigmam())
    with pytest.raises(ValueError, match='Cannot return the data object'):
        lindblad_dissipator(a, data_only=True)

def test_lindblad_dissipator_data_only_with_qobjevo_b_raises_s9_2():
    a = qutip.sigmam()
    b = QobjEvo(qutip.sigmap())
    with pytest.raises(ValueError, match='Cannot return the data object'):
        lindblad_dissipator(a, b, data_only=True)

def test_lindblad_dissipator_chi_branch_s9_3():
    a = qutip.sigmam()
    b = qutip.sigmap()
    chi = 0.3
    D = lindblad_dissipator(a, b, chi=chi)
    expected = qutip.spre(a) * qutip.spost(b.dag()) * np.exp(1j * chi) - 0.5 * qutip.santicommutator(a.dag() * b)
    assert isinstance(D, Qobj)
    assert D.dims == expected.dims
    assert np.allclose(D.full(), expected.full())

def test_lindblad_dissipator_chi_zero_uses_else_branch_s9_4():
    a = qutip.sigmam()
    b = qutip.sigmap()
    D = lindblad_dissipator(a, b, chi=0)
    expected = qutip.spre(a) * qutip.spost(b.dag()) - 0.5 * qutip.santicommutator(a.dag() * b)
    assert np.allclose(D.full(), expected.full())

def test_lindblad_dissipator_b_none_defaults_to_a_s9_5():
    a = qutip.sigmam()
    D = lindblad_dissipator(a)
    expected = qutip.spre(a) * qutip.spost(a.dag()) - 0.5 * qutip.santicommutator(a.dag() * a)
    assert np.allclose(D.full(), expected.full())

def test_lindblad_dissipator_data_only_returns_data_s9_6():
    a = qutip.sigmam()
    b = qutip.sigmap()
    D = lindblad_dissipator(a, b, data_only=True)
    assert not isinstance(D, Qobj)
    D_qobj = Qobj(D, dims=[[[2], [2]], [[2], [2]]])
    expected = qutip.spre(a) * qutip.spost(b.dag()) - 0.5 * qutip.santicommutator(a.dag() * b)
    assert np.allclose(D_qobj.full(), expected.full())

def test_lindblad_dissipator_qobjevo_compress_s9_7():
    a = QobjEvo(qutip.sigmam())
    b = QobjEvo(qutip.sigmap())
    D = lindblad_dissipator(a, b)
    assert isinstance(D, QobjEvo)
    expected = qutip.spre(qutip.sigmam()) * qutip.spost(qutip.sigmap().dag()) - 0.5 * qutip.santicommutator(qutip.sigmam().dag() * qutip.sigmap())
    assert np.allclose(D(0).full(), expected.full())

# === Segment 10 ===
import numpy as np
import pytest
from qutip.core.qobj import Qobj
from qutip.core.superoperator import vector_to_operator, operator_to_vector

def test_vector_to_operator_roundtrip_s10_1():
    op = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    vec = operator_to_vector(op)
    assert vec.isoperket
    assert vec.superrep == 'super'
    out = vector_to_operator(vec)
    assert out.isoper
    assert out.dims == op.dims
    np.testing.assert_allclose(out.full(), op.full())

def test_vector_to_operator_raises_on_non_operator_ket_s10_2():
    op = Qobj(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert not op.isoperket
    with pytest.raises(TypeError, match='only defined for operator-kets'):
        vector_to_operator(op)

def test_vector_to_operator_raises_on_wrong_superrep_s10_3():
    op = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    vec = operator_to_vector(op)
    vec.superrep = 'choi'
    assert vec.isoperket
    assert vec.superrep != 'super'
    with pytest.raises(TypeError, match='only defined for operator-kets in super format'):
        vector_to_operator(vec)

# === Segment 11 ===
import pytest
import numpy as np
import qutip
from qutip.core.superoperator import operator_to_vector

def test_operator_to_vector_raises_for_super_type_s11_1():
    """Line 252: operator_to_vector must raise TypeError for 'super' type."""
    op = qutip.sigmax()
    sup = qutip.spre(op)
    assert sup.type == 'super'
    with pytest.raises(TypeError, match='Cannot convert object already'):
        operator_to_vector(sup)

def test_operator_to_vector_raises_for_operator_ket_s11_2():
    """Line 252: operator_to_vector must raise TypeError for 'operator-ket'."""
    op = qutip.sigmax()
    ket = operator_to_vector(op)
    assert ket.type == 'operator-ket'
    with pytest.raises(TypeError, match='Cannot convert object already'):
        operator_to_vector(ket)

def test_operator_to_vector_raises_for_operator_bra_s11_3():
    """Line 252: operator_to_vector must raise TypeError for 'operator-bra'."""
    op = qutip.sigmax()
    ket = operator_to_vector(op)
    bra = ket.dag()
    assert bra.type == 'operator-bra'
    with pytest.raises(TypeError, match='Cannot convert object already'):
        operator_to_vector(bra)

def test_operator_to_vector_valid_oper_s11_4():
    """Sanity check: valid 'oper' input is converted to 'operator-ket'."""
    op = qutip.sigmax()
    assert op.type == 'oper'
    vec = operator_to_vector(op)
    assert vec.type == 'operator-ket'
    assert vec.shape == (4, 1)
    np.testing.assert_allclose(vec.full().ravel(), op.full().ravel(order='F'))
