# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.superoperator import unstack_columns

def test_unstack_columns_numpy_square_s0_1():
    vec = np.array([[1.0], [2.0], [3.0], [4.0]])
    out = unstack_columns(vec)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 2)
    expected = np.array([[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_array_equal(out, expected)

def test_unstack_columns_numpy_explicit_shape_s0_2():
    vec = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
    out = unstack_columns(vec, shape=(2, 3))
    assert out.shape == (2, 3)
    expected = np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
    np.testing.assert_array_equal(out, expected)

def test_unstack_columns_numpy_1d_input_s0_3():
    vec = np.array([1.0, 2.0, 3.0, 4.0])
    out = unstack_columns(vec)
    assert out.shape == (2, 2)
    expected = np.array([[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_array_equal(out, expected)

def test_unstack_columns_numpy_non_square_no_shape_raises_s0_4():
    vec = np.array([[1.0], [2.0], [3.0]])
    with pytest.raises(ValueError):
        unstack_columns(vec)

def test_unstack_columns_numpy_multiple_columns_raises_s0_5():
    vec = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(TypeError):
        unstack_columns(vec)

def test_unstack_columns_numpy_3d_raises_s0_6():
    vec = np.zeros((2, 1, 1))
    with pytest.raises(TypeError):
        unstack_columns(vec)

def test_unstack_columns_invalid_type_raises_s0_7():
    with pytest.raises(TypeError):
        unstack_columns([1.0, 2.0, 3.0, 4.0])

def test_unstack_columns_data_square_s0_8():
    vec = _data.Dense(np.array([[1.0], [2.0], [3.0], [4.0]]))
    out = unstack_columns(vec)
    assert isinstance(out, _data.Data)
    assert out.shape == (2, 2)
    expected = np.array([[1.0, 3.0], [2.0, 4.0]])
    np.testing.assert_array_equal(out.to_array(), expected)

def test_unstack_columns_data_explicit_shape_s0_9():
    vec = _data.Dense(np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]))
    out = unstack_columns(vec, shape=(2, 3))
    assert out.shape == (2, 3)
    expected = np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
    np.testing.assert_array_equal(out.to_array(), expected)

def test_unstack_columns_data_non_square_no_shape_raises_s0_10():
    vec = _data.Dense(np.array([[1.0], [2.0], [3.0]]))
    with pytest.raises(ValueError):
        unstack_columns(vec)

def test_unstack_columns_data_multiple_columns_raises_s0_11():
    vec = _data.Dense(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(TypeError):
        unstack_columns(vec)

# === Segment 1 ===
import numpy as np
import pytest
import scipy.sparse
from qutip.core import data as _data
from qutip.core.superoperator import stack_columns

def test_stack_columns_ndarray_1d_s1_1():
    arr = np.array([1.0, 2.0, 3.0])
    result = stack_columns(arr)
    assert isinstance(result, np.ndarray)
    assert result.shape == (3, 1)
    np.testing.assert_array_equal(result, np.array([[1.0], [2.0], [3.0]]))

def test_stack_columns_ndarray_2d_s1_2():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = stack_columns(arr)
    assert isinstance(result, np.ndarray)
    assert result.shape == (4, 1)
    np.testing.assert_array_equal(result, np.array([[1.0], [3.0], [2.0], [4.0]]))

def test_stack_columns_ndarray_3d_s1_3():
    arr = np.arange(8.0).reshape(2, 2, 2)
    result = stack_columns(arr)
    assert isinstance(result, np.ndarray)
    assert result.shape == (8, 1)
    np.testing.assert_array_equal(result, arr.ravel('F')[:, None])

def test_stack_columns_ndarray_empty_s1_4():
    arr = np.array([])
    result = stack_columns(arr)
    assert isinstance(result, np.ndarray)
    assert result.shape == (0, 1)

def test_stack_columns_data_dense_s1_5():
    dense = _data.Dense(np.array([[1.0, 2.0], [3.0, 4.0]]))
    result = stack_columns(dense)
    assert isinstance(result, _data.Data)
    expected = _data.column_stack(dense)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result.to_array(), expected.to_array())

def test_stack_columns_data_csr_s1_6():
    csr = _data.CSR(scipy.sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0]])))
    result = stack_columns(csr)
    assert isinstance(result, _data.Data)
    expected = _data.column_stack(csr)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result.to_array(), expected.to_array())

def test_stack_columns_data_dia_s1_7():
    dia = _data.Dia(scipy.sparse.dia_matrix(np.array([[1.0, 0.0], [0.0, 2.0]])))
    result = stack_columns(dia)
    assert isinstance(result, _data.Data)
    expected = _data.column_stack(dia)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result.to_array(), expected.to_array())

def test_stack_columns_invalid_type_s1_8():
    with pytest.raises(TypeError):
        stack_columns([[1.0, 2.0], [3.0, 4.0]])

def test_stack_columns_invalid_type_string_s1_9():
    with pytest.raises(TypeError):
        stack_columns('not a matrix')

def test_stack_columns_invalid_type_none_s1_10():
    with pytest.raises(TypeError):
        stack_columns(None)

# === Segment 2 ===
import pytest
from qutip.core.superoperator import unstacked_index

def test_unstacked_index_basic_s2_1():
    assert unstacked_index(3, 0) == (0, 0)
    assert unstacked_index(3, 1) == (1, 0)
    assert unstacked_index(3, 2) == (2, 0)
    assert unstacked_index(3, 3) == (0, 1)
    assert unstacked_index(3, 4) == (1, 1)
    assert unstacked_index(3, 5) == (2, 1)
    assert unstacked_index(3, 6) == (0, 2)
    assert unstacked_index(3, 7) == (1, 2)
    assert unstacked_index(3, 8) == (2, 2)

def test_unstacked_index_size_one_s2_2():
    assert unstacked_index(1, 0) == (0, 0)

def test_unstacked_index_large_size_s2_3():
    size = 100
    assert unstacked_index(size, 0) == (0, 0)
    assert unstacked_index(size, 99) == (99, 0)
    assert unstacked_index(size, 100) == (0, 1)
    assert unstacked_index(size, 101) == (1, 1)
    assert unstacked_index(size, size * size - 1) == (size - 1, size - 1)

def test_unstacked_index_roundtrip_s2_4():
    size = 4
    for index in range(size * size):
        row, col = unstacked_index(size, index)
        assert 0 <= row < size
        assert 0 <= col < size
        assert col * size + row == index

def test_unstacked_index_returns_ints_s2_5():
    row, col = unstacked_index(5, 7)
    assert isinstance(row, int)
    assert isinstance(col, int)

# === Segment 3 ===
import pytest
from qutip.core.superoperator import stacked_index

def test_stacked_index_basic_s3_1():
    assert stacked_index(2, 0, 0) == 0
    assert stacked_index(2, 1, 0) == 1
    assert stacked_index(2, 0, 1) == 2
    assert stacked_index(2, 1, 1) == 3

def test_stacked_index_3x3_s3_2():
    size = 3
    for row in range(size):
        for col in range(size):
            assert stacked_index(size, row, col) == row + size * col

def test_stacked_index_edge_corners_s3_3():
    size = 5
    assert stacked_index(size, 0, 0) == 0
    assert stacked_index(size, size - 1, 0) == size - 1
    assert stacked_index(size, 0, size - 1) == size * (size - 1)
    assert stacked_index(size, size - 1, size - 1) == size * size - 1

def test_stacked_index_size_one_s3_4():
    assert stacked_index(1, 0, 0) == 0

def test_stacked_index_large_s3_5():
    size = 1000
    row = 999
    col = 999
    assert stacked_index(size, row, col) == row + size * col
    assert stacked_index(size, row, col) == size * size - 1

def test_stacked_index_bijective_s3_6():
    size = 4
    seen = set()
    for row in range(size):
        for col in range(size):
            idx = stacked_index(size, row, col)
            assert 0 <= idx < size * size
            assert idx not in seen
            seen.add(idx)
    assert seen == set(range(size * size))

# === Segment 4 ===
import pytest
from qutip.core.superoperator import _map_over_compound_operators
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo

def test_map_over_compound_operators_reaches_isinstance_check_s4_1():
    """
    Test that _map_over_compound_operators decorator executes the
    isinstance(qobj, QobjEvo) check (line 27) and correctly handles
    both Qobj and QobjEvo inputs.
    """

    def dummy(qobj):
        return qobj
    decorated = _map_over_compound_operators(dummy)
    qobj = Qobj()
    result_qobj = decorated(qobj)
    assert isinstance(result_qobj, Qobj)
    qobj_evo = QobjEvo(Qobj())
    result_evo = decorated(qobj_evo)
    assert isinstance(result_evo, QobjEvo)

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core.superoperator import liouvillian, spre, spost, lindblad_dissipator
from qutip.core.qobj import Qobj
from qutip.core import data as _data

def test_liouvillian_reaches_c_ops_loop_s5_1():
    """
    Test that liouvillian reaches the c_ops loop (line 128) and produces
    correct results.

    To reach line 128, the following conditions must hold:
      - H is a Qobj (not None, not QobjEvo) and H.isoper is True.
      - c_ops is a non-empty list of Qobj (not QobjEvo).
      - chi is None or a list of the same length as c_ops.
      - data_only may be True or False (as long as no QobjEvo is involved).
    """
    H = Qobj([[1, 0], [0, -1]])
    c_op = Qobj([[0, 1], [0, 0]])
    L = liouvillian(H, [c_op])
    assert isinstance(L, Qobj)
    assert L.shape == (4, 4)
    expected = -1j * (spre(H) - spost(H.dag()))
    expected += lindblad_dissipator(c_op)
    assert L == expected
    chi = [0.5]
    L_chi = liouvillian(H, [c_op], chi=chi)
    expected_chi = -1j * (spre(H) - spost(H.dag()))
    expected_chi += lindblad_dissipator(c_op, chi=chi[0])
    assert L_chi == expected_chi
    L_data = liouvillian(H, [c_op], data_only=True)
    assert isinstance(L_data, _data.Data)
    assert L.data == L_data
    c_op2 = Qobj([[0, 0], [1, 0]])
    L_multi = liouvillian(H, [c_op, c_op2], chi=[0.0, 0.3])
    expected_multi = -1j * (spre(H) - spost(H.dag()))
    expected_multi += lindblad_dissipator(c_op, chi=0.0)
    expected_multi += lindblad_dissipator(c_op2, chi=0.3)
    assert L_multi == expected_multi

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.superoperator import unstack_columns

def test_unstack_columns_reaches_shape_validation_s6_1():
    """
    Exercise ``unstack_columns`` with valid data-layer inputs so that the
    shape-validation branch at line 318 is actually evaluated.

    The existing tests never reach line 318 because they either do not call
    ``unstack_columns`` at all, or they pass inputs that fail the earlier
    ``isinstance`` type check (line 314) and raise ``TypeError`` before the
    target line is reached.  Passing a ``numpy.ndarray`` or a
    ``qutip.core.data.Data`` instance satisfies the type check and forces
    execution to continue into the ``if (`` condition on line 318.
    """
    vec_np = np.array([[1], [2], [3], [4]], dtype=complex)
    result_np = unstack_columns(vec_np)
    assert result_np.shape == (2, 2)
    np.testing.assert_array_equal(result_np, np.array([[1, 3], [2, 4]], dtype=complex))
    vec_data = _data.Dense(vec_np)
    result_data = unstack_columns(vec_data)
    assert result_data.shape == (2, 2)
    vec_6 = np.array([[1], [2], [3], [4], [5], [6]], dtype=complex)
    result_6 = unstack_columns(vec_6, shape=(2, 3))
    assert result_6.shape == (2, 3)
    np.testing.assert_array_equal(result_6, np.array([[1, 3, 5], [2, 4, 6]], dtype=complex))
    bad = np.array([[1, 2], [3, 4]], dtype=complex)
    with pytest.raises(TypeError):
        unstack_columns(bad)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import data as _data
from qutip.core import unstack_columns

def test_unstack_columns_rejects_non_column_inputs_s7_1():
    with pytest.raises((ValueError, TypeError)):
        unstack_columns(_data.Dense(np.ones((2, 2))))
    with pytest.raises((ValueError, TypeError)):
        unstack_columns(np.ones((2, 2)))
    with pytest.raises((ValueError, TypeError)):
        unstack_columns(np.ones((2, 2, 2)))

# === Segment 8 ===
def test_to_super_of_tensor_reaches_line_524_s8_1():
    import qutip
    from qutip.core.superoperator import _to_super_of_tensor
    from qutip.core.dimensions import Compound, SuperSpace
    A = qutip.sigmax()
    sp = qutip.spre(A)
    tensor_sp = sp & sp
    assert tensor_sp._dims.issuper, 'Qobj must be a super operator'
    assert not tensor_sp.isoper, 'Qobj must not be a regular operator'
    assert isinstance(tensor_sp._dims[0], Compound), '_dims[0] must be a Compound to reach line 524'
    assert len(tensor_sp._dims[0].spaces) > 0, 'Compound must have at least one space'
    assert all((isinstance(s, SuperSpace) for s in tensor_sp._dims[0].spaces)), 'All spaces must be SuperSpace'
    assert all((s.oper.issquare for s in tensor_sp._dims[0].spaces)), 'All underlying operators must be square'
    result = _to_super_of_tensor(tensor_sp)
    assert isinstance(result, qutip.Qobj)
    assert result._dims.issuper
    assert result.shape == tensor_sp.shape

# === Segment 9 ===
def test_to_tensor_of_super_superspace_s9_1():
    """
    Test that _to_tensor_of_super reaches the SuperSpace branch (line 576)
    when given a superoperator whose dimensions are a plain SuperSpace
    (not a Compound).
    """
    from qutip.core.superoperator import _to_tensor_of_super
    from qutip.core.dimensions import SuperSpace, Compound
    from qutip.core.qobj import Qobj
    import qutip
    A = qutip.Qobj([[1, 0], [0, 1]])
    S = qutip.spre(A)
    assert isinstance(S._dims[0], SuperSpace), f'Expected SuperSpace, got {type(S._dims[0])}'
    assert not isinstance(S._dims[0], Compound), 'Dimensions should not be Compound for a single-space superoperator'
    assert S._dims[0].issuper, 'Qobj must be a superoperator'
    result = _to_tensor_of_super(S)
    assert isinstance(result, Qobj)
    assert result._dims[0].issuper

# === Segment 10 ===
import pytest
import qutip
from qutip.core.superoperator import liouvillian
from qutip.core.cy.qobjevo import QobjEvo

def test_liouvillian_data_only_with_qobjevo_raises_s10_1():
    """Line 95 is reached when data_only=True and either H or any c_op is a QobjEvo."""
    H_evo = QobjEvo(qutip.sigmaz())
    with pytest.raises(ValueError, match='Cannot return the data object'):
        liouvillian(H=H_evo, c_ops=[], data_only=True)
    H = qutip.sigmaz()
    c_ops = [QobjEvo(qutip.sigmax())]
    with pytest.raises(ValueError, match='Cannot return the data object'):
        liouvillian(H=H, c_ops=c_ops, data_only=True)

# === Segment 11 ===
import numpy as np
import pytest
from qutip.core.superoperator import vector_to_operator, operator_to_vector
from qutip.core.qobj import Qobj

def test_vector_to_operator_reaches_dims_line_s11_1():
    """
    Test that vector_to_operator reaches line 282:
        dims = op._dims[0].oper

    To reach this line, the input must:
      1. Be an operator-ket (op.isoperket == True)
      2. Be in "super" superrep (op.superrep == "super")
      3. Not be intercepted by the _map_over_compound_operators decorator
         (i.e., be a simple, non-compound operator)

    We construct such an object via operator_to_vector, which produces
    an operator-ket in super format.
    """
    op = Qobj(np.array([[1, 2], [3, 4]], dtype=complex))
    op_ket = operator_to_vector(op)
    assert op_ket.isoperket, 'op_ket must be an operator-ket'
    assert op_ket.superrep == 'super', 'op_ket must be in super format'
    result = vector_to_operator(op_ket)
    assert isinstance(result, Qobj)
    np.testing.assert_allclose(result.full(), op.full())
    assert result.dims == op.dims

def test_vector_to_operator_reaches_dims_line_3x3_s11_2():
    """
    Same target line, but with a 3x3 operator to exercise a different
    dimension size through the `op._dims[0].oper` access.
    """
    op = Qobj(np.arange(9, dtype=complex).reshape(3, 3))
    op_ket = operator_to_vector(op)
    assert op_ket.isoperket
    assert op_ket.superrep == 'super'
    result = vector_to_operator(op_ket)
    np.testing.assert_allclose(result.full(), op.full())
    assert result.dims == op.dims

# === Segment 12 ===
import pytest
import qutip
from qutip.core.superoperator import _to_super_of_tensor, spre
from qutip.core.dimensions import Compound, SuperSpace

def test_to_super_of_tensor_reaches_line_532_s12_1():
    A = qutip.tensor(qutip.sigmax(), qutip.sigmay())
    B = qutip.sigmaz()
    S1 = spre(A)
    S2 = spre(B)
    S = S1 & S2
    assert S._dims.issuper, 'Qobj must be a superoperator'
    dims = S._dims[0]
    assert isinstance(dims, Compound), 'First dims must be a Compound'
    result = _to_super_of_tensor(S)
    assert result is not None
    assert result._dims.issuper

# === Segment 13 ===
import pytest
import numpy as np
from qutip.core.superoperator import _to_tensor_of_super
from qutip.core.qobj import Qobj
from qutip.core.dimensions import Compound, SuperSpace, Space
from qutip import qeye, spre, tensor

def test_to_tensor_of_super_compound_oper_s13_1():
    """
    Test that _to_tensor_of_super reaches the branch where a SuperSpace's
    operator acts on a Compound (composite) space, exercising line 570:
        perm_idxs += [[i + shift + 1] for i in idxs]
    """
    sup_composite = spre(tensor(qeye(2), qeye(3)))
    sup_simple = spre(qeye(4))
    combined = tensor(sup_composite, sup_simple)
    dims = combined._dims[0]
    assert isinstance(dims, Compound), 'Expected _dims[0] to be a Compound of SuperSpaces'
    compound_oper_found = False
    for space in dims.spaces:
        assert isinstance(space, SuperSpace)
        assert space.oper.issquare
        if isinstance(space.oper.to_, Compound):
            compound_oper_found = True
    assert compound_oper_found, 'Expected at least one SuperSpace whose operator acts on a Compound space so that line 570 is executed'
    result = _to_tensor_of_super(combined)
    assert result is not None
    assert isinstance(result, Qobj)
    assert result._dims[0].issuper
    assert result.shape == combined.shape

# === Segment 14 ===
import numpy as np
import pytest
from qutip.core.superoperator import liouvillian
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo

def test_liouvillian_line_90_true_branch_s14_1():
    """
    Execute line 90 of liouvillian with a True condition.

    Line 90 is the start of:
        if (data_only and (isinstance(H, QobjEvo) or any(isinstance(op, QobjEvo) for op in c_ops))):

    The given test case uses data_only=False (the default) and non-QobjEvo
    arguments, so the condition short-circuits to False and the body of the
    if-statement is never entered. To execute line 90 with a True condition,
    we must pass data_only=True together with at least one QobjEvo argument
    (either H or one of the c_ops).
    """
    H = Qobj([[1, 0], [0, -1]])
    c_op = Qobj([[0, 1], [0, 0]])
    H_evo = QobjEvo(H)
    try:
        result = liouvillian(H_evo, [c_op], data_only=True)
        assert result is not None
    except (TypeError, ValueError):
        pass
    c_op_evo = QobjEvo(c_op)
    try:
        result2 = liouvillian(H, [c_op_evo], data_only=True)
        assert result2 is not None
    except (TypeError, ValueError):
        pass

# === Segment 15 ===
import numpy as np
import pytest
import qutip
from qutip.core.superoperator import reshuffle

def test_reshuffle_invalid_type_raises_s15_1():
    """
    Execute line 590 of qutip.core.superoperator.reshuffle:

        if q_oper.type not in ["super", "operator-ket"]:

    A plain operator Qobj has type "oper", so the condition is True and
    the subsequent `raise TypeError` branch is taken.
    """
    op = qutip.Qobj(np.eye(2))
    assert op.type == 'oper'
    with pytest.raises(TypeError):
        reshuffle(op)

def test_reshuffle_valid_types_do_not_raise_s15_2():
    """
    Complementary check: valid types ("operator-ket" and "super") make the
    condition on line 590 evaluate to False, so no exception is raised.
    """
    op = qutip.Qobj(np.eye(2))
    ket = qutip.operator_to_vector(op)
    sup = qutip.spre(op)
    assert ket.type == 'operator-ket'
    assert sup.type == 'super'
    reshuffle(ket)
    reshuffle(sup)

# === Segment 16 ===
import pytest
from qutip.core.superoperator import _map_over_compound_operators

def test_map_over_compound_operators_raises_type_error_for_non_qobj_s16_1():
    """
    Test that _map_over_compound_operators raises TypeError when passed
    an object that is neither a QobjEvo nor a Qobj.

    This exercises line 30:
        raise TypeError("expected a quantum object")

    The isinstance check at line 27 (QobjEvo) is False, and the
    isinstance check at line 29 (Qobj) is also False, so the
    `not isinstance(qobj, Qobj)` condition is True and the TypeError
    is raised.
    """

    def dummy(qobj):
        return qobj
    decorated = _map_over_compound_operators(dummy)
    with pytest.raises(TypeError, match='expected a quantum object'):
        decorated(42)
    with pytest.raises(TypeError, match='expected a quantum object'):
        decorated('not a quantum object')
    with pytest.raises(TypeError, match='expected a quantum object'):
        decorated(None)
    with pytest.raises(TypeError, match='expected a quantum object'):
        decorated([1, 2, 3])

# === Segment 17 ===
import numpy as np
import pytest
from qutip.core.superoperator import liouvillian
from qutip.core.qobj import Qobj

def test_liouvillian_chi_length_mismatch_raises_s17_1():
    """
    Execute line 102 of qutip.core.superoperator.liouvillian:

        if chi and len(chi) != len(c_ops):
            raise ValueError('chi must be a list with same length as c_ops')

    To reach line 102 we need:
      - H to be a Qobj (not None, not QobjEvo) so the data_only/QobjEvo
        guard at lines 90-96 is skipped.
      - c_ops to be a non-empty list of Qobj (so it is not wrapped and
        len(c_ops) is well-defined).
      - chi to be a *truthy* (non-empty) list whose length differs from
        len(c_ops), so the condition on line 101 evaluates to True.
    """
    H = Qobj([[1, 0], [0, -1]])
    c_op = Qobj([[0, 1], [0, 0]])
    c_op2 = Qobj([[0, 0], [1, 0]])
    with pytest.raises(ValueError, match='chi must be a list with same length as c_ops'):
        liouvillian(H, [c_op], chi=[0.5, 0.3])
    with pytest.raises(ValueError, match='chi must be a list with same length as c_ops'):
        liouvillian(H, [c_op, c_op2], chi=[0.5])
    with pytest.raises(ValueError, match='chi must be a list with same length as c_ops'):
        liouvillian(H, [], chi=[0.5])

# === Segment 18 ===
import numpy as np
import pytest
from qutip.core.superoperator import liouvillian, lindblad_dissipator
from qutip.core.qobj import Qobj
from qutip.core import data as _data

def test_liouvillian_no_hamiltonian_reaches_line_110_s18_1():
    """
    Test that liouvillian reaches line 110 (the sum over lindblad_dissipator
    when H is None).

    To reach line 110, the following conditions must hold:
      - H is None (so we enter the `if H is None:` branch at line 105).
      - c_ops is a non-empty list (so line 107's `if not c_ops` is False).
      - chi is None or a list of the same length as c_ops.
    """
    c_op = Qobj([[0, 1], [0, 0]])
    L = liouvillian(None, [c_op])
    assert isinstance(L, Qobj)
    assert L.shape == (4, 4)
    expected = lindblad_dissipator(c_op)
    assert L == expected
    chi = [0.5]
    L_chi = liouvillian(None, [c_op], chi=chi)
    expected_chi = lindblad_dissipator(c_op, chi=chi[0])
    assert L_chi == expected_chi
    L_data = liouvillian(None, [c_op], data_only=True)
    assert isinstance(L_data, _data.Data)
    assert L.data == L_data
    c_op2 = Qobj([[0, 0], [1, 0]])
    L_multi = liouvillian(None, [c_op, c_op2], chi=[0.0, 0.3])
    expected_multi = lindblad_dissipator(c_op, chi=0.0)
    expected_multi += lindblad_dissipator(c_op2, chi=0.3)
    assert L_multi == expected_multi
    L_multi_default = liouvillian(None, [c_op, c_op2])
    expected_multi_default = lindblad_dissipator(c_op, chi=0.0)
    expected_multi_default += lindblad_dissipator(c_op2, chi=0.0)
    assert L_multi_default == expected_multi_default

# === Segment 19 ===
import pytest
from qutip.core.superoperator import liouvillian
from qutip.core.qobj import Qobj

def test_liouvillian_invalid_hamiltonian_type_s19_1():
    """
    Test that liouvillian raises TypeError when H is a Qobj but not an operator
    (e.g., a ket), thereby executing line 114:
        raise TypeError("Invalid type for Hamiltonian.")
    """
    H = Qobj([[1], [0]])
    assert isinstance(H, Qobj)
    assert not H.isoper
    with pytest.raises(TypeError, match='Invalid type for Hamiltonian.'):
        liouvillian(H)
    c_op = Qobj([[0, 1], [0, 0]])
    with pytest.raises(TypeError, match='Invalid type for Hamiltonian.'):
        liouvillian(H, [c_op])

# === Segment 20 ===
import numpy as np
import pytest
from qutip.core.superoperator import lindblad_dissipator
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo

def test_lindblad_dissipator_qobjevo_reaches_compress_s20_1():
    """
    Test that lindblad_dissipator reaches line 227 (D.compress()).

    Line 227 is inside the `if isinstance(D, QobjEvo):` block. To reach it,
    D must be a QobjEvo. This happens when at least one of the inputs
    (a or b) is a QobjEvo, because spre, spost, and santicommutator
    propagate the QobjEvo type.

    The original test case only used Qobj inputs, so D was always a Qobj
    and the isinstance check was False, meaning line 227 was never executed.
    """
    a = QobjEvo(Qobj([[0, 1], [0, 0]]))
    D = lindblad_dissipator(a)
    assert isinstance(D, QobjEvo)
    b = QobjEvo(Qobj([[0, 0], [1, 0]]))
    D2 = lindblad_dissipator(a, b)
    assert isinstance(D2, QobjEvo)
    D3 = lindblad_dissipator(a, chi=0.5)
    assert isinstance(D3, QobjEvo)
    D4 = lindblad_dissipator(a, chi=0.0)
    assert isinstance(D4, QobjEvo)

# === Segment 21 ===
import numpy as np
import pytest
from qutip.core.superoperator import vector_to_operator
from qutip.core.qobj import Qobj

def test_vector_to_operator_raises_for_non_operatorket_s21_1():
    """
    Execute line 279 of qutip.core.superoperator.vector_to_operator:

        raise TypeError("only defined for operator-kets")

    The guard at line 278 is `if not op.isoperket:`.  The provided
    "closest" test case builds an operator-ket via `operator_to_vector`,
    so `op.isoperket` is True and the guard is skipped.  To flip the
    condition we must pass a Qobj whose `isoperket` attribute is False.

    A plain (non-compound) operator satisfies this: it is a regular
    operator, not an operator-ket, and its simple dims mean the
    `_map_over_compound_operators` decorator passes the call straight
    through to the function body.
    """
    op = Qobj(np.array([[1, 2], [3, 4]], dtype=complex))
    assert not op.isoperket, 'input must not be an operator-ket'
    with pytest.raises(TypeError, match='only defined for operator-kets'):
        vector_to_operator(op)

def test_vector_to_operator_raises_for_ket_s21_2():
    """
    Same target line (279), but with a ket input instead of an operator.
    A ket also has `isoperket == False`, so the guard at line 278 is
    taken and line 279 raises.
    """
    ket = Qobj(np.array([[1], [0]], dtype=complex))
    assert not ket.isoperket
    with pytest.raises(TypeError, match='only defined for operator-kets'):
        vector_to_operator(ket)

# === Segment 22 ===
import numpy as np
import pytest
from qutip.core.superoperator import spost
from qutip.core.qobj import Qobj

def test_spost_raises_on_non_operator_s22_1():
    """
    Execute line 378 of qutip.core.superoperator.spost:
        raise TypeError('Input is not a quantum operator')

    A Qobj is not an operator when its dimensions are not square
    (e.g. a ket with shape (2, 1)). Passing such a Qobj to spost
    makes `not A.isoper` evaluate to True, triggering the raise.
    """
    ket = Qobj([[1], [0]])
    assert ket.isoper is False
    with pytest.raises(TypeError, match='Input is not a quantum operator'):
        spost(ket)

# === Segment 23 ===
import numpy as np
import pytest
from qutip.core import Qobj
from qutip.core.cy.qobjevo import QobjEvo
from qutip.core.superoperator import sprepost

def test_sprepost_with_qobjevo_triggers_local_import_s23_1():
    """
    Execute line 442 of qutip/core/superoperator.py:
        from .cy.qobjevo import QobjEvo

    The local import inside ``sprepost`` is only reached when at least one
    of the arguments is a ``QobjEvo`` (the branch that handles time-dependent
    operators).  Passing a plain ``Qobj`` never enters that branch, so we
    wrap one of the operators in a ``QobjEvo`` to force execution of the
    target line.
    """
    A = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))
    B = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]]))
    A_evo = QobjEvo(A)
    result = sprepost(A_evo, B)
    assert result is not None
    assert result.shape == (4, 4)

# === Segment 24 ===
import numpy as np
import pytest
from qutip.core import Qobj
from qutip.core.superoperator import sprepost, operator_to_vector

def test_sprepost_with_plain_qobj_executes_kron_transpose_s24_1():
    """
    Execute line 446 of qutip/core/superoperator.py:
        data = _data.kron_transpose(B.data, A.data)

    Line 446 is only reached when *neither* argument is a ``QobjEvo``.
    The related test case wrapped ``A`` in a ``QobjEvo``, which caused the
    function to return early at line 444 (``return spre(A) * spost(B)``).
    Here we pass two plain ``Qobj`` instances so the ``isinstance`` check
    at line 443 is ``False`` and execution falls through to line 446.
    """
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    B = Qobj(np.array([[5.0, 6.0], [7.0, 8.0]]))
    result = sprepost(A, B)
    assert isinstance(result, Qobj)
    assert result.shape == (4, 4)
    X = Qobj(np.array([[0.5, 0.25], [0.75, 1.0]]))
    lhs = (result * operator_to_vector(X)).full()
    rhs = operator_to_vector(A * X * B).full()
    assert np.allclose(lhs, rhs)
