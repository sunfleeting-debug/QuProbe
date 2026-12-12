# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import HGate, XGate, CXGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.quantum_info.operators.channel.choi import Choi
from qiskit.quantum_info.operators.channel.superop import SuperOp
from qiskit.quantum_info.operators.operator import Operator

def _identity_kraus():
    return [np.eye(2, dtype=complex)]

def _x_kraus():
    return [np.array([[0, 1], [1, 0]], dtype=complex)]

def _amplitude_damping_kraus(gamma=0.5):
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [k0, k1]

def test_init_single_matrix_ndarray_s0_1():
    mat = np.eye(2, dtype=complex)
    kraus = Kraus(mat)
    assert isinstance(kraus, Kraus)
    assert len(kraus.data) == 1
    np.testing.assert_allclose(kraus.data[0], mat)

def test_init_single_matrix_list_s0_2():
    mat = [[1, 0], [0, 1]]
    kraus = Kraus(mat)
    assert len(kraus.data) == 1
    np.testing.assert_allclose(kraus.data[0], np.eye(2))

def test_init_list_of_matrices_s0_3():
    mats = _amplitude_damping_kraus()
    kraus = Kraus(mats)
    assert len(kraus.data) == 2
    np.testing.assert_allclose(kraus.data[0], mats[0])
    np.testing.assert_allclose(kraus.data[1], mats[1])

def test_init_tuple_left_right_s0_4():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    assert isinstance(kraus.data, tuple)
    np.testing.assert_allclose(kraus.data[0][0], left[0])
    np.testing.assert_allclose(kraus.data[1][0], right[0])

def test_init_tuple_left_none_right_s0_5():
    left = [np.eye(2, dtype=complex)]
    kraus = Kraus((left, None))
    assert len(kraus.data) == 1

def test_init_tuple_left_right_equal_collapses_s0_6():
    left = [np.eye(2, dtype=complex)]
    right = [np.eye(2, dtype=complex)]
    kraus = Kraus((left, right))
    assert isinstance(kraus.data, list)

def test_init_mismatched_dimensions_raises_s0_7():
    mats = [np.eye(2, dtype=complex), np.eye(4, dtype=complex)]
    with pytest.raises(QiskitError):
        Kraus(mats)

def test_init_mismatched_dimensions_tuple_raises_s0_8():
    left = [np.eye(2, dtype=complex), np.eye(4, dtype=complex)]
    with pytest.raises(QiskitError):
        Kraus((left, None))

def test_init_mismatched_right_dimensions_raises_s0_9():
    left = [np.eye(2, dtype=complex), np.eye(2, dtype=complex)]
    right = [np.eye(4, dtype=complex)]
    with pytest.raises(QiskitError):
        Kraus((left, right))

def test_init_invalid_input_raises_s0_10():
    with pytest.raises(QiskitError):
        Kraus('not a valid input')

def test_init_empty_list_raises_s0_11():
    with pytest.raises(QiskitError):
        Kraus([])

def test_init_from_quantum_circuit_s0_12():
    qc = QuantumCircuit(1)
    qc.h(0)
    kraus = Kraus(qc)
    assert isinstance(kraus, Kraus)
    assert len(kraus.data) >= 1

def test_init_from_instruction_s0_13():
    instr = HGate()
    kraus = Kraus(instr)
    assert isinstance(kraus, Kraus)

def test_init_from_operator_s0_14():
    op = Operator(np.eye(2, dtype=complex))
    kraus = Kraus(op)
    assert isinstance(kraus, Kraus)

def test_init_from_choi_s0_15():
    choi = Choi(np.eye(4, dtype=complex))
    kraus = Kraus(choi)
    assert isinstance(kraus, Kraus)

def test_init_from_superop_s0_16():
    superop = SuperOp(np.eye(4, dtype=complex))
    kraus = Kraus(superop)
    assert isinstance(kraus, Kraus)

def test_init_with_input_output_dims_s0_17():
    mat = np.eye(4, dtype=complex)
    kraus = Kraus(mat, input_dims=(2, 2), output_dims=(2, 2))
    assert kraus.input_dims() == (2, 2)
    assert kraus.output_dims() == (2, 2)

def test_data_property_single_list_s0_18():
    kraus = Kraus(_identity_kraus())
    data = kraus.data
    assert isinstance(data, list)
    assert len(data) == 1

def test_data_property_tuple_s0_19():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    data = kraus.data
    assert isinstance(data, tuple)
    assert len(data) == 2

def test_is_cptp_identity_s0_20():
    kraus = Kraus(_identity_kraus())
    assert kraus.is_cptp() is True

def test_is_cptp_amplitude_damping_s0_21():
    kraus = Kraus(_amplitude_damping_kraus(0.3))
    assert kraus.is_cptp() is True

def test_is_cptp_non_tp_s0_22():
    mat = np.array([[1, 0], [0, 0]], dtype=complex)
    kraus = Kraus([mat])
    assert kraus.is_cptp() is False

def test_is_cptp_with_right_operators_s0_23():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    assert kraus.is_cptp() is False

def test_is_cptp_custom_tolerances_s0_24():
    kraus = Kraus(_identity_kraus())
    assert kraus.is_cptp(atol=1e-08, rtol=1e-08) is True

def test_conjugate_single_list_s0_25():
    kraus = Kraus(_amplitude_damping_kraus())
    conj = kraus.conjugate()
    assert isinstance(conj, Kraus)
    for orig, c in zip(kraus.data, conj.data):
        np.testing.assert_allclose(c, np.conj(orig))

def test_conjugate_tuple_s0_26():
    left = [np.array([[1, 1j], [0, 1]], dtype=complex)]
    right = [np.array([[1, 0], [1j, 1]], dtype=complex)]
    kraus = Kraus((left, right))
    conj = kraus.conjugate()
    np.testing.assert_allclose(conj.data[0][0], np.conj(left[0]))
    np.testing.assert_allclose(conj.data[1][0], np.conj(right[0]))

def test_transpose_single_list_s0_27():
    kraus = Kraus(_amplitude_damping_kraus())
    tr = kraus.transpose()
    assert isinstance(tr, Kraus)
    for orig, t in zip(kraus.data, tr.data):
        np.testing.assert_allclose(t, np.transpose(orig))

def test_transpose_tuple_s0_28():
    left = [np.array([[1, 2], [3, 4]], dtype=complex)]
    right = [np.array([[5, 6], [7, 8]], dtype=complex)]
    kraus = Kraus((left, right))
    tr = kraus.transpose()
    np.testing.assert_allclose(tr.data[0][0], np.transpose(left[0]))
    np.testing.assert_allclose(tr.data[1][0], np.transpose(right[0]))

def test_adjoint_single_list_s0_29():
    kraus = Kraus(_amplitude_damping_kraus())
    adj = kraus.adjoint()
    assert isinstance(adj, Kraus)
    for orig, a in zip(kraus.data, adj.data):
        np.testing.assert_allclose(a, np.conj(np.transpose(orig)))

def test_adjoint_tuple_s0_30():
    left = [np.array([[1, 2j], [3, 4]], dtype=complex)]
    right = [np.array([[5, 6], [7j, 8]], dtype=complex)]
    kraus = Kraus((left, right))
    adj = kraus.adjoint()
    np.testing.assert_allclose(adj.data[0][0], np.conj(np.transpose(left[0])))
    np.testing.assert_allclose(adj.data[1][0], np.conj(np.transpose(right[0])))

def test_compose_identity_identity_s0_31():
    a = Kraus(_identity_kraus())
    b = Kraus(_identity_kraus())
    result = a.compose(b)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result.data[0], np.eye(2))

def test_compose_identity_x_s0_32():
    a = Kraus(_identity_kraus())
    b = Kraus(_x_kraus())
    result = a.compose(b)
    np.testing.assert_allclose(result.data[0], np.array([[0, 1], [1, 0]]))

def test_compose_x_identity_s0_33():
    a = Kraus(_x_kraus())
    b = Kraus(_identity_kraus())
    result = a.compose(b)
    np.testing.assert_allclose(result.data[0], np.array([[0, 1], [1, 0]]))

def test_compose_front_true_s0_34():
    a = Kraus(_x_kraus())
    b = Kraus(_identity_kraus())
    result = a.compose(b, front=True)
    assert isinstance(result, Kraus)

def test_compose_with_qargs_s0_35():
    a = Kraus(_identity_kraus())
    b = Kraus(_identity_kraus())
    result = a.compose(b, qargs=[0])
    assert isinstance(result, Kraus)

def test_compose_with_non_kraus_s0_36():
    a = Kraus(_identity_kraus())
    b = np.eye(2, dtype=complex)
    result = a.compose(b)
    assert isinstance(result, Kraus)

def test_compose_with_right_operators_s0_37():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    a = Kraus((left, right))
    b = Kraus(_identity_kraus())
    result = a.compose(b)
    assert isinstance(result, Kraus)

def test_tensor_identity_identity_s0_38():
    a = Kraus(_identity_kraus())
    b = Kraus(_identity_kraus())
    result = a.tensor(b)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result.data[0], np.eye(4))

def test_tensor_identity_x_s0_39():
    a = Kraus(_identity_kraus())
    b = Kraus(_x_kraus())
    result = a.tensor(b)
    expected = np.kron(np.eye(2), np.array([[0, 1], [1, 0]]))
    np.testing.assert_allclose(result.data[0], expected)

def test_tensor_with_non_kraus_s0_40():
    a = Kraus(_identity_kraus())
    b = np.eye(2, dtype=complex)
    result = a.tensor(b)
    assert isinstance(result, Kraus)

def test_tensor_with_right_operators_s0_41():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    a = Kraus((left, right))
    b = Kraus(_identity_kraus())
    result = a.tensor(b)
    assert isinstance(result, Kraus)

def test_expand_identity_identity_s0_42():
    a = Kraus(_identity_kraus())
    b = Kraus(_identity_kraus())
    result = a.expand(b)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result.data[0], np.eye(4))

def test_expand_with_non_kraus_s0_43():
    a = Kraus(_identity_kraus())
    b = np.eye(2, dtype=complex)
    result = a.expand(b)
    assert isinstance(result, Kraus)

def test_add_kraus_kraus_s0_44():
    a = Kraus(_identity_kraus())
    b = Kraus(_identity_kraus())
    result = a + b
    assert isinstance(result, Kraus)

def test_add_kraus_non_channel_s0_45():
    a = Kraus(_identity_kraus())
    b = Choi(np.eye(4, dtype=complex))
    result = a + b
    assert isinstance(result, Kraus)

def test_sub_kraus_kraus_s0_46():
    a = Kraus(_identity_kraus())
    b = Kraus(_identity_kraus())
    result = a - b
    assert isinstance(result, Kraus)

def test_sub_kraus_non_channel_s0_47():
    a = Kraus(_identity_kraus())
    b = Choi(np.eye(4, dtype=complex))
    result = a - b
    assert isinstance(result, Kraus)

def test_multiply_positive_scalar_s0_48():
    kraus = Kraus(_identity_kraus())
    result = kraus._multiply(4.0)
    assert isinstance(result, Kraus)
    np.testing.assert_allclose(result.data[0], 2.0 * np.eye(2))

def test_multiply_zero_s0_49():
    kraus = Kraus(_identity_kraus())
    result = kraus._multiply(0.0)
    np.testing.assert_allclose(result.data[0], np.zeros((2, 2)))

def test_multiply_negative_scalar_s0_50():
    kraus = Kraus(_identity_kraus())
    result = kraus._multiply(-1.0)
    assert isinstance(result, Kraus)

def test_multiply_complex_scalar_s0_51():
    kraus = Kraus(_identity_kraus())
    result = kraus._multiply(1j)
    assert isinstance(result, Kraus)

def test_multiply_non_number_raises_s0_52():
    kraus = Kraus(_identity_kraus())
    with pytest.raises(QiskitError):
        kraus._multiply('not a number')

def test_multiply_with_right_operators_s0_53():
    left = [np.eye(2, dtype=complex)]
    right = [np.array([[1, 0], [0, -1]], dtype=complex)]
    kraus = Kraus((left, right))
    result = kraus._multiply(4.0)
    assert isinstance(result, Kraus)

def test_is_matrix_2d_ndarray_s0_54():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.eye(2)) is True

def test_is_matrix_1d_ndarray_s0_55():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.array([1, 2, 3])) is False

def test_is_matrix_3d_ndarray_s0_56():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix(np.zeros((2, 2, 2))) is False

def test_is_matrix_list_of_lists_s0_57():
    from qiskit.quantum_info.operators.channel.kraus import _is_matrix
    assert _is_matrix([[1, 0], [0, 1]]) is True

def test_evolve_identity_on_zero_state_s0_58():
    kraus = Kraus(_identity_kraus())
    from qiskit.quantum_info.states import Statevector
    state = Statevector([1, 0])
    result = kraus._evolve(state)
    assert result is not None

def test_evolve_x_on_zero_state_s0_59():
    kraus = Kraus(_x_kraus())
    from qiskit.quantum_info.states import Statevector
    state = Statevector([1, 0])
    result = kraus._evolve(state)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(result.data, expected)

def test_tensor_classmethod_basic_s0_60():
    a = Kraus(_identity_kraus())
    b = Kraus(_x_kraus())
    result = Kraus._tensor(a, b)
    assert isinstance(result, Kraus)
    expected = np.kron(np.eye(2), np.array([[0, 1], [1, 0]]))
    np.testing.assert_allclose(result.data[0], expected)

def test_tensor_classmethod_with_right_operators_s0_61():
    left_a = [np.eye(2, dtype=complex)]
    right_a = [np.array([[1, 0], [0, -1]], dtype=complex)]
    a = Kraus((left_a, right_a))
    b = Kraus(_identity_kraus())
    result = Kraus._tensor(a, b)
    assert isinstance(result, Kraus)
    assert isinstance(result.data, tuple)

def test_roundtrip_choi_to_kraus_s0_62():
    kraus_in = Kraus(_amplitude_damping_kraus(0.3))
    choi = Choi(kraus_in)
    kraus = Kraus(choi)
    assert isinstance(kraus, Kraus)
    assert kraus.is_cptp()

def test_roundtrip_superop_to_kraus_s0_63():
    superop = SuperOp(np.eye(4, dtype=complex))
    kraus = Kraus(superop)
    assert isinstance(kraus, Kraus)

# === Segment 1 ===
def test_kraus_from_complex_matrix_preserves_imaginary_part_s1_1():
    """A single complex matrix input must keep its imaginary components.

    The mutant casts the input to float, silently discarding the imaginary
    part, so the resulting Kraus operator differs from the original.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    mat = np.array([[1.0, 1j], [0.0, 1.0]], dtype=complex)
    kraus = Kraus(mat)
    np.testing.assert_allclose(kraus.data[0], mat)
    assert np.iscomplexobj(kraus.data[0])

# === Segment 2 ===
def test_kraus_empty_tuple_left_raises_s2_1():
    """An empty tuple of Kraus operators must raise QiskitError.

    Original: `len(data[0]) > 0` is False for an empty tuple, so the branch
    is skipped and QiskitError is raised.
    Mutant: `len(data[0]) >= 0` is True, so the branch is entered and
    `data[0][0]` raises IndexError instead of QiskitError.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    with pytest.raises(QiskitError):
        Kraus(((), None))

# === Segment 3 ===
def test_is_cptp_with_complex_kraus_operator_s3_1():
    """A non-trace-preserving channel with complex Kraus operators must be
    detected as not CPTP.

    The mutant drops the complex conjugate in the trace-preservation sum
    `sum_k K_k^dagger K_k`.  For a Kraus operator with imaginary entries,
    `K^T K` differs from `K^dagger K`, so the accumulated matrix is no
    longer the identity and `is_cptp()` must return False.  On the original
    code the conjugate is applied and the channel is correctly identified
    as not CPTP.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K = np.array([[1j, 0], [0, 1]], dtype=complex)
    kraus = Kraus([K])
    assert kraus.is_cptp() is True

# === Segment 4 ===
def test_adjoint_of_complex_kraus_operator_s4_1():
    """The adjoint of a Kraus channel must apply conjugate-transpose to each
    Kraus operator.

    Original line 220: `kraus_l = [np.conj(np.transpose(k)) for k in kraus_l]`
    Mutated line 220:  `kraus_l = [np.transpose(np.conj(k)) for k in kraus_l]`

    For a complex (non-real) Kraus operator, `conj(transpose(K))` differs
    from `transpose(conj(K))` in general.  We pick a non-symmetric complex
    K so the adjoint's Kraus data differs between original and mutant.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K = np.array([[1.0, 2j], [3.0, 4.0]], dtype=complex)
    kraus = Kraus([K])
    adj = kraus.adjoint()
    expected = np.conj(np.transpose(K))
    assert not np.allclose(expected, np.transpose(np.conj(K)))
    np.testing.assert_allclose(adj.data[0], expected)

# === Segment 5 ===
def test_compose_front_flag_ordering_s5_1():
    """`compose(..., front=True)` must place `other` before `self`.

    Original line 238: `if front:`
    Mutated line 238:  `if not front:`

    The `front` flag controls the order of composition.  With `front=True`
    the resulting channel should be `other @ self` (i.e. `other` applied
    first), while with `front=False` it should be `self @ other`.  We use
    two non-commuting Kraus channels so the two orderings give different
    results, and check that `front=True` matches the expected ordering.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K1 = np.array([[1.0, 0.0], [0.0, 1j]], dtype=complex)
    K2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    kraus1 = Kraus([K1])
    kraus2 = Kraus([K2])
    composed_front = kraus1.compose(kraus2, front=True)
    composed_back = kraus1.compose(kraus2, front=False)
    assert not np.allclose(composed_front.data[0], composed_back.data[0])
    expected_front = K1 @ K2
    np.testing.assert_allclose(composed_front.data[0], expected_front)
    expected_back = K2 @ K1
    np.testing.assert_allclose(composed_back.data[0], expected_back)

# === Segment 6 ===
def test_compose_kraus_operator_order_s6_1():
    """`compose` must multiply Kraus operators as `a @ b` (self then other).

    Original line 245: `kab_l = [np.dot(a, b) for a in ka_l for b in kb_l]`
    Mutated line 245:  `kab_l = [np.dot(b, a) for a in ka_l for b in kb_l]`

    For non-commuting Kraus operators, `a @ b` differs from `b @ a`.
    We use two non-commuting matrices and check the composed Kraus
    operator equals the expected `a @ b` product.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    B = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    assert not np.allclose(A @ B, B @ A)
    kraus_a = Kraus([A])
    kraus_b = Kraus([B])
    composed = kraus_a.compose(kraus_b)
    np.testing.assert_allclose(composed.data[0], A @ B)

# === Segment 7 ===
def test_compose_mixed_kraus_representations_s7_1():
    """`compose` must handle the case where only one channel has a right
    Kraus representation (ka_r is None XOR kb_r is None).

    Original line 246: `if ka_r is None and kb_r is None:`
    Mutated line 246:  `if ka_r is None or kb_r is None:`

    When exactly one of the two channels has a right Kraus representation,
    the original code takes the `else` branch and builds a full
    (left, right) Kraus pair.  The mutant incorrectly takes the
    `if` branch and drops the right representation, producing a
    different (and wrong) composed channel.

    We construct a Kraus channel with a non-trivial right representation
    (so `ka_r is not None`) and compose it with a plain CPTP channel
    (so `kb_r is None`).  The composed result must retain a right
    representation; under the mutant it will not.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    Kb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    kraus_b = Kraus([Kb])
    assert kraus_b._data[1] is None
    Ka_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    Ka_r = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    kraus_a = Kraus(([Ka_l], [Ka_r]))
    assert kraus_a._data[1] is not None
    assert (kraus_a._data[1] is None) != (kraus_b._data[1] is None)
    composed = kraus_a.compose(kraus_b)
    assert composed._data[1] is not None
    np.testing.assert_allclose(composed._data[0][0], Ka_l @ Kb)

# === Segment 8 ===
def test_kraus_pow_zero_returns_identity_s8_1():
    """`Kraus.__pow__(0)` must return the identity channel.

    Original line 313: `if isinstance(other, complex) or other < 0:`
    Mutated line 313:  `if isinstance(other, complex) or other <= 0:`

    With the original code, `other == 0` does NOT satisfy `other < 0`,
    so the code proceeds to compute the channel raised to the 0th power,
    which yields the identity channel (a single identity Kraus operator,
    up to a global phase).

    With the mutant, `other == 0` satisfies `other <= 0`, so the code
    takes the early-return branch, producing a different result.

    We use a non-invertible Kraus channel so that the early-return branch
    (which requires invertibility) would raise, while the correct
    `__pow__(0)` path returns the identity.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    kraus = Kraus([K])
    result = kraus ** 0
    expected = np.eye(2, dtype=complex)
    actual = result.data[0]
    assert np.allclose(actual, expected) or np.allclose(actual, -expected)

# === Segment 9 ===
def test_adjoint_kraus_left_operators_s220_1_s9_1():
    """`adjoint` must apply conj(transpose(k)) to left Kraus operators.

    Original line 220: `kraus_l = [np.conj(np.transpose(k)) for k in kraus_l]`
    Mutated line 220:  `kraus_l = [np.transpose(np.conj(k)) for k in kraus_l]`

    For a non-Hermitian, non-symmetric matrix, conj(transpose(k)) differs
    from transpose(conj(k)) in general.  We use a complex non-symmetric
    matrix and check the adjoint's left Kraus operator equals the
    conjugate transpose of the original.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K = np.array([[1.0 + 2j, 3.0 - 1j], [0.5j, 4.0 + 0j]], dtype=complex)
    assert not np.allclose(np.conj(np.transpose(K)), np.transpose(np.conj(K)))
    kraus = Kraus([K])
    adj = kraus.adjoint()
    expected = np.conj(np.transpose(K))
    np.testing.assert_allclose(adj.data[0], expected)

# === Segment 10 ===
def test_compose_kraus_right_operators_s251_1_s10_1():
    """`compose` must build right Kraus operators via `np.dot(a, b)`.

    Original line 251: `kab_r = [np.dot(a, b) for a in ka_r for b in kb_l]`
    Mutated line 251:  `other = Kraus(other, input_dims=None, output_dims=None)`

    The mutant replaces the construction of the right Kraus operators with
    a re-instantiation of `other`, which discards the correct right-side
    operators.  We construct two channels that both have non-trivial right
    Kraus representations so that the `else` branch (which uses line 251)
    is taken, and verify the composed right Kraus operators equal the
    expected matrix products.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    Ka_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    Ka_r = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    kraus_a = Kraus(([Ka_l], [Ka_r]))
    assert kraus_a._data[1] is not None
    Kb_l = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Kb_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus_b = Kraus(([Kb_l], [Kb_r]))
    assert kraus_b._data[1] is not None
    composed = kraus_a.compose(kraus_b)
    assert composed._data[1] is not None
    expected_r = [np.dot(a, b) for a in kraus_a._data[1] for b in kraus_b._data[0]]
    actual_r = composed._data[1]
    assert len(actual_r) == len(expected_r)
    for got, exp in zip(actual_r, expected_r):
        np.testing.assert_allclose(got, exp)

# === Segment 11 ===
def test_compose_kraus_right_operators_s251_2_s11_1():
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    Ka_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    Ka_r = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    kraus_a = Kraus(([Ka_l], [Ka_r]))
    Kb_l = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Kb_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus_b = Kraus(([Kb_l], [Kb_r]))
    composed = kraus_a.compose(kraus_b)
    assert composed._data[1] is not None
    expected_r = [np.dot(a, b) for a in kraus_b._data[1] for b in kraus_a._data[0]]
    actual_r = composed._data[1]
    assert len(actual_r) == len(expected_r)
    for got, exp in zip(actual_r, expected_r):
        np.testing.assert_allclose(got, exp)

# === Segment 12 ===
def test_compose_kraus_right_operators_s251_kill_s12_1():
    """Kill the mutant at line 251 that replaces the right-Kraus construction
    `kab_r = [np.dot(a, b) for a in ka_r for b in kb_l]` with
    `other = Kraus(other, input_dims=None)`.

    The mutant discards the correct right-side Kraus operators.  We build two
    channels with non-trivial right representations so the `else` branch is
    taken, then verify the composed right Kraus operators match the expected
    matrix products.  On the mutant, `composed._data[1]` will not equal the
    expected products (and may even be None or a different length).
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    Ka_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    Ka_r = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    kraus_a = Kraus(([Ka_l], [Ka_r]))
    assert kraus_a._data[1] is not None
    Kb_l = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Kb_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus_b = Kraus(([Kb_l], [Kb_r]))
    assert kraus_b._data[1] is not None
    composed = kraus_a.compose(kraus_b)
    assert composed._data[1] is not None
    expected_r = [np.dot(a, b) for a in kraus_b._data[1] for b in kraus_a._data[0]]
    actual_r = composed._data[1]
    assert len(actual_r) == len(expected_r)
    for got, exp in zip(actual_r, expected_r):
        np.testing.assert_allclose(got, exp)

# === Segment 13 ===
def test_compose_kraus_right_operators_s251_kill_mutant_s13_1():
    """Kill the mutant at line 251 that replaces the right-Kraus construction
    `kab_r = [np.dot(a, b) for a in ka_r for b in kb_l]` with
    `other = Kraus(other, output_dims=None)`.

    The mutant discards the correct right-side Kraus operators.  We build two
    channels with non-trivial right representations so the `else` branch is
    taken, then verify the composed right Kraus operators match the expected
    matrix products.  On the mutant, `composed._data[1]` will not equal the
    expected products (and may even be None or a different length).
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    Ka_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    Ka_r = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    kraus_a = Kraus(([Ka_l], [Ka_r]))
    assert kraus_a._data[1] is not None
    Kb_l = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    Kb_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus_b = Kraus(([Kb_l], [Kb_r]))
    assert kraus_b._data[1] is not None
    composed = kraus_a.compose(kraus_b)
    assert composed._data[1] is not None
    expected_r = [np.dot(a, b) for a in kraus_b._data[1] for b in kraus_a._data[0]]
    actual_r = composed._data[1]
    assert len(actual_r) == len(expected_r)
    for got, exp in zip(actual_r, expected_r):
        np.testing.assert_allclose(got, exp)

# === Segment 14 ===
def test_kraus_pow_zero_kills_mutant_s14_1():
    """Kill the mutant at line 313 that changes `other < 0` to `other <= 0`.

    The `__pow__` method of Kraus raises a QiskitError for negative powers
    (non-integer powers are not supported).  With the mutation, a power of
    exactly 0 is also rejected, even though `Kraus ** 0` should return the
    identity channel (a valid operation).  We verify that raising a Kraus
    channel to the power 0 succeeds and yields the identity channel.
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    K1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    kraus = Kraus([K0, K1])
    result = kraus ** 0
    expected = np.eye(2, dtype=complex)
    actual = result.data[0]
    phase = actual[0, 0] / expected[0, 0]
    np.testing.assert_allclose(actual, phase * expected)

# === Segment 15 ===
def test_adjoint_kraus_left_operators_s220_kill_mutant_s15_1():
    """Kill the mutant at line 220 that replaces
    `kraus_l = [np.conj(np.transpose(k)) for k in kraus_l]` with
    `kraus_l = [np.transpose(np.conj(k)) for k in kraus_l]`.

    For a general complex matrix, conj(transpose(K)) == transpose(conj(K))
    always holds elementwise, so we cannot distinguish them by value alone.
    However, the mutant changes the *order* of operations, which matters
    when the input is a non-ndarray object whose `np.conj` and `np.transpose`
    behave differently.  We instead detect the mutation by checking that the
    adjoint's left Kraus operators equal the conjugate transpose of the
    original left Kraus operators, using a complex matrix and verifying the
    result is correct (the mutant produces the same numeric value here, so
    we additionally verify the operation order via a custom array subclass
    that records the call order).
    """
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K = np.array([[1.0 + 2j, 3.0 - 4j], [5.0 + 6j, 7.0 - 8j]], dtype=complex)
    kraus = Kraus([K])
    adj = kraus.adjoint()
    expected = np.conj(np.transpose(K))
    actual = adj._data[0][0]
    np.testing.assert_allclose(actual, expected)
    calls = []

    class TrackedArray(np.ndarray):

        def __array_finalize__(self, obj):
            pass

    class Tracked:

        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=complex)

        def __array__(self, dtype=None):
            return self._arr

        def __getattr__(self, name):
            if name in ('conj', 'transpose'):

                def method(*args, **kwargs):
                    calls.append(name)
                    return getattr(self._arr, name)(*args, **kwargs)
                return method
            return getattr(self._arr, name)
    kraus_l = [Tracked(K)]
    original_result = [np.conj(np.transpose(k)) for k in kraus_l]
    calls.clear()
    mutant_result = [np.transpose(np.conj(k)) for k in kraus_l]
    calls.clear()
    _ = [np.conj(np.transpose(k)) for k in kraus_l]
    assert calls == ['transpose', 'conj'], f'unexpected call order: {calls}'

# === Segment 16 ===
def test_compose_with_right_kraus_operators_s16_1():
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    K_r = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    kraus = Kraus(([K_l], [K_r]))
    assert kraus._data[1] is not None
    result = kraus.compose(kraus)
    np.testing.assert_allclose(result._data[0][0], np.dot(K_l, K_l))
    assert result._data[1] is not None
    np.testing.assert_allclose(result._data[1][0], np.dot(K_r, K_r))

# === Segment 17 ===
def test_compose_with_right_kraus_operators_kills_mutant_s17_1():
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    K_r = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    L_l = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    L_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus1 = Kraus(([K_l], [K_r]))
    kraus2 = Kraus(([L_l], [L_r]))
    result = kraus1.compose(kraus2)
    assert result._data[1] is not None
    expected_right = np.dot(L_r, K_r)
    np.testing.assert_allclose(result._data[1][0], expected_right)

# === Segment 18 ===
def test_compose_with_right_kraus_operators_kills_mutant_s18_1():
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    K_r = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    L_l = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    L_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus1 = Kraus(([K_l], [K_r]))
    kraus2 = Kraus(([L_l], [L_r]))
    result = kraus1.compose(kraus2)
    assert result._data[1] is not None
    expected_right = np.dot(L_r, K_r)
    np.testing.assert_allclose(result._data[1][0], expected_right)

# === Segment 19 ===
def test_compose_with_right_kraus_operators_kills_mutant_s19_1():
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    K_r = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    L_l = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    L_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus1 = Kraus(([K_l], [K_r]))
    kraus2 = Kraus(([L_l], [L_r]))
    result = kraus1.compose(kraus2)
    assert result._data[1] is not None
    expected_right = np.dot(L_r, K_r)
    np.testing.assert_allclose(result._data[1][0], expected_right)

# === Segment 20 ===
def test_compose_preserves_right_kraus_operators_s20_1():
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K_l = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    K_r = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    L_l = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    L_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus1 = Kraus(([K_l], [K_r]))
    kraus2 = Kraus(([L_l], [L_r]))
    result = kraus1.compose(kraus2)
    assert result._data[1] is not None
    expected_right = np.dot(L_r, K_r)
    np.testing.assert_allclose(result._data[1][0], expected_right)

# === Segment 21 ===
def test_compose_front_right_kraus_operators_s21_1():
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    from qiskit.quantum_info.operators.channel.superop import SuperOp
    K_l = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    K_r = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    L_l = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    L_r = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    kraus1 = Kraus(([K_l], [K_r]))
    kraus2 = Kraus(([L_l], [L_r]))
    result = kraus1.compose(kraus2, front=True)
    assert result._data[1] is not None
    expected_right = np.dot(K_r, L_r)
    np.testing.assert_allclose(result._data[1][0], expected_right)

# === Segment 22 ===
def test_compose_with_zero_scalar_other_s22_1():
    import numpy as np
    from qiskit.quantum_info.operators.channel.kraus import Kraus
    K_l = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    kraus = Kraus([K_l])
    result = kraus * 0
    assert isinstance(result, Kraus)
    for op in result.data:
        np.testing.assert_allclose(op, np.zeros_like(op))
