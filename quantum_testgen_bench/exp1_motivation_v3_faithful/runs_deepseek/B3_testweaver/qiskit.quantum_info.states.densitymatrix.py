# === Segment 0 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector

def test_to_statevector_pure_state_s0_1():
    """A pure density matrix should return the corresponding statevector."""
    psi = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.allclose(sv.data, psi)

def test_to_statevector_pure_superposition_s0_2():
    """A pure superposition state should round-trip correctly."""
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    overlap = np.abs(np.vdot(sv.data, psi))
    assert np.isclose(overlap, 1.0)

def test_to_statevector_bell_state_s0_3():
    """A 2-qubit Bell state should be recovered."""
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    overlap = np.abs(np.vdot(sv.data, psi))
    assert np.isclose(overlap, 1.0)

def test_to_statevector_mixed_state_raises_s0_4():
    """A mixed state should raise QiskitError."""
    dm = DensityMatrix(np.eye(2) / 2)
    with pytest.raises(QiskitError):
        dm.to_statevector()

def test_to_statevector_non_hermitian_raises_s0_5():
    """A non-hermitian matrix should raise QiskitError."""
    data = np.array([[0.5, 0.5], [0.0, 0.5]], dtype=complex)
    dm = DensityMatrix(data)
    with pytest.raises(QiskitError):
        dm.to_statevector()

def test_to_statevector_custom_tolerances_s0_6():
    """Custom atol/rtol should be accepted and used."""
    psi = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    sv = dm.to_statevector(atol=1e-10, rtol=1e-10)
    assert isinstance(sv, Statevector)
    assert np.allclose(sv.data, psi)

def test_to_statevector_almost_pure_within_tolerance_s0_7():
    """A nearly pure state within tolerance should still convert."""
    psi = np.array([1, 0], dtype=complex)
    data = np.outer(psi, psi.conj())
    data = data + np.array([[0.0, 0.0], [0.0, 1e-12]], dtype=complex)
    dm = DensityMatrix(data)
    sv = dm.to_statevector(atol=1e-06, rtol=1e-06)
    assert isinstance(sv, Statevector)
    assert np.isclose(np.abs(sv.data[0]), 1.0)

def test_to_statevector_returns_normalized_statevector_s0_8():
    """The returned statevector should be normalized."""
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    sv = dm.to_statevector()
    assert np.isclose(np.linalg.norm(sv.data), 1.0)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_is_valid_returns_true_for_valid_density_matrix_s1_1():
    """A proper density matrix (trace 1, Hermitian, PSD) should be valid."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert dm.is_valid() is True

def test_is_valid_returns_true_for_maximally_mixed_state_s1_2():
    """The maximally mixed state I/2 is a valid density matrix."""
    dm = DensityMatrix(np.eye(2, dtype=complex) / 2)
    assert dm.is_valid() is True

def test_is_valid_returns_true_for_plus_state_s1_3():
    """The |+> state density matrix is valid."""
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(plus, plus.conj()))
    assert dm.is_valid() is True

def test_is_valid_returns_false_for_wrong_trace_s1_4():
    """A matrix with trace != 1 should be invalid."""
    dm = DensityMatrix(np.array([[2, 0], [0, 0]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_returns_false_for_zero_matrix_s1_5():
    """The zero matrix has trace 0 and is not a valid density matrix."""
    dm = DensityMatrix(np.zeros((2, 2), dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_returns_false_for_non_hermitian_s1_6():
    """A non-Hermitian matrix with trace 1 should be invalid."""
    dm = DensityMatrix(np.array([[1, 1], [0, 0]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_returns_false_for_negative_eigenvalue_s1_7():
    """A Hermitian, trace-1 matrix with a negative eigenvalue is invalid."""
    dm = DensityMatrix(np.array([[1.5, 0], [0, -0.5]], dtype=complex))
    assert dm.is_valid() is False

def test_is_valid_respects_atol_parameter_s1_8():
    """A slightly off-trace matrix should be valid with a loose atol."""
    dm = DensityMatrix(np.array([[1.0 + 1e-06, 0], [0, 0]], dtype=complex))
    assert dm.is_valid(atol=0.0001) is True
    assert dm.is_valid(atol=1e-09, rtol=0) is False

def test_is_valid_respects_rtol_parameter_s1_9():
    """A matrix with trace slightly off 1 should be valid with loose rtol."""
    dm = DensityMatrix(np.array([[1.0 + 1e-06, 0], [0, 0]], dtype=complex))
    assert dm.is_valid(rtol=0.0001) is True
    assert dm.is_valid(rtol=1e-09, atol=0) is False

def test_is_valid_returns_bool_type_s1_10():
    """is_valid should return a Python bool."""
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = dm.is_valid()
    assert isinstance(result, bool)

def test_is_valid_returns_false_for_non_psd_hermitian_trace_one_s1_11():
    """A Hermitian trace-1 matrix with negative eigenvalue is invalid."""
    mat = np.array([[1.2, 0], [0, -0.2]], dtype=complex)
    dm = DensityMatrix(mat)
    assert dm.is_valid() is False

def test_is_valid_returns_true_for_pure_state_3qubit_s1_12():
    """A 3-qubit pure state density matrix should be valid."""
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1.0
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    assert dm.is_valid() is True

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_from_instruction_identity_circuit_s2_1():
    """A circuit with no gates should produce the |0...0> density matrix."""
    qc = QuantumCircuit(2)
    dm = DensityMatrix.from_instruction(qc)
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1
    assert dm.dims() == (2, 2)
    assert np.allclose(dm.data, expected)

def test_from_instruction_single_qubit_x_s2_2():
    """X gate on a single qubit should produce |1><1|."""
    qc = QuantumCircuit(1)
    qc.x(0)
    dm = DensityMatrix.from_instruction(qc)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    assert dm.dims() == (2,)
    assert np.allclose(dm.data, expected)

def test_from_instruction_bell_state_s2_3():
    """Bell state circuit should produce the expected density matrix."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix.from_instruction(qc)
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    expected = np.outer(bell, bell.conj())
    assert dm.dims() == (2, 2)
    assert np.allclose(dm.data, expected)

def test_from_instruction_accepts_instruction_object_s2_4():
    """Passing an Instruction (not a QuantumCircuit) should also work."""
    qc = QuantumCircuit(1)
    qc.x(0)
    instr = qc.to_instruction()
    assert isinstance(instr, Instruction)
    dm = DensityMatrix.from_instruction(instr)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    assert np.allclose(dm.data, expected)

def test_from_instruction_three_qubits_s2_5():
    """Multi-qubit circuit with a few gates."""
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.x(2)
    dm = DensityMatrix.from_instruction(qc)
    expected = np.zeros((8, 8), dtype=complex)
    expected[5, 5] = 1
    assert dm.dims() == (2, 2, 2)
    assert np.allclose(dm.data, expected)

def test_from_instruction_returns_density_matrix_type_s2_6():
    """Return type should be a DensityMatrix instance."""
    qc = QuantumCircuit(1)
    dm = DensityMatrix.from_instruction(qc)
    assert isinstance(dm, DensityMatrix)

def test_from_instruction_trace_is_one_s2_7():
    """Density matrix should always have trace 1."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(np.pi / 3, 1)
    dm = DensityMatrix.from_instruction(qc)
    assert np.isclose(np.trace(dm.data), 1.0)

def test_from_instruction_hermitian_and_positive_semidefinite_s2_8():
    """Density matrix should be Hermitian and PSD."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dm = DensityMatrix.from_instruction(qc)
    data = dm.data
    assert np.allclose(data, data.conj().T)
    eigvals = np.linalg.eigvalsh(data)
    assert np.all(eigvals > -1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_reverse_qargs_single_qubit_s3_1():
    """Reversing a single-qubit state should be a no-op."""
    dm = DensityMatrix([[1, 0], [0, 0]])
    rev = dm.reverse_qargs()
    assert isinstance(rev, DensityMatrix)
    np.testing.assert_allclose(rev.data, dm.data)
    assert rev.dim == dm.dim

def test_reverse_qargs_two_qubit_product_state_s3_2():
    """Reversing a product state should swap the tensor factors."""
    rho0 = np.array([[1, 0], [0, 0]])
    rho1 = np.array([[0, 0], [0, 1]])
    dm = DensityMatrix(np.kron(rho0, rho1))
    rev = dm.reverse_qargs()
    expected = np.kron(rho1, rho0)
    np.testing.assert_allclose(rev.data, expected)

def test_reverse_qargs_involution_s3_3():
    """Reversing twice should return the original state."""
    rng = np.random.default_rng(1234)
    mat = rng.random((4, 4)) + 1j * rng.random((4, 4))
    dm = DensityMatrix(mat @ mat.conj().T)
    rev = dm.reverse_qargs()
    rev2 = rev.reverse_qargs()
    np.testing.assert_allclose(rev2.data, dm.data)

def test_reverse_qargs_three_qubit_permutation_s3_4():
    """Reversing 3 qubits should permute subsystems (0,1,2) -> (2,1,0)."""
    a = np.array([[1, 0], [0, 0]])
    b = np.array([[0, 0], [0, 1]])
    c = np.array([[0.5, 0.5], [0.5, 0.5]])
    dm = DensityMatrix(np.kron(np.kron(a, b), c))
    rev = dm.reverse_qargs()
    expected = np.kron(np.kron(c, b), a)
    np.testing.assert_allclose(rev.data, expected)

def test_reverse_qargs_does_not_mutate_original_s3_5():
    """reverse_qargs should not modify the original DensityMatrix."""
    rng = np.random.default_rng(42)
    mat = rng.random((4, 4)) + 1j * rng.random((4, 4))
    dm = DensityMatrix(mat @ mat.conj().T)
    original_data = dm.data.copy()
    original_shape = dm._op_shape
    _ = dm.reverse_qargs()
    np.testing.assert_allclose(dm.data, original_data)
    assert dm._op_shape == original_shape

def test_reverse_qargs_returns_new_object_s3_6():
    """The returned object should be a distinct DensityMatrix instance."""
    dm = DensityMatrix([[1, 0], [0, 0]])
    rev = dm.reverse_qargs()
    assert rev is not dm

def test_reverse_qargs_entangled_state_s3_7():
    """Reversing a Bell state should preserve the state (symmetric)."""
    bell = np.array([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])
    dm = DensityMatrix(np.outer(bell, bell.conj()))
    rev = dm.reverse_qargs()
    np.testing.assert_allclose(rev.data, dm.data, atol=1e-12)

def test_reverse_qargs_asymmetric_entangled_state_s3_8():
    """Reversing an asymmetric entangled state should swap amplitudes."""
    psi = np.array([1 / np.sqrt(2), 0, 1 / np.sqrt(2), 0])
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    rev = dm.reverse_qargs()
    expected_psi = np.array([1 / np.sqrt(2), 1 / np.sqrt(2), 0, 0])
    expected = np.outer(expected_psi, expected_psi.conj())
    np.testing.assert_allclose(rev.data, expected, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_probabilities_full_system_s4_1():
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.5, 0.0], atol=1e-12)

def test_probabilities_single_qubit_s4_2():
    rho = DensityMatrix.from_label('+0')
    np.testing.assert_allclose(rho.probabilities([0]), [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rho.probabilities([1]), [0.5, 0.5], atol=1e-12)

def test_probabilities_permuted_qargs_s4_3():
    rho = DensityMatrix.from_label('+0')
    np.testing.assert_allclose(rho.probabilities([0, 1]), [0.5, 0.0, 0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(rho.probabilities([1, 0]), [0.5, 0.5, 0.0, 0.0], atol=1e-12)

def test_probabilities_decimals_rounding_s4_4():
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities(decimals=1)
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.5, 0.0], atol=1e-12)

def test_probabilities_sums_to_one_s4_5():
    rho = DensityMatrix.from_label('+0')
    assert np.isclose(np.sum(rho.probabilities()), 1.0)
    assert np.isclose(np.sum(rho.probabilities([0])), 1.0)
    assert np.isclose(np.sum(rho.probabilities([1])), 1.0)

def test_probabilities_nonnegative_and_bounded_s4_6():
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities()
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)

def test_probabilities_bell_state_s4_7():
    rho = DensityMatrix.from_label('00')
    np.testing.assert_allclose(rho.probabilities(), [1.0, 0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rho.probabilities([0]), [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rho.probabilities([1]), [1.0, 0.0], atol=1e-12)

def test_probabilities_returns_ndarray_s4_8():
    rho = DensityMatrix.from_label('+0')
    probs = rho.probabilities()
    assert isinstance(probs, np.ndarray)
    assert probs.dtype == float

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_from_int_basic_qubit_s5_1():
    """Test from_int for a single qubit basis state."""
    dm = DensityMatrix.from_int(0, 2)
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2,)
    dm = DensityMatrix.from_int(1, 2)
    expected = np.array([[0, 0], [0, 1]], dtype=complex)
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2,)

def test_from_int_two_qubits_s5_2():
    """Test from_int for a two-qubit system."""
    for i in range(4):
        dm = DensityMatrix.from_int(i, 4)
        expected = np.zeros((4, 4), dtype=complex)
        expected[i, i] = 1.0
        assert np.allclose(dm.data, expected)
        assert dm.dims() == (2, 2)

def test_from_int_with_tuple_dims_s5_3():
    """Test from_int with explicit tuple dimensions."""
    dm = DensityMatrix.from_int(2, (2, 2))
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2, 2)

def test_from_int_with_list_dims_s5_4():
    """Test from_int with explicit list dimensions."""
    dm = DensityMatrix.from_int(1, [2, 3])
    expected = np.zeros((6, 6), dtype=complex)
    expected[1, 1] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2, 3)

def test_from_int_non_power_of_two_s5_5():
    """Test from_int with a non-power-of-two integer dimension."""
    dm = DensityMatrix.from_int(2, 3)
    expected = np.zeros((3, 3), dtype=complex)
    expected[2, 2] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (3,)

def test_from_int_trace_and_purity_s5_6():
    """Test that the resulting density matrix is a valid pure state."""
    dm = DensityMatrix.from_int(3, 8)
    assert np.isclose(np.trace(dm.data), 1.0)
    assert np.isclose(dm.purity(), 1.0)
    assert dm.is_valid()

def test_from_int_hermitian_and_positive_s5_7():
    """Test Hermitian and positive semidefinite properties."""
    dm = DensityMatrix.from_int(5, 8)
    assert np.allclose(dm.data, dm.data.conj().T)
    eigenvalues = np.linalg.eigvalsh(dm.data)
    assert np.all(eigenvalues >= -1e-12)

def test_from_int_large_dim_s5_8():
    """Test from_int with a larger dimension."""
    dim = 16
    i = 10
    dm = DensityMatrix.from_int(i, dim)
    expected = np.zeros((dim, dim), dtype=complex)
    expected[i, i] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2, 2, 2, 2)

def test_from_int_multi_subsystem_dims_s5_9():
    """Test from_int with multiple subsystems of different sizes."""
    dm = DensityMatrix.from_int(4, (2, 2, 2))
    expected = np.zeros((8, 8), dtype=complex)
    expected[4, 4] = 1.0
    assert np.allclose(dm.data, expected)
    assert dm.dims() == (2, 2, 2)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_repr_returns_string_s6_1():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert isinstance(result, str)

def test_repr_starts_with_prefix_s6_2():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert result.startswith('DensityMatrix(')

def test_repr_contains_dims_s6_3():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert 'dims=' in result

def test_repr_contains_data_values_s6_4():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert '1' in result
    assert '0' in result

def test_repr_padding_alignment_s6_5():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    lines = result.split('\n')
    assert len(lines) >= 2
    prefix = 'DensityMatrix('
    pad = len(prefix) * ' '
    assert lines[-1].startswith(pad)
    assert lines[-1].strip().startswith('dims=')

def test_repr_single_qubit_dims_s6_6():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert 'dims=(2,)' in result

def test_repr_two_qubit_dims_s6_7():
    data = np.zeros((4, 4), dtype=complex)
    data[0, 0] = 1
    dm = DensityMatrix(data)
    result = repr(dm)
    assert 'dims=(2, 2)' in result

def test_repr_qutrit_dims_s6_8():
    data = np.zeros((3, 3), dtype=complex)
    data[0, 0] = 1
    dm = DensityMatrix(data, dims=(3,))
    result = repr(dm)
    assert 'dims=(3,)' in result

def test_repr_contains_separator_s6_9():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert ', ' in result

def test_repr_ends_with_closing_paren_s6_10():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    assert result.endswith(')')

def test_repr_roundtrip_eval_s6_11():
    dm = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    result = repr(dm)
    reconstructed = eval(result, {'DensityMatrix': DensityMatrix, 'np': np})
    assert isinstance(reconstructed, DensityMatrix)
    assert np.allclose(reconstructed.data, dm.data)
    assert reconstructed.dims() == dm.dims()

def test_repr_roundtrip_eval_two_qubit_s6_12():
    data = np.zeros((4, 4), dtype=complex)
    data[0, 0] = 1
    dm = DensityMatrix(data)
    result = repr(dm)
    reconstructed = eval(result, {'DensityMatrix': DensityMatrix, 'np': np})
    assert np.allclose(reconstructed.data, dm.data)
    assert reconstructed.dims() == dm.dims()

def test_repr_roundtrip_eval_qutrit_s6_13():
    data = np.zeros((3, 3), dtype=complex)
    data[0, 0] = 1
    dm = DensityMatrix(data, dims=(3,))
    result = repr(dm)
    reconstructed = eval(result, {'DensityMatrix': DensityMatrix, 'np': np})
    assert np.allclose(reconstructed.data, dm.data)
    assert reconstructed.dims() == dm.dims()

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_array_returns_ndarray_with_default_dtype_s7_1():
    dm = DensityMatrix(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    arr = np.asarray(dm)
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == dm.data.dtype
    np.testing.assert_array_equal(arr, dm.data)

def test_array_respects_explicit_dtype_s7_2():
    dm = DensityMatrix(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    arr = np.asarray(dm, dtype=np.complex64)
    assert arr.dtype == np.complex64
    np.testing.assert_array_equal(arr, dm.data.astype(np.complex64))

def test_array_dtype_float_conversion_s7_3():
    dm = DensityMatrix(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    arr = np.asarray(dm, dtype=float)
    assert arr.dtype == float
    np.testing.assert_array_equal(arr, np.array([[1.0, 0.0], [0.0, 0.0]]))

def test_array_copy_true_returns_independent_array_s7_4():
    dm = DensityMatrix(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    arr = np.array(dm, copy=True)
    assert arr is not dm.data
    arr[0, 0] = 0.0
    assert dm.data[0, 0] == 0.5

def test_array_copy_false_shares_memory_s7_5():
    dm = DensityMatrix(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    arr = np.array(dm, copy=False)
    assert np.shares_memory(arr, dm.data)

def test_array_single_qubit_pure_state_s7_6():
    dm = DensityMatrix(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    arr = np.asarray(dm)
    assert arr.shape == (2, 2)
    np.testing.assert_array_equal(arr, np.array([[1.0, 0.0], [0.0, 0.0]]))

def test_array_multi_qubit_shape_s7_7():
    data = np.eye(4, dtype=complex) / 4.0
    dm = DensityMatrix(data)
    arr = np.asarray(dm)
    assert arr.shape == (4, 4)
    np.testing.assert_array_equal(arr, data)

def test_array_returns_ndarray_type_s7_8():
    dm = DensityMatrix(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    arr = dm.__array__()
    assert type(arr) is np.ndarray

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

class _ToMatrixOnly:
    """Helper object exposing only a ``to_matrix`` method.

    It deliberately does NOT define ``to_operator`` so that the
    ``elif hasattr(data, "to_operator")`` branch in
    ``DensityMatrix.__init__`` is skipped and control reaches the
    ``elif hasattr(data, "to_matrix")`` branch (the target line).
    """

    def __init__(self, matrix):
        self._matrix = matrix

    def to_matrix(self):
        return self._matrix

def test_init_from_object_with_only_to_matrix_s8_1():
    """Reach the ``elif hasattr(data, "to_matrix")`` branch of __init__.

    The input object is neither a list/ndarray, nor a QuantumCircuit/
    Instruction, and it has no ``to_operator`` attribute.  It only
    provides ``to_matrix``, which forces execution of the target line.
    """
    raw = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    data = _ToMatrixOnly(raw)
    assert not isinstance(data, (list, np.ndarray))
    assert not hasattr(data, 'to_operator')
    assert hasattr(data, 'to_matrix')
    dm = DensityMatrix(data)
    np.testing.assert_allclose(np.asarray(dm), raw)
    assert dm.dims() == (2,)
    assert dm.is_valid()

def test_init_from_object_with_only_to_matrix_mixed_state_s8_2():
    """Same target branch, but with a non-trivial mixed state."""
    raw = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    data = _ToMatrixOnly(raw)
    assert not hasattr(data, 'to_operator')
    assert hasattr(data, 'to_matrix')
    dm = DensityMatrix(data)
    np.testing.assert_allclose(np.asarray(dm), raw)
    assert dm.is_valid()
    assert np.isclose(dm.trace(), 1.0)
    assert np.isclose(dm.purity(), 0.5)

# === Segment 9 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_multiply_reaches_number_check_s9_1():
    """Test that _multiply reaches the isinstance check on line 299.

    The target line is:
        if not isinstance(other, Number):

    This line is the first executable statement in the _multiply method
    (after any docstring). To reach it, we simply need to call _multiply
    on a valid DensityMatrix instance with any argument. We use a scalar
    (float) so that the isinstance check evaluates to False and the
    method proceeds to scale the density matrix.
    """
    dm = DensityMatrix([[1, 0], [0, 0]])
    result = dm._multiply(2.0)
    assert isinstance(result, DensityMatrix)
    expected = np.array([[2.0, 0.0], [0.0, 0.0]])
    np.testing.assert_array_almost_equal(result.data, expected)

def test_multiply_reaches_number_check_with_non_number_s9_2():
    """Test that _multiply reaches line 299 with a non-Number argument.

    This exercises the True branch of the isinstance check on line 299.
    A non-Number argument (e.g., a list) will make the condition True,
    and the method will attempt to handle the non-scalar case (likely
    raising a QiskitError or attempting operator multiplication).
    """
    dm = DensityMatrix([[1, 0], [0, 0]])
    with pytest.raises(Exception):
        dm._multiply([1, 2, 3])

# === Segment 10 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.symplectic import Pauli

def test_expectation_value_pauli_identity_s10_1():
    """Test _expectation_value_pauli with identity Pauli reaches line 385.

    The target line ``if x_mask + z_mask == 0:`` is only reached when the
    Pauli operator has no X and no Z components (i.e. it is the identity).
    Existing tests exercise non-identity Paulis, so this branch is never
    taken.  We call the private method directly with an identity Pauli to
    force execution of that line.
    """
    dm = DensityMatrix(np.array([[1, 0], [0, 0]]))
    pauli = Pauli('I')
    result = dm._expectation_value_pauli(pauli)
    assert np.isclose(result, 1.0)
    dm2 = DensityMatrix(np.eye(4) / 4)
    pauli2 = Pauli('II')
    result2 = dm2._expectation_value_pauli(pauli2)
    assert np.isclose(result2, 1.0)
    dm3 = DensityMatrix(np.array([[1, 0], [0, 0]]))
    result3 = dm3._expectation_value_pauli(Pauli('I'), qargs=[0])
    assert np.isclose(result3, 1.0)

# === Segment 11 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector

def test_partial_transpose_reaches_loop_s11_1():
    """Test that partial_transpose reaches the qargs loop and produces correct results.

    This test constructs a 2-qubit Bell state density matrix and calls
    partial_transpose with a non-empty qargs list, ensuring the for-loop
    at line 852 is executed.
    """
    sv = Statevector([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)])
    dm = DensityMatrix(sv)
    result0 = dm.partial_transpose([0])
    assert isinstance(result0, DensityMatrix)
    expected = 0.5 * np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(result0.data, expected)
    result1 = dm.partial_transpose([1])
    assert isinstance(result1, DensityMatrix)
    np.testing.assert_allclose(result1.data, expected)
    result01 = dm.partial_transpose([0, 1])
    np.testing.assert_allclose(result01.data, dm.data)
    result0_twice = result0.partial_transpose([0])
    np.testing.assert_allclose(result0_twice.data, dm.data)

# === Segment 12 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_density_matrix_init_invalid_non_square_matrix_s12_1():
    """Test that a non-square 2D matrix raises QiskitError at line 112.

    A 2D array with shape (2, 3) is not square (shape[0] != shape[1]),
    is not 1D, and does not have shape[1] == 1, so it must fall through
    to the final else branch and raise the "not a square matrix" error.
    """
    data = np.array([[1, 2, 3], [4, 5, 6]], dtype=complex)
    assert data.ndim == 2
    assert data.shape == (2, 3)
    assert data.shape[0] != data.shape[1]
    assert data.shape[1] != 1
    with pytest.raises(QiskitError, match='not a square matrix'):
        DensityMatrix(data)

def test_density_matrix_init_invalid_3d_array_s12_2():
    """Test that a 3D array raises QiskitError at line 112.

    A 3D array has ndim == 3, which is neither 2 nor 1, so it must
    fall through to the final else branch.
    """
    data = np.zeros((2, 2, 2), dtype=complex)
    assert data.ndim == 3
    with pytest.raises(QiskitError, match='not a square matrix'):
        DensityMatrix(data)

# === Segment 13 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_density_matrix_tensor_reaches_kron_line_s13_1():
    """Test that DensityMatrix.tensor executes the np.kron line and produces correct result."""
    dm1 = DensityMatrix([[1, 0], [0, 0]])
    dm2 = DensityMatrix([[0, 0], [0, 1]])
    result = dm1.tensor(dm2)
    assert isinstance(result, DensityMatrix)
    expected_data = np.kron(dm1.data, dm2.data)
    np.testing.assert_array_almost_equal(result.data, expected_data)
    dm3 = DensityMatrix([[1, 0], [0, 0]])
    result2 = dm3.tensor([[0, 0], [0, 1]])
    expected_data2 = np.kron(dm3.data, np.array([[0, 0], [0, 1]]))
    np.testing.assert_array_almost_equal(result2.data, expected_data2)
    assert result.dims() == (2, 2)

# === Segment 14 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_expand_reaches_return_line_s14_1():
    """Exercise DensityMatrix.expand so that the final `return ret` line is executed."""
    psi0 = np.array([1.0, 0.0], dtype=complex)
    psi_plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    rho_self = DensityMatrix(np.outer(psi0, psi0.conj()))
    rho_other = DensityMatrix(np.outer(psi_plus, psi_plus.conj()))
    assert rho_self.is_valid()
    assert rho_other.is_valid()
    result = rho_self.expand(rho_other)
    assert isinstance(result, DensityMatrix)
    expected_data = np.kron(rho_other.data, rho_self.data)
    np.testing.assert_allclose(result.data, expected_data, atol=1e-12)
    expected_shape = rho_self._op_shape.expand(rho_other._op_shape)
    assert result._op_shape == expected_shape
    assert result.dims() == rho_other.dims() + rho_self.dims()
    assert result.is_valid()

def test_expand_with_raw_array_other_s14_2():
    """Exercise the `DensityMatrix(other)` conversion branch inside expand."""
    psi0 = np.array([1.0, 0.0], dtype=complex)
    rho_self = DensityMatrix(np.outer(psi0, psi0.conj()))
    other_array = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    result = rho_self.expand(other_array)
    assert isinstance(result, DensityMatrix)
    expected_data = np.kron(other_array, rho_self.data)
    np.testing.assert_allclose(result.data, expected_data, atol=1e-12)
    assert result.is_valid()

def test_expand_two_qubit_result_shape_s14_3():
    """Expand two 1-qubit states and verify the resulting 2-qubit shape."""
    rho_a = DensityMatrix.from_label('0')
    rho_b = DensityMatrix.from_label('1')
    result = rho_a.expand(rho_b)
    assert result.data.shape == (4, 4)
    assert result.dims() == (2, 2)
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = 1.0
    np.testing.assert_allclose(result.data, expected, atol=1e-12)

# === Segment 15 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_evolve_with_numpy_array_reaches_dims_line_s15_1():
    """Test that evolve() with a raw numpy array (not an Operator, QuantumChannel,
    QuantumCircuit, or Instruction) reaches line 340: dims = self.dims(qargs=qargs).

    A numpy array satisfies all the controlling conditions:
      - not isinstance(other, (QuantumCircuit, Instruction))
      - not hasattr(other, "to_quantumchannel")
      - not isinstance(other, QuantumChannel)
      - not isinstance(other, Operator)
    so execution falls through to the target line.
    """
    rho = DensityMatrix(np.array([[1, 0], [0, 0]], dtype=complex))
    assert rho.dims() == (2,)
    x_gate = np.array([[0, 1], [1, 0]], dtype=complex)
    result = rho.evolve(x_gate)
    expected = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert result == expected
    assert result.dims() == (2,)

def test_evolve_with_list_reaches_dims_line_s15_2():
    """Same target line, but using a nested list instead of a numpy array."""
    rho = DensityMatrix([[1, 0], [0, 0]])
    h_gate = [[1 / np.sqrt(2), 1 / np.sqrt(2)], [1 / np.sqrt(2), -1 / np.sqrt(2)]]
    result = rho.evolve(h_gate)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    expected = DensityMatrix(np.outer(plus, plus.conj()))
    assert result == expected
    assert result.dims() == (2,)

# === Segment 16 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.symplectic import Pauli

def test_expectation_value_pauli_with_x_reaches_y_phase_s16_1():
    """Test _expectation_value_pauli reaches line 394 (y_phase[0]) for Paulis with X."""
    dm = DensityMatrix.from_label('+')
    assert np.isclose(dm._expectation_value_pauli(Pauli('X')), 1.0)
    assert np.isclose(dm._expectation_value_pauli(Pauli('Y')), 0.0)
    dm0 = DensityMatrix.from_label('0')
    assert np.isclose(dm0._expectation_value_pauli(Pauli('X')), 0.0)
    assert np.isclose(dm0._expectation_value_pauli(Pauli('Y')), 0.0)
    dm00 = DensityMatrix.from_label('00')
    assert np.isclose(dm00._expectation_value_pauli(Pauli('XI')), 0.0)
    assert np.isclose(dm00._expectation_value_pauli(Pauli('IX')), 0.0)
    assert np.isclose(dm00._expectation_value_pauli(Pauli('YI')), 0.0)
    assert np.isclose(dm00._expectation_value_pauli(Pauli('IY')), 0.0)
    assert np.isclose(dm00._expectation_value_pauli(Pauli('XY')), 0.0)
    dm_q = DensityMatrix.from_label('01')
    assert np.isclose(dm_q._expectation_value_pauli(Pauli('X'), qargs=[0]), 0.0)
    assert np.isclose(dm_q._expectation_value_pauli(Pauli('X'), qargs=[1]), 0.0)

# === Segment 17 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_reset_all_qubits_reaches_target_line_s17_1():
    """
    Test that calling DensityMatrix.reset() with no arguments (qargs=None)
    executes the branch that creates a zero state array (line 528) and
    returns the |0...0> density matrix.
    """
    dm = DensityMatrix(np.array([[0, 0], [0, 1]], dtype=complex))
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))
    dm_reset = dm.reset()
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    assert np.allclose(dm_reset.data, expected)
    assert np.allclose(dm.data, np.array([[0, 0], [0, 1]], dtype=complex))

# === Segment 18 ===
import numpy as np
from qiskit.circuit.reset import Reset
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_append_instruction_reset_s18_1():
    """Test that _append_instruction handles a Reset instruction.

    This exercises the branch at line 766 where the method returns after
    applying a Reset. To reach this line, the instruction must:
      1. Not have a matrix representation (so Operator._instruction_to_matrix
         returns None and we don't return early at line 761).
      2. Be an instance of Reset.
    """
    dm = DensityMatrix.from_label('1')
    expected_before = np.array([[0, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(dm.data, expected_before)
    reset_instr = Reset()
    assert reset_instr.name == 'reset'
    dm._append_instruction(reset_instr)
    expected_after = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(dm.data, expected_after)

def test_append_instruction_reset_multi_qubit_s18_2():
    """Test _append_instruction with Reset on a multi-qubit DensityMatrix."""
    dm = DensityMatrix.from_label('11')
    expected_before = np.zeros((4, 4), dtype=complex)
    expected_before[3, 3] = 1
    np.testing.assert_allclose(dm.data, expected_before)
    reset_instr = Reset()
    dm._append_instruction(reset_instr)
    expected_after = np.zeros((4, 4), dtype=complex)
    expected_after[0, 0] = 1
    np.testing.assert_allclose(dm.data, expected_after)

# === Segment 19 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_ipython_display_executes_string_branch_s19_1():
    """Calling _ipython_display_ with default draw output (a str) should
    execute the `isinstance(out, str)` branch on line 181."""
    psi = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    out = dm.draw()
    assert isinstance(out, str)
    result = dm._ipython_display_()
    assert result is None

# === Segment 20 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.symplectic import SparsePauliOp

def test_expectation_value_sparse_pauli_op_s20_1():
    """Passing a SparsePauliOp to expectation_value should hit the
    `isinstance(oper, SparsePauliOp)` branch (line 412)."""
    psi = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    oper = SparsePauliOp('Z')
    result = dm.expectation_value(oper)
    assert np.isclose(result, 1.0)
    psi_plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    dm_plus = DensityMatrix(np.outer(psi_plus, psi_plus.conj()))
    assert np.isclose(dm_plus.expectation_value(SparsePauliOp('X')), 1.0)
    assert np.isclose(dm_plus.expectation_value(SparsePauliOp('Z')), 0.0)

# === Segment 21 ===
import importlib
import typing
import numpy as np
import pytest
import qiskit.quantum_info.states.densitymatrix as densitymatrix_module
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.states.statevector import Statevector

def test_type_checking_block_executes_line_42_s21_1():
    """Force the TYPE_CHECKING branch to run so line 42 (`from qiskit import circuit`) executes."""
    original_type_checking = typing.TYPE_CHECKING
    typing.TYPE_CHECKING = True
    try:
        reloaded = importlib.reload(densitymatrix_module)
    finally:
        typing.TYPE_CHECKING = original_type_checking
    assert hasattr(reloaded, 'DensityMatrix')
    psi = np.array([1, 0], dtype=complex)
    dm = reloaded.DensityMatrix(np.outer(psi, psi.conj()))
    sv = dm.to_statevector()
    assert isinstance(sv, Statevector)
    assert np.allclose(sv.data, psi)

# === Segment 22 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_density_matrix_init_from_1d_array_s22_1():
    """Test that a 1D array is converted to a density matrix via outer product.

    A 1D array has ndim == 1, so it skips the 2D square-matrix branch
    (line 105) and enters the `elif ndim == 1:` branch (line 107),
    executing line 108:
        self._data = np.outer(self._data, np.conj(self._data))

    For the state vector [1, 0] (i.e. |0>), the resulting density matrix
    should be [[1, 0], [0, 0]].
    """
    data = np.array([1, 0], dtype=complex)
    assert data.ndim == 1
    dm = DensityMatrix(data)
    expected = np.array([[1, 0], [0, 0]], dtype=complex)
    np.testing.assert_allclose(dm.data, expected)
    assert dm.data.shape == (2, 2)

def test_density_matrix_init_from_1d_superposition_s22_2():
    """Test 1D array in a superposition state produces the correct outer product.

    For the state vector [1/sqrt(2), 1/sqrt(2)], the density matrix is
    [[1/2, 1/2], [1/2, 1/2]].
    """
    data = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)
    assert data.ndim == 1
    dm = DensityMatrix(data)
    expected = np.outer(data, np.conj(data))
    np.testing.assert_allclose(dm.data, expected)
    assert dm.data.shape == (2, 2)
    assert dm.is_valid()
    np.testing.assert_allclose(dm.trace(), 1.0)

# === Segment 23 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.operator import Operator

def test_to_operator_executes_dims_line_s23_1():
    """Calling to_operator() on a DensityMatrix must execute line 210
    (`dims = self.dims()`) inside DensityMatrix.to_operator."""
    psi = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    op = dm.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, dm.data)
    assert op.input_dims() == dm.dims()
    assert op.output_dims() == dm.dims()

def test_to_operator_executes_dims_line_multiqubit_s23_2():
    """Same as above but for a 2-qubit Bell state, exercising a
    non-trivial dims tuple returned by self.dims()."""
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    op = dm.to_operator()
    assert isinstance(op, Operator)
    assert np.allclose(op.data, dm.data)
    assert op.input_dims() == dm.dims()
    assert op.output_dims() == dm.dims()

# === Segment 24 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_add_with_non_densitymatrix_other_s24_1():
    """Adding a non-DensityMatrix (numpy array) should trigger line 281.

    The `_add` method checks `if not isinstance(other, DensityMatrix)` and
    converts `other` via `DensityMatrix(other)`. Passing a raw numpy array
    forces that branch to execute.
    """
    dm = DensityMatrix(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    other = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    result = dm + other
    assert isinstance(result, DensityMatrix)
    assert np.allclose(result.data, np.eye(2, dtype=complex))

def test_add_with_statevector_other_s24_2():
    """Adding a Statevector (a QuantumState but not a DensityMatrix) also
    triggers the conversion on line 281."""
    from qiskit.quantum_info.states.statevector import Statevector
    dm = DensityMatrix(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    other = Statevector(np.array([0.0, 1.0], dtype=complex))
    result = dm + other
    assert isinstance(result, DensityMatrix)
    assert np.allclose(result.data, np.eye(2, dtype=complex))

# === Segment 25 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.symplectic import Pauli

def test_expectation_value_pauli_s25_1():
    """Passing a Pauli to expectation_value should make the
    `isinstance(oper, Pauli)` check at line 409 True, thereby
    executing line 410: `return self._expectation_value_pauli(oper, qargs)`.
    """
    psi = np.array([1, 0], dtype=complex)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    oper = Pauli('Z')
    result = dm.expectation_value(oper)
    assert np.isclose(result, 1.0)
    psi_plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    dm_plus = DensityMatrix(np.outer(psi_plus, psi_plus.conj()))
    assert np.isclose(dm_plus.expectation_value(Pauli('X')), 1.0)
    assert np.isclose(dm_plus.expectation_value(Pauli('Z')), 0.0)
    psi_00 = np.array([1, 0, 0, 0], dtype=complex)
    dm_00 = DensityMatrix(np.outer(psi_00, psi_00.conj()))
    assert np.isclose(dm_00.expectation_value(Pauli('Z'), qargs=[0]), 1.0)
    assert np.isclose(dm_00.expectation_value(Pauli('Z'), qargs=[1]), 1.0)

# === Segment 26 ===
import numpy as np
from qiskit.quantum_info.states.densitymatrix import DensityMatrix
from qiskit.quantum_info.operators.operator import Operator

def test_expectation_value_with_plain_operator_s26_1():
    """Execute line 420: expectation_value with a plain Operator.

    The operator is neither a Pauli nor a SparsePauliOp, so the early
    returns at lines 410 and 413 are skipped, and the final
    ``np.trace(Operator(self).dot(oper, qargs=qargs).data)`` is executed.
    """
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    zz = Operator(np.diag([1, -1, -1, 1]).astype(complex))
    result = dm.expectation_value(zz)
    assert np.isclose(result, 1.0)
    xx = Operator(np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=complex))
    result_xx = dm.expectation_value(xx)
    assert np.isclose(result_xx, 1.0)

def test_expectation_value_with_plain_operator_and_qargs_s26_2():
    """Execute line 420 with a non-None qargs argument."""
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    dm = DensityMatrix(np.outer(psi, psi.conj()))
    z = Operator(np.array([[1, 0], [0, -1]], dtype=complex))
    result = dm.expectation_value(z, qargs=[0])
    assert np.isclose(result, 0.0)
    x = Operator(np.array([[0, 1], [1, 0]], dtype=complex))
    result_x = dm.expectation_value(x, qargs=[0])
    assert np.isclose(result_x, 1.0)

# === Segment 27 ===
import numpy as np
import pytest
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.densitymatrix import DensityMatrix

def test_from_instruction_raises_for_instruction_without_matrix_s27_1():
    """An Instruction with no matrix representation and not Reset/Barrier
    should raise QiskitError at line 780 of _append_instruction."""

    class NoMatrixInstruction(Instruction):

        def __init__(self):
            super().__init__('no_matrix', 1, 0, [])
    instr = NoMatrixInstruction()
    with pytest.raises(QiskitError, match='Cannot apply Instruction: no_matrix'):
        DensityMatrix.from_instruction(instr)
