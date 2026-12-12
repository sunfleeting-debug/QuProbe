"""Generated pytest unit tests for :mod:`qiskit.synthesis.unitary.qsd`.

The tests exercise the public entry point ``qs_decomposition`` as well as the
module-private helpers ``_block_zxz_decomp``, ``_closest_unitary``,
``_demultiplex``, ``_get_ucrz``, ``_apply_a2``, ``_extract_multiplex_blocks``
and ``_off_diagonals_are_zero``.

All randomness is seeded, all inputs are small, and the suite only imports
symbols from the *installed* ``qiskit`` package.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg

from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate, UCPauliRotGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis import OneQubitEulerDecomposer, TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand_unitary(dim: int, seed: int) -> np.ndarray:
    """Deterministic Haar-random unitary matrix of dimension ``dim``."""
    return np.asarray(random_unitary(dim, seed=seed).data, dtype=complex)


def _equiv(circuit: QuantumCircuit, matrix: np.ndarray) -> bool:
    """True if the circuit implements ``matrix`` up to a global phase."""
    return Operator(circuit).equiv(Operator(np.asarray(matrix, dtype=complex)))


def _multiplexer_matrix(um0: np.ndarray, um1: np.ndarray, ctrl_index: int) -> np.ndarray:
    """Reference block-diagonal multiplexer wrt qubit ``ctrl_index``."""
    dim = um0.shape[0] + um1.shape[0]
    mat = np.zeros((dim, dim), dtype=complex)
    idx0 = [i for i in range(dim) if not (i >> ctrl_index) & 1]
    idx1 = [i for i in range(dim) if (i >> ctrl_index) & 1]
    mat[np.ix_(idx0, idx0)] = um0
    mat[np.ix_(idx1, idx1)] = um1
    return mat


def _cx_count(circuit: QuantumCircuit) -> int:
    return circuit.count_ops().get("cx", 0)


def _qsd2q_gate(matrix: np.ndarray):
    """A two-qubit gate named like the marker gate used by optimization A.2."""
    qc = QuantumCircuit(2, name="qsd2q")
    qc.append(UnitaryGate(matrix), [0, 1])
    return qc.to_gate()


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------

class TestModuleSurface:
    def test_public_and_private_symbols_exist(self):
        for name in (
            "qs_decomposition",
            "_block_zxz_decomp",
            "_closest_unitary",
            "_demultiplex",
            "_get_ucrz",
            "_apply_a2",
            "_extract_multiplex_blocks",
            "_off_diagonals_are_zero",
        ):
            assert hasattr(qsd, name), name
            assert callable(getattr(qsd, name))

    def test_eps_constant(self):
        assert qsd._EPS == 1e-10
        assert isinstance(qsd._EPS, float)


# ---------------------------------------------------------------------------
# qs_decomposition
# ---------------------------------------------------------------------------

class TestQSDecomposition:
    def test_identity_returns_empty_circuit(self):
        for nqubits in (1, 2, 3, 4):
            circ = qsd.qs_decomposition(np.eye(2**nqubits))
            assert isinstance(circ, QuantumCircuit)
            assert circ.num_qubits == nqubits
            assert len(circ.data) == 0

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_one_qubit_equivalence(self, seed):
        mat = _rand_unitary(2, seed)
        circ = qsd.qs_decomposition(mat)
        assert isinstance(circ, QuantumCircuit)
        assert circ.num_qubits == 1
        assert _equiv(circ, mat)
        # The optimized accelerated path produces no CX for a 1-qubit unitary.
        assert _cx_count(circ) == 0
        # Any single-qubit circuit is one-qubit, one gate (up to global phase
        # handling the decomposer may add).
        assert len(circ.data) >= 1

    @pytest.mark.parametrize("seed", [10, 11, 12])
    def test_two_qubit_equivalence_and_cx_budget(self, seed):
        mat = _rand_unitary(4, seed)
        circ = qsd.qs_decomposition(mat)
        assert circ.num_qubits == 2
        assert _equiv(circ, mat)
        assert _cx_count(circ) <= 3

    @pytest.mark.parametrize("seed", [20, 21])
    def test_three_qubit_equivalence_and_optimal_cx_count(self, seed):
        mat = _rand_unitary(8, seed)
        circ = qsd.qs_decomposition(mat)
        assert circ.num_qubits == 3
        assert _equiv(circ, mat)
        # With both optimizations applied automatically for a generic unitary.
        expected = round((22 / 48) * 4**3 - (3 / 2) * 2**3 + 5 / 3)
        assert expected == 19
        assert _cx_count(circ) == expected

    def test_four_qubit_equivalence_and_optimal_cx_count(self):
        mat = _rand_unitary(16, 4242)
        circ = qsd.qs_decomposition(mat)
        assert circ.num_qubits == 4
        assert _equiv(circ, mat)
        expected = round((22 / 48) * 4**4 - (3 / 2) * 2**4 + 5 / 3)
        assert expected == 95
        assert _cx_count(circ) == expected

    def test_input_matrix_is_not_modified(self):
        mat = _rand_unitary(8, 30)
        original = mat.copy()
        qsd.qs_decomposition(mat)
        assert np.array_equal(mat, original)

    def test_deterministic_output(self):
        mat = _rand_unitary(8, 31)
        first = qsd.qs_decomposition(mat)
        second = qsd.qs_decomposition(mat)
        assert _equiv(first, mat)
        assert _equiv(second, mat)
        assert _cx_count(first) == _cx_count(second)

    def test_result_is_circuit_with_expected_register_size(self):
        for nqubits in (1, 2, 3):
            circ = qsd.qs_decomposition(_rand_unitary(2**nqubits, 40 + nqubits))
            assert isinstance(circ, QuantumCircuit)
            assert circ.num_qubits == nqubits
            assert circ.num_clbits == 0

    def test_non_unitary_two_qubit_input_uses_closest_unitary(self):
        mat = 3.0 * _rand_unitary(4, 50)
        circ = qsd.qs_decomposition(mat)
        assert Operator(circ).is_unitary()
        assert _equiv(circ, qsd._closest_unitary(mat))

    def test_controlled_unitary_is_recognized(self):
        um0 = _rand_unitary(4, 60)
        um1 = _rand_unitary(4, 61)
        mat = scipy.linalg.block_diag(um0, um1)  # controlled on the MSB
        circ = qsd.qs_decomposition(mat)
        assert circ.num_qubits == 3
        assert _equiv(circ, mat)
        # Controlled input disables optimization A.2 automatically, so the
        # generic 19-CX count must not be blindly produced.
        assert _cx_count(circ) != 19

    def test_controlled_unitary_with_low_control_qubit(self):
        target = QuantumCircuit(2)
        target.append(UnitaryGate(_rand_unitary(4, 62)), [0, 1])
        controlled = target.control(1, annotated=False)
        mat = Operator(controlled).data
        circ = qsd.qs_decomposition(mat)
        assert circ.num_qubits == 3
        assert _equiv(circ, mat)


class TestQSDecompositionDeprecations:
    def test_opt_a1_warns(self):
        with pytest.warns(DeprecationWarning, match="opt_a1"):
            qsd.qs_decomposition(np.eye(2), opt_a1=True)

    def test_opt_a2_warns(self):
        with pytest.warns(DeprecationWarning, match="opt_a2"):
            qsd.qs_decomposition(np.eye(2), opt_a2=False)

    def test_default_call_does_not_warn(self):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            qsd.qs_decomposition(_rand_unitary(4, 70))
        deprecations = [w for w in recorded if issubclass(w.category, DeprecationWarning)]
        assert deprecations == []

    def test_deprecated_flags_still_work(self):
        mat = _rand_unitary(8, 71)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            circ = qsd.qs_decomposition(mat, opt_a1=False, opt_a2=False)
        assert _equiv(circ, mat)
        # The fully unoptimized method needs 9/16 * 4**n - 3/2 * 2**n CX gates.
        assert _cx_count(circ) == 24

    @pytest.mark.parametrize(
        ("opt_a1", "opt_a2", "expected_cx"),
        [
            (None, None, 19),
            (True, True, 19),
            (True, False, 22),
            (False, True, 21),
            (False, False, 24),
        ],
    )
    def test_optimization_flags_control_cx_count(self, opt_a1, opt_a2, expected_cx):
        mat = _rand_unitary(8, 78)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            circ = qsd.qs_decomposition(mat, opt_a1=opt_a1, opt_a2=opt_a2)
        assert _equiv(circ, mat)
        assert _cx_count(circ) == expected_cx

    def test_controlled_input_disables_optimization_a2_automatically(self):
        mat = scipy.linalg.block_diag(_rand_unitary(4, 79), _rand_unitary(4, 80))
        default = qsd.qs_decomposition(mat)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            forced_off = qsd.qs_decomposition(mat, opt_a2=False)
            forced_on = qsd.qs_decomposition(mat, opt_a2=True)
        assert _equiv(default, mat)
        # Automatic detection must match explicitly disabling A.2 ...
        assert _cx_count(default) == _cx_count(forced_off)
        # ... and must not behave like force-enabling A.2 on a controlled gate.
        assert _cx_count(forced_on) != _cx_count(default)

    def test_custom_1q_callable_warns_and_is_used(self):
        mat = _rand_unitary(2, 72)
        sentinel = QuantumCircuit(1)
        sentinel.x(0)

        def custom(matrix):
            return sentinel

        with pytest.warns(DeprecationWarning, match="decomposer_1q"):
            result = qsd.qs_decomposition(mat, decomposer_1q=custom)
        assert result is sentinel

    def test_custom_1q_callable_warning_names_expected_class(self):
        mat = _rand_unitary(2, 720)

        def custom(matrix):
            return QuantumCircuit(1)

        with pytest.warns(DeprecationWarning, match="OneQubitEulerDecomposer"):
            qsd.qs_decomposition(mat, decomposer_1q=custom)

    def test_custom_2q_callable_warning_names_expected_class(self):
        mat = _rand_unitary(4, 721)

        def custom(matrix):
            return QuantumCircuit(2)

        with pytest.warns(DeprecationWarning, match="TwoQubitBasisDecomposer"):
            qsd.qs_decomposition(mat, decomposer_2q=custom)

    def test_custom_2q_callable_warns_and_is_used(self):
        mat = _rand_unitary(4, 73)
        sentinel = QuantumCircuit(2)
        sentinel.h(0)

        def custom(matrix):
            return sentinel

        with pytest.warns(DeprecationWarning, match="decomposer_2q"):
            result = qsd.qs_decomposition(mat, decomposer_2q=custom)
        assert result is sentinel

    def test_standard_decomposer_instances_do_not_warn(self):
        mat = _rand_unitary(4, 74)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            circ = qsd.qs_decomposition(
                mat,
                decomposer_1q=OneQubitEulerDecomposer("U"),
                decomposer_2q=TwoQubitBasisDecomposer(CXGate()),
            )
        assert _equiv(circ, mat)
        deprecations = [w for w in recorded if issubclass(w.category, DeprecationWarning)]
        assert deprecations == []

    def test_custom_1q_callable_forces_recursive_path(self):
        mat = _rand_unitary(8, 75)

        def custom(matrix):
            qc = QuantumCircuit(1)
            qc.append(UnitaryGate(matrix), [0])
            return qc

        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            circ = qsd.qs_decomposition(mat, decomposer_1q=custom)
        messages = [
            str(w.message)
            for w in recorded
            if issubclass(w.category, DeprecationWarning)
        ]
        assert any("decomposer_1q" in message for message in messages)
        assert circ.num_qubits == 3
        assert _equiv(circ, mat)

    def test_custom_1q_callable_with_none_2q_one_qubit(self):
        mat = _rand_unitary(2, 76)

        def custom2(matrix):
            return QuantumCircuit(2)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            circ = qsd.qs_decomposition(mat, decomposer_2q=custom2)
        assert circ.num_qubits == 1
        assert _equiv(circ, mat)

    def test_depth_parameter_reaches_internal_two_qubit_branch(self):
        mat = _rand_unitary(4, 77)

        def custom(matrix):
            qc = QuantumCircuit(1)
            qc.append(UnitaryGate(matrix), [0])
            return qc

        with pytest.warns(DeprecationWarning):
            circ = qsd.qs_decomposition(mat, opt_a2=True, decomposer_1q=custom, _depth=1)
        assert circ.num_qubits == 2
        assert _equiv(circ, mat)
        names = [instruction.operation.name.lower() for instruction in circ.data]
        assert any("unitary" in name for name in names)


# ---------------------------------------------------------------------------
# _block_zxz_decomp
# ---------------------------------------------------------------------------

class TestBlockZXZDecomp:
    @pytest.mark.parametrize("dim", [2, 4, 8])
    def test_shapes_and_dtype(self, dim):
        mat = _rand_unitary(dim, 100 + dim)
        a1, a2, b, c = qsd._block_zxz_decomp(mat)
        half = dim // 2
        for block in (a1, a2, b, c):
            assert block.shape == (half, half)
            assert np.iscomplexobj(block)
            assert np.all(np.isfinite(block))

    @pytest.mark.parametrize("seed", [110, 111])
    def test_a1_and_c_are_unitary(self, seed):
        mat = _rand_unitary(4, seed)
        a1, _a2, _b, c = qsd._block_zxz_decomp(mat)
        assert Operator(a1).is_unitary()
        assert Operator(c).is_unitary()

    @pytest.mark.parametrize("seed", [120, 121])
    def test_reconstruction_relations(self, seed):
        """The returned blocks satisfy the defining linear-algebra relations."""
        mat = _rand_unitary(4, seed)
        a1, a2, b, c = qsd._block_zxz_decomp(mat)
        half = 2
        x = mat[:half, :half]
        y = mat[:half, half:]
        u21 = mat[half:, :half]
        u22 = mat[half:, half:]

        # A2 = U21 + U22 @ C^dagger
        assert np.allclose(a2, u21 + u22 @ c.conj().T)
        # B = 2 A1^dagger X - I
        assert np.allclose(b, 2 * a1.conj().T @ x - np.eye(half))

        # A1 and C encode the top row exactly:
        #   X = (SX^2 - i SX SY) A1
        #   Y = (i SX SY + SY^2) A1 C
        sx_vals, sx_vecs = np.linalg.eigh(x @ x.conj().T)
        sx = sx_vecs @ np.diag(np.sqrt(np.maximum(sx_vals, 0.0))) @ sx_vecs.conj().T
        sy_vals, sy_vecs = np.linalg.eigh(y @ y.conj().T)
        sy = sy_vecs @ np.diag(np.sqrt(np.maximum(sy_vals, 0.0))) @ sy_vecs.conj().T
        assert np.allclose(x, (sx @ sx - 1j * sx @ sy) @ a1)
        assert np.allclose(y, (1j * sx @ sy + sy @ sy) @ a1 @ c)

    def test_one_qubit_dimension(self):
        mat = _rand_unitary(2, 130)
        a1, a2, b, c = qsd._block_zxz_decomp(mat)
        for block in (a1, a2, b, c):
            assert block.shape == (1, 1)


# ---------------------------------------------------------------------------
# _closest_unitary
# ---------------------------------------------------------------------------

class TestClosestUnitary:
    def test_unitary_is_returned_unchanged(self):
        mat = _rand_unitary(4, 140)
        assert np.allclose(qsd._closest_unitary(mat), mat)

    def test_scaled_unitary_recovers_unitary(self):
        mat = _rand_unitary(4, 141)
        result = qsd._closest_unitary(2.5 * mat)
        assert np.allclose(result, mat)

    def test_returns_unitary_for_generic_matrix(self):
        rng = np.random.default_rng(142)
        mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        result = qsd._closest_unitary(mat)
        assert Operator(result).is_unitary()
        # It must be the polar factor V W^dagger of the SVD.
        v, _s, wdg = np.linalg.svd(mat)
        assert np.allclose(result, v @ wdg)

    def test_idempotent(self):
        rng = np.random.default_rng(143)
        mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        once = qsd._closest_unitary(mat)
        assert Operator(once).is_unitary()
        assert np.allclose(qsd._closest_unitary(once), once)

    def test_negative_unitary(self):
        mat = _rand_unitary(4, 144)
        assert np.allclose(qsd._closest_unitary(-mat), -mat)

    def test_non_square_input_raises(self):
        # ``_closest_unitary`` only supports square matrices.
        with pytest.raises(ValueError):
            qsd._closest_unitary(np.ones((2, 3), dtype=complex))


# ---------------------------------------------------------------------------
# _demultiplex
# ---------------------------------------------------------------------------

class TestDemultiplex:
    # ``_demultiplex`` forwards the (default) deprecated opt flags to the
    # recursive decomposition, which emits expected DeprecationWarnings.
    pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

    @pytest.mark.parametrize("opt_a1", [True, False])
    @pytest.mark.parametrize("opt_a2", [True, False])
    def test_all_type_reconstructs_multiplexer(self, opt_a1, opt_a2):
        um0 = _rand_unitary(4, 150)
        um1 = _rand_unitary(4, 151)
        # Explicit opt flags are deprecated internally; only the result matters.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            circ, _vmat, _wmat = qsd._demultiplex(
                um0, um1, opt_a1=opt_a1, opt_a2=opt_a2, _vw_type="all"
            )
        assert circ.num_qubits == 3
        assert _equiv(circ, scipy.linalg.block_diag(um0, um1))

    @pytest.mark.parametrize("ctrl_index", [0, 1, 2])
    def test_custom_control_index(self, ctrl_index):
        um0 = _rand_unitary(4, 160)
        um1 = _rand_unitary(4, 161)
        circ, _vmat, _wmat = qsd._demultiplex(
            um0, um1, _vw_type="all", _ctrl_index=ctrl_index
        )
        expected = _multiplexer_matrix(um0, um1, ctrl_index)
        assert circ.num_qubits == 3
        assert _equiv(circ, expected)

    @pytest.mark.parametrize("n", [2, 3])
    def test_two_block_sizes(self, n):
        um0 = _rand_unitary(2**n, 170 + n)
        um1 = _rand_unitary(2**n, 180 + n)
        circ, _vmat, _wmat = qsd._demultiplex(um0, um1, _vw_type="all")
        assert circ.num_qubits == n + 1
        assert _equiv(circ, scipy.linalg.block_diag(um0, um1))

    @pytest.mark.parametrize("vw_type", ["all", "only_v", "only_w"])
    @pytest.mark.parametrize("opt_a1", [True, False])
    def test_returned_v_and_w_invariants(self, vw_type, opt_a1):
        um0 = _rand_unitary(4, 190)
        um1 = _rand_unitary(4, 191)
        circ, vmat, wmat = qsd._demultiplex(um0, um1, opt_a1=opt_a1, _vw_type=vw_type)
        assert Operator(vmat).is_unitary()
        assert Operator(wmat).is_unitary()
        # Extract the diagonal matrix from the multiplexer identity
        # um0 = vmat @ dmat @ wmat, um1 = vmat @ dmat.conj() @ wmat.
        dmat = vmat.conj().T @ um0 @ wmat.conj().T
        assert np.allclose(dmat, np.diag(np.diag(dmat)))
        assert np.allclose(np.abs(np.diag(dmat)), 1.0)
        assert np.allclose(um0, vmat @ dmat @ wmat)
        assert np.allclose(um1, vmat @ dmat.conj() @ wmat)
        assert circ.num_qubits == 3

    def test_hermitian_branch_um1_equals_um0(self):
        um0 = _rand_unitary(4, 200)
        circ, vmat, wmat = qsd._demultiplex(um0, um0, _vw_type="all")
        assert _equiv(circ, scipy.linalg.block_diag(um0, um0))

    def test_hermitian_branch_um1_identity(self):
        um0 = _rand_unitary(4, 201)
        ident = np.eye(4, dtype=complex)
        circ, _vmat, _wmat = qsd._demultiplex(um0, ident, _vw_type="all")
        assert _equiv(circ, scipy.linalg.block_diag(um0, ident))

    def test_schur_branch_non_hermitian_product(self):
        um0 = _rand_unitary(4, 202)
        um1 = _rand_unitary(4, 203)
        product = um0 @ um1.conj().T
        # Sanity check that the generic branch is actually exercised.
        assert not np.allclose(product, product.conj().T)
        circ, _vmat, _wmat = qsd._demultiplex(um0, um1, _vw_type="all")
        assert _equiv(circ, scipy.linalg.block_diag(um0, um1))

    def test_only_v_and_only_w_build_smaller_circuits(self):
        um0 = _rand_unitary(4, 204)
        um1 = _rand_unitary(4, 205)
        full, _, _ = qsd._demultiplex(um0, um1, _vw_type="all")
        only_v, _, _ = qsd._demultiplex(um0, um1, _vw_type="only_v")
        only_w, _, _ = qsd._demultiplex(um0, um1, _vw_type="only_w")
        assert len(only_v.data) < len(full.data)
        assert len(only_w.data) < len(full.data)


# ---------------------------------------------------------------------------
# _get_ucrz
# ---------------------------------------------------------------------------

class TestGetUCRZ:
    @pytest.mark.parametrize("nqubits", [2, 3])
    def test_qubit_count_and_diagonal(self, nqubits):
        angles = np.linspace(-1.0, 1.0, 2 ** (nqubits - 1))
        circ = qsd._get_ucrz(nqubits, angles.copy(), _vw_type="all")
        assert circ.num_qubits == nqubits
        mat = Operator(circ).data
        assert np.allclose(mat, np.diag(np.diag(mat)))
        assert Operator(circ).is_unitary()

    @pytest.mark.parametrize("nqubits", [2, 3])
    def test_rotation_angles_match_control_values(self, nqubits):
        angles = np.array([0.1, -0.3, 0.7, 1.1][: 2 ** (nqubits - 1)])
        circ = qsd._get_ucrz(nqubits, angles.copy(), _vw_type="all")
        diag = np.diag(Operator(circ).data)
        for control in range(len(angles)):
            index0 = (control << 1) | 0
            index1 = (control << 1) | 1
            ratio = diag[index1] / diag[index0]
            assert np.isclose(ratio, np.exp(1j * angles[control]))

    @pytest.mark.parametrize("nqubits", [2, 3])
    def test_all_type_adds_exactly_one_final_cx(self, nqubits):
        angles = np.linspace(0.2, 1.4, 2 ** (nqubits - 1))
        full = qsd._get_ucrz(nqubits, angles.copy(), _vw_type="all")
        partial = qsd._get_ucrz(nqubits, angles.copy(), _vw_type=None)
        assert len(full.data) == len(partial.data) + 1
        assert full.data[-1].operation.name == "cx"
        assert [d.operation.name for d in full.data[:-1]] == [
            d.operation.name for d in partial.data
        ]

    def test_zero_angles_produce_no_rotations(self):
        angles = np.zeros(4)
        circ = qsd._get_ucrz(3, angles, _vw_type=None)
        assert circ.count_ops().get("rz", 0) == 0
        # Every emitted gate is a CX in this case.
        assert set(d.operation.name for d in circ.data) <= {"cx"}

    def test_tiny_angles_below_eps_are_skipped(self):
        angles = np.full(4, 1e-11)
        circ = qsd._get_ucrz(3, angles.copy(), _vw_type=None)
        assert circ.count_ops().get("rz", 0) == 0

    @pytest.mark.parametrize("nqubits", [2, 3])
    def test_rz_count_tracks_decoded_angles_above_eps(self, nqubits):
        angles = np.array([0.0, 1e-12, 1e-3, 0.9][: 2 ** (nqubits - 1)])
        decoded = angles.copy()
        UCPauliRotGate._dec_uc_rotations(decoded, 0, len(decoded), False)
        expected = int(np.sum(np.abs(decoded) > qsd._EPS))
        circ = qsd._get_ucrz(nqubits, angles.copy(), _vw_type=None)
        assert circ.count_ops().get("rz", 0) == expected

    def test_only_v_style_reverse(self):
        angles = np.linspace(0.1, 0.9, 4)
        forward = qsd._get_ucrz(3, angles.copy(), _vw_type=None)
        reversed_circ = forward.reverse_ops()
        assert [d.operation.name for d in reversed_circ.data] == list(
            reversed([d.operation.name for d in forward.data])
        )


# ---------------------------------------------------------------------------
# _apply_a2
# ---------------------------------------------------------------------------

class TestApplyA2:
    def test_no_marker_gate_returns_equivalent_circuit(self):
        circ = QuantumCircuit(2)
        circ.h(0)
        circ.cx(0, 1)
        out = qsd._apply_a2(circ)
        assert _equiv(out, Operator(circ).data)
        assert all(d.operation.name != "qsd2q" for d in out.data)

    def test_single_marker_gate_is_renamed_and_kept(self):
        mat = _rand_unitary(4, 210)
        circ = QuantumCircuit(2)
        circ.append(_qsd2q_gate(mat), [0, 1])
        out = qsd._apply_a2(circ)
        assert _equiv(out, Operator(circ).data)
        assert len(out.data) == 1
        assert out.data[0].operation.name != "qsd2q"

    def test_multiple_marker_gates_are_merged(self):
        mat1 = _rand_unitary(4, 211)
        mat2 = _rand_unitary(4, 212)
        circ = QuantumCircuit(3)
        circ.append(_qsd2q_gate(mat1), [0, 1])
        circ.cx(1, 2)
        circ.append(_qsd2q_gate(mat2), [0, 1])
        out = qsd._apply_a2(circ)
        assert _equiv(out, Operator(circ).data)
        assert all(d.operation.name != "qsd2q" for d in out.data)
        # The rolling optimization replaces the marker gates by at most
        # 2 + 3 CX gates.
        assert _cx_count(out) <= 6

    def test_input_circuit_is_not_mutated(self):
        mat = _rand_unitary(4, 213)
        circ = QuantumCircuit(2)
        circ.append(_qsd2q_gate(mat), [0, 1])
        before = [d.operation.name for d in circ.data]
        qsd._apply_a2(circ)
        assert [d.operation.name for d in circ.data] == before

    def test_three_marker_gates_roll_diagonals(self):
        circ = QuantumCircuit(3)
        circ.append(_qsd2q_gate(_rand_unitary(4, 214)), [0, 1])
        circ.cx(1, 2)
        circ.append(_qsd2q_gate(_rand_unitary(4, 215)), [0, 1])
        circ.cx(0, 2)
        circ.append(_qsd2q_gate(_rand_unitary(4, 216)), [0, 1])
        out = qsd._apply_a2(circ)
        assert _equiv(out, Operator(circ).data)
        assert all(d.operation.name != "qsd2q" for d in out.data)
        # Two rolled two-CX decompositions plus the final three-CX decomposition.
        assert _cx_count(out) <= 7


# ---------------------------------------------------------------------------
# _extract_multiplex_blocks
# ---------------------------------------------------------------------------

class TestExtractMultiplexBlocks:
    @pytest.mark.parametrize("nqubits", [2, 3])
    def test_blocks_match_manual_slicing(self, nqubits):
        mat = _rand_unitary(2**nqubits, 220 + nqubits)
        dim = 2**nqubits
        for k in range(nqubits):
            # The helper's ``k`` is an axis index: it selects qubit n-1-k.
            qubit = nqubits - 1 - k
            idx0 = [i for i in range(dim) if not (i >> qubit) & 1]
            idx1 = [i for i in range(dim) if (i >> qubit) & 1]
            um00, um11, um01, um10 = qsd._extract_multiplex_blocks(mat, k)
            assert np.allclose(um00, mat[np.ix_(idx0, idx0)])
            assert np.allclose(um11, mat[np.ix_(idx1, idx1)])
            assert np.allclose(um01, mat[np.ix_(idx0, idx1)])
            assert np.allclose(um10, mat[np.ix_(idx1, idx0)])

    @pytest.mark.parametrize("qubit", [0, 1, 2])
    def test_block_diagonal_matrix_has_zero_off_diagonals(self, qubit):
        nqubits = 3
        k = nqubits - 1 - qubit
        um0 = _rand_unitary(4, 230)
        um1 = _rand_unitary(4, 231)
        mat = _multiplexer_matrix(um0, um1, qubit)
        um00, um11, um01, um10 = qsd._extract_multiplex_blocks(mat, k)
        assert np.allclose(um00, um0)
        assert np.allclose(um11, um1)
        assert qsd._off_diagonals_are_zero(um01, um10)

    def test_generic_matrix_blocks_are_not_zero(self):
        mat = _rand_unitary(8, 240)
        for k in range(3):
            _um00, _um11, um01, um10 = qsd._extract_multiplex_blocks(mat, k)
            assert not qsd._off_diagonals_are_zero(um01, um10)


# ---------------------------------------------------------------------------
# _off_diagonals_are_zero
# ---------------------------------------------------------------------------

class TestOffDiagonalsAreZero:
    def test_exact_zeros(self):
        zeros = np.zeros((4, 4), dtype=complex)
        assert qsd._off_diagonals_are_zero(zeros, zeros)

    def test_values_below_tolerance(self):
        tiny = np.full((4, 4), 5e-13, dtype=complex)
        assert qsd._off_diagonals_are_zero(tiny, tiny)

    def test_values_above_tolerance(self):
        big = np.full((4, 4), 1e-9, dtype=complex)
        zeros = np.zeros((4, 4), dtype=complex)
        assert not qsd._off_diagonals_are_zero(big, zeros)
        assert not qsd._off_diagonals_are_zero(zeros, big)

    def test_custom_atol(self):
        values = np.full((4, 4), 5e-13, dtype=complex)
        zeros = np.zeros((4, 4), dtype=complex)
        assert qsd._off_diagonals_are_zero(values, zeros, atol=1e-12)
        assert not qsd._off_diagonals_are_zero(values, zeros, atol=1e-14)

    def test_complex_entries(self):
        zeros = np.zeros((2, 2), dtype=complex)
        values = np.full((2, 2), 1e-13j, dtype=complex)
        assert qsd._off_diagonals_are_zero(values, values)
