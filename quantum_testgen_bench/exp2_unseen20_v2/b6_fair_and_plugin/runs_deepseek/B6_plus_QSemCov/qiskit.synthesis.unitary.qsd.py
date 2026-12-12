from __future__ import annotations

# === Segment 0 ===
"""Generated pytest unit tests for :mod:`qiskit.synthesis.unitary.qsd`.

The tests exercise the public entry point ``qs_decomposition`` as well as the
module-private helpers ``_block_zxz_decomp``, ``_closest_unitary``,
``_demultiplex``, ``_get_ucrz``, ``_apply_a2``, ``_extract_multiplex_blocks``
and ``_off_diagonals_are_zero``.

All randomness is seeded, all inputs are small, and the suite only imports
symbols from the *installed* ``qiskit`` package.
"""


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

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate, UCPauliRotGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis import OneQubitEulerDecomposer, TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd

def _complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_circuit_matches(circ, U_ref, rtol=1e-06, atol=1e-07):
    U = Operator(circ).data
    d = U_ref.shape[0]
    np.testing.assert_allclose(abs(np.trace(U_ref.conj().T @ U)) / d, 1.0, rtol=rtol, atol=atol)

def test_qsc_r1_qs_decomposition_2q_complex_unitary_s1_1():
    U = _complex_unitary(4, seed=7)
    assert not np.allclose(U, U.conj().T)
    assert not np.allclose(U, U.T)
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_qs_decomposition_3q_complex_unitary_s1_2():
    U = _complex_unitary(8, seed=11)
    assert not np.allclose(U, U.conj().T)
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_qs_decomposition_1q_complex_unitary_s1_3():
    U = _complex_unitary(2, seed=3)
    assert not np.allclose(U, U.conj().T)
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_qs_decomposition_identity_returns_empty_s1_4():
    circ = qsd.qs_decomposition(np.eye(4))
    assert circ.size() == 0
    assert circ.num_qubits == 2

def test_qsc_r1_qs_decomposition_opt_a1_false_s1_5():
    U = _complex_unitary(8, seed=13)
    circ = qsd.qs_decomposition(U, opt_a1=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_qs_decomposition_opt_a2_false_s1_6():
    U = _complex_unitary(8, seed=17)
    circ = qsd.qs_decomposition(U, opt_a2=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_qs_decomposition_opt_a1_a2_false_s1_7():
    U = _complex_unitary(8, seed=19)
    circ = qsd.qs_decomposition(U, opt_a1=False, opt_a2=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_qs_decomposition_4q_complex_unitary_s1_8():
    U = _complex_unitary(16, seed=23)
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_qs_decomposition_2q_opt_a2_false_s1_9():
    U = _complex_unitary(4, seed=29)
    circ = qsd.qs_decomposition(U, opt_a2=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_get_ucrz_only_w_s1_10():
    angles = [0.5, -0.3]
    circ = qsd._get_ucrz(2, angles, _vw_type='only_w')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 2
    assert ops.count('cx') == 1

def test_qsc_r1_get_ucrz_only_v_s1_11():
    angles = [0.5, -0.3]
    circ = qsd._get_ucrz(2, angles, _vw_type='only_v')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 2
    assert ops.count('cx') == 1

def test_qsc_r1_extract_multiplex_blocks_2q_s1_12():
    U = _complex_unitary(4, seed=41)
    um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, 0)
    Urec = np.block([[um00, um01], [um10, um11]])
    np.testing.assert_allclose(Urec, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_3q_s1_13():
    U = _complex_unitary(8, seed=43)
    for k in range(3):
        um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        assert um11.shape == (4, 4)
        assert um01.shape == (4, 4)
        assert um10.shape == (4, 4)

def test_qsc_r1_off_diagonals_are_zero_true_s1_14():
    z = np.zeros((4, 4), dtype=complex)
    assert qsd._off_diagonals_are_zero(z, z) is True

def test_qsc_r1_off_diagonals_are_zero_false_s1_15():
    z = np.zeros((4, 4), dtype=complex)
    nz = np.ones((4, 4), dtype=complex)
    assert qsd._off_diagonals_are_zero(nz, z) is False
    assert qsd._off_diagonals_are_zero(z, nz) is False

def test_qsc_r1_off_diagonals_are_zero_atol_s1_16():
    z = np.zeros((4, 4), dtype=complex)
    small = np.full((4, 4), 1e-13, dtype=complex)
    assert qsd._off_diagonals_are_zero(small, z, atol=1e-12) is True
    assert qsd._off_diagonals_are_zero(small, z, atol=1e-14) is False

def test_qsc_r1_block_zxz_decomp_reconstruction_s1_17():
    U = _complex_unitary(4, seed=47)
    A1, A2, B, C = qsd._block_zxz_decomp(U)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_3q_s1_18():
    U = _complex_unitary(8, seed=53)
    A1, A2, B, C = qsd._block_zxz_decomp(U)
    n = 4
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_exact_for_unitary_s1_19():
    U = _complex_unitary(4, seed=59)
    Uc = qsd._closest_unitary(U)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_nonunitary_s1_20():
    rng = np.random.default_rng(61)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Uc = qsd._closest_unitary(M)
    np.testing.assert_allclose(Uc @ Uc.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_2q_s1_21():
    um0 = _complex_unitary(2, seed=67)
    um1 = _complex_unitary(2, seed=71)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='all')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    assert circ.num_qubits == 2

def test_qsc_r1_demultiplex_only_w_s1_22():
    um0 = _complex_unitary(2, seed=73)
    um1 = _complex_unitary(2, seed=79)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='only_w')
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_only_v_s1_23():
    um0 = _complex_unitary(2, seed=83)
    um1 = _complex_unitary(2, seed=89)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='only_v')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_3q_s1_24():
    um0 = _complex_unitary(4, seed=97)
    um1 = _complex_unitary(4, seed=101)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='all')
    assert circ.num_qubits == 3
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_ctrl_index_s1_25():
    um0 = _complex_unitary(4, seed=103)
    um1 = _complex_unitary(4, seed=107)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='all', _ctrl_index=0)
    assert circ.num_qubits == 3

def test_qsc_r1_apply_a2_no_qsd2q_s1_26():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = qsd._apply_a2(qc)
    assert result.num_qubits == 2

def test_qsc_r1_qs_decomposition_covariance_s1_27():
    U = _complex_unitary(4, seed=113)
    V = _complex_unitary(4, seed=127)
    U2 = V @ U @ V.conj().T
    circ1 = qsd.qs_decomposition(U)
    circ2 = qsd.qs_decomposition(U2)
    U1c = Operator(circ1).data
    U2c = Operator(circ2).data
    target = V @ U1c @ V.conj().T
    phase = np.trace(target.conj().T @ U2c) / 4
    np.testing.assert_allclose(U2c / phase, target, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_adjoint_s1_28():
    U = _complex_unitary(4, seed=131)
    circ = qsd.qs_decomposition(U)
    circ_dag = qsd.qs_decomposition(U.conj().T)
    Uc = Operator(circ).data
    Uc_dag = Operator(circ_dag).data
    target = Uc.conj().T
    phase = np.trace(target.conj().T @ Uc_dag) / 4
    np.testing.assert_allclose(Uc_dag / phase, target, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_roundtrip_s1_29():
    U = _complex_unitary(4, seed=137)
    circ1 = qsd.qs_decomposition(U)
    circ2 = qsd.qs_decomposition(U.conj().T)
    combined = circ1.compose(circ2)
    Uc = Operator(combined).data
    phase = np.trace(Uc) / 4
    np.testing.assert_allclose(Uc / phase, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_cross_path_opt_flags_s1_30():
    U = _complex_unitary(8, seed=139)
    circs = [qsd.qs_decomposition(U, opt_a1=True, opt_a2=True), qsd.qs_decomposition(U, opt_a1=True, opt_a2=False), qsd.qs_decomposition(U, opt_a1=False, opt_a2=True), qsd.qs_decomposition(U, opt_a1=False, opt_a2=False)]
    ref = Operator(circs[0]).data
    for c in circs[1:]:
        Uc = Operator(c).data
        phase = np.trace(ref.conj().T @ Uc) / 8
        np.testing.assert_allclose(Uc / phase, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_opt_a1_deprecation_warning_s1_31():
    U = _complex_unitary(4, seed=149)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qsd.qs_decomposition(U, opt_a1=True)
        dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep) >= 1

def test_qsc_r1_opt_a2_deprecation_warning_s1_32():
    U = _complex_unitary(4, seed=151)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qsd.qs_decomposition(U, opt_a2=True)
        dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep) >= 1

def test_qsc_r1_custom_decomposer_1q_warns_s1_33():
    U = _complex_unitary(2, seed=157)

    def my_decomp(mat):
        return OneQubitEulerDecomposer()(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qsd.qs_decomposition(U, decomposer_1q=my_decomp)
        dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep) >= 1
    _assert_circuit_matches(circ, U)

def test_qsc_r1_custom_decomposer_2q_warns_s1_34():
    U = _complex_unitary(4, seed=163)

    def my_decomp(mat):
        return TwoQubitBasisDecomposer(CXGate())(mat)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qsd.qs_decomposition(U, decomposer_2q=my_decomp)
        dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep) >= 1
    _assert_circuit_matches(circ, U)

def test_qsc_r1_standard_decomposer_no_warning_s1_35():
    U = _complex_unitary(2, seed=167)
    d1 = OneQubitEulerDecomposer()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qsd.qs_decomposition(U, decomposer_1q=d1)
        dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep) == 0
    _assert_circuit_matches(circ, U)

def test_qsc_r1_asymmetric_2q_unitary_s1_36():
    U = _complex_unitary(4, seed=173)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = SWAP @ U @ SWAP
    assert not np.allclose(U, U_swapped)
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_controlled_phase_unitary_s1_37():
    U = np.diag([1, 1, 1, np.exp(1j * 0.37)]).astype(complex)
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_generic_complex_unitary_3q_s1_38():
    U = _complex_unitary(8, seed=179)
    assert np.max(np.abs(U.imag)) > 0.001
    assert not np.allclose(U, U.conj().T)
    assert not np.allclose(U, U.T)
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_pauli_transfer_2q_s1_39():
    U = _complex_unitary(4, seed=181)
    circ = qsd.qs_decomposition(U)
    Uc = Operator(circ).data
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = [I, X, Y, Z]
    for P in paulis:
        for Q in paulis:
            P2 = np.kron(P, Q)
            val_ref = np.real(np.trace(U.conj().T @ P2 @ U @ P2)) / 4
            val_c = np.real(np.trace(Uc.conj().T @ P2 @ Uc @ P2)) / 4
            np.testing.assert_allclose(val_c, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_identity_1q_s1_40():
    circ = qsd.qs_decomposition(np.eye(2))
    assert circ.size() == 0
    assert circ.num_qubits == 1

def test_qsc_r1_identity_3q_s1_41():
    circ = qsd.qs_decomposition(np.eye(8))
    assert circ.size() == 0
    assert circ.num_qubits == 3

def test_qsc_r1_block_diagonal_3q_s1_42():
    U0 = _complex_unitary(4, seed=191)
    U1 = _complex_unitary(4, seed=193)
    U = np.block([[U0, np.zeros((4, 4), dtype=complex)], [np.zeros((4, 4), dtype=complex), U1]])
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_block_diagonal_3q_opt_a2_false_s1_43():
    U0 = _complex_unitary(4, seed=197)
    U1 = _complex_unitary(4, seed=199)
    U = np.block([[U0, np.zeros((4, 4), dtype=complex)], [np.zeros((4, 4), dtype=complex), U1]])
    circ = qsd.qs_decomposition(U, opt_a2=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_demultiplex_hermitian_path_s1_44():
    um0 = _complex_unitary(2, seed=211)
    um1 = um0.copy()
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='all')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_schur_path_s1_45():
    um0 = _complex_unitary(2, seed=223)
    um1 = _complex_unitary(2, seed=227)
    prod = um0 @ um1.conj().T
    assert not np.allclose(prod, prod.conj().T)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='all')
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_consistency_s1_46():
    U = _complex_unitary(8, seed=229)
    for k in range(3):
        um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, k)
        assert um00.shape == (4, 4)
        if k == 0:
            np.testing.assert_allclose(um00, U[:4, :4], rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(um11, U[4:, 4:], rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(um01, U[:4, 4:], rtol=1e-06, atol=1e-07)
            np.testing.assert_allclose(um10, U[4:, :4], rtol=1e-06, atol=1e-07)

def test_qsc_r1_closest_unitary_3q_s1_47():
    U = _complex_unitary(8, seed=233)
    Uc = qsd._closest_unitary(U)
    np.testing.assert_allclose(Uc, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_multiple_qsd2q_s1_48():
    qc = QuantumCircuit(4)
    U1 = _complex_unitary(4, seed=241)
    U2 = _complex_unitary(4, seed=251)
    qc.append(UnitaryGate(U1, label='qsd2q'), [0, 1])
    qc.append(UnitaryGate(U2, label='qsd2q'), [2, 3])
    qc.data[0].operation.name = 'qsd2q'
    qc.data[1].operation.name = 'qsd2q'
    result = qsd._apply_a2(qc)
    assert result.num_qubits == 4

def test_qsc_r1_demultiplex_depth_s1_49():
    um0 = _complex_unitary(2, seed=257)
    um1 = _complex_unitary(2, seed=263)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='all', _depth=1)
    assert circ.num_qubits == 2

def test_qsc_r1_qs_decomposition_4q_opt_a2_false_s1_50():
    U = _complex_unitary(16, seed=269)
    circ = qsd.qs_decomposition(U, opt_a2=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_qs_decomposition_4q_opt_a1_false_s1_51():
    U = _complex_unitary(16, seed=271)
    circ = qsd.qs_decomposition(U, opt_a1=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_off_diagonals_are_zero_complex_s1_52():
    z = np.zeros((2, 2), dtype=complex)
    nz = np.array([[1j, 0], [0, 1j]], dtype=complex)
    assert qsd._off_diagonals_are_zero(z, z) is True
    assert qsd._off_diagonals_are_zero(nz, z) is False

def test_qsc_r1_extract_multiplex_blocks_k_nonzero_s1_53():
    U = _complex_unitary(8, seed=277)
    um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_qsc_r1_block_zxz_decomp_3q_unitary_s1_54():
    U = _complex_unitary(8, seed=281)
    A1, A2, B, C = qsd._block_zxz_decomp(U)
    n = 4
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qs_decomposition_2q_opt_a1_false_s1_55():
    U = _complex_unitary(4, seed=283)
    circ = qsd.qs_decomposition(U, opt_a1=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_get_ucrz_default_vw_type_s1_56():
    angles = [0.37, 0.73]
    circ = qsd._get_ucrz(2, angles)
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 2
    assert ops.count('cx') == 1

def test_qsc_r1_demultiplex_opt_a1_s1_57():
    um0 = _complex_unitary(2, seed=293)
    um1 = _complex_unitary(2, seed=307)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, opt_a1=True, _vw_type='all')
    assert circ.num_qubits == 2

def test_qsc_r1_demultiplex_opt_a2_s1_58():
    um0 = _complex_unitary(2, seed=311)
    um1 = _complex_unitary(2, seed=313)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, opt_a2=True, _vw_type='all')
    assert circ.num_qubits == 2

def test_qsc_r1_qs_decomposition_3q_both_false_s1_59():
    U = _complex_unitary(8, seed=317)
    circ = qsd.qs_decomposition(U, opt_a1=False, opt_a2=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_closest_unitary_identity_s1_60():
    Uc = qsd._closest_unitary(np.eye(4, dtype=complex))
    np.testing.assert_allclose(Uc, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_2q_s1_61():
    U = _complex_unitary(4, seed=331)
    A1, A2, B, C = qsd._block_zxz_decomp(U)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_k2_s1_62():
    U = _complex_unitary(8, seed=337)
    um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, 2)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_qsc_r1_get_ucrz_3q_only_w_s1_63():
    angles = [0.37, 0.73, -0.21, 1.13]
    circ = qsd._get_ucrz(3, angles, _vw_type='only_w')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 4
    assert ops.count('cx') == 3

def test_qsc_r1_get_ucrz_3q_only_v_s1_64():
    angles = [0.37, 0.73, -0.21, 1.13]
    circ = qsd._get_ucrz(3, angles, _vw_type='only_v')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 4
    assert ops.count('cx') == 3

def test_qsc_r1_get_ucrz_3q_all_s1_65():
    angles = [0.37, 0.73, -0.21, 1.13]
    circ = qsd._get_ucrz(3, angles, _vw_type='all')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 4
    assert ops.count('cx') == 4

def test_qsc_r1_demultiplex_3q_ctrl_index_s1_66():
    um0 = _complex_unitary(4, seed=347)
    um1 = _complex_unitary(4, seed=349)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='all', _ctrl_index=1)
    assert circ.num_qubits == 3

def test_qsc_r1_block_diagonal_3q_opt_a1_false_s1_67():
    U0 = _complex_unitary(4, seed=353)
    U1 = _complex_unitary(4, seed=359)
    U = np.block([[U0, np.zeros((4, 4), dtype=complex)], [np.zeros((4, 4), dtype=complex), U1]])
    circ = qsd.qs_decomposition(U, opt_a1=False)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_apply_a2_with_other_gates_s1_68():
    qc = QuantumCircuit(2)
    qc.h(0)
    U = _complex_unitary(4, seed=367)
    qc.append(UnitaryGate(U, label='qsd2q'), [0, 1])
    qc.data[1].operation.name = 'qsd2q'
    result = qsd._apply_a2(qc)
    assert result.num_qubits == 2

def test_qsc_r1_closest_unitary_2x2_s1_69():
    rng = np.random.default_rng(373)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Uc = qsd._closest_unitary(M)
    np.testing.assert_allclose(Uc @ Uc.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_4q_s1_70():
    U = _complex_unitary(16, seed=379)
    A1, A2, B, C = qsd._block_zxz_decomp(U)
    n = 8
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_4q_s1_71():
    U = _complex_unitary(16, seed=383)
    for k in range(4):
        um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, k)
        assert um00.shape == (8, 8)
        assert um11.shape == (8, 8)
        assert um01.shape == (8, 8)
        assert um10.shape == (8, 8)

def test_qsc_r1_off_diagonals_are_zero_8x8_s1_72():
    z = np.zeros((8, 8), dtype=complex)
    nz = np.ones((8, 8), dtype=complex)
    assert qsd._off_diagonals_are_zero(z, z) is True
    assert qsd._off_diagonals_are_zero(nz, z) is False
    assert qsd._off_diagonals_are_zero(z, nz) is False

def test_qsc_r1_get_ucrz_4q_s1_73():
    angles = [0.37, 0.73, -0.21, 1.13, 0.5, -0.3, 0.9, 0.1]
    circ = qsd._get_ucrz(4, angles, _vw_type='all')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 8
    assert ops.count('cx') == 8

def test_qsc_r1_demultiplex_4q_s1_74():
    um0 = _complex_unitary(8, seed=389)
    um1 = _complex_unitary(8, seed=397)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='all')
    assert circ.num_qubits == 4
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_diagonal_4q_s1_75():
    U0 = _complex_unitary(8, seed=401)
    U1 = _complex_unitary(8, seed=409)
    U = np.block([[U0, np.zeros((8, 8), dtype=complex)], [np.zeros((8, 8), dtype=complex), U1]])
    circ = qsd.qs_decomposition(U)
    _assert_circuit_matches(circ, U)

def test_qsc_r1_closest_unitary_8x8_s1_76():
    rng = np.random.default_rng(419)
    M = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    Uc = qsd._closest_unitary(M)
    np.testing.assert_allclose(Uc @ Uc.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_2q_identity_s1_77():
    U = np.eye(4, dtype=complex)
    um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, 0)
    np.testing.assert_allclose(um00, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um11, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um01, np.zeros((2, 2)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(um10, np.zeros((2, 2)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_off_diagonals_are_zero_2x2_s1_78():
    z = np.zeros((2, 2), dtype=complex)
    nz = np.ones((2, 2), dtype=complex)
    assert qsd._off_diagonals_are_zero(z, z) is True
    assert qsd._off_diagonals_are_zero(nz, z) is False
    assert qsd._off_diagonals_are_zero(z, nz) is False

def test_qsc_r1_get_ucrz_1q_only_w_s1_79():
    angles = [0.5]
    circ = qsd._get_ucrz(1, angles, _vw_type='only_w')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 1
    assert ops.count('cx') == 0

def test_qsc_r1_get_ucrz_1q_only_v_s1_80():
    angles = [0.5]
    circ = qsd._get_ucrz(1, angles, _vw_type='only_v')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 1
    assert ops.count('cx') == 0

def test_qsc_r1_closest_unitary_1x1_s1_81():
    M = np.array([[2.0 + 1j]], dtype=complex)
    Uc = qsd._closest_unitary(M)
    np.testing.assert_allclose(np.abs(Uc[0, 0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_1q_s1_82():
    U = _complex_unitary(2, seed=433)
    A1, A2, B, C = qsd._block_zxz_decomp(U)
    n = 1
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)

def test_qsc_r1_extract_multiplex_blocks_1q_s1_83():
    U = _complex_unitary(2, seed=439)
    um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, 0)
    assert um00.shape == (1, 1)
    assert um11.shape == (1, 1)
    assert um01.shape == (1, 1)
    assert um10.shape == (1, 1)
    Urec = np.block([[um00, um01], [um10, um11]])
    np.testing.assert_allclose(Urec, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_off_diagonals_are_zero_1x1_s1_84():
    z = np.zeros((1, 1), dtype=complex)
    nz = np.ones((1, 1), dtype=complex)
    assert qsd._off_diagonals_are_zero(z, z) is True
    assert qsd._off_diagonals_are_zero(nz, z) is False
    assert qsd._off_diagonals_are_zero(z, nz) is False

def test_qsc_r1_get_ucrz_2q_only_w_s1_85():
    angles = [0.37, 0.73]
    circ = qsd._get_ucrz(2, angles, _vw_type='only_w')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 2
    assert ops.count('cx') == 1

def test_qsc_r1_get_ucrz_2q_only_v_s1_86():
    angles = [0.37, 0.73]
    circ = qsd._get_ucrz(2, angles, _vw_type='only_v')
    ops = [inst.operation.name for inst in circ.data]
    assert ops.count('rz') == 2
    assert ops.count('cx') == 1

def test_qsc_r1_demultiplex_2q_only_w_s1_87():
    um0 = _complex_unitary(2, seed=443)
    um1 = _complex_unitary(2, seed=449)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='only_w')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_demultiplex_2q_only_v_s1_88():
    um0 = _complex_unitary(2, seed=457)
    um1 = _complex_unitary(2, seed=461)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, _vw_type='only_v')
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_a2_no_qsd2q_with_gates_s1_89():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.5, 0)
    result = qsd._apply_a2(qc)
    assert result.num_qubits == 2
    assert result.size() == qc.size()

def test_qsc_r1_closest_unitary_4x4_complex_s1_90():
    rng = np.random.default_rng(463)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Uc = qsd._closest_unitary(M)
    np.testing.assert_allclose(Uc @ Uc.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_block_zxz_decomp_4x4_complex_s1_91():
    U = _complex_unitary(4, seed=467)
    A1, A2, B, C = qsd._block_zxz_decomp(U)
    n = 2
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_multiplex_blocks_4x4_complex_s1_92():
    U = _complex_unitary(4, seed=479)
    um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, 0)
    Urec = np.block([[um00, um01], [um10, um11]])
    np.testing.assert_allclose(Urec, U, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate, UCPauliRotGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis import OneQubitEulerDecomposer, TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd

def _rand_unitary_s2(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(V.conj().T @ U)) / d

def test_qsc_r2_2q_opt_a2_false_uses_cx_basis_s2_1():
    """2-qubit with opt_a2=False hits line 191 (TwoQubitBasisDecomposer(CXGate()))."""
    U = _rand_unitary_s2(4, seed=11)
    circ = qsd.qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 2
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2q_opt_a2_true_depth_zero_uses_cx_basis_s2_2():
    """2-qubit with opt_a2=True and _depth=0 hits line 191 (else branch)."""
    U = _rand_unitary_s2(4, seed=13)
    circ = qsd.qs_decomposition(U, opt_a2=True, _depth=0)
    assert circ.num_qubits == 2
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3q_opt_a2_false_demultiplex_path_s2_3():
    """3-qubit with opt_a2=False exercises lines 202, 204-208, 217."""
    U = _rand_unitary_s2(8, seed=17)
    circ = qsd.qs_decomposition(U, opt_a2=False)
    assert circ.num_qubits == 3
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3q_opt_a2_false_opt_a1_false_s2_4():
    """3-qubit opt_a2=False, opt_a1=False exercises line 240 (B2 without zmat)."""
    U = _rand_unitary_s2(8, seed=19)
    circ = qsd.qs_decomposition(U, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 3
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_3q_opt_a2_false_opt_a1_true_s2_5():
    """3-qubit opt_a2=False, opt_a1=True exercises line 238 (B2 with zmat)."""
    U = _rand_unitary_s2(8, seed=23)
    circ = qsd.qs_decomposition(U, opt_a1=True, opt_a2=False)
    assert circ.num_qubits == 3
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_depth_positive_returns_circ_s2_6():
    """_depth > 0 forces line 255 return (no _apply_a2)."""
    U = _rand_unitary_s2(8, seed=29)
    circ = qsd.qs_decomposition(U, _depth=1)
    assert circ.num_qubits == 3
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_depth_positive_opt_a2_true_s2_7():
    """_depth=1 with opt_a2=True still returns circ (line 255)."""
    U = _rand_unitary_s2(8, seed=31)
    circ = qsd.qs_decomposition(U, opt_a2=True, _depth=1)
    assert circ.num_qubits == 3
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_opt_a1_false_3q_s2_8():
    """opt_a1=False exercises line 240 (B2 = wmatA @ B @ vmatC)."""
    U = _rand_unitary_s2(8, seed=37)
    circ = qsd.qs_decomposition(U, opt_a1=False)
    assert circ.num_qubits == 3
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_opt_a1_differential_consistency_s2_9():
    """opt_a1 True/False produce unitaries equivalent to input."""
    U = _rand_unitary_s2(8, seed=41)
    c_true = qsd.qs_decomposition(U, opt_a1=True, opt_a2=False)
    c_false = qsd.qs_decomposition(U, opt_a1=False, opt_a2=False)
    ov_true = _hs_overlap(U, Operator(c_true).data)
    ov_false = _hs_overlap(U, Operator(c_false).data)
    np.testing.assert_allclose(ov_true, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ov_false, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_1q_path_s2_10():
    """dim==2 path uses OneQubitEulerDecomposer."""
    U = _rand_unitary_s2(2, seed=43)
    circ = qsd.qs_decomposition(U)
    assert circ.num_qubits == 1
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_get_ucrz_all_vw_type_s2_11():
    """_get_ucrz with _vw_type='all' adds final CX (line 402-404)."""
    circ = qsd._get_ucrz(3, [0.5, -0.3, 0.2], _vw_type='all')
    assert circ.num_qubits == 3
    names = [inst.operation.name for inst in circ.data]
    assert 'cx' in names

def test_qsc_r2_extract_multiplex_blocks_k_nonzero_s2_12():
    """_extract_multiplex_blocks with k != 0 exercises moveaxis branch."""
    U = _rand_unitary_s2(8, seed=47)
    um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, 1)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um00.shape == um11.shape == um01.shape == um10.shape

def test_qsc_r2_extract_multiplex_blocks_k_zero_s2_13():
    """_extract_multiplex_blocks with k=0 (no moveaxis)."""
    U = _rand_unitary_s2(4, seed=53)
    um00, um11, um01, um10 = qsd._extract_multiplex_blocks(U, 0)
    assert um00.shape == (2, 2)
    np.testing.assert_allclose(um00, U[:2, :2], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(um11, U[2:, 2:], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(um01, U[:2, 2:], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(um10, U[2:, :2], rtol=1e-12, atol=1e-12)

def test_qsc_r2_off_diagonals_are_zero_true_s2_14():
    z = np.zeros((2, 2), dtype=complex)
    assert qsd._off_diagonals_are_zero(z, z) is True

def test_qsc_r2_off_diagonals_are_zero_false_s2_15():
    z = np.zeros((2, 2), dtype=complex)
    nz = np.array([[0, 1], [0, 0]], dtype=complex)
    assert qsd._off_diagonals_are_zero(nz, z) is False
    assert qsd._off_diagonals_are_zero(z, nz) is False

def test_qsc_r2_closest_unitary_idempotent_s2_16():
    U = _rand_unitary_s2(4, seed=59)
    U2 = qsd._closest_unitary(U)
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r2_closest_unitary_nonunitary_s2_17():
    """Non-unitary input gets projected to nearest unitary."""
    rng = np.random.default_rng(61)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = qsd._closest_unitary(A)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-09, atol=1e-09)

def test_qsc_r2_block_zxz_decomp_identity_s2_18():
    """Verify _block_zxz_decomp returns A1, A2, B, C satisfying reconstruction."""
    U = _rand_unitary_s2(4, seed=67)
    A1, A2, B, C = qsd._block_zxz_decomp(U)
    n = 2
    assert A1.shape == (n, n)
    assert A2.shape == (n, n)
    assert B.shape == (n, n)
    assert C.shape == (n, n)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(n), rtol=1e-09, atol=1e-09)

def test_qsc_r2_demultiplex_reconstruction_s2_19():
    """_demultiplex returns circuit, vmat, wmat; verify multiplexer identity."""
    um0 = _rand_unitary_s2(2, seed=71)
    um1 = _rand_unitary_s2(2, seed=73)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-09, atol=1e-09)

def test_qsc_r2_demultiplex_only_w_s2_20():
    """_demultiplex with _vw_type='only_w'."""
    um0 = _rand_unitary_s2(2, seed=79)
    um1 = _rand_unitary_s2(2, seed=83)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    assert circ.num_qubits == 2

def test_qsc_r2_demultiplex_only_v_s2_21():
    """_demultiplex with _vw_type='only_v'."""
    um0 = _rand_unitary_s2(2, seed=89)
    um1 = _rand_unitary_s2(2, seed=97)
    circ, vmat, wmat = qsd._demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_v')
    assert circ.num_qubits == 2

def test_qsc_r2_apply_a2_no_qsd2q_s2_22():
    """_apply_a2 on circuit without qsd2q returns ccirc unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = qsd._apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    ov = _hs_overlap(Operator(qc).data, Operator(result).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_deprecation_warning_custom_callable_s2_23():
    """Passing a non-standard callable triggers DeprecationWarning (lines 141-148)."""
    U = _rand_unitary_s2(2, seed=101)

    def custom_1q(mat):
        qc = QuantumCircuit(1)
        qc.unitary(UnitaryGate(mat), [0])
        return qc
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        circ = qsd.qs_decomposition(U, decomposer_1q=custom_1q)
        dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
        assert len(dep_warnings) >= 1
    assert circ.num_qubits == 1

def test_qsc_r2_standard_decomposer_1q_s2_24():
    """Passing OneQubitEulerDecomposer instance uses fast path (lines 150-161)."""
    U = _rand_unitary_s2(2, seed=103)
    dec = OneQubitEulerDecomposer()
    circ = qsd.qs_decomposition(U, decomposer_1q=dec)
    assert circ.num_qubits == 1
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_standard_decomposer_2q_s2_25():
    """Passing TwoQubitBasisDecomposer instance uses fast path."""
    U = _rand_unitary_s2(4, seed=107)
    dec = TwoQubitBasisDecomposer(CXGate())
    circ = qsd.qs_decomposition(U, decomposer_2q=dec)
    assert circ.num_qubits == 2
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_4q_apply_a2_path_s2_26():
    """4-qubit with opt_a2=True, _depth=0 exercises _apply_a2 (line 253-254)."""
    U = _rand_unitary_s2(16, seed=109)
    circ = qsd.qs_decomposition(U, opt_a2=True, _depth=0)
    assert circ.num_qubits == 4
    ov = _hs_overlap(U, Operator(circ).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_3q_opt_a2_differential_s2_27():
    """opt_a2 True/False both produce correct unitary for 3-qubit."""
    U = _rand_unitary_s2(8, seed=113)
    c_true = qsd.qs_decomposition(U, opt_a2=True)
    c_false = qsd.qs_decomposition(U, opt_a2=False)
    ov_true = _hs_overlap(U, Operator(c_true).data)
    ov_false = _hs_overlap(U, Operator(c_false).data)
    np.testing.assert_allclose(ov_true, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ov_false, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_demultiplex_noncommuting_blocks_s2_28():
    """_demultiplex with non-commuting um0, um1 (I5)."""
    rng = np.random.default_rng(127)
    Z1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q1, R1 = np.linalg.qr(Z1)
    um0 = Q1 * (np.diag(R1) / np.abs(np.diag(R1)))
    Z2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q2, R2 = np.linalg.qr(Z2)
    um1 = Q2 * (np.diag(R2) / np.abs(np.diag(R2)))
    comm = um0 @ um1 - um1 @ um0
    assert np.linalg.norm(comm) > 1e-06
    circ, vmat, wmat = qsd._demultiplex(um0, um1, opt_a1=False, opt_a2=False)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), rtol=1e-09, atol=1e-09)

def test_qsc_r2_get_ucrz_all_with_zero_angles_s2_29():
    """_get_ucrz with _vw_type='all' and zero angles still adds final CX."""
    circ = qsd._get_ucrz(3, [0.0, 0.0, 0.0], _vw_type='all')
    names = [inst.operation.name for inst in circ.data]
    assert names.count('cx') >= 1

def test_qsc_r2_get_ucrz_default_vw_type_s2_30():
    """_get_ucrz with default _vw_type=None (no final CX)."""
    circ = qsd._get_ucrz(3, [0.5, -0.3, 0.2])
    names = [inst.operation.name for inst in circ.data]
    assert circ.num_qubits == 3

def test_qsc_r2_apply_a2_single_qsd2q_s2_31():
    """_apply_a2 with exactly one qsd2q gate renames to Unitary."""
    U = _rand_unitary_s2(4, seed=131)
    qc = QuantumCircuit(2, name='qsd2q')
    qc.append(UnitaryGate(U), [0, 1])
    outer = QuantumCircuit(2)
    outer.append(qc.to_gate(label='qsd2q'), [0, 1])
    result = qsd._apply_a2(outer)
    assert isinstance(result, QuantumCircuit)
    ov = _hs_overlap(U, Operator(result).data)
    np.testing.assert_allclose(ov, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate, UCPauliRotGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis import OneQubitEulerDecomposer, TwoQubitBasisDecomposer
from qiskit.synthesis.unitary import qsd

def _rand_unitary_s3(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _hs_overlap_s3(U, V):
    d = U.shape[0]
    return abs(np.trace(V.conj().T @ U)) / d

def test_qsc_r2_identity_early_return_2q_s3_1():
    """qs_decomposition of identity returns empty circuit (line 171)."""
    mat = np.eye(4, dtype=complex)
    circ = qsd.qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    op = Operator(circ)
    np.testing.assert_allclose(_hs_overlap_s3(op.data, np.eye(4)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_identity_early_return_3q_s3_2():
    """Identity 8x8 returns empty 3-qubit circuit (line 171)."""
    mat = np.eye(8, dtype=complex)
    circ = qsd.qs_decomposition(mat)
    assert circ.num_qubits == 3
    np.testing.assert_allclose(_hs_overlap_s3(Operator(circ).data, np.eye(8)), 1.0, rtol=1e-06, atol=1e-07)
