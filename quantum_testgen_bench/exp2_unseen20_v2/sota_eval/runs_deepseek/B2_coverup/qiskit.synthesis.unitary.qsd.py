# === Segment 0 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition

def _random_unitary(n, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(m)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def test_qs_decomposition_identity_s0_1():
    mat = np.identity(4)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_one_qubit_s0_2():
    mat = _random_unitary(2, seed=1)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_two_qubit_s0_3():
    mat = _random_unitary(4, seed=2)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_s0_4():
    mat = _random_unitary(8, seed=3)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_controlled_block_diagonal_s0_5():
    sub = _random_unitary(2, seed=4)
    mat = np.identity(4, dtype=complex)
    mat[2:, 2:] = sub
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_with_decomposers_s0_6():
    mat = _random_unitary(4, seed=5)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_deprecated_callables_s0_7():
    mat = _random_unitary(4, seed=6)

    def custom_1q(m):
        return OneQubitEulerDecomposer('ZXZ')(m)

    def custom_2q(m):
        return TwoQubitBasisDecomposer(CXGate())(m)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(mat, decomposer_1q=custom_1q, decomposer_2q=custom_2q)
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) >= 2
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_deprecated_opt_args_s0_8():
    mat = _random_unitary(4, seed=7)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circ = qs_decomposition(mat, opt_a1=True, opt_a2=True)
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) >= 2
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_opt_a1_false_s0_9():
    mat = _random_unitary(4, seed=8)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_opt_a2_false_s0_10():
    mat = _random_unitary(4, seed=9)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=True, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_opt_a1_none_opt_a2_false_s0_11():
    mat = _random_unitary(4, seed=10)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a2_false_s0_12():
    mat = _random_unitary(8, seed=11)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_s0_13():
    mat = _random_unitary(8, seed=12)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_only_1q_decomposer_s0_14():
    mat = _random_unitary(4, seed=13)
    d1q = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_only_2q_decomposer_s0_15():
    mat = _random_unitary(4, seed=14)
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_with_decomposers_s0_16():
    mat = _random_unitary(8, seed=15)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_s0_17():
    sub = _random_unitary(4, seed=16)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_s0_18():
    mat = _random_unitary(16, seed=17)
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a2_false_s0_19():
    mat = _random_unitary(16, seed=18)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_s0_20():
    mat = _random_unitary(16, seed=19)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_s0_21():
    sub = _random_unitary(8, seed=20)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    circ = qs_decomposition(mat)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_one_qubit_with_decomposer_s0_22():
    mat = _random_unitary(2, seed=21)
    d1q = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_one_qubit_opt_a2_false_s0_23():
    mat = _random_unitary(2, seed=22)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_two_qubit_opt_a1_false_s0_24():
    mat = _random_unitary(4, seed=23)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_two_qubit_opt_a1_false_opt_a2_false_s0_25():
    mat = _random_unitary(4, seed=24)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_s0_26():
    mat = _random_unitary(8, seed=25)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_s0_27():
    mat = _random_unitary(16, seed=26)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_s0_28():
    sub = _random_unitary(4, seed=27)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_s0_29():
    sub = _random_unitary(8, seed=28)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_with_1q_decomposer_only_s0_30():
    mat = _random_unitary(8, seed=29)
    d1q = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_with_2q_decomposer_only_s0_31():
    mat = _random_unitary(8, seed=30)
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_with_decomposers_s0_32():
    mat = _random_unitary(16, seed=31)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_with_1q_decomposer_only_s0_33():
    mat = _random_unitary(16, seed=32)
    d1q = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_with_2q_decomposer_only_s0_34():
    mat = _random_unitary(16, seed=33)
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_with_decomposers_s0_35():
    sub = _random_unitary(4, seed=34)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_with_decomposers_s0_36():
    sub = _random_unitary(8, seed=35)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_s0_37():
    sub = _random_unitary(4, seed=36)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_s0_38():
    sub = _random_unitary(8, seed=37)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_s0_39():
    sub = _random_unitary(4, seed=38)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_s0_40():
    sub = _random_unitary(8, seed=39)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_with_1q_decomposer_only_s0_41():
    sub = _random_unitary(4, seed=40)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_with_2q_decomposer_only_s0_42():
    sub = _random_unitary(4, seed=41)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_with_1q_decomposer_only_s0_43():
    sub = _random_unitary(8, seed=42)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_with_2q_decomposer_only_s0_44():
    sub = _random_unitary(8, seed=43)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_with_decomposers_s0_45():
    sub = _random_unitary(4, seed=44)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_with_decomposers_s0_46():
    sub = _random_unitary(8, seed=45)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a2_false_with_decomposers_s0_47():
    mat = _random_unitary(8, seed=46)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a2_false_with_decomposers_s0_48():
    mat = _random_unitary(16, seed=47)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_with_decomposers_s0_49():
    mat = _random_unitary(8, seed=48)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_with_decomposers_s0_50():
    mat = _random_unitary(16, seed=49)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_with_decomposers_s0_51():
    mat = _random_unitary(8, seed=50)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_with_decomposers_s0_52():
    mat = _random_unitary(16, seed=51)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_with_decomposers_s0_53():
    sub = _random_unitary(4, seed=52)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_with_decomposers_s0_54():
    sub = _random_unitary(8, seed=53)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_with_decomposers_s0_55():
    sub = _random_unitary(4, seed=54)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_with_decomposers_s0_56():
    sub = _random_unitary(8, seed=55)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_with_1q_decomposer_only_s0_57():
    sub = _random_unitary(4, seed=56)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_with_2q_decomposer_only_s0_58():
    sub = _random_unitary(4, seed=57)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_with_1q_decomposer_only_s0_59():
    sub = _random_unitary(8, seed=58)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_with_2q_decomposer_only_s0_60():
    sub = _random_unitary(8, seed=59)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a2_false_with_1q_decomposer_only_s0_61():
    mat = _random_unitary(8, seed=60)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a2_false_with_2q_decomposer_only_s0_62():
    mat = _random_unitary(8, seed=61)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a2_false_with_1q_decomposer_only_s0_63():
    mat = _random_unitary(16, seed=62)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a2_false_with_2q_decomposer_only_s0_64():
    mat = _random_unitary(16, seed=63)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_with_1q_decomposer_only_s0_65():
    mat = _random_unitary(8, seed=64)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_with_2q_decomposer_only_s0_66():
    mat = _random_unitary(8, seed=65)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_with_1q_decomposer_only_s0_67():
    mat = _random_unitary(16, seed=66)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_with_2q_decomposer_only_s0_68():
    mat = _random_unitary(16, seed=67)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_with_1q_decomposer_only_s0_69():
    mat = _random_unitary(8, seed=68)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_with_2q_decomposer_only_s0_70():
    mat = _random_unitary(8, seed=69)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_with_1q_decomposer_only_s0_71():
    mat = _random_unitary(16, seed=70)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_with_2q_decomposer_only_s0_72():
    mat = _random_unitary(16, seed=71)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_with_1q_decomposer_only_s0_73():
    sub = _random_unitary(4, seed=72)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_with_2q_decomposer_only_s0_74():
    sub = _random_unitary(4, seed=73)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_with_1q_decomposer_only_s0_75():
    sub = _random_unitary(8, seed=74)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_with_2q_decomposer_only_s0_76():
    sub = _random_unitary(8, seed=75)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_with_1q_decomposer_only_s0_77():
    sub = _random_unitary(4, seed=76)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_with_2q_decomposer_only_s0_78():
    sub = _random_unitary(4, seed=77)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_with_1q_decomposer_only_s0_79():
    sub = _random_unitary(8, seed=78)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_with_2q_decomposer_only_s0_80():
    sub = _random_unitary(8, seed=79)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_with_1q_decomposer_only_2_s0_81():
    sub = _random_unitary(4, seed=80)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_with_1q_decomposer_only_2_s0_82():
    sub = _random_unitary(8, seed=81)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_with_2q_decomposer_only_2_s0_83():
    sub = _random_unitary(4, seed=82)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_with_2q_decomposer_only_2_s0_84():
    sub = _random_unitary(8, seed=83)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_with_1q_decomposer_only_2_s0_85():
    mat = _random_unitary(8, seed=84)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_with_1q_decomposer_only_2_s0_86():
    mat = _random_unitary(16, seed=85)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_with_2q_decomposer_only_2_s0_87():
    mat = _random_unitary(8, seed=86)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_with_2q_decomposer_only_2_s0_88():
    mat = _random_unitary(16, seed=87)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_with_1q_decomposer_only_2_s0_89():
    sub = _random_unitary(4, seed=88)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_with_1q_decomposer_only_2_s0_90():
    sub = _random_unitary(8, seed=89)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_with_2q_decomposer_only_2_s0_91():
    sub = _random_unitary(4, seed=90)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_with_2q_decomposer_only_2_s0_92():
    sub = _random_unitary(8, seed=91)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_with_decomposers_2_s0_93():
    sub = _random_unitary(4, seed=92)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_with_decomposers_2_s0_94():
    sub = _random_unitary(8, seed=93)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_with_decomposers_2_s0_95():
    sub = _random_unitary(4, seed=94)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_with_decomposers_2_s0_96():
    sub = _random_unitary(8, seed=95)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_with_decomposers_2_s0_97():
    sub = _random_unitary(4, seed=96)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_with_decomposers_2_s0_98():
    sub = _random_unitary(8, seed=97)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a2_false_with_decomposers_2_s0_99():
    mat = _random_unitary(8, seed=98)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a2_false_with_decomposers_2_s0_100():
    mat = _random_unitary(16, seed=99)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_with_decomposers_2_s0_101():
    mat = _random_unitary(8, seed=100)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_with_decomposers_2_s0_102():
    mat = _random_unitary(16, seed=101)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_with_decomposers_2_s0_103():
    mat = _random_unitary(8, seed=102)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_with_decomposers_2_s0_104():
    mat = _random_unitary(16, seed=103)
    d1q = OneQubitEulerDecomposer('ZXZ')
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_with_1q_decomposer_only_3_s0_105():
    sub = _random_unitary(4, seed=104)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_with_1q_decomposer_only_3_s0_106():
    sub = _random_unitary(8, seed=105)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a2_false_with_2q_decomposer_only_3_s0_107():
    sub = _random_unitary(4, seed=106)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a2_false_with_2q_decomposer_only_3_s0_108():
    sub = _random_unitary(8, seed=107)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_with_1q_decomposer_only_3_s0_109():
    sub = _random_unitary(4, seed=108)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_with_1q_decomposer_only_3_s0_110():
    sub = _random_unitary(8, seed=109)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_with_2q_decomposer_only_3_s0_111():
    sub = _random_unitary(4, seed=110)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_with_2q_decomposer_only_3_s0_112():
    sub = _random_unitary(8, seed=111)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_with_1q_decomposer_only_3_s0_113():
    sub = _random_unitary(4, seed=112)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_with_1q_decomposer_only_3_s0_114():
    sub = _random_unitary(8, seed=113)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_controlled_opt_a1_false_opt_a2_false_with_2q_decomposer_only_3_s0_115():
    sub = _random_unitary(4, seed=114)
    mat = np.identity(8, dtype=complex)
    mat[4:, 4:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_controlled_opt_a1_false_opt_a2_false_with_2q_decomposer_only_3_s0_116():
    sub = _random_unitary(8, seed=115)
    mat = np.identity(16, dtype=complex)
    mat[8:, 8:] = sub
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a2_false_with_1q_decomposer_only_3_s0_117():
    mat = _random_unitary(8, seed=116)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a2_false_with_1q_decomposer_only_3_s0_118():
    mat = _random_unitary(16, seed=117)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a2_false_with_2q_decomposer_only_3_s0_119():
    mat = _random_unitary(8, seed=118)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a2_false_with_2q_decomposer_only_3_s0_120():
    mat = _random_unitary(16, seed=119)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_with_1q_decomposer_only_3_s0_121():
    mat = _random_unitary(8, seed=120)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_with_1q_decomposer_only_3_s0_122():
    mat = _random_unitary(16, seed=121)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_with_2q_decomposer_only_3_s0_123():
    mat = _random_unitary(8, seed=122)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_with_2q_decomposer_only_3_s0_124():
    mat = _random_unitary(16, seed=123)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_with_1q_decomposer_only_3_s0_125():
    mat = _random_unitary(8, seed=124)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_with_1q_decomposer_only_3_s0_126():
    mat = _random_unitary(16, seed=125)
    d1q = OneQubitEulerDecomposer('ZXZ')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_1q=d1q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_three_qubit_opt_a1_false_opt_a2_false_with_2q_decomposer_only_3_s0_127():
    mat = _random_unitary(8, seed=126)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

def test_qs_decomposition_four_qubit_opt_a1_false_opt_a2_false_with_2q_decomposer_only_3_s0_128():
    mat = _random_unitary(16, seed=127)
    d2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ = qs_decomposition(mat, opt_a1=False, opt_a2=False, decomposer_2q=d2q)
    assert Operator(circ).equiv(Operator(mat))

# === Segment 1 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _demultiplex

def _random_unitary_s1(n, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    return q * (d / np.abs(d))

def _block_diag(um0, um1):
    n = um0.shape[0]
    block = np.zeros((2 * n, 2 * n), dtype=complex)
    block[:n, :n] = um0
    block[n:, n:] = um1
    return block

def _block_diag_ctrl0(um0, um1):
    """Block-diagonal multiplexer where the control is qubit 0 (LSB).

    In Qiskit's little-endian ordering, basis index = q1*2 + q0.  um0 acts when
    q0 == 0 (indices 0, 2) and um1 acts when q0 == 1 (indices 1, 3).
    """
    n = um0.shape[0]
    dim = 2 * n
    mat = np.zeros((dim, dim), dtype=complex)
    for i in range(n):
        for j in range(n):
            mat[2 * i, 2 * j] = um0[i, j]
            mat[2 * i + 1, 2 * j + 1] = um1[i, j]
    return mat

def test_demultiplex_hermitian_all_s1_1():
    """Hermitian branch, _vw_type='all' (default), _ctrl_index None."""
    um0 = _random_unitary_s1(2, 1)
    h = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    um1 = um0 @ h
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert np.allclose(vmat @ vmat.conj().T, np.eye(2), atol=1e-08)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(2), atol=1e-08)
    assert Operator(circ).equiv(Operator(_block_diag(um0, um1)))

def test_demultiplex_nonhermitian_all_s1_2():
    """Non-Hermitian branch (schur), _vw_type='all'."""
    um0 = _random_unitary_s1(2, 3)
    um1 = _random_unitary_s1(2, 4)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert circ.num_qubits == 2
    assert np.allclose(vmat @ vmat.conj().T, np.eye(2), atol=1e-08)
    assert np.allclose(wmat @ wmat.conj().T, np.eye(2), atol=1e-08)
    assert Operator(circ).equiv(Operator(_block_diag(um0, um1)))

def test_demultiplex_only_w_opt_a1_s1_3():
    """_vw_type='only_w' with opt_a1=True -> _get_ucrz without reverse."""
    um0 = _random_unitary_s1(2, 5)
    um1 = _random_unitary_s1(2, 6)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_w')
        circ_all, _, _ = _demultiplex(um0, um1, opt_a1=True, _vw_type='all')
    assert circ.num_qubits == 2
    assert circ.size() < circ_all.size()

def test_demultiplex_only_v_opt_a1_s1_4():
    """_vw_type='only_v' with opt_a1=True -> reversed ucrz branch."""
    um0 = _random_unitary_s1(2, 7)
    um1 = _random_unitary_s1(2, 8)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_v')
        circ_all, _, _ = _demultiplex(um0, um1, opt_a1=True, _vw_type='all')
    assert circ.num_qubits == 2
    assert circ.size() < circ_all.size()

def test_demultiplex_only_w_no_opt_a1_s1_5():
    """_vw_type='only_w' with opt_a1=False -> else branch for ucrz."""
    um0 = _random_unitary_s1(2, 9)
    um1 = _random_unitary_s1(2, 10)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, _vw_type='only_w')
    assert circ.num_qubits == 2

def test_demultiplex_only_v_no_opt_a1_s1_6():
    """_vw_type='only_v' with opt_a1=False -> else branch for ucrz."""
    um0 = _random_unitary_s1(2, 11)
    um1 = _random_unitary_s1(2, 12)
    circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, _vw_type='only_v')
    assert circ.num_qubits == 2

def test_demultiplex_ctrl_index_provided_s1_7():
    """Explicit _ctrl_index=0 places the control on qubit 0 (LSB)."""
    um0 = _random_unitary_s1(2, 13)
    um1 = _random_unitary_s1(2, 14)
    circ, vmat, wmat = _demultiplex(um0, um1, _ctrl_index=0)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(_block_diag_ctrl0(um0, um1)))

def test_demultiplex_three_qubit_all_s1_8():
    """Larger case exercising recursion with _vw_type='all'."""
    um0 = _random_unitary_s1(4, 15)
    um1 = _random_unitary_s1(4, 16)
    circ, vmat, wmat = _demultiplex(um0, um1)
    assert circ.num_qubits == 3
    assert Operator(circ).equiv(Operator(_block_diag(um0, um1)))

# === Segment 2 ===
"""Tests to cover lines 414-446 of qiskit/synthesis/unitary/qsd.py (_apply_a2)."""
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2

def _make_qsd2q_gate(matrix):
    """Create a gate named 'qsd2q' wrapping the given 2-qubit unitary matrix."""
    gate = UnitaryGate(matrix)
    gate.name = 'qsd2q'
    return gate

def _random_unitary_s2(dim, seed):
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, _ = np.linalg.qr(mat)
    return q

def test_apply_a2_no_qsd2q_gates_s2_1():
    """Lines 424-425: no qsd2q gates -> return ccirc unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = _apply_a2(qc)
    assert result is not None
    assert all((instr.operation.name != 'qsd2q' for instr in result.data))

def test_apply_a2_single_qsd2q_gate_s2_2():
    """Lines 426-429: exactly one qsd2q gate -> renamed to 'Unitary'."""
    mat = _random_unitary_s2(4, seed=1)
    qc = QuantumCircuit(2)
    qc.append(_make_qsd2q_gate(mat), [0, 1])
    result = _apply_a2(qc)
    names = [instr.operation.name for instr in result.data]
    assert 'qsd2q' not in names
    assert 'Unitary' in names
    assert Operator(result).equiv(Operator(mat))

def test_apply_a2_multiple_qsd2q_gates_s2_3():
    """Lines 431-446: multiple qsd2q gates -> rolling diagonal merge + final decompose."""
    mat1 = _random_unitary_s2(4, seed=2)
    mat2 = _random_unitary_s2(4, seed=3)
    qc = QuantumCircuit(2)
    qc.append(_make_qsd2q_gate(mat1), [0, 1])
    qc.append(_make_qsd2q_gate(mat2), [0, 1])
    original = Operator(qc)
    result = _apply_a2(qc)
    assert all((instr.operation.name != 'qsd2q' for instr in result.data))
    assert Operator(result).equiv(original)

def test_apply_a2_three_qsd2q_gates_s2_4():
    """Lines 431-446 with more than two gates to exercise the zip loop fully."""
    mats = [_random_unitary_s2(4, seed=s) for s in (10, 11, 12)]
    qc = QuantumCircuit(2)
    for m in mats:
        qc.append(_make_qsd2q_gate(m), [0, 1])
    original = Operator(qc)
    result = _apply_a2(qc)
    assert all((instr.operation.name != 'qsd2q' for instr in result.data))
    assert Operator(result).equiv(original)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _block_zxz_decomp

def _random_unitary_s3(dim, seed):
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def test_block_zxz_decomp_returns_expected_shapes_s3_1():
    dim = 4
    n = dim // 2
    umat = _random_unitary_s3(dim, seed=1234)
    a1, a2, b, c = _block_zxz_decomp(umat)
    assert a1.shape == (n, n)
    assert a2.shape == (n, n)
    assert b.shape == (n, n)
    assert c.shape == (n, n)

def test_block_zxz_decomp_reconstructs_unitary_s3_2():
    dim = 4
    n = dim // 2
    umat = _random_unitary_s3(dim, seed=42)
    a1, a2, b, c = _block_zxz_decomp(umat)
    x = umat[:n, :n]
    y = umat[:n, n:]
    u21 = umat[n:, :n]
    u22 = umat[n:, n:]
    a1dg = a1.conj().T
    np.testing.assert_allclose(a1dg @ x, (b + np.eye(n)) / 2, atol=1e-10)
    cdg = c.conj().T
    np.testing.assert_allclose(a2, u21 + u22 @ cdg, atol=1e-10)
    m = a1 @ c
    np.testing.assert_allclose(m @ m.conj().T, (m @ m.conj().T).conj().T, atol=1e-10)

def test_block_zxz_decomp_identity_s3_3():
    dim = 4
    n = dim // 2
    umat = np.eye(dim, dtype=complex)
    a1, a2, b, c = _block_zxz_decomp(umat)
    assert a1.shape == (n, n)
    assert a2.shape == (n, n)
    assert b.shape == (n, n)
    assert c.shape == (n, n)
    a1dg = a1.conj().T
    np.testing.assert_allclose(a1dg @ umat[:n, :n], (b + np.eye(n)) / 2, atol=1e-10)
    np.testing.assert_allclose(a2, c.conj().T, atol=1e-10)

def test_block_zxz_decomp_larger_dim_s3_4():
    dim = 8
    n = dim // 2
    umat = _random_unitary_s3(dim, seed=7)
    a1, a2, b, c = _block_zxz_decomp(umat)
    assert a1.shape == (n, n)
    assert a2.shape == (n, n)
    assert b.shape == (n, n)
    assert c.shape == (n, n)
    x = umat[:n, :n]
    u21 = umat[n:, :n]
    u22 = umat[n:, n:]
    a1dg = a1.conj().T
    np.testing.assert_allclose(a1dg @ x, (b + np.eye(n)) / 2, atol=1e-10)
    np.testing.assert_allclose(a2, u21 + u22 @ c.conj().T, atol=1e-10)

# === Segment 4 ===
import numpy as np
from qiskit.synthesis.unitary.qsd import _get_ucrz, _EPS

def test_get_ucrz_zero_angle_skips_rz_s4_1():
    """Branch 396->398: when an angle is ~0, the rz gate is skipped and
    execution proceeds directly to the CX-insertion logic."""
    angles = [0.0, 0.0]
    circuit = _get_ucrz(2, angles)
    rz_gates = [inst for inst in circuit.data if inst.operation.name == 'rz']
    assert rz_gates == []
    cx_gates = [inst for inst in circuit.data if inst.operation.name == 'cx']
    assert len(cx_gates) == 1

def test_get_ucrz_mixed_zero_and_nonzero_angles_s4_2():
    """Exercise both the taken (396->398) and not-taken (396->397) paths
    within a single call, and verify postconditions.

    ``_dec_uc_rotations`` transforms the angles in place. For two angles
    [a, b] it produces [(a + b) / 2, (a - b) / 2]. Choosing a == b yields
    a zero second angle, so the second iteration skips the RZ gate.
    """
    angles = [0.5, 0.5]
    circuit = _get_ucrz(2, angles)
    rz_gates = [inst for inst in circuit.data if inst.operation.name == 'rz']
    assert len(rz_gates) == 1
    assert np.isclose(rz_gates[0].operation.params[0], 0.5)
    cx_gates = [inst for inst in circuit.data if inst.operation.name == 'cx']
    assert len(cx_gates) == 1

def test_get_ucrz_all_vw_type_final_cx_s4_3():
    """With _vw_type='all', the final index also gets a CX gate."""
    angles = [0.0, 0.0]
    circuit = _get_ucrz(2, angles, _vw_type='all')
    cx_gates = [inst for inst in circuit.data if inst.operation.name == 'cx']
    assert len(cx_gates) == 2

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _extract_multiplex_blocks

def test_extract_multiplex_blocks_k_zero_s5_1():
    """Cover the k == 0 branch (no moveaxis) and all extraction lines."""
    umat = np.arange(16, dtype=complex).reshape(4, 4)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    ud4 = umat.reshape(2, 2, 2, 2)
    np.testing.assert_array_equal(um00, ud4[0, :, 0, :])
    np.testing.assert_array_equal(um11, ud4[1, :, 1, :])
    np.testing.assert_array_equal(um01, ud4[0, :, 1, :])
    np.testing.assert_array_equal(um10, ud4[1, :, 0, :])
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_extract_multiplex_blocks_k_nonzero_s5_2():
    """Cover the k != 0 branch (moveaxis path) and all extraction lines."""
    umat = np.arange(16, dtype=complex).reshape(4, 4)
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 1)
    nqubits = 2
    halfdim = 2
    utensor = umat.reshape((2,) * (2 * nqubits))
    utensor = np.moveaxis(utensor, 1, 0)
    utensor = np.moveaxis(utensor, 1 + nqubits, nqubits)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    np.testing.assert_array_equal(um00, ud4[0, :, 0, :])
    np.testing.assert_array_equal(um11, ud4[1, :, 1, :])
    np.testing.assert_array_equal(um01, ud4[0, :, 1, :])
    np.testing.assert_array_equal(um10, ud4[1, :, 0, :])
    assert um00.shape == (2, 2)
    assert um11.shape == (2, 2)
    assert um01.shape == (2, 2)
    assert um10.shape == (2, 2)

def test_extract_multiplex_blocks_three_qubits_k_nonzero_s5_3():
    """Cover k != 0 with a larger (3-qubit) unitary to exercise moveaxis fully."""
    dim = 8
    umat = np.arange(dim * dim, dtype=complex).reshape(dim, dim)
    k = 2
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, k)
    nqubits = dim.bit_length() - 1
    halfdim = dim // 2
    utensor = umat.reshape((2,) * (2 * nqubits))
    utensor = np.moveaxis(utensor, k, 0)
    utensor = np.moveaxis(utensor, k + nqubits, nqubits)
    ud4 = utensor.reshape(2, halfdim, 2, halfdim)
    np.testing.assert_array_equal(um00, ud4[0, :, 0, :])
    np.testing.assert_array_equal(um11, ud4[1, :, 1, :])
    np.testing.assert_array_equal(um01, ud4[0, :, 1, :])
    np.testing.assert_array_equal(um10, ud4[1, :, 0, :])
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)

def test_extract_multiplex_blocks_reconstructs_unitary_s5_4():
    """Verify the four blocks reassemble into the original matrix (k == 0)."""
    rng = np.random.default_rng(1234)
    dim = 4
    a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    umat = q * ph
    um00, um11, um01, um10 = _extract_multiplex_blocks(umat, 0)
    top = np.hstack([um00, um01])
    bottom = np.hstack([um10, um11])
    reconstructed = np.vstack([top, bottom])
    np.testing.assert_allclose(reconstructed, umat)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.synthesis.unitary.qsd import _off_diagonals_are_zero

def test_off_diagonals_are_zero_both_zero_s6_1():
    """Both blocks zero -> returns True (executes line 501)."""
    um01 = np.zeros((2, 2))
    um10 = np.zeros((2, 2))
    result = _off_diagonals_are_zero(um01, um10)
    assert result is True

def test_off_diagonals_are_zero_first_nonzero_s6_2():
    """First block nonzero -> short-circuits, returns False."""
    um01 = np.array([[1.0, 0.0], [0.0, 0.0]])
    um10 = np.zeros((2, 2))
    result = _off_diagonals_are_zero(um01, um10)
    assert result is False

def test_off_diagonals_are_zero_second_nonzero_s6_3():
    """First block zero, second nonzero -> returns False."""
    um01 = np.zeros((2, 2))
    um10 = np.array([[0.0, 0.0], [0.0, 5.0]])
    result = _off_diagonals_are_zero(um01, um10)
    assert result is False

def test_off_diagonals_are_zero_within_tolerance_s6_4():
    """Values within atol are treated as zero -> returns True."""
    um01 = np.full((2, 2), 1e-13)
    um10 = np.full((2, 2), -1e-13)
    result = _off_diagonals_are_zero(um01, um10, atol=1e-12)
    assert result is True

def test_off_diagonals_are_zero_outside_tolerance_s6_5():
    """Values outside atol are treated as nonzero -> returns False."""
    um01 = np.full((2, 2), 1e-06)
    um10 = np.zeros((2, 2))
    result = _off_diagonals_are_zero(um01, um10, atol=1e-12)
    assert result is False

# === Segment 7 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import qs_decomposition

def _random_unitary_s7(dim, seed):
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, _ = np.linalg.qr(mat)
    return q

def test_identity_returns_empty_circuit_s7_1():
    """Line 171: identity matrix returns an empty circuit on nqubits."""
    dim = 4
    mat = np.identity(dim)
    circ = qs_decomposition(mat)
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    assert len(circ.data) == 0

def test_one_qubit_default_decomposer_s7_2():
    """Lines 174-177: dim == 2 with default decomposer_1q."""
    mat = _random_unitary_s7(2, 1)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 1
    assert Operator(circ).equiv(Operator(mat))

def test_one_qubit_custom_decomposer_s7_3():
    """Lines 174-177: dim == 2 with a custom OneQubitEulerDecomposer."""
    mat = _random_unitary_s7(2, 2)
    decomp = OneQubitEulerDecomposer('ZXZ')
    circ = qs_decomposition(mat, decomposer_1q=decomp)
    assert circ.num_qubits == 1
    assert Operator(circ).equiv(Operator(mat))

def test_two_qubit_default_decomposer_s7_4():
    """Lines 181-191: dim == 4 with default decomposers."""
    mat = _random_unitary_s7(4, 3)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))

def test_two_qubit_custom_decomposers_s7_5():
    """Lines 181-191: dim == 4 with custom decomposers."""
    mat = _random_unitary_s7(4, 4)
    decomp_1q = OneQubitEulerDecomposer('ZXZ')
    decomp_2q = TwoQubitBasisDecomposer(CXGate())
    circ = qs_decomposition(mat, decomposer_1q=decomp_1q, decomposer_2q=decomp_2q)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))

def test_three_qubit_recursion_s7_6():
    """Lines 196-255: recursion for dim == 8."""
    mat = _random_unitary_s7(8, 5)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 3
    assert Operator(circ).equiv(Operator(mat))

def test_four_qubit_recursion_s7_7():
    """Lines 196-255: deeper recursion for dim == 16."""
    mat = _random_unitary_s7(16, 6)
    circ = qs_decomposition(mat)
    assert circ.num_qubits == 4
    assert Operator(circ).equiv(Operator(mat))

def test_opt_a1_false_branch_s7_8():
    """Branch 167->170: opt_a1 explicitly set (not None)."""
    mat = _random_unitary_s7(4, 7)
    circ = qs_decomposition(mat, opt_a1=False)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))

def test_opt_a2_false_branch_s7_9():
    """Branch 167->170: opt_a2 explicitly set (not None)."""
    mat = _random_unitary_s7(4, 8)
    circ = qs_decomposition(mat, opt_a2=False)
    assert circ.num_qubits == 2
    assert Operator(circ).equiv(Operator(mat))

def test_deprecated_callable_decomposer_1q_s7_10():
    """Deprecation warning for non-OneQubitEulerDecomposer callable."""
    mat = _random_unitary_s7(2, 9)

    def custom_1q(m):
        return QuantumCircuit(1)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_1q=custom_1q)
    assert circ.num_qubits == 1

def test_deprecated_callable_decomposer_2q_s7_11():
    """Deprecation warning for non-TwoQubitBasisDecomposer callable."""
    mat = _random_unitary_s7(4, 10)

    def custom_2q(m):
        return QuantumCircuit(2)
    with pytest.warns(DeprecationWarning):
        circ = qs_decomposition(mat, decomposer_2q=custom_2q)
    assert circ.num_qubits == 2
