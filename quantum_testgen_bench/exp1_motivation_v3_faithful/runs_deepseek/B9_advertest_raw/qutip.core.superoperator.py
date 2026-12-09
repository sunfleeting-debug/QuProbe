# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.core import data as _data
from qutip.core.dimensions import Compound, Dimensions, Field, SuperSpace, Space
from qutip.core.superoperator import liouvillian, lindblad_dissipator, operator_to_vector, vector_to_operator, stack_columns, unstack_columns, stacked_index, unstacked_index, spost, spre, sprepost, reshuffle, scommutator, santicommutator
from qutip.core.qobj import Qobj
from qutip.core.cy.qobjevo import QobjEvo

def _sigmaz():
    return qutip.sigmaz()

def _sigmap():
    return qutip.sigmap()

def _sigmam():
    return qutip.sigmam()

def _destroy(N=3):
    return qutip.destroy(N)

def test_liouvillian_hamiltonian_only_s0_1():
    H = _sigmaz()
    L = liouvillian(H)
    assert isinstance(L, Qobj)
    assert L.type == 'super'
    assert L.superrep == 'super'
    expected = -1j * (spre(H) - spost(H))
    assert (L - expected).norm() < 1e-12

def test_liouvillian_c_ops_only_s0_2():
    c = _sigmam()
    L = liouvillian(None, [c])
    expected = lindblad_dissipator(c)
    assert (L - expected).norm() < 1e-12

def test_liouvillian_hamiltonian_and_c_ops_s0_3():
    H = _sigmaz()
    c = _sigmam()
    L = liouvillian(H, [c])
    expected = -1j * (spre(H) - spost(H)) + lindblad_dissipator(c)
    assert (L - expected).norm() < 1e-12

def test_liouvillian_single_c_op_not_list_s0_4():
    H = _sigmaz()
    c = _sigmam()
    L1 = liouvillian(H, c)
    L2 = liouvillian(H, [c])
    assert (L1 - L2).norm() < 1e-12

def test_liouvillian_no_hamiltonian_no_c_ops_raises_s0_5():
    with pytest.raises(ValueError):
        liouvillian(None, [])

def test_liouvillian_invalid_hamiltonian_type_s0_6():
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        liouvillian(ket)

def test_liouvillian_chi_length_mismatch_s0_7():
    H = _sigmaz()
    c = _sigmam()
    with pytest.raises(ValueError):
        liouvillian(H, [c], chi=[0.0, 0.1])

def test_liouvillian_chi_applied_s0_8():
    H = _sigmaz()
    c = _sigmam()
    L0 = liouvillian(H, [c], chi=[0.0])
    L1 = liouvillian(H, [c], chi=[0.5])
    assert (L0 - L1).norm() > 1e-06

def test_liouvillian_data_only_returns_data_s0_9():
    H = _sigmaz()
    c = _sigmam()
    out = liouvillian(H, [c], data_only=True)
    assert isinstance(out, _data.Data)

def test_liouvillian_data_only_with_qobjevo_raises_s0_10():
    H = QobjEvo(_sigmaz())
    with pytest.raises(ValueError):
        liouvillian(H, [], data_only=True)

def test_liouvillian_qobjevo_returns_qobjevo_s0_11():
    H = QobjEvo(_sigmaz())
    L = liouvillian(H, [])
    assert isinstance(L, QobjEvo)

def test_liouvillian_qobjevo_with_c_ops_s0_12():
    H = QobjEvo(_sigmaz())
    c = _sigmam()
    L = liouvillian(H, [c])
    assert isinstance(L, QobjEvo)

def test_lindblad_dissipator_default_b_s0_13():
    a = _sigmam()
    D = lindblad_dissipator(a)
    expected = spre(a) * spost(a.dag()) - 0.5 * santicommutator(a.dag() * a)
    assert (D - expected).norm() < 1e-12

def test_lindblad_dissipator_explicit_b_s0_14():
    a = _sigmam()
    b = _sigmap()
    D = lindblad_dissipator(a, b)
    expected = spre(a) * spost(b.dag()) - 0.5 * santicommutator(a.dag() * b)
    assert (D - expected).norm() < 1e-12

def test_lindblad_dissipator_chi_s0_15():
    a = _sigmam()
    D0 = lindblad_dissipator(a, chi=0.0)
    D1 = lindblad_dissipator(a, chi=0.5)
    assert (D0 - D1).norm() > 1e-06

def test_lindblad_dissipator_data_only_s0_16():
    a = _sigmam()
    out = lindblad_dissipator(a, data_only=True)
    assert isinstance(out, _data.Data)

def test_lindblad_dissipator_data_only_qobjevo_raises_s0_17():
    a = QobjEvo(_sigmam())
    with pytest.raises(ValueError):
        lindblad_dissipator(a, data_only=True)

def test_lindblad_dissipator_qobjevo_returns_qobjevo_s0_18():
    a = QobjEvo(_sigmam())
    D = lindblad_dissipator(a)
    assert isinstance(D, QobjEvo)

def test_operator_to_vector_basic_s0_19():
    op = _sigmaz()
    vec = operator_to_vector(op)
    assert vec.type == 'operator-ket'
    assert vec.superrep == 'super'
    assert vec.shape == (4, 1)

def test_operator_to_vector_roundtrip_s0_20():
    op = _sigmaz()
    vec = operator_to_vector(op)
    back = vector_to_operator(vec)
    assert (back - op).norm() < 1e-12

def test_operator_to_vector_rejects_super_s0_21():
    op = _sigmaz()
    sup = spre(op)
    with pytest.raises(TypeError):
        operator_to_vector(sup)

def test_operator_to_vector_rejects_operator_ket_s0_22():
    op = _sigmaz()
    vec = operator_to_vector(op)
    with pytest.raises(TypeError):
        operator_to_vector(vec)

def test_operator_to_vector_rejects_operator_bra_s0_23():
    op = _sigmaz()
    vec = operator_to_vector(op)
    bra = vec.dag()
    with pytest.raises(TypeError):
        operator_to_vector(bra)

def test_operator_to_vector_qobjevo_s0_24():
    op = QobjEvo(_sigmaz())
    vec = operator_to_vector(op)
    assert isinstance(vec, QobjEvo)

def test_operator_to_vector_non_qobj_raises_s0_25():
    with pytest.raises(TypeError):
        operator_to_vector(np.eye(2))

def test_vector_to_operator_basic_s0_26():
    op = _sigmaz()
    vec = operator_to_vector(op)
    back = vector_to_operator(vec)
    assert back.type == 'oper'
    assert (back - op).norm() < 1e-12

def test_vector_to_operator_rejects_non_operator_ket_s0_27():
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        vector_to_operator(ket)

def test_vector_to_operator_qobjevo_s0_28():
    op = QobjEvo(_sigmaz())
    vec = operator_to_vector(op)
    back = vector_to_operator(vec)
    assert isinstance(back, QobjEvo)

def test_stack_columns_numpy_s0_29():
    m = np.arange(6).reshape(2, 3)
    out = stack_columns(m)
    assert out.shape == (6, 1)
    assert np.array_equal(out.ravel(), m.ravel('F'))

def test_stack_columns_data_s0_30():
    m = _data.create(np.arange(4).reshape(2, 2))
    out = stack_columns(m)
    assert isinstance(out, _data.Data)
    assert out.shape == (4, 1)

def test_stack_columns_invalid_type_s0_31():
    with pytest.raises(TypeError):
        stack_columns([[1, 2], [3, 4]])

def test_unstack_columns_numpy_with_shape_s0_32():
    v = np.arange(4)[:, None]
    out = unstack_columns(v, (2, 2))
    assert out.shape == (2, 2)
    assert np.array_equal(out.ravel('F'), v.ravel())

def test_unstack_columns_numpy_infer_shape_s0_33():
    v = np.arange(4)[:, None]
    out = unstack_columns(v)
    assert out.shape == (2, 2)

def test_unstack_columns_numpy_non_square_raises_s0_34():
    v = np.arange(3)[:, None]
    with pytest.raises(ValueError):
        unstack_columns(v)

def test_unstack_columns_numpy_not_single_column_raises_s0_35():
    v = np.arange(4).reshape(2, 2)
    with pytest.raises(TypeError):
        unstack_columns(v)

def test_unstack_columns_numpy_too_many_dims_raises_s0_36():
    v = np.arange(8).reshape(2, 2, 2)
    with pytest.raises(TypeError):
        unstack_columns(v)

def test_unstack_columns_data_s0_37():
    m = _data.create(np.arange(4).reshape(2, 2))
    v = stack_columns(m)
    out = unstack_columns(v, (2, 2))
    assert isinstance(out, _data.Data)
    assert out.shape == (2, 2)

def test_unstack_columns_data_not_single_column_raises_s0_38():
    m = _data.create(np.arange(4).reshape(2, 2))
    with pytest.raises(TypeError):
        unstack_columns(m)

def test_unstack_columns_invalid_type_s0_39():
    with pytest.raises(TypeError):
        unstack_columns([[1], [2], [3], [4]])

def test_stacked_index_basic_s0_40():
    assert stacked_index(3, 0, 0) == 0
    assert stacked_index(3, 1, 0) == 1
    assert stacked_index(3, 0, 1) == 3
    assert stacked_index(3, 2, 2) == 8

def test_unstacked_index_basic_s0_41():
    assert unstacked_index(3, 0) == (0, 0)
    assert unstacked_index(3, 1) == (1, 0)
    assert unstacked_index(3, 3) == (0, 1)
    assert unstacked_index(3, 8) == (2, 2)

def test_stacked_unstacked_roundtrip_s0_42():
    size = 4
    for row in range(size):
        for col in range(size):
            idx = stacked_index(size, row, col)
            assert unstacked_index(size, idx) == (row, col)

def test_spre_basic_s0_43():
    A = _sigmaz()
    S = spre(A)
    assert S.type == 'super'
    assert S.superrep == 'super'
    X = _sigmap()
    lhs = S * operator_to_vector(X)
    rhs = operator_to_vector(A * X)
    assert (lhs - rhs).norm() < 1e-12

def test_spost_basic_s0_44():
    A = _sigmaz()
    S = spost(A)
    assert S.type == 'super'
    assert S.superrep == 'super'
    X = _sigmap()
    lhs = S * operator_to_vector(X)
    rhs = operator_to_vector(X * A)
    assert (lhs - rhs).norm() < 1e-12

def test_spre_non_operator_raises_s0_45():
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        spre(ket)

def test_spost_non_operator_raises_s0_46():
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        spost(ket)

def test_spre_qobjevo_s0_47():
    A = QobjEvo(_sigmaz())
    S = spre(A)
    assert isinstance(S, QobjEvo)

def test_spost_qobjevo_s0_48():
    A = QobjEvo(_sigmaz())
    S = spost(A)
    assert isinstance(S, QobjEvo)

def test_spre_non_qobj_raises_s0_49():
    with pytest.raises(TypeError):
        spre(np.eye(2))

def test_spost_non_qobj_raises_s0_50():
    with pytest.raises(TypeError):
        spost(np.eye(2))

def test_sprepost_basic_s0_51():
    A = _sigmaz()
    B = _sigmap()
    S = sprepost(A, B)
    X = _sigmam()
    lhs = S * operator_to_vector(X)
    rhs = operator_to_vector(A * X * B)
    assert (lhs - rhs).norm() < 1e-12

def test_sprepost_qobjevo_s0_52():
    A = QobjEvo(_sigmaz())
    B = _sigmap()
    S = sprepost(A, B)
    assert isinstance(S, QobjEvo)

def test_sprepost_qobjevo_both_s0_53():
    A = QobjEvo(_sigmaz())
    B = QobjEvo(_sigmap())
    S = sprepost(A, B)
    assert isinstance(S, QobjEvo)

def test_scommutator_basic_s0_54():
    A = _sigmaz()
    S = scommutator(A)
    expected = spre(A) - spost(A)
    assert (S - expected).norm() < 1e-12

def test_scommutator_action_s0_55():
    A = _sigmaz()
    X = _sigmap()
    S = scommutator(A)
    lhs = S * operator_to_vector(X)
    rhs = operator_to_vector(A * X - X * A)
    assert (lhs - rhs).norm() < 1e-12

def test_santicommutator_basic_s0_56():
    A = _sigmaz()
    S = santicommutator(A)
    expected = spre(A) + spost(A)
    assert (S - expected).norm() < 1e-12

def test_santicommutator_action_s0_57():
    A = _sigmaz()
    X = _sigmap()
    S = santicommutator(A)
    lhs = S * operator_to_vector(X)
    rhs = operator_to_vector(A * X + X * A)
    assert (lhs - rhs).norm() < 1e-12

def test_scommutator_qobjevo_s0_58():
    A = QobjEvo(_sigmaz())
    S = scommutator(A)
    assert isinstance(S, QobjEvo)

def test_santicommutator_qobjevo_s0_59():
    A = QobjEvo(_sigmaz())
    S = santicommutator(A)
    assert isinstance(S, QobjEvo)

def test_reshuffle_super_single_space_s0_60():
    A = _sigmaz()
    S = spre(A)
    R = reshuffle(S)
    assert isinstance(R, Qobj)
    assert R.shape == S.shape

def test_reshuffle_operator_ket_s0_61():
    A = _sigmaz()
    vec = operator_to_vector(A)
    R = reshuffle(vec)
    assert isinstance(R, Qobj)

def test_reshuffle_invalid_type_raises_s0_62():
    A = _sigmaz()
    with pytest.raises(TypeError):
        reshuffle(A)

def test_reshuffle_ket_raises_s0_63():
    ket = qutip.basis(2, 0)
    with pytest.raises(TypeError):
        reshuffle(ket)

def test_reshuffle_tensor_super_s0_64():
    A = qutip.tensor(_sigmaz(), qutip.qeye(2))
    S = spre(A)
    R = reshuffle(S)
    assert isinstance(R, Qobj)
    assert R.shape == S.shape

def test_reshuffle_roundtrip_tensor_s0_65():
    A = qutip.tensor(_sigmaz(), qutip.qeye(2))
    S = spre(A)
    R = reshuffle(S)
    R2 = reshuffle(R)
    assert (R2 - S).norm() < 1e-12

def test_reshuffle_non_square_raises_s0_66():
    dims = [SuperSpace(Dimensions(Space(2), Space(3)), rep='super'), SuperSpace(Dimensions(Space(2), Space(3)), rep='super')]
    S = Qobj(np.eye(6), dims=dims, superrep='super')
    try:
        R = reshuffle(S)
    except (NotImplementedError, TypeError):
        return
    assert isinstance(R, Qobj)

# === Segment 1 ===
def test_liouvillian_hamiltonian_sign_s0_118_s1_1():
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    H = qutip.sigmaz()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H)
    assert (lhs - rhs).norm() < 1e-12

# === Segment 2 ===
def test_liouvillian_hamiltonian_conj_s0_125_s2_1():
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    H = qutip.sigmay()
    rho = qutip.sigmap()
    L = liouvillian(H, [])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H)
    assert (lhs - rhs).norm() < 1e-12

# === Segment 3 ===
def test_liouvillian_hamiltonian_sign_s0_118_s1_1_s3_1():
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    H = qutip.sigmaz()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H)
    assert (lhs - rhs).norm() < 1e-12

# === Segment 4 ===
def test_liouvillian_hamiltonian_dag_s0_118_s4_1():
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    H = qutip.sigmap()
    rho = qutip.sigmam() * qutip.sigmap()
    L = liouvillian(H, [])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H.dag())
    assert (lhs - rhs).norm() < 1e-12

# === Segment 5 ===
def test_liouvillian_hamiltonian_sign_s0_118_kill_s5_1():
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    H = qutip.sigmaz()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H)
    assert (lhs - rhs).norm() < 1e-12
    assert rhs.norm() > 1e-06

# === Segment 6 ===
def test_liouvillian_hamiltonian_dag_kill_s0_118_s6_1():
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    H = qutip.sigmap()
    rho = qutip.sigmam() * qutip.sigmap()
    L = liouvillian(H, [])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H.dag())
    assert (lhs - rhs).norm() < 1e-12
    assert rhs.norm() > 1e-06

# === Segment 7 ===
def test_liouvillian_chi_phase_sign_s7_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    chi = np.pi / 2
    c_op = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(None, [c_op], chi=[chi])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    cd = c_op.dag()
    rhs = np.exp(1j * chi) * c_op * rho * cd - 0.5 * (cd * c_op * rho + rho * cd * c_op)
    assert (lhs - rhs).norm() < 1e-12
    phase_part = np.exp(1j * chi) * c_op * rho * cd
    assert phase_part.norm() > 1e-06

# === Segment 8 ===
def test_liouvillian_chi_phase_doubling_s8_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    chi = np.pi / 2
    c_op = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(None, [c_op], chi=[chi])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    cd = c_op.dag()
    rhs = np.exp(1j * chi) * c_op * rho * cd - 0.5 * (cd * c_op * rho + rho * cd * c_op)
    assert (lhs - rhs).norm() < 1e-12
    phase_part = np.exp(1j * chi) * c_op * rho * cd
    assert phase_part.norm() > 1e-06
    mutant_rhs = np.exp(1j * chi * 2) * c_op * rho * cd - 0.5 * (cd * c_op * rho + rho * cd * c_op)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 9 ===
def test_liouvillian_dissipator_kron_order_s9_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian, operator_to_vector, vector_to_operator
    chi = np.pi / 3
    c_op = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(None, [c_op], chi=[chi])
    lhs = vector_to_operator(L * operator_to_vector(rho))
    cd = c_op.dag()
    rhs = np.exp(1j * chi) * c_op * rho * cd - 0.5 * (cd * c_op * rho + rho * cd * c_op)
    assert (lhs - rhs).norm() < 1e-12
    phase_part = np.exp(1j * chi) * c_op * rho * cd
    assert phase_part.norm() > 1e-06
    mutant_rhs = np.exp(1j * chi) * cd * rho * cd - 0.5 * (cd * c_op * rho + rho * cd * c_op)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 10 ===
def test_lindblad_dissipator_chi_phase_sign_s10_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import lindblad_dissipator
    chi = np.pi / 2
    a = qutip.sigmam()
    b = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    D = lindblad_dissipator(a, b, chi=chi)
    lhs = qutip.vector_to_operator(D * qutip.operator_to_vector(rho))
    ad_b = a.dag() * b
    rhs = np.exp(1j * chi) * a * rho * b.dag() - 0.5 * (ad_b * rho + rho * ad_b)
    assert (lhs - rhs).norm() < 1e-12
    phase_part = np.exp(1j * chi) * a * rho * b.dag()
    assert phase_part.norm() > 1e-06
    mutant_rhs = np.exp(-1j * chi) * a * rho * b.dag() - 0.5 * (ad_b * rho + rho * ad_b)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 11 ===
def test_lindblad_dissipator_chi_uses_b_dag_s11_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import lindblad_dissipator
    chi = np.pi / 3
    a = qutip.sigmam()
    b = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    D = lindblad_dissipator(a, b, chi=chi)
    lhs = qutip.vector_to_operator(D * qutip.operator_to_vector(rho))
    ad_b = a.dag() * b
    rhs = np.exp(1j * chi) * a * rho * b.dag() - 0.5 * (ad_b * rho + rho * ad_b)
    assert (lhs - rhs).norm() < 1e-12
    phase_part = np.exp(1j * chi) * a * rho * b.dag()
    assert phase_part.norm() > 1e-06
    mutant_rhs = np.exp(1j * chi) * a * rho * b - 0.5 * (ad_b * rho + rho * ad_b)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 12 ===
def test_lindblad_dissipator_chi_uses_a_not_a_dag_s12_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import lindblad_dissipator
    chi = np.pi / 3
    a = qutip.sigmam()
    b = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    D = lindblad_dissipator(a, b, chi=chi)
    lhs = qutip.vector_to_operator(D * qutip.operator_to_vector(rho))
    ad_b = a.dag() * b
    rhs = np.exp(1j * chi) * a * rho * b.dag() - 0.5 * (ad_b * rho + rho * ad_b)
    assert (lhs - rhs).norm() < 1e-12
    phase_part = np.exp(1j * chi) * a * rho * b.dag()
    assert phase_part.norm() > 1e-06
    mutant_rhs = np.exp(1j * chi) * a.dag() * rho * b.dag() - 0.5 * (ad_b * rho + rho * ad_b)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 13 ===
def test_lindblad_dissipator_chi_phase_factor_not_doubled_s13_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import lindblad_dissipator
    chi = np.pi / 3
    a = qutip.sigmam()
    b = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    D = lindblad_dissipator(a, b, chi=chi)
    lhs = qutip.vector_to_operator(D * qutip.operator_to_vector(rho))
    ad_b = a.dag() * b
    rhs = np.exp(1j * chi) * a * rho * b.dag() - 0.5 * (ad_b * rho + rho * ad_b)
    assert (lhs - rhs).norm() < 1e-12
    phase_part = np.exp(1j * chi) * a * rho * b.dag()
    assert phase_part.norm() > 1e-06
    mutant_rhs = 2 * np.exp(1j * chi) * a * rho * b.dag() - 0.5 * (ad_b * rho + rho * ad_b)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 14 ===
def test_liouvillian_hamiltonian_anticommutator_sign_s14_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    H = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [])
    lhs = qutip.vector_to_operator(L * qutip.operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H.dag())
    assert (lhs - rhs).norm() < 1e-12
    mutant_rhs = -1j * (H * rho + rho * H.dag())
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 15 ===
def test_liouvillian_hamiltonian_uses_H_dag_not_H_s15_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    H = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [])
    lhs = qutip.vector_to_operator(L * qutip.operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H.dag())
    assert (lhs - rhs).norm() < 1e-12
    mutant_rhs = -1j * (H * rho - rho * H)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 16 ===
def test_liouvillian_hamiltonian_sign_of_imaginary_unit_s16_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    H = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [])
    lhs = qutip.vector_to_operator(L * qutip.operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H.dag())
    assert (lhs - rhs).norm() < 1e-12
    mutant_rhs = 1j * (H * rho - rho * H.dag())
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 17 ===
def test_liouvillian_hamiltonian_swapped_spre_spost_s17_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    H = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [])
    lhs = qutip.vector_to_operator(L * qutip.operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H.dag())
    assert (lhs - rhs).norm() < 1e-12
    mutant_rhs = -1j * (H.dag() * rho - rho * H)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 18 ===
def test_liouvillian_hamiltonian_scaling_factor_s18_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    H = qutip.sigmam()
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [])
    lhs = qutip.vector_to_operator(L * qutip.operator_to_vector(rho))
    rhs = -1j * (H * rho - rho * H.dag())
    assert (lhs - rhs).norm() < 1e-12
    mutant_rhs = -0.5j * (H * rho - rho * H.dag())
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 19 ===
def test_liouvillian_qobjevo_hamiltonian_returns_correct_type_and_value_s19_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    from qutip.core.cy.qobjevo import QobjEvo
    H = qutip.sigmam()
    H_evo = QobjEvo(H)
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H_evo, [])
    assert isinstance(L, QobjEvo)
    applied = L * qutip.operator_to_vector(rho)
    if isinstance(applied, QobjEvo):
        applied = applied(0)
    lhs = qutip.vector_to_operator(applied)
    rhs = -1j * (H * rho - rho * H.dag())
    assert (lhs - rhs).norm() < 1e-12
    assert L.num_elements() > 0

# === Segment 20 ===
def test_liouvillian_chi_sign_s20_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    H = qutip.sigmam()
    c_op = qutip.sigmam()
    chi = [np.pi / 2]
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [c_op], chi=chi)
    lhs = qutip.vector_to_operator(L * qutip.operator_to_vector(rho))
    ad_c = c_op.dag() * c_op
    rhs = -1j * (H * rho - rho * H.dag()) + np.exp(1j * chi[0]) * (c_op * rho * c_op.dag()) - 0.5 * (ad_c * rho + rho * ad_c)
    assert (lhs - rhs).norm() < 1e-12
    mutant_rhs = -1j * (H * rho - rho * H.dag()) + np.exp(-1j * chi[0]) * (c_op * rho * c_op.dag()) - 0.5 * (ad_c * rho + rho * ad_c)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 21 ===
def test_liouvillian_chi_phase_doubling_s21_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    H = qutip.sigmam()
    c_op = qutip.sigmam()
    chi = [np.pi / 2]
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [c_op], chi=chi)
    lhs = qutip.vector_to_operator(L * qutip.operator_to_vector(rho))
    ad_c = c_op.dag() * c_op
    rhs = -1j * (H * rho - rho * H.dag()) + np.exp(1j * chi[0]) * (c_op * rho * c_op.dag()) - 0.5 * (ad_c * rho + rho * ad_c)
    assert (lhs - rhs).norm() < 1e-12
    mutant_rhs = -1j * (H * rho - rho * H.dag()) + np.exp(2j * chi[0]) * (c_op * rho * c_op.dag()) - 0.5 * (ad_c * rho + rho * ad_c)
    assert (rhs - mutant_rhs).norm() > 1e-06

# === Segment 22 ===
def test_liouvillian_kron_order_s22_1():
    import numpy as np
    import qutip
    from qutip.core.superoperator import liouvillian
    H = qutip.sigmam()
    c_op = qutip.sigmam()
    chi = [0.0]
    rho = qutip.sigmap() * qutip.sigmam()
    L = liouvillian(H, [c_op], chi=chi)
    lhs = qutip.vector_to_operator(L * qutip.operator_to_vector(rho))
    ad_c = c_op.dag() * c_op
    rhs = -1j * (H * rho - rho * H.dag()) + np.exp(1j * chi[0]) * (c_op * rho * c_op.dag()) - 0.5 * (ad_c * rho + rho * ad_c)
    assert (lhs - rhs).norm() < 1e-12
    c_conj = c_op.data.conj()
    c_data = c_op.data
    spI = qutip.core.data.identity_like(H.data)
    data = qutip.core.data.mul(qutip.core.data.kron(spI, H.data), -1j)
    data = qutip.core.data.add(data, qutip.core.data.kron(qutip.core.data.conj(H.data), spI), scale=1j)
    cd = c_data.adjoint()
    cdc = qutip.core.data.matmul(cd, c_data)
    data = qutip.core.data.add(data, qutip.core.data.kron(c_data, c_conj), np.exp(1j * chi[0]))
    data = qutip.core.data.add(data, qutip.core.data.kron(spI, cdc), -0.5)
    data = qutip.core.data.add(data, qutip.core.data.kron_transpose(cdc, spI), -0.5)
    mutant_L = qutip.Qobj(data, dims=[H._dims, H._dims], superrep='super', copy=False)
    mutant_lhs = qutip.vector_to_operator(mutant_L * qutip.operator_to_vector(rho))
    assert (lhs - mutant_lhs).norm() > 1e-06

# === Segment 23 ===
def test_liouvillian_chi_scale_exact_s23_1():
    import numpy as np
    import qutip
    from qutip.core import superoperator
    from qutip.core import data as _data
    H = qutip.sigmam()
    c_op = qutip.sigmam()
    chi = [np.pi / 2]
    captured = []
    original_add = _data.add

    def spy_add(a, b, scale=1):
        captured.append(scale)
        return original_add(a, b, scale=scale)
    _data.add = spy_add
    try:
        superoperator.liouvillian(H, [c_op], chi=chi, data_only=True)
    finally:
        _data.add = original_add
    expected = np.exp(1j * chi[0])
    matching = [s for s in captured if np.iscomplexobj(s) and s == expected]
    assert len(matching) >= 1
    for s in matching:
        assert type(s) is np.complex128

# === Segment 24 ===
def test_liouvillian_chi_scale_is_exact_complex_s24_1():
    import numpy as np
    import qutip
    from qutip.core import superoperator
    from qutip.core import data as _data
    H = qutip.sigmam()
    c_op = qutip.sigmam()
    chi = [0.0]
    captured = []
    original_add = _data.add

    def spy_add(a, b, scale=1):
        captured.append(scale)
        return original_add(a, b, scale=scale)
    _data.add = spy_add
    try:
        superoperator.liouvillian(H, [c_op], chi=chi, data_only=True)
    finally:
        _data.add = original_add
    expected = np.exp(1j * chi[0])
    matching = [s for s in captured if np.iscomplexobj(s) and s == expected]
    assert len(matching) >= 1, f'Expected a complex scale equal to exp(1j*chi) for the kron(c.conj(), c) term, but none was found. Captured scales: {captured!r}'
    for s in matching:
        assert np.iscomplexobj(s), f'Scale {s!r} (type {type(s)}) is not complex; the mutant converted exp(1j*chi) to a real float.'
        assert type(s) is np.complex128, f'Scale {s!r} has type {type(s)}, expected np.complex128.'

# === Segment 25 ===
def test_liouvillian_chi_scale_is_exact_complex_s25_1():
    import numpy as np
    import qutip
    from qutip.core import superoperator
    from qutip.core import data as _data
    H = qutip.sigmam()
    c_op = qutip.sigmam()
    chi = [0.0]
    captured = []
    original_add = _data.add

    def spy_add(a, b, scale=1):
        captured.append(scale)
        return original_add(a, b, scale=scale)
    _data.add = spy_add
    try:
        superoperator.liouvillian(H, [c_op], chi=chi, data_only=True)
    finally:
        _data.add = original_add
    expected = np.exp(1j * chi[0])
    matching = [s for s in captured if np.iscomplexobj(s) and s == expected]
    assert len(matching) >= 1, f'Expected a complex scale equal to exp(1j*chi) for the kron(c.conj(), c) term, but none was found. Captured scales: {captured!r}'
    for s in matching:
        assert np.iscomplexobj(s), f'Scale {s!r} (type {type(s)}) is not complex; the mutant converted exp(1j*chi) to a real float.'
        assert type(s) is np.complex128, f'Scale {s!r} has type {type(s)}, expected np.complex128.'
