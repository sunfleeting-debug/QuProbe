# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import metrics
from qutip.core.qobj import Qobj
from qutip.core.dimensions import Dimensions
from qutip.core.superop_reps import to_super, to_choi, kraus_to_choi

def _identity_oper(d=2):
    return Qobj(np.eye(d), dims=[[d], [d]])

def _x_oper():
    return Qobj(np.array([[0, 1], [1, 0]], dtype=complex), dims=[[2], [2]])

def _kraus_identity():
    return [Qobj(np.eye(2), dims=[[2], [2]])]

def _kraus_x():
    return [Qobj(np.array([[0, 1], [1, 0]], dtype=complex), dims=[[2], [2]])]

def _super_identity():
    return to_super(_identity_oper())

def _choi_identity():
    return to_choi(_identity_oper())

def _chi_identity():
    from qutip.core.superop_reps import to_chi
    return to_chi(_super_identity())

def test_process_fidelity_target_none_oper_s0_1():
    fid = metrics.process_fidelity(_identity_oper())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_target_none_kraus_s0_2():
    fid = metrics.process_fidelity(_kraus_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_target_none_super_s0_3():
    fid = metrics.process_fidelity(_super_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_target_none_choi_s0_4():
    fid = metrics.process_fidelity(_choi_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_target_none_chi_s0_5():
    fid = metrics.process_fidelity(_chi_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_non_dimension_preserving_raises_s0_6():
    k = Qobj(np.zeros((3, 2), dtype=complex), dims=[[3], [2]])
    with pytest.raises(NotImplementedError):
        metrics.process_fidelity(k, _identity_oper())

def test_process_fidelity_dimension_mismatch_raises_s0_7():
    oper = _identity_oper(2)
    target = _identity_oper(3)
    with pytest.raises(TypeError):
        metrics.process_fidelity(oper, target)

def test_process_fidelity_oper_oper_s0_8():
    fid = metrics.process_fidelity(_identity_oper(), _identity_oper())
    assert np.isclose(fid, 1.0)
    fid2 = metrics.process_fidelity(_x_oper(), _x_oper())
    assert np.isclose(fid2, 1.0)

def test_process_fidelity_kraus_oper_s0_9():
    fid = metrics.process_fidelity(_kraus_identity(), _identity_oper())
    assert np.isclose(fid, 1.0)
    fid2 = metrics.process_fidelity(_kraus_x(), _x_oper())
    assert np.isclose(fid2, 1.0)

def test_process_fidelity_super_oper_s0_10():
    fid = metrics.process_fidelity(_super_identity(), _identity_oper())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_oper_target_super_reverse_s0_11():
    fid = metrics.process_fidelity(_identity_oper(), _super_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_oper_target_kraus_reverse_s0_12():
    fid = metrics.process_fidelity(_identity_oper(), _kraus_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_super_super_s0_13():
    fid = metrics.process_fidelity(_super_identity(), _super_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_choi_choi_s0_14():
    fid = metrics.process_fidelity(_choi_identity(), _choi_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_kraus_kraus_s0_15():
    fid = metrics.process_fidelity(_kraus_identity(), _kraus_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_super_kraus_s0_16():
    fid = metrics.process_fidelity(_super_identity(), _kraus_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_choi_kraus_s0_17():
    fid = metrics.process_fidelity(_choi_identity(), _kraus_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_chi_chi_s0_18():
    fid = metrics.process_fidelity(_chi_identity(), _chi_identity())
    assert np.isclose(fid, 1.0)

def test_process_fidelity_chi_super_s0_19():
    fid = metrics.process_fidelity(_chi_identity(), _super_identity())
    assert np.isclose(fid, 1.0)

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core import metrics
from qutip.core.states import fock_dm, coherent_dm, basis

def test_fidelity_ket_ket_s1_1():
    """Lines 57-60: both A and B are kets/bras -> modulus of overlap."""
    a = basis(2, 0)
    b = basis(2, 0)
    assert metrics.fidelity(a, b) == pytest.approx(1.0)
    c = basis(2, 1)
    assert metrics.fidelity(a, c) == pytest.approx(0.0)
    assert metrics.fidelity(a.dag(), b) == pytest.approx(1.0)

def test_fidelity_ket_operator_s1_2():
    """Line 63: A is ket, B is operator -> sqrtmA = A.proj()."""
    a = basis(2, 0)
    b = fock_dm(2, 0)
    assert metrics.fidelity(a, b) == pytest.approx(1.0)
    c = fock_dm(2, 1)
    assert metrics.fidelity(a, c) == pytest.approx(0.0)

def test_fidelity_operator_ket_swaps_s1_3():
    """Line 68: A is operator, B is ket -> recursive call fidelity(B, A)."""
    a = fock_dm(2, 0)
    b = basis(2, 0)
    assert metrics.fidelity(a, b) == pytest.approx(1.0)
    c = basis(2, 1)
    assert metrics.fidelity(a, c) == pytest.approx(0.0)
    assert metrics.fidelity(a, b.dag()) == pytest.approx(1.0)

def test_fidelity_operator_operator_s1_4():
    """Both operators -> sqrtm path."""
    a = fock_dm(2, 0)
    b = fock_dm(2, 0)
    assert metrics.fidelity(a, b) == pytest.approx(1.0)
    c = fock_dm(2, 1)
    assert metrics.fidelity(a, c) == pytest.approx(0.0)

def test_fidelity_dimension_mismatch_raises_s1_5():
    """Line 74: mismatched dimensions raise TypeError."""
    a = fock_dm(2, 0)
    b = fock_dm(3, 0)
    with pytest.raises(TypeError, match='Density matrices do not have same dimensions'):
        metrics.fidelity(a, b)
    with pytest.raises(TypeError, match='Density matrices do not have same dimensions'):
        metrics.fidelity(basis(2, 0), fock_dm(3, 0))
    with pytest.raises(TypeError, match='Density matrices do not have same dimensions'):
        metrics.fidelity(fock_dm(2, 0), basis(3, 0))

def test_fidelity_known_value_s1_6():
    """Sanity check against documented example."""
    x = fock_dm(5, 3)
    y = coherent_dm(5, 1)
    assert metrics.fidelity(x, y) == pytest.approx(0.24104350624628332, abs=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
from qutip.core import Qobj
from qutip.core.metrics import hellinger_dist
from qutip.core.states import basis, fock_dm, coherent_dm

def test_hellinger_dist_ket_ket_s2_1():
    a = basis(3, 0)
    b = basis(3, 1)
    d = hellinger_dist(a, b)
    assert np.isclose(d, np.sqrt(2.0))

def test_hellinger_dist_ket_dm_s2_2():
    a = basis(3, 0)
    b = fock_dm(3, 0)
    d = hellinger_dist(a, b)
    assert np.isclose(d, 0.0, atol=1e-10)

def test_hellinger_dist_dm_ket_s2_3():
    a = fock_dm(3, 0)
    b = basis(3, 0)
    d = hellinger_dist(a, b)
    assert np.isclose(d, 0.0, atol=1e-10)

def test_hellinger_dist_dm_dm_s2_4():
    a = fock_dm(5, 3)
    b = coherent_dm(5, 1)
    d = hellinger_dist(a, b)
    assert np.isclose(d, 1.3725145002591095)

def test_hellinger_dist_bra_bra_s2_5():
    a = basis(3, 0).dag()
    b = basis(3, 1).dag()
    d = hellinger_dist(a, b)
    assert np.isclose(d, np.sqrt(2.0))

def test_hellinger_dist_incompatible_dims_s2_6():
    a = fock_dm(3, 0)
    b = fock_dm(4, 0)
    with pytest.raises(TypeError, match='compatible dimensions'):
        hellinger_dist(a, b)

def test_hellinger_dist_sparse_s2_7():
    a = fock_dm(5, 3)
    b = coherent_dm(5, 1)
    d = hellinger_dist(a, b, sparse=True, tol=1e-12)
    assert np.isclose(d, 1.3725145002591095, atol=1e-06)

def test_hellinger_dist_same_state_zero_s2_8():
    a = coherent_dm(5, 1)
    d = hellinger_dist(a, a)
    assert np.isclose(d, 0.0, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qutip.core import metrics
from qutip.core.states import basis, fock_dm, coherent_dm
from qutip.core.qobj import Qobj

def test_tracedist_ket_and_bra_inputs_s3_1():
    a = basis(2, 0)
    b = basis(2, 1)
    assert a.isket and b.isket
    result = metrics.tracedist(a, b)
    assert np.isclose(result, 1.0)
    a_bra = a.dag()
    b_bra = b.dag()
    assert a_bra.isbra and b_bra.isbra
    result_bra = metrics.tracedist(a_bra, b_bra)
    assert np.isclose(result_bra, 1.0)
    result_mixed = metrics.tracedist(a, b_bra)
    assert np.isclose(result_mixed, 1.0)

def test_tracedist_ket_vs_dm_s3_2():
    ket = basis(2, 0)
    dm = fock_dm(2, 0)
    assert ket.isket
    assert not dm.isket and (not dm.isbra)
    result = metrics.tracedist(ket, dm)
    assert np.isclose(result, 0.0)

def test_tracedist_dm_vs_ket_s3_3():
    dm = fock_dm(2, 0)
    ket = basis(2, 0)
    result = metrics.tracedist(dm, ket)
    assert np.isclose(result, 0.0)

def test_tracedist_bra_vs_dm_s3_4():
    bra = basis(2, 0).dag()
    dm = fock_dm(2, 0)
    assert bra.isbra
    result = metrics.tracedist(bra, dm)
    assert np.isclose(result, 0.0)

def test_tracedist_dm_vs_bra_s3_5():
    dm = fock_dm(2, 0)
    bra = basis(2, 0).dag()
    result = metrics.tracedist(dm, bra)
    assert np.isclose(result, 0.0)

def test_tracedist_mismatched_dims_raises_s3_6():
    a = fock_dm(2, 0)
    b = fock_dm(3, 0)
    with pytest.raises(TypeError, match='same dimensions'):
        metrics.tracedist(a, b)

def test_tracedist_mismatched_dims_ket_raises_s3_7():
    a = basis(2, 0)
    b = basis(3, 0)
    with pytest.raises(TypeError, match='same dimensions'):
        metrics.tracedist(a, b)

def test_tracedist_sparse_and_tol_s3_8():
    a = fock_dm(3, 0)
    b = fock_dm(3, 1)
    result_dense = metrics.tracedist(a, b, sparse=False)
    result_sparse = metrics.tracedist(a, b, sparse=True, tol=1e-12)
    assert np.isclose(result_dense, 1.0)
    assert np.isclose(result_sparse, 1.0)

def test_tracedist_known_value_s3_9():
    x = fock_dm(5, 3)
    y = coherent_dm(5, 1)
    result = metrics.tracedist(x, y)
    assert np.isclose(result, 0.9705143161472971, atol=1e-06)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core import metrics
from qutip.core.states import basis, fock_dm, coherent_dm

def test_bures_dist_ket_ket_s4_1():
    a = basis(2, 0)
    b = basis(2, 0)
    dist = metrics.bures_dist(a, b)
    assert np.isclose(dist, 0.0, atol=1e-12)

def test_bures_dist_ket_bra_s4_2():
    a = basis(2, 0)
    b = basis(2, 0).dag()
    dist = metrics.bures_dist(a, b)
    assert np.isclose(dist, 0.0, atol=1e-12)

def test_bures_dist_bra_ket_s4_3():
    a = basis(2, 0).dag()
    b = basis(2, 0)
    dist = metrics.bures_dist(a, b)
    assert np.isclose(dist, 0.0, atol=1e-12)

def test_bures_dist_bra_bra_s4_4():
    a = basis(2, 0).dag()
    b = basis(2, 0).dag()
    dist = metrics.bures_dist(a, b)
    assert np.isclose(dist, 0.0, atol=1e-12)

def test_bures_dist_ket_dm_s4_5():
    a = basis(2, 0)
    b = fock_dm(2, 0)
    dist = metrics.bures_dist(a, b)
    assert np.isclose(dist, 0.0, atol=1e-12)

def test_bures_dist_dm_ket_s4_6():
    a = fock_dm(2, 0)
    b = basis(2, 0)
    dist = metrics.bures_dist(a, b)
    assert np.isclose(dist, 0.0, atol=1e-12)

def test_bures_dist_dm_dm_s4_7():
    a = fock_dm(2, 0)
    b = fock_dm(2, 0)
    dist = metrics.bures_dist(a, b)
    assert np.isclose(dist, 0.0, atol=1e-12)

def test_bures_dist_orthogonal_states_s4_8():
    a = basis(2, 0)
    b = basis(2, 1)
    dist = metrics.bures_dist(a, b)
    assert np.isclose(dist, np.sqrt(2.0), atol=1e-12)

def test_bures_dist_mismatched_dims_raises_s4_9():
    a = basis(2, 0)
    b = basis(3, 0)
    with pytest.raises(TypeError, match='same dimensions'):
        metrics.bures_dist(a, b)

def test_bures_dist_mismatched_dims_dm_raises_s4_10():
    a = fock_dm(2, 0)
    b = fock_dm(3, 0)
    with pytest.raises(TypeError, match='same dimensions'):
        metrics.bures_dist(a, b)

def test_bures_dist_coherent_dm_s4_11():
    x = fock_dm(5, 3)
    y = coherent_dm(5, 1)
    dist = metrics.bures_dist(x, y)
    expected = np.sqrt(2 * np.maximum(0, 1 - metrics.fidelity(x, y)))
    assert np.isclose(dist, expected, atol=1e-12)
    assert 0.0 <= dist <= np.sqrt(2.0)

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core import Qobj
from qutip.core.metrics import hilbert_dist

def test_hilbert_dist_ket_and_bra_inputs_s5_1():
    ket_a = Qobj([[1.0], [0.0]])
    ket_b = Qobj([[0.0], [1.0]])
    bra_a = ket_a.dag()
    bra_b = ket_b.dag()
    dist_kk = hilbert_dist(ket_a, ket_b)
    dist_bb = hilbert_dist(bra_a, bra_b)
    dist_kb = hilbert_dist(ket_a, bra_b)
    dist_bk = hilbert_dist(bra_a, ket_b)
    assert np.isclose(dist_kk, 2.0)
    assert np.isclose(dist_bb, 2.0)
    assert np.isclose(dist_kb, 2.0)
    assert np.isclose(dist_bk, 2.0)

def test_hilbert_dist_ket_vs_operator_s5_2():
    ket_a = Qobj([[1.0], [0.0]])
    op_b = Qobj([[0.0, 0.0], [0.0, 1.0]])
    dist = hilbert_dist(ket_a, op_b)
    assert np.isclose(dist, 2.0)

def test_hilbert_dist_operator_vs_bra_s5_3():
    op_a = Qobj([[1.0, 0.0], [0.0, 0.0]])
    bra_b = Qobj([[0.0, 1.0]])
    dist = hilbert_dist(op_a, bra_b)
    assert np.isclose(dist, 2.0)

def test_hilbert_dist_identical_states_is_zero_s5_4():
    ket = Qobj([[1.0], [0.0]])
    assert np.isclose(hilbert_dist(ket, ket), 0.0)
    dm = ket.proj()
    assert np.isclose(hilbert_dist(dm, dm), 0.0)

def test_hilbert_dist_mismatched_dimensions_raises_s5_5():
    ket_a = Qobj([[1.0], [0.0]])
    ket_b = Qobj([[1.0], [0.0], [0.0]])
    with pytest.raises(TypeError, match='same dimensions'):
        hilbert_dist(ket_a, ket_b)
    op_a = Qobj(np.eye(2))
    with pytest.raises(TypeError, match='same dimensions'):
        hilbert_dist(op_a, ket_b)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core import metrics
from qutip.core.states import basis, fock_dm

def test_bures_angle_ket_ket_s6_1():
    """Lines 370-371: A is a ket, B is a ket."""
    a = basis(2, 0)
    b = basis(2, 0)
    angle = metrics.bures_angle(a, b)
    assert np.isclose(angle, 0.0, atol=1e-10)

def test_bures_angle_bra_bra_s6_2():
    """Lines 370-371: A is a bra, B is a bra."""
    a = basis(2, 0).dag()
    b = basis(2, 0).dag()
    angle = metrics.bures_angle(a, b)
    assert np.isclose(angle, 0.0, atol=1e-10)

def test_bures_angle_ket_dm_s6_3():
    """Lines 370-371: A is a ket, B is a density matrix."""
    a = basis(2, 0)
    b = fock_dm(2, 0)
    angle = metrics.bures_angle(a, b)
    assert np.isclose(angle, 0.0, atol=1e-10)

def test_bures_angle_dm_ket_s6_4():
    """Lines 372-373: A is a density matrix, B is a ket."""
    a = fock_dm(2, 0)
    b = basis(2, 0)
    angle = metrics.bures_angle(a, b)
    assert np.isclose(angle, 0.0, atol=1e-10)

def test_bures_angle_dm_bra_s6_5():
    """Lines 372-373: A is a density matrix, B is a bra."""
    a = fock_dm(2, 0)
    b = basis(2, 0).dag()
    angle = metrics.bures_angle(a, b)
    assert np.isclose(angle, 0.0, atol=1e-10)

def test_bures_angle_dm_dm_s6_6():
    """Lines 370-376: A and B are both density matrices."""
    a = fock_dm(2, 0)
    b = fock_dm(2, 1)
    angle = metrics.bures_angle(a, b)
    assert np.isclose(angle, np.pi / 2, atol=1e-10)

def test_bures_angle_orthogonal_kets_s6_7():
    """Lines 370-376: orthogonal kets give pi/2."""
    a = basis(2, 0)
    b = basis(2, 1)
    angle = metrics.bures_angle(a, b)
    assert np.isclose(angle, np.pi / 2, atol=1e-10)

def test_bures_angle_mismatched_dims_raises_s6_8():
    """Lines 374-375: mismatched dimensions raise TypeError."""
    a = basis(2, 0)
    b = basis(3, 0)
    with pytest.raises(TypeError, match='same dimensions'):
        metrics.bures_angle(a, b)

def test_bures_angle_mismatched_dims_dm_raises_s6_9():
    """Lines 374-375: mismatched density matrix dimensions raise TypeError."""
    a = fock_dm(2, 0)
    b = fock_dm(3, 0)
    with pytest.raises(TypeError, match='same dimensions'):
        metrics.bures_angle(a, b)

def test_bures_angle_mixed_dm_s6_10():
    """Lines 370-376: mixed density matrices produce a valid angle."""
    a = fock_dm(2, 0)
    b = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    angle = metrics.bures_angle(a, b)
    assert np.isfinite(angle)
    assert 0.0 <= angle <= np.pi / 2 + 1e-10
    assert np.isclose(angle, np.pi / 4, atol=1e-10)

# === Segment 7 ===
import numpy as np
import pytest
from qutip.core import metrics
from qutip.core.qobj import Qobj

def _identity_oper_s7(dim=2):
    return Qobj(np.eye(dim), dims=[[dim], [dim]])

def test_average_gate_fidelity_identity_no_target_s7_1():
    """Covers lines 245, 250, 251 with target=None."""
    ident = _identity_oper_s7(2)
    fid = metrics.average_gate_fidelity(ident)
    assert np.isclose(fid, 1.0)

def test_average_gate_fidelity_with_unitary_target_s7_2():
    """Covers lines 245, 246 (false branch), 250, 251 with a valid target."""
    ident = _identity_oper_s7(2)
    fid = metrics.average_gate_fidelity(ident, ident)
    assert np.isclose(fid, 1.0)

def test_average_gate_fidelity_with_superoperator_oper_s7_3():
    """Covers lines 245, 250, 251 when oper is a superoperator."""
    from qutip.core.superop_reps import to_super
    ident = _identity_oper_s7(2)
    superop = to_super(ident)
    fid = metrics.average_gate_fidelity(superop)
    assert np.isclose(fid, 1.0)

def test_average_gate_fidelity_with_kraus_list_s7_4():
    """Covers lines 245, 250, 251 when oper is a list of Kraus operators."""
    ident = _identity_oper_s7(2)
    fid = metrics.average_gate_fidelity([ident])
    assert np.isclose(fid, 1.0)

def test_average_gate_fidelity_invalid_target_raises_s7_5():
    """Covers lines 246-248: target is not None and not type 'oper'."""
    from qutip.core.superop_reps import to_super
    ident = _identity_oper_s7(2)
    superop_target = to_super(ident)
    with pytest.raises(TypeError, match='target must be None or a Qobj'):
        metrics.average_gate_fidelity(ident, superop_target)

def test_average_gate_fidelity_invalid_target_ket_raises_s7_6():
    """Covers lines 246-248: target is a ket (type 'ket')."""
    ident = _identity_oper_s7(2)
    ket = Qobj(np.array([[1.0], [0.0]]), dims=[[2], [1]])
    with pytest.raises(TypeError, match='target must be None or a Qobj'):
        metrics.average_gate_fidelity(ident, ket)

# === Segment 8 ===
import numpy as np
import pytest
from qutip.core import metrics
from qutip.core.operators import sigmax, sigmay, sigmaz, qeye
from qutip.core.superop_reps import to_super, to_choi, to_chi

def _depolarizing_superop(p):
    """Build the superoperator for the depolarizing channel with parameter p."""
    I = qeye(2)
    X, Y, Z = (sigmax(), sigmay(), sigmaz())
    kraus = [np.sqrt(1 - 3 * p / 4) * I, np.sqrt(p / 4) * X, np.sqrt(p / 4) * Y, np.sqrt(p / 4) * Z]
    superop = sum((to_super(k) for k in kraus))
    return superop

def test_unitarity_identity_channel_s8_1():
    """Unitarity of the identity channel should be 1."""
    ident = qeye(2)
    u = metrics.unitarity(ident)
    assert np.isclose(u, 1.0)

def test_unitarity_unitary_operator_s8_2():
    """Unitarity of a unitary operator (conjugation channel) should be 1."""
    U = (sigmax() + sigmay()) / np.sqrt(2)
    u = metrics.unitarity(U)
    assert np.isclose(u, 1.0)

def test_unitarity_depolarizing_channel_s8_3():
    """Unitarity of a depolarizing channel with p<1 should be < 1."""
    p = 0.3
    superop = _depolarizing_superop(p)
    u = metrics.unitarity(superop)
    assert np.isclose(u, (1 - p) ** 2, atol=1e-06)

def test_unitarity_choi_representation_s8_4():
    """Unitarity should work for Choi representation too."""
    U = sigmax()
    superop = to_super(U)
    choi = to_choi(superop)
    u_super = metrics.unitarity(superop)
    u_choi = metrics.unitarity(choi)
    assert np.isclose(u_super, u_choi)

def test_unitarity_chi_representation_s8_5():
    """Unitarity should work for chi representation too."""
    U = sigmax()
    superop = to_super(U)
    chi = to_chi(superop)
    u_super = metrics.unitarity(superop)
    u_chi = metrics.unitarity(chi)
    assert np.isclose(u_super, u_chi)

def test_unitarity_two_qubit_identity_s8_6():
    """Unitarity of two-qubit identity channel should be 1."""
    ident = qeye([2, 2])
    u = metrics.unitarity(ident)
    assert np.isclose(u, 1.0)

def test_unitarity_non_qubit_raises_s8_7():
    """Unitarity should raise ValueError for non-qubit dimensions."""
    ident = qeye(3)
    with pytest.raises(ValueError):
        metrics.unitarity(ident)

def test_unitarity_returns_float_s8_8():
    """Unitarity should return a real float."""
    U = sigmax()
    u = metrics.unitarity(U)
    assert isinstance(u, (float, np.floating))
    assert np.isreal(u)
