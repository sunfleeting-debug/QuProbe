# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import qobj as qobj_mod
from qutip.core import superop_reps
from qutip.core.qobj import Qobj
from qutip.core.superoperator import sprepost

def _make_choi():
    """Build a valid 2-qubit Choi matrix (identity channel on a qubit)."""
    omega = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    choi_data = np.outer(omega, omega.conj())
    return Qobj(choi_data, dims=[[[2], [2]], [[2], [2]]], superrep='choi')

def test_to_choi_returns_same_object_for_choi_input_s0_1():
    choi = _make_choi()
    assert choi.superrep == 'choi'
    result = superop_reps.to_choi(choi)
    assert result is choi
    assert result.superrep == 'choi'

def test_to_choi_converts_super_to_choi_s0_2():
    choi = _make_choi()
    superop = superop_reps.to_super(choi)
    assert superop.superrep == 'super'
    result = superop_reps.to_choi(superop)
    assert result.superrep == 'choi'
    assert np.allclose(result.full(), choi.full())

def test_to_choi_converts_chi_to_choi_s0_3():
    choi = _make_choi()
    chi = superop_reps.to_chi(choi)
    assert chi.superrep == 'chi'
    result = superop_reps.to_choi(chi)
    assert result.superrep == 'choi'
    assert np.allclose(result.full(), choi.full())

def test_to_choi_raises_typeerror_for_unknown_superrep_s0_4():
    choi = _make_choi()
    superop = superop_reps.to_super(choi)
    superop.superrep = 'bogus'
    with pytest.raises(TypeError):
        superop_reps.to_choi(superop)

def test_to_choi_converts_oper_to_choi_s0_5():
    from qutip.core.operators import sigmax
    op = sigmax()
    assert op.type == 'oper'
    result = superop_reps.to_choi(op)
    assert result.superrep == 'choi'
    expected = superop_reps.to_choi(sprepost(op, op.dag()))
    assert np.allclose(result.full(), expected.full())

def test_to_choi_raises_typeerror_for_unsupported_type_s0_6():
    ket = Qobj(np.array([[1], [0]], dtype=complex), dims=[[2], [1]])
    assert ket.type == 'ket'
    with pytest.raises(TypeError):
        superop_reps.to_choi(ket)

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core import qobj as qobj_mod
from qutip.core import superop_reps
from qutip.core.qobj import Qobj

def _make_chi_qubit():
    """Build a valid chi-representation Qobj for a single qubit."""
    data = np.zeros((4, 4), dtype=complex)
    data[0, 0] = 1.0
    dims = [[[2], [2]], [[2], [2]]]
    return Qobj(data, dims=dims, superrep='chi', copy=False)

def _make_super_qubit():
    """Build a valid super-representation Qobj for a single qubit."""
    data = np.eye(4, dtype=complex)
    dims = [[[2], [2]], [[2], [2]]]
    return Qobj(data, dims=dims, superrep='super', copy=False)

def _make_choi_qubit():
    """Build a valid choi-representation Qobj for a single qubit."""
    omega = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    data = np.outer(omega, omega.conj())
    dims = [[[2], [2]], [[2], [2]]]
    return Qobj(data, dims=dims, superrep='choi', copy=False)

def test_to_chi_returns_chi_unchanged_s1_1():
    """Line 489: to_chi on a chi Qobj returns it unchanged."""
    chi = _make_chi_qubit()
    result = superop_reps.to_chi(chi)
    assert result is chi
    assert result.superrep == 'chi'

def test_to_chi_from_super_s1_2():
    """Lines 492-493: to_chi on a super Qobj converts via to_choi then _choi_to_chi."""
    superop = _make_super_qubit()
    result = superop_reps.to_chi(superop)
    assert result.superrep == 'chi'
    assert result.shape == (4, 4)
    back = superop_reps.to_super(result)
    assert back.superrep == 'super'
    np.testing.assert_allclose(back.full(), superop.full(), atol=1e-10)

def test_to_chi_from_oper_s1_3():
    """Lines 496-497: to_chi on an oper Qobj converts via sprepost."""
    oper = Qobj(np.eye(2, dtype=complex), dims=[[2], [2]])
    result = superop_reps.to_chi(oper)
    assert result.superrep == 'chi'
    assert result.shape == (4, 4)
    expected = superop_reps.to_chi(superop_reps.sprepost(oper, oper.dag()))
    np.testing.assert_allclose(result.full(), expected.full(), atol=1e-10)

def test_to_chi_unsupported_type_raises_s1_4():
    """Line 499: to_chi on an unsupported Qobj type raises TypeError."""
    ket = Qobj(np.array([1, 0], dtype=complex), dims=[[2], [1]])
    with pytest.raises(TypeError) as excinfo:
        superop_reps.to_chi(ket)
    assert 'to Chi not supported' in str(excinfo.value)

def test_to_chi_unsupported_superrep_raises_s1_5():
    """Line 495: to_chi on a super Qobj with unknown superrep raises TypeError."""
    superop = _make_super_qubit()
    superop.superrep = 'bogus'
    with pytest.raises(TypeError) as excinfo:
        superop_reps.to_chi(superop)
    assert 'bogus' in str(excinfo.value)

# === Segment 2 ===
import numpy as np
import pytest
from qutip.core import superop_reps
from qutip.core.qobj import Qobj

def _make_super_qobj(superrep):
    """Create a valid 2x2 superoperator Qobj with the given superrep."""
    data = np.eye(4, dtype=complex)
    dims = [[[2], [2]], [[2], [2]]]
    return Qobj(data, dims=dims, superrep=superrep)

def test_to_super_returns_same_object_for_super_rep_s2_1():
    """Line 531: to_super returns the input unchanged when superrep == 'super'."""
    q = _make_super_qobj('super')
    result = superop_reps.to_super(q)
    assert result is q
    assert result.superrep == 'super'

def test_to_super_raises_value_error_for_unrecognized_superrep_s2_2():
    """Lines 537-538: unrecognized superrep raises ValueError."""
    q = _make_super_qobj('super')
    q._dims = q._dims.replace_superrep('bogus')
    assert q.superrep == 'bogus'
    with pytest.raises(ValueError, match="Unrecognized superrep 'bogus'"):
        superop_reps.to_super(q)

def test_to_super_oper_returns_sprepost_s2_3():
    """Lines 539-540: oper input is converted via sprepost(A, A.dag())."""
    from qutip.core.superoperator import sprepost
    a = Qobj(np.array([[1, 0], [0, 1j]], dtype=complex))
    result = superop_reps.to_super(a)
    expected = sprepost(a, a.dag())
    assert result.superrep == 'super'
    assert np.allclose(result.full(), expected.full())

def test_to_super_raises_type_error_for_unsupported_type_s2_4():
    """Lines 541-542: unsupported Qobj type raises TypeError."""
    ket = Qobj(np.array([[1], [0]], dtype=complex))
    assert ket.type == 'ket'
    with pytest.raises(TypeError, match='to supermatrix not supported'):
        superop_reps.to_super(ket)

# === Segment 3 ===
import numpy as np
import pytest
from qutip.core import qobj as qobj_mod
from qutip.core import superop_reps

def _make_oper():
    return qobj_mod.Qobj(np.array([[1.0, 0.0], [0.0, 0.0]]))

def _make_super():
    return superop_reps.to_super(_make_oper())

def _make_choi_s3():
    return superop_reps.to_choi(_make_oper())

def _make_chi():
    return superop_reps.to_chi(_make_oper())

def test_to_kraus_from_oper_returns_single_operator_s3_1():
    oper = _make_oper()
    kraus = superop_reps.to_kraus(oper)
    assert isinstance(kraus, list)
    assert len(kraus) == 1
    assert kraus[0] == oper

def test_to_kraus_from_choi_superoperator_s3_2():
    choi = _make_choi_s3()
    assert choi.issuper
    assert choi.superrep == 'choi'
    kraus = superop_reps.to_kraus(choi)
    assert isinstance(kraus, list)
    assert len(kraus) >= 1
    for op in kraus:
        assert op.isoper

def test_to_kraus_from_super_converts_to_choi_s3_3():
    superop = _make_super()
    assert superop.issuper
    assert superop.superrep == 'super'
    kraus = superop_reps.to_kraus(superop)
    assert isinstance(kraus, list)
    assert len(kraus) >= 1
    for op in kraus:
        assert op.isoper

def test_to_kraus_from_chi_converts_to_choi_s3_4():
    chi = _make_chi()
    assert chi.issuper
    assert chi.superrep == 'chi'
    kraus = superop_reps.to_kraus(chi)
    assert isinstance(kraus, list)
    assert len(kraus) >= 1
    for op in kraus:
        assert op.isoper

def test_to_kraus_raises_typeerror_for_ket_s3_5():
    ket = qobj_mod.Qobj(np.array([[1.0], [0.0]]))
    assert ket.type == 'ket'
    with pytest.raises(TypeError):
        superop_reps.to_kraus(ket)

def test_to_kraus_raises_typeerror_for_bra_s3_6():
    bra = qobj_mod.Qobj(np.array([[1.0, 0.0]]))
    assert bra.type == 'bra'
    with pytest.raises(TypeError):
        superop_reps.to_kraus(bra)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core import qobj as qobj_mod
from qutip.core import superop_reps
from qutip.core.qobj import Qobj
from qutip.core.superop_reps import to_superpauli

def _make_qubit_superop():
    """Build a valid 1-qubit superoperator (identity channel) in 'super' rep."""
    I = Qobj(np.eye(2), dims=[[2], [2]])
    return superop_reps.sprepost(I, I)

def test_to_superpauli_qubit_superop_returns_pauli_rep_s4_1():
    """Exercise the full happy path (lines 124-135) for a 1-qubit superop."""
    sqobj = _make_qubit_superop()
    assert sqobj.type == 'super'
    assert sqobj.superrep == 'super'
    out = to_superpauli(sqobj)
    assert out.type == 'super'
    assert out.superrep == 'pauli'
    assert out.shape == sqobj.shape
    assert out.dims == sqobj.dims
    np.testing.assert_allclose(out.full(), np.eye(4), atol=1e-10)

def test_to_superpauli_accepts_operator_input_s4_2():
    """to_superpauli should also accept an operator (converted via to_super)."""
    I = Qobj(np.eye(2), dims=[[2], [2]])
    out = to_superpauli(I)
    assert out.type == 'super'
    assert out.superrep == 'pauli'
    assert out.shape == (4, 4)
    np.testing.assert_allclose(out.full(), np.eye(4), atol=1e-10)

def test_to_superpauli_two_qubit_superop_s4_3():
    """Exercise the nq > 1 branch of _int_log_two / _superpauli_basis."""
    I4 = Qobj(np.eye(4), dims=[[2, 2], [2, 2]])
    sqobj = superop_reps.sprepost(I4, I4)
    out = to_superpauli(sqobj)
    assert out.type == 'super'
    assert out.superrep == 'pauli'
    assert out.shape == (16, 16)
    assert out.dims == sqobj.dims
    np.testing.assert_allclose(out.full(), np.eye(16), atol=1e-10)

def test_to_superpauli_non_qubit_dims_raises_value_error_s4_4():
    """Non-qubit dims must raise ValueError (line 126)."""
    I3 = Qobj(np.eye(3), dims=[[3], [3]])
    sqobj = superop_reps.sprepost(I3, I3)
    with pytest.raises(ValueError, match='Pauli basis is only defined for qubits'):
        to_superpauli(sqobj)

def test_to_superpauli_non_qubit_operator_raises_value_error_s4_5():
    """Non-qubit operator input also raises ValueError via to_super conversion."""
    I3 = Qobj(np.eye(3), dims=[[3], [3]])
    with pytest.raises(ValueError, match='Pauli basis is only defined for qubits'):
        to_superpauli(I3)

# === Segment 5 ===
import pytest
from qutip.core.dimensions import Dimensions, Space, SumSpace
from qutip.core.superop_reps import isqubitdims

def test_isqubitdims_returns_false_for_non_pure_dimensions_s5_1():
    sum_space = SumSpace([Space(2), Space(2)])
    assert sum_space._pure_dims is False
    dims = Dimensions(sum_space, sum_space)
    assert dims._pure_dims is False
    result = isqubitdims(dims)
    assert result is False

def test_isqubitdims_returns_false_for_non_pure_dimensions_operator_s5_2():
    sum_space = SumSpace([Space(2), Space(2)])
    pure_space = Space(4)
    dims = Dimensions(sum_space, pure_space)
    assert dims._pure_dims is False
    result = isqubitdims(dims)
    assert result is False

def test_isqubitdims_returns_true_for_pure_qubit_dimensions_s5_3():
    dims = Dimensions(Space(2), Space(2))
    assert dims._pure_dims is True
    assert isqubitdims(dims) is True

def test_isqubitdims_returns_false_for_pure_non_power_of_two_dimensions_s5_4():
    dims = Dimensions(Space(3), Space(3))
    assert dims._pure_dims is True
    assert isqubitdims(dims) is False

def test_isqubitdims_accepts_plain_lists_s5_5():
    assert isqubitdims([2, 2]) is True
    assert isqubitdims([2, 3]) is False

# === Segment 6 ===
import numpy as np
from qutip.core import superop_reps
from qutip.core.qobj import Qobj

def _make_oper_s6(data, dims=None):
    """Construct a Qobj operator, tolerating different Qobj constructor APIs."""
    data = np.asarray(data, dtype=complex)
    if dims is None:
        dims = [[data.shape[0]], [data.shape[1]]]
    try:
        return Qobj(data, dims=dims)
    except TypeError:
        return Qobj(data, dims)

def test_kraus_to_choi_single_identity_operator_s6_1():
    """Execute the full body of kraus_to_choi with a single Kraus operator."""
    ident = _make_oper_s6(np.eye(2))
    choi = superop_reps.kraus_to_choi([ident])
    assert isinstance(choi, Qobj)
    assert choi.shape == (4, 4)
    assert choi.superrep == 'choi'
    v = np.reshape(ident.full(), 4, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, atol=1e-12)

def test_kraus_to_choi_multiple_kraus_operators_s6_2():
    """Execute the tensordot branch with several Kraus operators."""
    k0 = _make_oper_s6(np.array([[1.0, 0.0], [0.0, 1.0]]) / np.sqrt(2))
    k1 = _make_oper_s6(np.array([[0.0, 1.0], [1.0, 0.0]]) / np.sqrt(2))
    choi = superop_reps.kraus_to_choi([k0, k1])
    assert isinstance(choi, Qobj)
    assert choi.shape == (4, 4)
    assert choi.superrep == 'choi'
    v0 = np.reshape(k0.full(), 4, order='F')
    v1 = np.reshape(k1.full(), 4, order='F')
    expected = np.outer(v0, v0.conj()) + np.outer(v1, v1.conj())
    np.testing.assert_allclose(choi.full(), expected, atol=1e-12)

def test_kraus_to_choi_rectangular_kraus_operator_s6_3():
    """Exercise the len_op computation for non-square Kraus operators."""
    k = _make_oper_s6(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    choi = superop_reps.kraus_to_choi([k])
    assert isinstance(choi, Qobj)
    assert choi.shape == (6, 6)
    assert choi.superrep == 'choi'
    v = np.reshape(k.full(), 6, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, atol=1e-12)

def test_kraus_to_choi_does_not_mutate_inputs_s6_4():
    """Ensure the function leaves the input Kraus operators unchanged."""
    k0 = _make_oper_s6(np.eye(2))
    k1 = _make_oper_s6(np.array([[0.0, 1.0], [1.0, 0.0]]))
    before0 = k0.full().copy()
    before1 = k1.full().copy()
    superop_reps.kraus_to_choi([k0, k1])
    np.testing.assert_allclose(k0.full(), before0)
    np.testing.assert_allclose(k1.full(), before1)

# === Segment 7 ===
import numpy as np
import pytest
from qutip.core import qobj as qobj_mod
from qutip.core import superop_reps

def _make_choi_identity():
    """Build a Choi matrix for the identity channel on a qubit."""
    omega = np.zeros(4, dtype=complex)
    omega[0] = 1.0
    omega[3] = 1.0
    choi = np.outer(omega, omega.conj())
    return qobj_mod.Qobj(choi, dims=[[[2], [2]], [[2], [2]]], superrep='choi')

def test_to_stinespring_choi_input_s7_1():
    """Line 613: to_stinespring on a Choi-represented superoperator."""
    choi = _make_choi_identity()
    A, B = superop_reps.to_stinespring(choi)
    assert A is not None and B is not None
    assert A.type == 'oper'
    assert B.type == 'oper'
    assert np.allclose(A.full(), B.full(), atol=1e-08)

def test_to_stinespring_super_input_s7_2():
    """Line 613: to_stinespring on a super-represented superoperator."""
    choi = _make_choi_identity()
    superop = superop_reps.to_super(choi)
    assert superop.superrep == 'super'
    A, B = superop_reps.to_stinespring(superop)
    assert A.type == 'oper'
    assert B.type == 'oper'
    assert np.allclose(A.full(), B.full(), atol=1e-08)

def test_to_stinespring_oper_input_s7_3():
    """Line 613: to_stinespring on an operator (conjugation map)."""
    op = qobj_mod.Qobj(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex))
    A, B = superop_reps.to_stinespring(op)
    assert A.type == 'oper'
    assert B.type == 'oper'
    assert np.allclose(A.full(), B.full(), atol=1e-08)

def test_to_stinespring_chi_input_s7_4():
    """Line 613: to_stinespring on a chi-represented superoperator."""
    choi = _make_choi_identity()
    chi = superop_reps.to_chi(choi)
    assert chi.superrep == 'chi'
    A, B = superop_reps.to_stinespring(chi)
    assert A.type == 'oper'
    assert B.type == 'oper'
    assert np.allclose(A.full(), B.full(), atol=1e-08)

def test_to_stinespring_threshold_kwarg_s7_5():
    """Line 613: to_stinespring forwards the threshold argument."""
    choi = _make_choi_identity()
    A, B = superop_reps.to_stinespring(choi, threshold=1e-12)
    assert A.type == 'oper'
    assert B.type == 'oper'
    assert np.allclose(A.full(), B.full(), atol=1e-08)

def test_to_stinespring_invalid_type_raises_s7_6():
    """to_stinespring should propagate TypeError for unsupported Qobj types."""
    ket = qobj_mod.Qobj(np.array([[1.0], [0.0]], dtype=complex))
    with pytest.raises(TypeError):
        superop_reps.to_stinespring(ket)
