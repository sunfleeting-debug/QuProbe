# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import operators as ops
from qutip.core import data as _data

def test_jmat_invalid_j_raises_s0_1():
    with pytest.raises(ValueError, match='non-negative integer or half-integer'):
        ops.jmat(-1)
    with pytest.raises(ValueError, match='non-negative integer or half-integer'):
        ops.jmat(0.3)

def test_jmat_default_returns_tuple_of_three_s0_2():
    result = ops.jmat(1)
    assert isinstance(result, tuple)
    assert len(result) == 3
    jx, jy, jz = result
    assert jx.shape == (3, 3)
    assert jy.shape == (3, 3)
    assert jz.shape == (3, 3)
    assert jx.isherm
    assert jy.isherm
    assert jz.isherm

def test_jmat_plus_and_minus_s0_3():
    jp = ops.jmat(1, '+')
    jm = ops.jmat(1, '-')
    assert jp.shape == (3, 3)
    assert jm.shape == (3, 3)
    assert not jp.isherm
    assert not jm.isherm
    assert np.allclose(jm.full(), jp.full().conj().T)

def test_jmat_x_y_z_s0_4():
    jx = ops.jmat(1, 'x')
    jy = ops.jmat(1, 'y')
    jz = ops.jmat(1, 'z')
    for op in (jx, jy, jz):
        assert op.shape == (3, 3)
        assert op.isherm
    comm = jx.full() @ jy.full() - jy.full() @ jx.full()
    assert np.allclose(comm, 1j * jz.full())

def test_jmat_invalid_which_raises_s0_5():
    with pytest.raises(ValueError, match='Invalid spin operator'):
        ops.jmat(1, 'w')

def test_jmat_half_integer_s0_6():
    jx, jy, jz = ops.jmat(0.5)
    assert jx.shape == (2, 2)
    assert jy.shape == (2, 2)
    assert jz.shape == (2, 2)
    assert np.allclose(jz.full(), np.diag([0.5, -0.5]))

def test_jmat_dtype_dense_s0_7():
    jx = ops.jmat(1, 'x', dtype='dense')
    assert jx.shape == (3, 3)
    assert jx.isherm
    jp = ops.jmat(1, '+', dtype='dense')
    assert jp.shape == (3, 3)
    assert not jp.isherm

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.operators import qutrit_ops

def test_qutrit_ops_default_dtype_s1_1():
    ops = qutrit_ops()
    assert isinstance(ops, list)
    assert len(ops) == 6
    for op in ops:
        assert op.shape == (3, 3)
        assert op.dims == [[3], [3]]
        assert op.dtype is _data.CSR
    for i in range(3):
        op = ops[i]
        assert op.isherm is True
        assert op.isunitary is False
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, i] = 1.0
        np.testing.assert_allclose(op.full(), expected)
    for i in range(3):
        op = ops[3 + i]
        assert op.isherm is False
        assert op.isunitary is False
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, (i + 1) % 3] = 1.0
        np.testing.assert_allclose(op.full(), expected)

def test_qutrit_ops_dense_dtype_s1_2():
    ops = qutrit_ops(dtype='dense')
    assert len(ops) == 6
    for op in ops:
        assert op.shape == (3, 3)
        assert op.dtype is _data.Dense
    for i in range(3):
        assert ops[i].isherm is True
        assert ops[i].isunitary is False
    for i in range(3):
        assert ops[3 + i].isherm is False
        assert ops[3 + i].isunitary is False

def test_qutrit_ops_dia_dtype_s1_3():
    ops = qutrit_ops(dtype='dia')
    assert len(ops) == 6
    for op in ops:
        assert op.shape == (3, 3)
        assert op.dtype is _data.Dia
    for i in range(3):
        assert ops[i].isherm is True
        assert ops[i].isunitary is False
    for i in range(3):
        assert ops[3 + i].isherm is False
        assert ops[3 + i].isunitary is False

def test_qutrit_ops_dtype_type_object_s1_4():
    ops = qutrit_ops(dtype=_data.Dense)
    assert len(ops) == 6
    for op in ops:
        assert op.dtype is _data.Dense

# === Segment 2 ===
import numpy as np
import pytest
from qutip.core import operators as _operators
from qutip.core import data as _data
from qutip.core.qobj import Qobj
from qutip.core.dimensions import Space

def test_qzero_square_default_dtype_s2_1():
    """Covers lines 735-740 and 744-747 with dims_right=None."""
    q = _operators.qzero(3)
    assert isinstance(q, Qobj)
    assert q.shape == (3, 3)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is False
    assert q.dims == [[3], [3]]
    assert np.allclose(q.full(), np.zeros((3, 3)))
    assert q.dtype == _data._parse_default_dtype(None, 'sparse')

def test_qzero_square_explicit_dtype_s2_2():
    """Covers dtype parsing branch with an explicit dtype."""
    q = _operators.qzero(2, dtype='dense')
    assert q.shape == (2, 2)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is False
    assert q.dtype == _data._parse_default_dtype('dense', 'sparse')
    assert np.allclose(q.full(), np.zeros((2, 2)))

def test_qzero_rectangular_dims_right_int_s2_3():
    """Covers lines 742-743 (dims_right is not None) and non-square isherm=False."""
    q = _operators.qzero(3, 2)
    assert q.shape == (3, 2)
    assert bool(q.isherm) is False
    assert bool(q.isunitary) is False
    assert q.dims == [[3], [2]]
    assert np.allclose(q.full(), np.zeros((3, 2)))

def test_qzero_rectangular_dims_right_list_s2_4():
    """Covers dims_right as a list of ints (tensor structure)."""
    q = _operators.qzero([2, 3], [4, 5])
    assert q.shape == (6, 20)
    assert bool(q.isherm) is False
    assert bool(q.isunitary) is False
    assert q.dims == [[2, 3], [4, 5]]
    assert np.allclose(q.full(), np.zeros((6, 20)))

def test_qzero_dims_right_space_object_s2_5():
    """Covers dims_right passed as a Space instance."""
    right = Space([2, 2])
    q = _operators.qzero(4, right)
    assert q.shape == (4, 4)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is False
    assert q.dims == [[4], [2, 2]]
    assert np.allclose(q.full(), np.zeros((4, 4)))

def test_qzero_dims_left_space_object_s2_6():
    """Covers dimensions passed as a Space instance."""
    left = Space([2, 3])
    q = _operators.qzero(left)
    assert q.shape == (6, 6)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is False
    assert q.dims == [[2, 3], [2, 3]]
    assert np.allclose(q.full(), np.zeros((6, 6)))

def test_qzero_rectangular_with_dtype_s2_7():
    """Covers rectangular branch combined with explicit dtype."""
    q = _operators.qzero(2, 5, dtype='dense')
    assert q.shape == (2, 5)
    assert bool(q.isherm) is False
    assert bool(q.isunitary) is False
    assert q.dtype == _data._parse_default_dtype('dense', 'sparse')
    assert np.allclose(q.full(), np.zeros((2, 5)))

# === Segment 3 ===
import pytest
import qutip

def test_commutator_normal_s3_1():
    A = qutip.sigmax()
    B = qutip.sigmay()
    result = qutip.commutator(A, B, kind='normal')
    expected = A @ B - B @ A
    assert result == expected
    assert result == 2j * qutip.sigmaz()

def test_commutator_anti_s3_2():
    A = qutip.sigmax()
    B = qutip.sigmay()
    result = qutip.commutator(A, B, kind='anti')
    expected = A @ B + B @ A
    assert result == expected
    assert result == 0 * qutip.qeye(2)

def test_commutator_default_kind_is_normal_s3_3():
    A = qutip.sigmax()
    B = qutip.sigmaz()
    assert qutip.commutator(A, B) == qutip.commutator(A, B, kind='normal')

def test_commutator_unknown_kind_raises_type_error_s3_4():
    A = qutip.sigmax()
    B = qutip.sigmay()
    with pytest.raises(TypeError, match="Unknown commutator kind 'invalid'"):
        qutip.commutator(A, B, kind='invalid')

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core import operators as _ops

def test_charge_default_nmin_and_dtype_s4_1():
    """Exercise lines 1218-1224 with default Nmin and dtype."""
    out = _ops.charge(3)
    assert out.shape == (7, 7)
    expected = np.arange(-3, 4, dtype=float)
    np.testing.assert_allclose(np.diag(out.full()), expected)
    assert bool(out._isunitary) is False
    assert bool(out.isherm) is True

def test_charge_explicit_nmin_and_frac_s4_2():
    """Exercise explicit Nmin and fractional charge."""
    out = _ops.charge(2, Nmin=0, frac=0.5)
    assert out.shape == (3, 3)
    expected = 0.5 * np.arange(0, 3, dtype=float)
    np.testing.assert_allclose(np.diag(out.full()), expected)
    assert bool(out._isunitary) is False

def test_charge_unitary_single_state_s4_3():
    """len(diag) <= 2 and |diag| == 1 -> _isunitary True."""
    out = _ops.charge(0)
    assert out.shape == (1, 1)
    np.testing.assert_allclose(out.full(), [[0.0]])
    assert bool(out._isunitary) is False
    out2 = _ops.charge(1, Nmin=1)
    assert out2.shape == (1, 1)
    np.testing.assert_allclose(out2.full(), [[1.0]])
    assert bool(out2._isunitary) is True

def test_charge_unitary_two_states_s4_4():
    """len(diag) == 2 with |diag| == 1 -> _isunitary True."""
    out = _ops.charge(1, Nmin=0)
    assert out.shape == (2, 2)
    np.testing.assert_allclose(np.diag(out.full()), [0.0, 1.0])
    assert bool(out._isunitary) is False
    out2 = _ops.charge(2, Nmin=1)
    assert out2.shape == (2, 2)
    np.testing.assert_allclose(np.diag(out2.full()), [1.0, 2.0])
    assert bool(out2._isunitary) is False

def test_charge_dtype_argument_s4_5():
    """Exercise dtype parsing branch (line 1218) with explicit dtype."""
    out = _ops.charge(2, dtype='dense')
    assert out.shape == (5, 5)
    expected = np.arange(-2, 3, dtype=float)
    np.testing.assert_allclose(np.diag(out.full()), expected)
    assert bool(out._isunitary) is False

def test_charge_dtype_csr_s4_6():
    """Exercise dtype parsing with a sparse layer."""
    out = _ops.charge(2, dtype='csr')
    assert out.shape == (5, 5)
    expected = np.arange(-2, 3, dtype=float)
    np.testing.assert_allclose(np.diag(out.full()), expected)
    assert bool(out._isunitary) is False

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.operators import qft

def test_qft_basic_int_dimension_s5_1():
    """Execute the full qft body with an integer dimension."""
    result = qft(4)
    assert result.shape == (4, 4)
    assert result.dims == [[4], [4]]
    assert result.isunitary is True
    assert result.isherm is False
    prod = result.full() @ result.full().conj().T
    np.testing.assert_allclose(prod, np.eye(4), atol=1e-12)

def test_qft_list_dimension_s5_2():
    """Execute qft with a list of dimensions."""
    result = qft([2, 2])
    assert result.shape == (4, 4)
    assert result.dims == [[2, 2], [2, 2]]
    assert result.isunitary is True
    prod = result.full() @ result.full().conj().T
    np.testing.assert_allclose(prod, np.eye(4), atol=1e-12)

def test_qft_explicit_dtype_s5_3():
    """Execute qft with an explicit dtype argument."""
    result = qft(2, dtype='csr')
    assert result.shape == (2, 2)
    assert result.dims == [[2], [2]]
    assert result.isunitary is True
    assert type(result.data) is _data.CSR
    prod = result.full() @ result.full().conj().T
    np.testing.assert_allclose(prod, np.eye(2), atol=1e-12)

def test_qft_dense_dtype_s5_4():
    """Execute qft with explicit dense dtype."""
    result = qft(3, dtype='dense')
    assert result.shape == (3, 3)
    assert result.dims == [[3], [3]]
    assert type(result.data) is _data.Dense
    prod = result.full() @ result.full().conj().T
    np.testing.assert_allclose(prod, np.eye(3), atol=1e-12)

def test_qft_invalid_dimension_raises_s5_5():
    """Space(dimensions) should raise for invalid dimensions."""
    with pytest.raises(ValueError):
        qft(0)
    with pytest.raises(ValueError):
        qft(-1)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core import operators as _ops
from qutip.core import data as _data
from qutip.core.qobj import Qobj

def test_swap_1x1_returns_identity_s6_1():
    """Lines 1305-1306: N == 1 and M == 1 returns qeye([1, 1])."""
    out = _ops.swap(1, 1)
    assert isinstance(out, Qobj)
    assert out.shape == (1, 1)
    assert out.dims == [[1], [1]]
    assert out.isherm is True
    assert out.isunitary is True
    assert np.allclose(out.full(), np.array([[1.0]]))

def test_swap_1x1_with_dtype_s6_2():
    """Line 1303 + 1305-1306: dtype parsing and 1x1 branch with explicit dtype."""
    out = _ops.swap(1, 1, dtype='dense')
    assert isinstance(out, Qobj)
    assert out.shape == (1, 1)
    assert out.dims == [[1], [1]]
    assert np.allclose(out.full(), np.array([[1.0]]))

def test_swap_general_2x3_s6_3():
    """Lines 1303, 1308-1311: general N, M branch."""
    N, M = (2, 3)
    out = _ops.swap(N, M)
    assert isinstance(out, Qobj)
    assert out.shape == (N * M, N * M)
    assert out.dims == [[M, N], [N, M]]
    assert out.isherm is False
    assert out.isunitary is True
    ketN = np.zeros(N)
    ketN[1] = 1.0
    ketM = np.zeros(M)
    ketM[2] = 1.0
    in_vec = np.kron(ketN, ketM)
    expected = np.kron(ketM, ketN)
    result = out.full() @ in_vec
    assert np.allclose(result, expected)

def test_swap_general_3x2_s6_4():
    """Lines 1308-1311: general N, M branch with N > M."""
    N, M = (3, 2)
    out = _ops.swap(N, M)
    assert out.shape == (N * M, N * M)
    assert out.dims == [[M, N], [N, M]]
    assert out.isherm is False
    assert out.isunitary is True
    ketN = np.zeros(N)
    ketN[2] = 1.0
    ketM = np.zeros(M)
    ketM[1] = 1.0
    in_vec = np.kron(ketN, ketM)
    expected = np.kron(ketM, ketN)
    assert np.allclose(out.full() @ in_vec, expected)

def test_swap_square_2x2_isherm_s6_5():
    """Lines 1308-1311: N == M branch sets isherm=True."""
    N = M = 2
    out = _ops.swap(N, M)
    assert out.shape == (N * M, N * M)
    assert out.dims == [[M, N], [N, M]]
    assert out.isherm is True
    assert out.isunitary is True
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    assert np.allclose(out.full(), expected)

def test_swap_general_with_dtype_s6_6():
    """Line 1303 + 1308-1311: general branch with explicit dtype."""
    N, M = (2, 3)
    out = _ops.swap(N, M, dtype='dense')
    assert out.shape == (N * M, N * M)
    assert out.dims == [[M, N], [N, M]]
    assert out.isunitary is True
    assert out.isherm is False
    full = out.full()
    assert np.allclose(full @ full.conj().T, np.eye(N * M))

# === Segment 7 ===
import numpy as np
import pytest
from qutip.core import operators as _ops
from qutip.core import data as _data

def test_destroy_basic_and_offset_s7_1():
    op = _ops.destroy(4)
    assert op.shape == (4, 4)
    assert op.dims == [[4], [4]]
    assert op.isherm is False
    arr = op.full()
    expected = np.zeros((4, 4), dtype=complex)
    for i in range(3):
        expected[i, i + 1] = np.sqrt(i + 1)
    np.testing.assert_allclose(arr, expected)
    op_off = _ops.destroy(3, offset=2)
    arr_off = op_off.full()
    expected_off = np.zeros((3, 3), dtype=complex)
    for i in range(2):
        expected_off[i, i + 1] = np.sqrt(i + 1 + 2)
    np.testing.assert_allclose(arr_off, expected_off)

def test_destroy_accepts_numpy_integer_s7_2():
    op = _ops.destroy(np.int64(4))
    assert op.shape == (4, 4)
    arr = op.full()
    expected = np.zeros((4, 4), dtype=complex)
    for i in range(3):
        expected[i, i + 1] = np.sqrt(i + 1)
    np.testing.assert_allclose(arr, expected)

def test_destroy_rejects_non_integer_s7_3():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer value'):
        _ops.destroy(4.0)
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer value'):
        _ops.destroy('4')

def test_destroy_dtype_argument_s7_4():
    op = _ops.destroy(4, dtype='dense')
    assert op.shape == (4, 4)
    assert op.dtype is _data.Dense
    arr = op.full()
    expected = np.zeros((4, 4), dtype=complex)
    for i in range(3):
        expected[i, i + 1] = np.sqrt(i + 1)
    np.testing.assert_allclose(arr, expected)

# === Segment 8 ===
import numpy as np
import pytest
from qutip.core import operators as ops

def test_create_basic_s8_1():
    op = ops.create(4)
    assert op.shape == (4, 4)
    assert op.dims == [[4], [4]]
    expected = np.zeros((4, 4), dtype=complex)
    expected[1, 0] = 1.0
    expected[2, 1] = np.sqrt(2)
    expected[3, 2] = np.sqrt(3)
    np.testing.assert_allclose(op.full(), expected, atol=1e-12)

def test_create_offset_s8_2():
    op = ops.create(3, offset=2)
    assert op.shape == (3, 3)
    expected = np.zeros((3, 3), dtype=complex)
    expected[1, 0] = np.sqrt(3)
    expected[2, 1] = np.sqrt(4)
    np.testing.assert_allclose(op.full(), expected, atol=1e-12)

def test_create_dtype_s8_3():
    op = ops.create(3, dtype='dense')
    assert op.shape == (3, 3)
    assert op.dtype is not None

def test_create_non_integer_raises_s8_4():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer value'):
        ops.create(3.5)

def test_create_numpy_integer_s8_5():
    op = ops.create(np.int64(3))
    assert op.shape == (3, 3)
    expected = np.zeros((3, 3), dtype=complex)
    expected[1, 0] = 1.0
    expected[2, 1] = np.sqrt(2)
    np.testing.assert_allclose(op.full(), expected, atol=1e-12)

def test_create_string_raises_s8_6():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer value'):
        ops.create('4')

# === Segment 9 ===
import numpy as np
import pytest
from qutip.core import operators as _ops
from qutip.core import data as _data
from qutip.core.qobj import Qobj

def test_squeeze_basic_returns_qobj_with_expected_attributes_s9_1():
    out = _ops.squeeze(4, 0.25)
    assert isinstance(out, Qobj)
    assert out.shape == (4, 4)
    assert out.isherm is False
    assert out._isunitary is True
    assert out.isunitary is True
    arr = out.full()
    np.testing.assert_allclose(arr @ arr.conj().T, np.eye(4), atol=1e-10)

def test_squeeze_isherm_true_when_N_is_2_s9_2():
    out = _ops.squeeze(2, 0.25)
    assert out.isherm is True
    assert out._isunitary is True
    assert out.isunitary is True

def test_squeeze_isherm_true_when_z_is_zero_s9_3():
    out = _ops.squeeze(4, 0.0)
    assert out.isherm is True
    assert out._isunitary is True
    assert out.isunitary is True
    np.testing.assert_allclose(out.full(), np.eye(4), atol=1e-12)

def test_squeeze_with_offset_s9_4():
    out = _ops.squeeze(4, 0.25, offset=1)
    assert out.shape == (4, 4)
    assert out._isunitary is True
    assert out.isunitary is True
    arr = out.full()
    np.testing.assert_allclose(arr @ arr.conj().T, np.eye(4), atol=1e-10)

def test_squeeze_with_explicit_dtype_s9_5():
    out = _ops.squeeze(4, 0.25, dtype='dense')
    assert out.shape == (4, 4)
    assert out._isunitary is True
    assert out.isunitary is True
    arr = out.full()
    np.testing.assert_allclose(arr @ arr.conj().T, np.eye(4), atol=1e-10)

def test_squeeze_complex_z_s9_6():
    z = 0.25 + 0.1j
    out = _ops.squeeze(4, z)
    assert out.shape == (4, 4)
    assert out.isherm is False
    assert out._isunitary is True
    assert out.isunitary is True
    arr = out.full()
    np.testing.assert_allclose(arr @ arr.conj().T, np.eye(4), atol=1e-10)

def test_squeeze_isherm_property_uses_cached_value_s9_7():
    out = _ops.squeeze(4, 0.25)
    assert out._isherm is False
    assert out.isherm is False
    out2 = _ops.squeeze(2, 0.25)
    assert out2._isherm is True
    assert out2.isherm is True

# === Segment 10 ===
import numpy as np
import pytest
from qutip.core import operators as _ops
from qutip.core import data as _data
from qutip.core.qobj import Qobj

def test_position_default_dtype_and_properties_s10_1():
    """Exercise the full body of position() with default dtype."""
    N = 5
    pos = _ops.position(N)
    assert isinstance(pos, Qobj)
    assert pos.shape == (N, N)
    assert pos.isherm is True
    assert pos._isunitary is False
    a = _ops.destroy(N)
    expected = np.sqrt(0.5) * (a + a.dag())
    np.testing.assert_allclose(pos.full(), expected.full(), atol=1e-12)
    np.testing.assert_allclose(pos.full(), pos.full().conj().T, atol=1e-12)

def test_position_with_offset_s10_2():
    """Exercise position() with a non-zero offset."""
    N = 4
    offset = 2
    pos = _ops.position(N, offset=offset)
    assert isinstance(pos, Qobj)
    assert pos.shape == (N, N)
    assert pos.isherm is True
    assert pos._isunitary is False
    a = _ops.destroy(N, offset=offset)
    expected = np.sqrt(0.5) * (a + a.dag())
    np.testing.assert_allclose(pos.full(), expected.full(), atol=1e-12)

def test_position_with_explicit_dtype_s10_3():
    """Exercise position() with an explicit dtype argument."""
    N = 4
    pos = _ops.position(N, dtype='dense')
    assert isinstance(pos, Qobj)
    assert pos.shape == (N, N)
    assert pos.isherm is True
    assert pos._isunitary is False
    a = _ops.destroy(N, dtype='dense')
    expected = np.sqrt(0.5) * (a + a.dag())
    np.testing.assert_allclose(pos.full(), expected.full(), atol=1e-12)

def test_position_dtype_roundtrip_s10_4():
    """Ensure the returned Qobj's data layer matches the requested dtype."""
    N = 3
    pos = _ops.position(N, dtype='csr')
    assert pos.dtype is _data.to.parse('csr')
    assert pos.isherm is True
    assert pos._isunitary is False

# === Segment 11 ===
import numpy as np
import pytest
from qutip.core import operators as _ops
from qutip.core import data as _data
from qutip.core.qobj import Qobj

def test_momentum_basic_properties_s11_1():
    """Exercise the full body of momentum() and verify postconditions."""
    N = 5
    p = _ops.momentum(N)
    assert isinstance(p, Qobj)
    assert p.shape == (N, N)
    assert p.dims == [[N], [N]]
    assert p.isherm is True
    assert p.isunitary is False
    a = _ops.destroy(N)
    expected = -1j * np.sqrt(0.5) * (a - a.dag())
    np.testing.assert_allclose(p.full(), expected.full(), atol=1e-12)

def test_momentum_with_offset_s11_2():
    """Exercise momentum() with a non-zero offset."""
    N = 4
    offset = 2
    p = _ops.momentum(N, offset=offset)
    assert p.shape == (N, N)
    assert p.isherm is True
    assert p.isunitary is False
    a = _ops.destroy(N, offset=offset)
    expected = -1j * np.sqrt(0.5) * (a - a.dag())
    np.testing.assert_allclose(p.full(), expected.full(), atol=1e-12)

def test_momentum_with_dtype_s11_3():
    """Exercise momentum() with an explicit dtype argument."""
    N = 4
    p = _ops.momentum(N, dtype='dense')
    assert p.shape == (N, N)
    assert p.isherm is True
    assert p.isunitary is False
    assert type(p.data) is _data.to.parse('dense')

def test_momentum_dtype_dia_s11_4():
    """Exercise momentum() with the 'dia' data-layer dtype explicitly."""
    N = 3
    p = _ops.momentum(N, dtype='dia')
    assert p.shape == (N, N)
    assert p.isherm is True
    assert p.isunitary is False
    assert type(p.data) is _data.to.parse('dia')

def test_momentum_hermiticity_consistency_s11_5():
    """Verify momentum() is Hermitian by comparing with its adjoint."""
    N = 6
    p = _ops.momentum(N)
    np.testing.assert_allclose(p.full(), p.dag().full(), atol=1e-12)
    prod = p.full() @ p.dag().full()
    assert not np.allclose(prod, np.eye(N), atol=1e-12)

# === Segment 12 ===
import numpy as np
import pytest
from qutip.core import operators as _operators
from qutip.core import data as _data
from qutip.core.qobj import Qobj

def test_displace_default_dtype_and_attributes_s12_1():
    """Exercise displace with default dtype (None) and verify postconditions."""
    out = _operators.displace(4, 0.25)
    assert isinstance(out, Qobj)
    assert out.shape == (4, 4)
    assert out.isherm is False
    assert out._isunitary is True
    assert out.isunitary is True
    a = _operators.destroy(4)
    expected = (0.25 * a.dag() - np.conj(0.25) * a).expm(dtype=_data.Dense)
    assert np.allclose(out.full(), expected.full())

def test_displace_zero_alpha_is_hermitian_s12_2():
    """alpha == 0 branch: isherm should be True."""
    out = _operators.displace(3, 0.0)
    assert out.isherm is True
    assert out._isunitary is True
    assert np.allclose(out.full(), np.eye(3))

def test_displace_explicit_dtype_and_offset_s12_3():
    """Exercise displace with explicit dtype and non-zero offset."""
    out = _operators.displace(3, 0.5, offset=1, dtype=_data.Dense)
    assert isinstance(out, Qobj)
    assert out.shape == (3, 3)
    assert out.isherm is False
    assert out._isunitary is True
    a = _operators.destroy(3, offset=1)
    expected = (0.5 * a.dag() - np.conj(0.5) * a).expm(dtype=_data.Dense)
    assert np.allclose(out.full(), expected.full())

def test_displace_complex_alpha_s12_4():
    """Exercise displace with a complex alpha."""
    alpha = 0.3 + 0.4j
    out = _operators.displace(4, alpha)
    assert out.isherm is False
    assert out._isunitary is True
    a = _operators.destroy(4)
    expected = (alpha * a.dag() - np.conj(alpha) * a).expm(dtype=_data.Dense)
    assert np.allclose(out.full(), expected.full())
