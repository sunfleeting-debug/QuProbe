# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import operators as _operators
from qutip.core.qobj import Qobj

def test_jmat_invalid_j_raises_s0_1():
    with pytest.raises(ValueError, match='non-negative integer or half-integer'):
        _operators.jmat(-1)
    with pytest.raises(ValueError, match='non-negative integer or half-integer'):
        _operators.jmat(0.3)

def test_jmat_default_returns_tuple_of_three_s0_2():
    result = _operators.jmat(1)
    assert isinstance(result, tuple)
    assert len(result) == 3
    for op in result:
        assert isinstance(op, Qobj)
        assert op.shape == (3, 3)
        assert op.dims == [[3], [3]]

def test_jmat_plus_and_minus_s0_3():
    jp = _operators.jmat(1, '+')
    jm = _operators.jmat(1, '-')
    assert isinstance(jp, Qobj)
    assert isinstance(jm, Qobj)
    assert jp.shape == (3, 3)
    assert jm.shape == (3, 3)
    assert jp.dims == [[3], [3]]
    assert jm.dims == [[3], [3]]
    np.testing.assert_allclose(jp.full(), jm.full().conj().T)
    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 1] = np.sqrt(2)
    expected[1, 2] = np.sqrt(2)
    np.testing.assert_allclose(jp.full(), expected)

def test_jmat_x_y_z_s0_4():
    jx = _operators.jmat(1, 'x')
    jy = _operators.jmat(1, 'y')
    jz = _operators.jmat(1, 'z')
    for op in (jx, jy, jz):
        assert isinstance(op, Qobj)
        assert op.shape == (3, 3)
        assert op.dims == [[3], [3]]
        assert op.isherm
    np.testing.assert_allclose(np.diag(jz.full()), [1, 0, -1])
    expected_x = np.zeros((3, 3), dtype=complex)
    expected_x[0, 1] = expected_x[1, 0] = np.sqrt(2) / 2
    expected_x[1, 2] = expected_x[2, 1] = np.sqrt(2) / 2
    np.testing.assert_allclose(jx.full(), expected_x)
    expected_y = np.zeros((3, 3), dtype=complex)
    expected_y[0, 1] = -1j * np.sqrt(2) / 2
    expected_y[1, 0] = 1j * np.sqrt(2) / 2
    expected_y[1, 2] = -1j * np.sqrt(2) / 2
    expected_y[2, 1] = 1j * np.sqrt(2) / 2
    np.testing.assert_allclose(jy.full(), expected_y)

def test_jmat_invalid_which_raises_s0_5():
    with pytest.raises(ValueError, match='Invalid spin operator'):
        _operators.jmat(1, 'w')

def test_jmat_half_integer_spin_s0_6():
    jx = _operators.jmat(0.5, 'x')
    jy = _operators.jmat(0.5, 'y')
    jz = _operators.jmat(0.5, 'z')
    for op in (jx, jy, jz):
        assert op.shape == (2, 2)
        assert op.dims == [[2], [2]]
    np.testing.assert_allclose(np.diag(jz.full()), [0.5, -0.5])
    np.testing.assert_allclose(jx.full(), [[0, 0.5], [0.5, 0]])
    np.testing.assert_allclose(jy.full(), [[0, -0.5j], [0.5j, 0]])

def test_jmat_dtype_argument_s0_7():
    jx = _operators.jmat(1, 'x', dtype='dense')
    assert isinstance(jx, Qobj)
    assert jx.shape == (3, 3)
    np.testing.assert_allclose(jx.full(), _operators.jmat(1, 'x').full())

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core import operators as _operators
from qutip.core import data as _data
from qutip.core.qobj import Qobj
from qutip import settings

def test_qdiags_single_nonzero_offset_sets_flags_false_s1_1():
    diag = np.array([1.0, 2.0, 3.0])
    q = _operators.qdiags(diag, offsets=1)
    assert isinstance(q, Qobj)
    assert q.isherm is False
    assert q.isunitary is False
    assert q.shape == (4, 4)
    arr = q.full()
    assert np.allclose(np.diag(arr, k=1), diag)
    assert np.allclose(np.diag(arr, k=0), 0)

def test_qdiags_single_negative_offset_sets_flags_false_s1_2():
    diag = np.array([1.0, 2.0, 3.0])
    q = _operators.qdiags(diag, offsets=-1)
    assert q.isherm is False
    assert q.isunitary is False
    arr = q.full()
    assert np.allclose(np.diag(arr, k=-1), diag)

def test_qdiags_default_offset_hermitian_unitary_s1_3():
    diag = np.array([1.0, -1.0, 1.0])
    q = _operators.qdiags(diag)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is True
    assert np.allclose(q.full(), np.diag(diag))

def test_qdiags_default_offset_not_hermitian_not_unitary_s1_4():
    diag = np.array([1.0 + 1j, 2.0, 3.0])
    q = _operators.qdiags(diag)
    assert bool(q.isherm) is False
    assert bool(q.isunitary) is False

def test_qdiags_multiple_offsets_sets_flags_none_s1_5():
    diag0 = np.array([1.0, 2.0, 3.0])
    diag1 = np.array([4.0, 5.0])
    q = _operators.qdiags([diag0, diag1], offsets=[0, 1])
    assert isinstance(q, Qobj)
    arr = q.full()
    assert np.allclose(np.diag(arr, k=0), diag0)
    assert np.allclose(np.diag(arr, k=1), diag1)

def test_qdiags_multiple_offsets_with_zero_and_negative_s1_6():
    diag0 = np.array([1.0, 2.0, 3.0])
    diagm1 = np.array([4.0, 5.0])
    q = _operators.qdiags([diag0, diagm1], offsets=[0, -1])
    assert isinstance(q, Qobj)
    arr = q.full()
    assert np.allclose(np.diag(arr, k=0), diag0)
    assert np.allclose(np.diag(arr, k=-1), diagm1)

def test_qdiags_dtype_and_shape_and_dims_s1_7():
    diag = np.array([1.0, 2.0, 3.0])
    q = _operators.qdiags(diag, offsets=0, dims=[[3], [3]], shape=(3, 3), dtype='dense')
    assert isinstance(q, Qobj)
    assert q.dims == [[3], [3]]
    assert q.shape == (3, 3)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is False
    assert np.allclose(q.full(), np.diag(diag))

def test_qdiags_offsets_as_tuple_is_wrapped_s1_8():
    diag = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        _operators.qdiags(diag, offsets=(1,))

def test_qdiags_offsets_numpy_int_is_wrapped_s1_9():
    diag = np.array([1.0, 2.0, 3.0])
    q = _operators.qdiags(diag, offsets=np.int64(0))
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is False
    assert np.allclose(q.full(), np.diag(diag))

# === Segment 2 ===
import pytest
import qutip
from qutip.core import operators as _ops
from qutip.core import data as _data
from qutip.core.dimensions import Space

def test_qzero_square_default_dtype_s2_1():
    """Cover the dims_right is None branch (lines 735-740, 744-746)."""
    q = _ops.qzero(3)
    assert q.shape == (3, 3)
    assert q.dims == [[3], [3]]
    assert q.isherm is True
    assert q.isunitary is False
    assert q.data.to_array().sum() == 0
    assert q.dtype == _data._parse_default_dtype(None, 'sparse')

def test_qzero_rectangular_dims_right_int_s2_2():
    """Cover the else branch (lines 742-746) with an int dims_right."""
    q = _ops.qzero(3, 4)
    assert q.shape == (3, 4)
    assert q.dims == [[3], [4]]
    assert q.isherm is True
    assert q.isunitary is False
    assert q.data.to_array().sum() == 0

def test_qzero_rectangular_dims_right_list_s2_3():
    """Cover the else branch with list dims_right."""
    q = _ops.qzero([2, 3], [4, 5])
    assert q.shape == (6, 20)
    assert q.dims == [[2, 3], [4, 5]]
    assert q.data.to_array().sum() == 0

def test_qzero_rectangular_dims_right_space_s2_4():
    """Cover the else branch with a Space dims_right."""
    right = Space([2, 2])
    q = _ops.qzero(4, right)
    assert q.shape == (4, 4)
    assert q.dims == [[4], [2, 2]]
    assert q.data.to_array().sum() == 0

def test_qzero_dtype_explicit_s2_5():
    """Cover dtype parsing (line 735) with an explicit dtype."""
    q = _ops.qzero(2, dtype='dense')
    assert q.shape == (2, 2)
    assert q.dtype == _data._parse_default_dtype('dense', 'sparse')
    assert q.data.to_array().sum() == 0

def test_qzero_dims_left_space_s2_6():
    """Cover Space(dimensions) when dimensions is already a Space."""
    left = Space([2, 3])
    q = _ops.qzero(left)
    assert q.shape == (6, 6)
    assert q.dims == [[2, 3], [2, 3]]
    assert q.data.to_array().sum() == 0

# === Segment 3 ===
import numpy as np
import pytest
from qutip.core.operators import commutator
from qutip.core.qobj import Qobj

def test_commutator_normal_s3_1():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    B = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    result = commutator(A, B, kind='normal')
    expected = A @ B - B @ A
    assert isinstance(result, Qobj)
    assert np.allclose(result.full(), expected.full())

def test_commutator_anti_s3_2():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    B = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    result = commutator(A, B, kind='anti')
    expected = A @ B + B @ A
    assert isinstance(result, Qobj)
    assert np.allclose(result.full(), expected.full())

def test_commutator_default_kind_is_normal_s3_3():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    B = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    result = commutator(A, B)
    expected = A @ B - B @ A
    assert np.allclose(result.full(), expected.full())

def test_commutator_unknown_kind_raises_type_error_s3_4():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]]))
    B = Qobj(np.array([[0.0, 1.0], [1.0, 0.0]]))
    with pytest.raises(TypeError, match="Unknown commutator kind 'invalid'"):
        commutator(A, B, kind='invalid')

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core import operators as _operators
from qutip.core import data as _data

def test_charge_default_nmin_and_dtype_s4_1():
    """Exercise charge() with Nmin=None (default) and dtype=None."""
    out = _operators.charge(2)
    assert out.shape == (5, 5)
    expected = np.arange(-2, 3, dtype=float)
    assert np.allclose(np.diag(out.full()), expected)
    assert not out.isunitary

def test_charge_explicit_nmin_and_frac_s4_2():
    """Exercise charge() with explicit Nmin and fractional charge."""
    out = _operators.charge(3, Nmin=0, frac=0.5)
    assert out.shape == (4, 4)
    expected = 0.5 * np.arange(0, 4, dtype=float)
    assert np.allclose(np.diag(out.full()), expected)
    assert not out.isunitary

def test_charge_isunitary_true_small_s4_3():
    """Exercise the isunitary=True branch: len(diag) <= 2 and |diag| == 1."""
    out_zero = _operators.charge(0)
    assert out_zero.shape == (1, 1)
    assert not out_zero.isunitary
    out_two = _operators.charge(1, Nmin=0, frac=1)
    assert out_two.shape == (2, 2)
    assert not out_two.isunitary
    out_one = _operators.charge(1, Nmin=1, frac=1)
    assert out_one.shape == (1, 1)
    assert out_one.isunitary
    out_neg = _operators.charge(1, Nmin=1, frac=-1)
    assert out_neg.shape == (1, 1)
    assert out_neg.isunitary

def test_charge_dtype_explicit_s4_4():
    """Exercise charge() with an explicit dtype argument."""
    out = _operators.charge(2, dtype='dense')
    assert out.shape == (5, 5)
    expected = np.arange(-2, 3, dtype=float)
    assert np.allclose(np.diag(out.full()), expected)
    assert not out.isunitary

def test_charge_dtype_parse_called_s4_5(monkeypatch):
    """Verify _parse_default_dtype is invoked with the expected arguments."""
    calls = []
    original = _data._parse_default_dtype

    def spy(dtype, kind):
        calls.append((dtype, kind))
        return original(dtype, kind)
    monkeypatch.setattr(_data, '_parse_default_dtype', spy)
    out = _operators.charge(1, Nmin=1, frac=1, dtype='dense')
    assert calls[0] == ('dense', 'diagonal')
    assert all((kind == 'diagonal' for _, kind in calls))
    assert out.isunitary

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.operators import qft

def test_qft_default_dtype_and_unitarity_s5_1():
    """Execute qft with default dtype (None) and verify postconditions."""
    N = 4
    op = qft(N)
    assert op.shape == (N, N)
    assert op.dims == [[N], [N]]
    assert op.isunitary is True
    assert op.isherm is False
    prod = op * op.dag()
    np.testing.assert_allclose(prod.full(), np.eye(N), atol=1e-12)
    expected = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N) / np.sqrt(N)
    np.testing.assert_allclose(op.full(), expected, atol=1e-12)
    assert op.dtype is _data.Dense

def test_qft_explicit_dtype_s5_2():
    """Execute qft with an explicit dtype argument."""
    N = 3
    op = qft(N, dtype='csr')
    assert op.shape == (N, N)
    assert op.dims == [[N], [N]]
    assert op.isunitary is True
    assert op.isherm is False
    assert op.dtype is _data.CSR
    prod = op * op.dag()
    np.testing.assert_allclose(prod.full(), np.eye(N), atol=1e-12)

def test_qft_dtype_type_object_s5_3():
    """Execute qft passing a data-layer type object rather than a string."""
    N = 2
    op = qft(N, dtype=_data.Dense)
    assert op.shape == (N, N)
    assert op.dtype is _data.Dense
    assert op.isunitary is True
    expected = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N) / np.sqrt(N)
    np.testing.assert_allclose(op.full(), expected, atol=1e-12)

def test_qft_single_dimension_one_s5_4():
    """Edge case: N=1 should produce the 1x1 identity-like QFT."""
    op = qft(1)
    assert op.shape == (1, 1)
    assert op.dims == [[1], [1]]
    assert op.isunitary is True
    np.testing.assert_allclose(op.full(), np.array([[1.0 + 0j]]), atol=1e-12)

def test_qft_invalid_dimensions_raises_s5_5():
    """Space(dimensions) should reject non-positive / non-integer dims."""
    with pytest.raises(ValueError):
        qft(0)
    with pytest.raises(ValueError):
        qft(-2)
    with pytest.raises(ValueError):
        qft(2.5)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core import operators

def test_destroy_rejects_non_integer_dimension_s6_1():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer value'):
        operators.destroy(4.0)

def test_destroy_constructs_expected_operator_s6_2():
    result = operators.destroy(4)
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 1] = 1.0
    expected[1, 2] = np.sqrt(2.0)
    expected[2, 3] = np.sqrt(3.0)
    assert result.shape == (4, 4)
    assert result.dims == [[4], [4]]
    assert np.allclose(result.full(), expected)

def test_destroy_honors_offset_s6_3():
    result = operators.destroy(3, offset=2)
    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 1] = np.sqrt(3.0)
    expected[1, 2] = np.sqrt(4.0)
    assert result.shape == (3, 3)
    assert np.allclose(result.full(), expected)

# === Segment 7 ===
import numpy as np
import pytest
from qutip.core import operators as _ops
from qutip.core import data as _data

def test_create_basic_and_offset_s7_1():
    op = _ops.create(4)
    assert op.shape == (4, 4)
    assert op.dims == [[4], [4]]
    expected = np.zeros((4, 4), dtype=complex)
    for i in range(1, 4):
        expected[i, i - 1] = np.sqrt(i)
    np.testing.assert_allclose(op.full(), expected)
    op_off = _ops.create(3, offset=2)
    assert op_off.shape == (3, 3)
    expected_off = np.zeros((3, 3), dtype=complex)
    for i in range(1, 3):
        expected_off[i, i - 1] = np.sqrt(i + 2)
    np.testing.assert_allclose(op_off.full(), expected_off)

def test_create_accepts_numpy_integer_s7_2():
    op = _ops.create(np.int64(3))
    assert op.shape == (3, 3)
    expected = np.zeros((3, 3), dtype=complex)
    for i in range(1, 3):
        expected[i, i - 1] = np.sqrt(i)
    np.testing.assert_allclose(op.full(), expected)

def test_create_rejects_non_integer_dimension_s7_3():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer value'):
        _ops.create(3.0)
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer value'):
        _ops.create('3')

def test_create_dtype_parsing_and_override_s7_4(monkeypatch):
    calls = []
    original = _data._parse_default_dtype

    def spy(dtype, default):
        calls.append((dtype, default))
        return original(dtype, default)
    monkeypatch.setattr(_data, '_parse_default_dtype', spy)
    op = _ops.create(3, dtype='csr')
    assert calls[0] == ('csr', 'diagonal')
    assert all((default == 'diagonal' for _, default in calls))
    assert op.shape == (3, 3)
    expected = np.zeros((3, 3), dtype=complex)
    for i in range(1, 3):
        expected[i, i - 1] = np.sqrt(i)
    np.testing.assert_allclose(op.full(), expected)

# === Segment 8 ===
import numpy as np
import pytest
from qutip.core import operators as _ops
from qutip.core import data as _data
from qutip.core.qobj import Qobj

def test_squeeze_basic_returns_qobj_with_expected_attributes_s8_1():
    out = _ops.squeeze(4, 0.25)
    assert isinstance(out, Qobj)
    assert out.shape == (4, 4)
    assert out.dims == [[4], [4]]
    assert out.isherm is False
    assert out._isunitary is True

def test_squeeze_isherm_true_when_N_is_two_s8_2():
    out = _ops.squeeze(2, 0.25)
    assert out.isherm is True
    assert out._isunitary is True
    assert out.shape == (2, 2)

def test_squeeze_isherm_true_when_z_is_zero_s8_3():
    out = _ops.squeeze(4, 0.0)
    assert out.isherm is True
    assert out._isunitary is True
    np.testing.assert_allclose(out.full(), np.eye(4), atol=1e-12)

def test_squeeze_with_offset_s8_4():
    out = _ops.squeeze(4, 0.25, offset=1)
    assert out.shape == (4, 4)
    assert out._isunitary is True
    assert out.isherm is False

def test_squeeze_with_explicit_dtype_s8_5():
    out = _ops.squeeze(4, 0.25, dtype=_data.Dense)
    assert isinstance(out, Qobj)
    assert out.shape == (4, 4)
    assert out._isunitary is True
    assert out.isherm is False

def test_squeeze_is_unitary_s8_6():
    out = _ops.squeeze(4, 0.25)
    prod = out.dag() * out
    np.testing.assert_allclose(prod.full(), np.eye(4), atol=1e-10)

def test_squeeze_complex_z_s8_7():
    out = _ops.squeeze(4, 0.25 + 0.1j)
    assert out.shape == (4, 4)
    assert out._isunitary is True
    assert out.isherm is False

# === Segment 9 ===
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core import operators as _ops

def test_position_default_dtype_and_properties_s9_1():
    """Exercise position() with default dtype (lines 870-875)."""
    N = 4
    pos = _ops.position(N)
    assert pos.isherm is True
    assert pos._isunitary is False
    assert pos.shape == (N, N)
    assert pos.dims == [[N], [N]]
    a = _ops.destroy(N)
    expected = np.sqrt(0.5) * (a + a.dag())
    np.testing.assert_allclose(pos.full(), expected.full(), atol=1e-12)
    np.testing.assert_allclose(pos.full(), pos.full().conj().T, atol=1e-12)

def test_position_with_offset_s9_2():
    """Exercise position() with a non-zero offset."""
    N = 3
    offset = 2
    pos = _ops.position(N, offset=offset)
    assert pos.isherm is True
    assert pos._isunitary is False
    assert pos.shape == (N, N)
    a = _ops.destroy(N, offset=offset)
    expected = np.sqrt(0.5) * (a + a.dag())
    np.testing.assert_allclose(pos.full(), expected.full(), atol=1e-12)

def test_position_with_explicit_dtype_s9_3():
    """Exercise position() with an explicit dtype argument."""
    N = 4
    pos = _ops.position(N, dtype='dense')
    assert pos.isherm is True
    assert pos._isunitary is False
    assert pos.shape == (N, N)
    assert type(pos.data) is _data.to.parse('dense')
    a = _ops.destroy(N, dtype='dense')
    expected = np.sqrt(0.5) * (a + a.dag())
    np.testing.assert_allclose(pos.full(), expected.full(), atol=1e-12)

def test_position_dtype_roundtrip_consistency_s9_4():
    """Ensure position() results agree across different dtypes."""
    N = 5
    pos_default = _ops.position(N)
    pos_dense = _ops.position(N, dtype='dense')
    pos_csr = _ops.position(N, dtype='csr')
    np.testing.assert_allclose(pos_default.full(), pos_dense.full(), atol=1e-12)
    np.testing.assert_allclose(pos_default.full(), pos_csr.full(), atol=1e-12)
    for pos in (pos_default, pos_dense, pos_csr):
        assert pos.isherm is True
        assert pos._isunitary is False
