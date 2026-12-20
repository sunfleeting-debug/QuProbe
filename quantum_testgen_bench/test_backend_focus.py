from backend_focus import backend_hint
from unittest.mock import patch

SRC = "if interface == 'jax':\n    dispatch()"


def test_joint_gradient_opt_in():
    src = SRC + "\ncompute_grad(batch)"
    with patch("backend_focus.subprocess.run") as run:
        run.return_value.returncode = 0
        assert "directional" not in backend_hint(src, set(), "python")
        assert "directional" in backend_hint(src, set(), "python", joint_gradient=True)
        assert "directional" not in backend_hint(SRC, set(), "python", joint_gradient=True)


def test_covered_or_unrelated():
    with patch("backend_focus.subprocess.run") as run:
        assert not backend_hint(SRC, {2}, "python")
        assert not backend_hint("if flag: f()", set(), "python")
        run.assert_not_called()


def test_backend_availability():
    with patch("backend_focus.subprocess.run") as run:
        run.return_value.returncode = 1
        assert not backend_hint(SRC, set(), "python")
        run.return_value.returncode = 0
        assert "jax" in backend_hint(SRC, set(), "python")
