"""Optional development prompt driven only by source, coverage and installed backends."""
import ast
import subprocess


def backend_hint(source, covered, python, *, joint_gradient=False):
    gaps = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.If):
            continue
        if all(stmt.lineno in covered for stmt in node.body):
            continue
        for part in ast.walk(node.test):
            if isinstance(part, ast.Constant) and part.value in ("jax", "torch", "autograd"):
                gaps.add(part.value)
    available = []
    for name in sorted(gaps):
        try:
            check = subprocess.run([str(python), "-I", "-c", "import " + name],
                                   capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if check.returncode == 0:
            available.append(name)
    if not available:
        return ""
    extra = ""
    if joint_gradient and "batch" in source.lower() and any(
        name in source.lower() for name in ("grad", "vjp")
    ):
        extra = (" Test differentiation and batching together through a public API. "
                 "Where valid, use distinct complex inputs with nonzero imaginary parts "
                 "and a real parameter preserving all input constraints. Compare the "
                 "batched directional derivative to central differences of an independent "
                 "scalar reference at a smooth interior point.")
    return ("Exercise uncovered backend dispatch through public APIs using "
            + ", ".join(available) + ". Where supported, compare unbatched, left-, right- "
            "and jointly batched inputs against independent scalar references. Check shapes "
            "and smooth interior gradients against analytic values or central differences. "
            "Respect dtype tolerances. Avoid global configuration changes." + extra)
