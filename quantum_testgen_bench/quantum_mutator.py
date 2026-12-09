"""Classical + Quantum-Specific AST Mutation Testing Engine (Windows/Linux Safe, Zero In-Place Package Edits).

Grounded in:
  - QMutPy & Muskit: quantum gate replacement, phase/angle perturbation, qubit-index swap.
  - Quantum Circuit Mutants (EMSE 2025 / ASE 2025): quantum-specific operator selection & equivalent-mutant risk tagging.
  - Killing Surviving Mutants (ISSTA 2026 Distinguished Paper): mutation score as proxy for real fault detection.

Key safety guarantee:
  NEVER mutates files inside `.venv` or the original repository!
  Instead, evaluates each mutant by writing a mutated module copy into an isolated temporary package overlay
  (loaded via a lightweight sys.meta_path import hook inside the subprocess), guaranteeing 100% isolation and zero pollution.
"""
from __future__ import annotations

import ast
import copy
import json
import os
import random
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Quantum Gate & Operator Mutation Maps
# ---------------------------------------------------------------------------

QUANTUM_GATE_SWAPS = {
    # Qiskit / Cirq / PennyLane gate method or class names
    "rx": "ry",
    "ry": "rz",
    "rz": "rx",
    "RXGate": "RYGate",
    "RYGate": "RZGate",
    "RZGate": "RXGate",
    "h": "x",
    "HGate": "XGate",
    "x": "z",
    "y": "x",
    "z": "x",
    "XGate": "ZGate",
    "YGate": "XGate",
    "ZGate": "XGate",
    "cx": "cz",
    "cy": "cx",
    "cz": "cx",
    "CXGate": "CZGate",
    "CZGate": "CXGate",
    "s": "t",
    "t": "s",
    "sdg": "tdg",
    "tdg": "sdg",
    "SGate": "TGate",
    "TGate": "SGate",
    "sx": "x",
    "SXGate": "XGate",
    # QuTiP operator generators
    "sigmax": "sigmay",
    "sigmay": "sigmaz",
    "sigmaz": "sigmax",
    "create": "destroy",
    "destroy": "create",
    "sigmap": "sigmam",
    "sigmam": "sigmap",
    # PennyLane gate classes
    "RX": "RY",
    "RY": "RZ",
    "RZ": "RX",
    "Hadamard": "PauliX",
    "PauliX": "PauliZ",
    "PauliY": "PauliX",
    "PauliZ": "PauliX",
    "CNOT": "CZ",
    "CZ": "CNOT",
    "CRX": "CRY",
    "CRY": "CRZ",
    "CRZ": "CRX",
    # Cirq gate classes
    "XPowGate": "YPowGate",
    "YPowGate": "ZPowGate",
    "ZPowGate": "XPowGate",
    "HPowGate": "XPowGate",
    "CXPowGate": "CZPowGate",
    "CZPowGate": "CXPowGate",
    "rx_gate": "ry_gate",
}

QUANTUM_ADJOINT_METHODS = {"dag", "conj", "conjugate", "adjoint", "inverse", "trans"}
ASYMMETRIC_TWO_QUBIT_CALLS = {"cx", "cy", "cnot"}
ASYMMETRIC_PARAM_TWO_QUBIT_CALLS = {"crx", "cry", "crz", "cp", "cu", "rxx"}
_NON_GATE_CREATE_OWNERS = {"_data", "data", "Data"}

CLASSICAL_BINOP_SWAPS = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
}

CLASSICAL_CMP_SWAPS = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}

CLASSICAL_BOOL_SWAPS = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}


@dataclass
class MutantSpec:
    mutant_id: str
    family: str          # "QUANTUM" or "CLASSICAL"
    operator: str        # e.g., QTM_CONJ_DAG_DROP, QTM_GATE_SWAP, QTM_PHASE_SIGN_FLIP, CLS_AOR, ...
    lineno: int
    description: str
    equiv_risk: str      # "LOW" or "GLOBAL_PHASE_RISK"
    mutated_source: str


def _clone_and_apply(tree: ast.AST, path: list[tuple[str, int | None]], transform_fn) -> str | None:
    """Deep-copy AST, navigate to target node by structural path, apply mutation, and unparse."""
    new_tree = copy.deepcopy(tree)
    parent = None
    last_attr = None
    last_idx = None
    cur: Any = new_tree
    for attr, idx in path:
        parent = cur
        last_attr = attr
        last_idx = idx
        val = getattr(cur, attr)
        cur = val[idx] if idx is not None else val

    replacement = transform_fn(cur)
    if replacement is None:
        return None
    if last_idx is not None:
        getattr(parent, last_attr)[last_idx] = replacement
    else:
        setattr(parent, last_attr, replacement)
    ast.fix_missing_locations(new_tree)
    try:
        src = ast.unparse(new_tree)
        ast.parse(src)
        return src
    except Exception:
        return None


def _walk_with_paths(node: ast.AST, path: list[tuple[str, int | None]]):
    yield node, path
    for field_name, value in ast.iter_fields(node):
        if isinstance(value, ast.AST):
            yield from _walk_with_paths(value, path + [(field_name, None)])
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                if isinstance(item, ast.AST):
                    yield from _walk_with_paths(item, path + [(field_name, idx)])


# Strictly verified APIs where a complex literal (`1j`) is inspected ONLY for dtype/shape (never its sign/value).
# Explicitly EXCLUDES data-carrying calls like `asarray(1j)`, `array(1j)`, `full_like(x, 1j)`, and `cast_like(1j, x)` (arg 0)!
_PURE_DTYPE_INSPECTION_CALLS = {
    "result_type", "promote_types", "can_cast", "common_type",
    "dtype", "type", "isinstance", "iscomplexobj",
    "zeros_like", "ones_like", "empty_like",
}
_HERMITIAN_PT_NAMES = {"rho_pt", "dm_pt", "pt_rho", "rho_partial_transpose"}


def _build_parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return ""


def _is_verified_dtype_only_complex_context(node: ast.Constant, parents: dict[int, ast.AST]) -> bool:
    """Return True ONLY when flipping `1j -> -1j` is provably equivalent by verified API contract & argument position.

    - `cast_like(value, like)`: ONLY when `node` is arg index 1 (`like`) or keyword `like=...` (never arg 0 `value`!).
    - `_PURE_DTYPE_INSPECTION_CALLS`: APIs that inspect dtype/shape only (`result_type`, `zeros_like`, `isinstance`, ...).
    Does NOT exclude `asarray(1j)`, `array(1j)`, `full_like(...)`, or small imaginary literals (tagged for review instead).
    """
    val = node.value
    if not isinstance(val, complex) or val.imag == 0:
        return True
    par = parents.get(id(node))
    if par is None:
        return False
    # Case A: keyword argument, e.g. `cast_like(x, like=1j)` or `dtype=1j`
    if isinstance(par, ast.keyword):
        call = parents.get(id(par))
        if isinstance(call, ast.Call):
            cname = _call_name(call)
            if cname == "cast_like" and par.arg == "like":
                return True
            if cname in _PURE_DTYPE_INSPECTION_CALLS:
                return True
        return False
    # Case B: positional argument
    if isinstance(par, ast.Call):
        cname = _call_name(par)
        if cname == "cast_like":
            return len(par.args) >= 2 and par.args[1] is node
        if cname in _PURE_DTYPE_INSPECTION_CALLS:
            return True
    return False


def _is_hermitian_contract_review_context(node: ast.Call, parents: dict[int, ast.AST]) -> bool:
    """Return True if dropping `.dag()/.adjoint()/.conj()` MAY be equivalent under a Hermitian input contract.

    IMPORTANT: Never silently drops the mutant (since non-Hermitian inputs distinguish `(x + x.dag())/2` from `(x + x)/2`!).
    Instead tags `equiv_risk = "HERMITIAN_CONTRACT_REVIEW"` for transparent post-hoc review.
    """
    if not isinstance(node.func, ast.Attribute):
        return False
    try:
        base_src = ast.unparse(node.func.value)
    except Exception:
        return False
    par = parents.get(id(node))
    if par is None:
        return False
    if isinstance(par, ast.BinOp) and isinstance(par.op, ast.Add):
        other = par.right if par.left is node else par.left
        try:
            if ast.unparse(other) == base_src:
                return True
        except Exception:
            pass
    if isinstance(par, ast.Call) and _call_name(par) == "add" and len(par.args) == 2:
        other = par.args[1] if par.args[0] is node else par.args[0]
        try:
            if ast.unparse(other) == base_src:
                return True
        except Exception:
            pass
    if isinstance(par, ast.BinOp) and isinstance(par.op, (ast.Mult, ast.MatMult)):
        other = par.right if par.left is node else par.left
        try:
            if ast.unparse(other) == base_src and base_src in _HERMITIAN_PT_NAMES:
                return True
        except Exception:
            pass
    return False


def generate_mutants(
    target_module_path: Path | str,
    max_quantum: int = 15,
    max_classical: int = 15,
    seed: int = 42,
    covered_lines: set[int] | None = None,
) -> list[MutantSpec]:
    """Deterministically generate Classical + Quantum AST mutants for a Python module."""
    src = Path(target_module_path).read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(src)
    parents = _build_parent_map(tree)

    q_mutants: list[MutantSpec] = []
    c_mutants: list[MutantSpec] = []

    for node, path in _walk_with_paths(tree, []):
        if not path:
            continue
        lineno = getattr(node, "lineno", 0)
        if covered_lines is not None and lineno not in covered_lines:
            continue

        # --- QUANTUM MUTATORS ---
        # 1. QTM_CONJ_DAG_DROP: obj.dag() / obj.conj() / obj.adjoint() / obj.inverse() -> obj
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in QUANTUM_ADJOINT_METHODS
            and len(node.args) == 0
            and len(node.keywords) == 0
        ):
            op_name = node.func.attr
            mut = _clone_and_apply(tree, path, lambda n: n.func.value)
            if mut:
                risk = "HERMITIAN_CONTRACT_REVIEW" if _is_hermitian_contract_review_context(node, parents) else "LOW"
                q_mutants.append(MutantSpec(
                    mutant_id="",
                    family="QUANTUM",
                    operator="QTM_CONJ_DAG_DROP",
                    lineno=lineno,
                    description=f"Drop .{op_name}() call at line {lineno}",
                    equiv_risk=risk,
                    mutated_source=mut,
                ))

        # 2. QTM_CONJ_FUNC_DROP: np.conj(x) / np.conjugate(x) -> x
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("conj", "conjugate")
            and len(node.args) == 1
        ):
            mut = _clone_and_apply(tree, path, lambda n: n.args[0])
            if mut:
                q_mutants.append(MutantSpec(
                    mutant_id="",
                    family="QUANTUM",
                    operator="QTM_CONJ_DAG_DROP",
                    lineno=lineno,
                    description=f"Drop np.{node.func.attr}(x) at line {lineno}",
                    equiv_risk="LOW",
                    mutated_source=mut,
                ))

        # 3. QTM_GATE_SWAP: swap quantum gate method/function name (rx->ry, sigmax->sigmay, cx->cz, ...)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in QUANTUM_GATE_SWAPS:
                old_g = node.func.attr
                owner_name = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                # Skip QuTiP v5 `_data.create(...)` matrix-factory calls (not bosonic `qutip.create(N)`)
                if old_g in ("create", "destroy") and owner_name in _NON_GATE_CREATE_OWNERS:
                    pass
                else:
                    new_g = QUANTUM_GATE_SWAPS[old_g]
                    def _swap_attr(n, ng=new_g):
                        n.func.attr = ng
                        return n
                    mut = _clone_and_apply(tree, path, _swap_attr)
                    if mut:
                        q_mutants.append(MutantSpec(
                            mutant_id="",
                            family="QUANTUM",
                            operator="QTM_GATE_SWAP",
                            lineno=lineno,
                            description=f"Swap quantum gate .{old_g}() -> .{new_g}() at line {lineno}",
                            equiv_risk="LOW",
                            mutated_source=mut,
                        ))
            elif isinstance(node.func, ast.Name) and node.func.id in QUANTUM_GATE_SWAPS:
                old_g = node.func.id
                new_g = QUANTUM_GATE_SWAPS[old_g]
                def _swap_name(n, ng=new_g):
                    n.func.id = ng
                    return n
                mut = _clone_and_apply(tree, path, _swap_name)
                if mut:
                    q_mutants.append(MutantSpec(
                        mutant_id="",
                        family="QUANTUM",
                        operator="QTM_GATE_SWAP",
                        lineno=lineno,
                        description=f"Swap quantum gate {old_g}() -> {new_g}() at line {lineno}",
                        equiv_risk="LOW",
                        mutated_source=mut,
                    ))

        # 4. QTM_QUBIT_ARG_SWAP: swap control/target qubit args on asymmetric 2-qubit gates
        #    Unparameterized (`cx(q0, q1)`): swap args[0] <-> args[1].
        #    Parameterized (`crx(theta, q0, q1)`): swap args[1] <-> args[2] (keep angle at args[0]!).
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            gname = node.func.attr
            if gname in ASYMMETRIC_TWO_QUBIT_CALLS and len(node.args) >= 2:
                def _swap_qargs01(n):
                    n.args[0], n.args[1] = n.args[1], n.args[0]
                    return n
                mut = _clone_and_apply(tree, path, _swap_qargs01)
                if mut:
                    q_mutants.append(MutantSpec(
                        mutant_id="",
                        family="QUANTUM",
                        operator="QTM_QUBIT_ARG_SWAP",
                        lineno=lineno,
                        description=f"Swap qubit args (0<->1) in .{gname}(q0, q1) at line {lineno}",
                        equiv_risk="LOW",
                        mutated_source=mut,
                    ))
            elif gname in ASYMMETRIC_PARAM_TWO_QUBIT_CALLS and len(node.args) >= 3:
                def _swap_qargs12(n):
                    n.args[1], n.args[2] = n.args[2], n.args[1]
                    return n
                mut = _clone_and_apply(tree, path, _swap_qargs12)
                if mut:
                    q_mutants.append(MutantSpec(
                        mutant_id="",
                        family="QUANTUM",
                        operator="QTM_QUBIT_ARG_SWAP",
                        lineno=lineno,
                        description=f"Swap qubit args (1<->2) in .{gname}(angle, q0, q1) at line {lineno}",
                        equiv_risk="LOW",
                        mutated_source=mut,
                    ))

        # 5. QTM_PHASE_SIGN_FLIP: imaginary literal 1j -> -1j or complex constant conjugate
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, complex)
            and node.value.imag != 0
            and not _is_verified_dtype_only_complex_context(node, parents)
        ):
            old_c = node.value
            new_c = old_c.conjugate()
            def _flip_imag(n, nc=new_c):
                n.value = nc
                return n
            mut = _clone_and_apply(tree, path, _flip_imag)
            if mut:
                p_risk = "SUB_EPSILON_REVIEW" if abs(old_c.imag) < 1e-12 else "GLOBAL_PHASE_RISK"
                q_mutants.append(MutantSpec(
                    mutant_id="",
                    family="QUANTUM",
                    operator="QTM_PHASE_SIGN_FLIP",
                    lineno=lineno,
                    description=f"Conjugate complex constant {old_c} -> {new_c} at line {lineno}",
                    equiv_risk=p_risk,
                    mutated_source=mut,
                ))

        # --- CLASSICAL MUTATORS ---
        # 6. CLS_AOR: arithmetic operator flip
        if isinstance(node, ast.BinOp) and type(node.op) in CLASSICAL_BINOP_SWAPS:
            old_op = type(node.op).__name__
            new_op_cls = CLASSICAL_BINOP_SWAPS[type(node.op)]
            def _flip_binop(n, cls=new_op_cls):
                n.op = cls()
                return n
            mut = _clone_and_apply(tree, path, _flip_binop)
            if mut:
                c_mutants.append(MutantSpec(
                    mutant_id="",
                    family="CLASSICAL",
                    operator="CLS_AOR",
                    lineno=lineno,
                    description=f"Arithmetic op {old_op} -> {new_op_cls.__name__} at line {lineno}",
                    equiv_risk="LOW",
                    mutated_source=mut,
                ))

        # 7. CLS_ROR: relational operator flip
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CLASSICAL_CMP_SWAPS:
            old_op = type(node.ops[0]).__name__
            new_op_cls = CLASSICAL_CMP_SWAPS[type(node.ops[0])]
            def _flip_cmp(n, cls=new_op_cls):
                n.ops = [cls()]
                return n
            mut = _clone_and_apply(tree, path, _flip_cmp)
            if mut:
                c_mutants.append(MutantSpec(
                    mutant_id="",
                    family="CLASSICAL",
                    operator="CLS_ROR",
                    lineno=lineno,
                    description=f"Compare op {old_op} -> {new_op_cls.__name__} at line {lineno}",
                    equiv_risk="LOW",
                    mutated_source=mut,
                ))

        # 8. CLS_LCR: boolean op flip
        if isinstance(node, ast.BoolOp) and type(node.op) in CLASSICAL_BOOL_SWAPS:
            old_op = type(node.op).__name__
            new_op_cls = CLASSICAL_BOOL_SWAPS[type(node.op)]
            def _flip_bool(n, cls=new_op_cls):
                n.op = cls()
                return n
            mut = _clone_and_apply(tree, path, _flip_bool)
            if mut:
                c_mutants.append(MutantSpec(
                    mutant_id="",
                    family="CLASSICAL",
                    operator="CLS_LCR",
                    lineno=lineno,
                    description=f"Bool op {old_op} -> {new_op_cls.__name__} at line {lineno}",
                    equiv_risk="LOW",
                    mutated_source=mut,
                ))

        # 9. CLS_SIGN: unary minus removal
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            mut = _clone_and_apply(tree, path, lambda n: n.operand)
            if mut:
                c_mutants.append(MutantSpec(
                    mutant_id="",
                    family="CLASSICAL",
                    operator="CLS_SIGN",
                    lineno=lineno,
                    description=f"Drop unary negation at line {lineno}",
                    equiv_risk="LOW",
                    mutated_source=mut,
                ))

    # Deterministic sampling with fixed seed
    rng = random.Random(seed)
    q_mutants.sort(key=lambda m: (m.lineno, m.operator, m.description))
    c_mutants.sort(key=lambda m: (m.lineno, m.operator, m.description))
    if len(q_mutants) > max_quantum:
        q_mutants = rng.sample(q_mutants, max_quantum)
    if len(c_mutants) > max_classical:
        c_mutants = rng.sample(c_mutants, max_classical)

    selected = sorted(q_mutants, key=lambda m: (m.lineno, m.operator)) + sorted(c_mutants, key=lambda m: (m.lineno, m.operator))
    for i, m in enumerate(selected, 1):
        m.mutant_id = f"M{i:03d}_{m.operator}_L{m.lineno}"
    return selected


# ---------------------------------------------------------------------------
# Isolated Mutant Runner (Import Hook Overlay — Zero Disk Mutation of .venv!)
# ---------------------------------------------------------------------------

MUTANT_WORKER_SCRIPT = r'''
import importlib.abc, importlib.machinery, importlib.util, json, sys

cfg = json.loads(sys.argv[1])
target_module = cfg["module_import"]
mutated_file = cfg["mutated_file"]
test_file = cfg["test_file"]
extra_sys_path = cfg.get("extra_sys_path", [])

for p in reversed(extra_sys_path):
    if p and p not in sys.path:
        sys.path.insert(0, p)

class _MutantOverlayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == target_module:
            loader = importlib.machinery.SourceFileLoader(fullname, mutated_file)
            return importlib.util.spec_from_file_location(fullname, mutated_file, loader=loader)
        return None

sys.meta_path.insert(0, _MutantOverlayFinder())
# Evict target (and its parent package if stdlib like json/fnmatch was pre-imported by worker startup)
_top_pkg = target_module.split(".")[0]
for _k in list(sys.modules.keys()):
    if _k == target_module or _k.startswith(target_module + ".") or (_top_pkg in ("json", "fnmatch") and (_k == _top_pkg or _k.startswith(_top_pkg + "."))):
        sys.modules.pop(_k, None)

import pytest
rc = int(pytest.main(["-q", "--tb=no", "-x", "-o", "addopts=", test_file]))
sys.exit(rc)
'''


def evaluate_mutation_score(
    test_code: str,
    target_module_path: Path | str,
    module_import: str,
    target_python: Path | str,
    mutants: list[MutantSpec],
    extra_sys_path: list[str] | None = None,
    timeout_sec: int = 45,
) -> dict[str, Any]:
    """Run a passing test suite against each isolated mutant via import-hook overlay."""
    killed_total = 0
    killed_q = 0
    killed_c = 0
    tot_q = sum(1 for m in mutants if m.family == "QUANTUM")
    tot_c = sum(1 for m in mutants if m.family == "CLASSICAL")
    details = []

    with tempfile.TemporaryDirectory(prefix="qmut_") as tmp:
        tmp_dir = Path(tmp)
        test_file = tmp_dir / "test_mut_target.py"
        worker_file = tmp_dir / "_mut_worker.py"
        test_file.write_text(test_code, encoding="utf-8")
        worker_file.write_text(MUTANT_WORKER_SCRIPT, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTEST_ADDOPTS"] = ""

        OS_TRANSIENT_CRASH_RCS = {3221226091, -1073741205, 3221225781, -1073741515, 3221225477, -1073741819}

        def _eval_one(m: MutantSpec) -> dict[str, Any]:
            mut_file = tmp_dir / f"{m.mutant_id}.py"
            mut_file.write_text(m.mutated_source, encoding="utf-8")
            cfg = {
                "module_import": module_import,
                "mutated_file": str(mut_file),
                "test_file": str(test_file),
                "extra_sys_path": extra_sys_path or [],
            }
            try:
                proc = None
                for _attempt in range(2):
                    proc = subprocess.run(
                        [str(target_python), str(worker_file), json.dumps(cfg)],
                        cwd=str(tmp_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                    )
                    if proc.returncode in OS_TRANSIENT_CRASH_RCS and _attempt == 0:
                        import time as _t
                        _t.sleep(0.4)
                        continue
                    break
                killed = (proc.returncode != 0)
                status = "KILLED" if killed else "SURVIVED"
            except subprocess.TimeoutExpired:
                killed = True
                status = "KILLED_TIMEOUT"

            return {
                "mutant_id": m.mutant_id,
                "family": m.family,
                "operator": m.operator,
                "lineno": m.lineno,
                "equiv_risk": m.equiv_risk,
                "status": status,
                "killed": killed,
                "description": m.description,
            }

        with ThreadPoolExecutor(max_workers=min(2, max(len(mutants), 1))) as pool:
            results = list(pool.map(_eval_one, mutants))

        for r in results:
            if r["killed"]:
                killed_total += 1
                if r["family"] == "QUANTUM":
                    killed_q += 1
                else:
                    killed_c += 1
            r_clean = {k: v for k, v in r.items() if k != "killed"}
            details.append(r_clean)

    tot = len(mutants)
    return {
        "total_mutants": tot,
        "killed_total": killed_total,
        "mutation_score_pct": round(100.0 * killed_total / tot, 2) if tot else 0.0,
        "quantum_mutants": tot_q,
        "quantum_killed": killed_q,
        "quantum_mutation_score_pct": round(100.0 * killed_q / tot_q, 2) if tot_q else 0.0,
        "classical_mutants": tot_c,
        "classical_killed": killed_c,
        "classical_mutation_score_pct": round(100.0 * killed_c / tot_c, 2) if tot_c else 0.0,
        "details": details,
    }


if __name__ == "__main__":
    print("Quantum AST Mutator loaded successfully.")
