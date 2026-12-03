"""Deterministic Benchmark Builder for Phase 2 (Quantum Modules Track M, Classical Control Track C, Real Bugs Track B).

Grounded in:
  - CoverUp (FSE 2025) & TestWeaver (ICSE 2026): multi-branch Python modules suitable for line+branch coverage.
  - TestGenEval (ICLR 2025): objective automated filtering + fixed-seed stratified sampling (zero cherry-picking).
  - QTestBench & Quantum Circuit Mutants (EMSE 2025): explicit quantum-domain characterization tags.

Outputs in `quantum_testgen_bench/`:
  - track_m_all_scanned_audit.csv        (full audit log of every scanned Qiskit/QuTiP module with exclusion code)
  - track_m_quantum_modules_60.csv       (60 mechanically selected real quantum modules: 30 Qiskit + 30 QuTiP, seed=42)
  - track_c_classical_control_30.csv     (30 LOC- & branch-matched pure-Python stdlib control modules, seed=42)
  - track_b_real_bugs_unified.csv        (unified real historical bug catalog: 28 local verified + 14 T1 + 106 T2)
  - benchmark_manifest_hashes.json       (complete summary stats + SHA256 reproducibility hashes)
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"c:\Users\Lenovo\Documents\ChatGPT\QuantumPaperWriting")
BENCH_DIR = ROOT / "quantum_testgen_bench"
BENCH_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
MIN_EXEC_LOC = 40
MAX_EXEC_LOC = 500
MIN_BRANCHES = 5
PER_FRAMEWORK_QUOTA = 30
CLASSICAL_CONTROL_QUOTA = 30

# Objective non-core path exclusions (same spirit as CoverUp / TestGenEval / KQFuzz)
EXCLUDED_PATH_RE = re.compile(
    r"(^|/)(tests?|testing|docs?|examples?|benchmarks?|visualization|visualisation|plotting|plots|draw|"
    r"providers?|qpy|cli|legacy|deprecated|extensions|benchmarks|_cython|cy|ui|gui|notebook|ipynb)/"
    r"|(^|/)(__init__|__main__|setup|conftest|_?version|conf|bloch|cli|about|cite|ipynbtools)\.py$",
    re.IGNORECASE,
)

# Classical stdlib exclusions (OS/network/GUI/IO/concurrency/packaging/test modules unsuitable for pure unit testing)
STDLIB_EXCLUDED_RE = re.compile(
    r"(^|/)(test|tests|idlelib|tkinter|turtledemo|ensurepip|venv|distutils|multiprocessing|asyncio|concurrent|"
    r"ctypes|curses|dbm|email/test|http|xmlrpc|wsgiref|sqlite3|unittest|pydoc_data|encodings|lib2to3|site-packages|"
    r"__pycache__|plat-|_pyrepl|importlib|logging|pdb|bdb|trace|profile|cProfile|timeit|subprocess|socket|ssl|"
    r"ftplib|poplib|imaplib|smtplib|telnetlib|socketserver|webbrowser|antigravity|this|turtle|tty|pty|fcntl|"
    r"termios|signal|mmap|faulthandler|tracemalloc|gc|sysconfig|platform|getpass|shutil|tempfile|os|ntpath|"
    r"posixpath|genericpath|pathlib|glob|zipfile|tarfile|gzip|bz2|lzma|shelve|pickle|pickletools|compileall|"
    r"py_compile|modulefinder|runpy|code|codeop|rlcompleter|cmd|sched|threading|queue|selectors|select|"
    r"zoneinfo|locale|gettext|warnings|inspect|dis|symtable|tabnanny|tokenize|ast|doctest|argparse|optparse|"
    r"getopt|fileinput|filecmp|linecache|netrc|mailbox|mimetypes|plistlib|wave|sunau|aifc|audioop|chunk|colorsys_bad)",
    re.IGNORECASE,
)

# Quantum-domain AST/source characterization detectors (6 distinct quantum characteristics)
QUANTUM_PATTERNS = {
    "complex_math": re.compile(r"\b(complex|complex128|complex64|np\.conj|\.conj\(|np\.angle|np\.imag|np\.real|1j|cmath)\b"),
    "quantum_objects": re.compile(r"\b(QuantumCircuit|Qobj|Statevector|DensityMatrix|Operator|Pauli|SparsePauliOp|DAGCircuit|QuantumRegister|Gate|Instruction|QobjEvo|SuperOp|Choi|Kraus|PTM|Chi|Clifford|StabilizerState)\b"),
    "linear_algebra_tensors": re.compile(r"\b(np\.linalg|scipy\.linalg|kron|tensor|einsum|expm|eigh|eigvals|svd|\.dag\(|dagger|adjoint|hermitian|matmul|partial_trace|ptrace)\b"),
    "phase_or_unitary_semantics": re.compile(r"\b(global_phase|is_unitary|isherm|isbra|isket|isoper|issuper|unitary|fidelity|purity|entropy|trace|\.tr\(|norm|allclose|equiv|phase)\b"),
    "stochastic_sampling": re.compile(r"\b(shots|sample_counts|measure|probabilities|rng|default_rng|mcsolve|stochastic|expect|variance)\b"),
    "transpiler_or_qec": re.compile(r"\b(TransformationPass|AnalysisPass|PassManager|Layout|CouplingMap|BasisTranslator|decompose|transpile|synth|clifford|stabilizer|pauli|commut)\b"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_python_module(py_file: Path) -> dict | None:
    """Parse a Python module via AST to compute objective size, branch count, and quantum profile."""
    try:
        src = py_file.read_text(encoding="utf-8", errors="strict")
        tree = ast.parse(src)
    except Exception:
        return None

    # Executable statements count (excluding docstrings / pure import statements)
    exec_lines = set()
    n_funcs = 0
    n_classes = 0
    n_branches = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            n_funcs += 1
        elif isinstance(node, ast.ClassDef):
            n_classes += 1
        elif isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.Match)):
            n_branches += 1
            if isinstance(node, ast.If) and node.orelse:
                n_branches += 1
            elif isinstance(node, ast.Try):
                n_branches += len(node.handlers)
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue  # skip docstring
            if hasattr(node, "lineno"):
                exec_lines.add(node.lineno)

    q_tags = []
    for dim, pat in QUANTUM_PATTERNS.items():
        if pat.search(src):
            q_tags.append(dim)

    return {
        "total_lines": len(src.splitlines()),
        "exec_loc": len(exec_lines),
        "num_funcs": n_funcs,
        "num_classes": n_classes,
        "num_branches": n_branches,
        "quantum_dims": q_tags,
        "quantum_dim_count": len(q_tags),
        "file_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest()[:16],
    }


def scan_quantum_package(pkg_name: str, pkg_version: str, venv_name: str, pkg_root: Path, allowed_top_subpkgs: set[str]):
    audit_rows = []
    eligible = []

    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root).as_posix()
        parts = rel.split("/")
        top_subpkg = parts[0] if len(parts) > 1 else "_root"
        mod_path = f"{pkg_name}.{rel[:-3].replace('/', '.')}"

        status = "ELIGIBLE"
        code = "PASS"
        reason = "通过客观路径、规模、分支与量子语义门槛"

        stats = analyze_python_module(py_file)
        if stats is None:
            status, code, reason = "EXCLUDED", "EX_M0_PARSE_FAIL", "AST 解析或编码读取失败"
            stats = {"total_lines": 0, "exec_loc": 0, "num_funcs": 0, "num_classes": 0, "num_branches": 0, "quantum_dims": [], "quantum_dim_count": 0, "file_sha256": ""}
        elif top_subpkg not in allowed_top_subpkgs:
            status, code, reason = "EXCLUDED", "EX_M1A_OUTSIDE_CORE_SUBPKG", f"非核心计算子包（{top_subpkg}）"
        elif EXCLUDED_PATH_RE.search(rel):
            status, code, reason = "EXCLUDED", "EX_M1B_NON_CORE_OR_TRIVIAL_PATH", "测试/可视化/I-O/初始化或辅助路径"
        elif stats["exec_loc"] < MIN_EXEC_LOC or stats["exec_loc"] > MAX_EXEC_LOC:
            status, code, reason = "EXCLUDED", "EX_M2A_LOC_OUT_OF_RANGE", f"可执行行数不在 [{MIN_EXEC_LOC}, {MAX_EXEC_LOC}] 区间（实测 {stats['exec_loc']}）"
        elif stats["num_branches"] < MIN_BRANCHES or (stats["num_funcs"] + stats["num_classes"]) == 0:
            status, code, reason = "EXCLUDED", "EX_M2B_LOW_BRANCH_COMPLEXITY", f"分支数不足（{stats['num_branches']} < {MIN_BRANCHES}）或无函数/类定义"
        elif stats["quantum_dim_count"] < 2:
            status, code, reason = "EXCLUDED", "EX_M3_LOW_QUANTUM_SIGNAL", f"量子计算特征维度不足（命中 {stats['quantum_dim_count']} < 2：{stats['quantum_dims']}）"

        rec = {
            "framework": pkg_name,
            "version": pkg_version,
            "venv": venv_name,
            "subpackage": top_subpkg,
            "module_import": mod_path,
            "rel_path": rel,
            "abs_path": str(py_file),
            "total_lines": stats["total_lines"],
            "exec_loc": stats["exec_loc"],
            "num_funcs": stats["num_funcs"],
            "num_classes": stats["num_classes"],
            "num_branches": stats["num_branches"],
            "quantum_dim_count": stats["quantum_dim_count"],
            "quantum_dims": "|".join(stats["quantum_dims"]),
            "file_sha256_16": stats["file_sha256"],
            "eligibility": status,
            "rule_code": code,
            "reason": reason,
            "selected": "NO",
        }
        audit_rows.append(rec)
        if status == "ELIGIBLE":
            eligible.append(rec)

    # Deterministic subpackage-stratified sampling (seed=42)
    rng = random.Random(RANDOM_SEED)
    by_sub = defaultdict(list)
    for rec in eligible:
        by_sub[rec["subpackage"]].append(rec)

    sub_keys = sorted(by_sub.keys())
    for k in sub_keys:
        by_sub[k].sort(key=lambda x: x["rel_path"])
        rng.shuffle(by_sub[k])

    selected = []
    idx = 0
    while len(selected) < PER_FRAMEWORK_QUOTA:
        progressed = False
        for k in sub_keys:
            if idx < len(by_sub[k]) and len(selected) < PER_FRAMEWORK_QUOTA:
                item = by_sub[k][idx]
                item["selected"] = "YES"
                selected.append(item)
                progressed = True
        if not progressed:
            break
        idx += 1

    return audit_rows, selected


def scan_classical_control_stdlib(stdlib_root: Path):
    """Select 30 complexity-matched pure-Python stdlib modules under identical LOC/branch bounds."""
    eligible = []
    # Only scan top-level .py files + safe algorithmic subpackages (collections, email/header, html, urllib, tomllib, json, re, zoneinfo excluded)
    candidates = sorted(stdlib_root.glob("*.py"))
    for sub in ("json", "html", "urllib", "tomllib", "collections", "re", "csv", "email"):
        sp = stdlib_root / sub
        if sp.is_dir():
            candidates.extend(sorted(sp.glob("*.py")))

    seen = set()
    for py_file in candidates:
        rel = py_file.relative_to(stdlib_root).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        if STDLIB_EXCLUDED_RE.search(rel) or EXCLUDED_PATH_RE.search(rel):
            continue
        if py_file.stem.startswith("_"):
            continue
        stats = analyze_python_module(py_file)
        if stats is None:
            continue
        if not (MIN_EXEC_LOC <= stats["exec_loc"] <= MAX_EXEC_LOC):
            continue
        if stats["num_branches"] < MIN_BRANCHES or (stats["num_funcs"] + stats["num_classes"]) == 0:
            continue
        # Ensure it's genuinely classical (no quantum objects)
        if "quantum_objects" in stats["quantum_dims"]:
            continue
        mod_path = rel[:-3].replace("/", ".")
        eligible.append({
            "suite": "PythonStdlib-Control-3.13",
            "module_import": mod_path,
            "rel_path": rel,
            "abs_path": str(py_file),
            "total_lines": stats["total_lines"],
            "exec_loc": stats["exec_loc"],
            "num_funcs": stats["num_funcs"],
            "num_classes": stats["num_classes"],
            "num_branches": stats["num_branches"],
            "file_sha256_16": stats["file_sha256"],
        })

    rng = random.Random(RANDOM_SEED)
    eligible.sort(key=lambda x: x["rel_path"])
    rng.shuffle(eligible)
    return eligible[:CLASSICAL_CONTROL_QUOTA], len(eligible)


def build_track_b_real_bugs():
    """Unify all verified & stratified real historical quantum bugs across workspace assets."""
    unified = []

    # B1a: heldout_benchmark_v1 (18 verified Qiskit+QuTiP bugs)
    p_h18 = ROOT / "quantum_edit_pilot" / "heldout_benchmark_v1" / "benchmark_heldout_v1.json"
    if p_h18.exists():
        data = json.loads(p_h18.read_text(encoding="utf-8"))
        items = data.get("bugs", data) if isinstance(data, dict) else data
        for b in items:
            if not isinstance(b, dict):
                continue
            unified.append({
                "bug_id": b.get("bug_id") or b.get("id") or "",
                "tier": "B1_Local_ExecVerified_28",
                "source_artifact": "heldout_benchmark_v1/benchmark_heldout_v1.json",
                "repo": b.get("repo") or b.get("framework") or "",
                "pr_number": str(b.get("pr_number") or b.get("pr") or ""),
                "title": b.get("title") or b.get("summary") or "",
                "target_files": b.get("target_file") or b.get("file") or "",
                "exec_verified_f2p": "YES",
                "pr_url": b.get("pr_url") or b.get("url") or "",
            })

    # B1b: strict_unseen_v2 (10 verified zero-overlap Qiskit+QuTiP bugs)
    p_s10 = ROOT / "quantum_edit_pilot" / "strict_unseen_v2" / "benchmark_new10_strict.json"
    if p_s10.exists():
        data = json.loads(p_s10.read_text(encoding="utf-8"))
        items = data.get("bugs", data) if isinstance(data, dict) else data
        for b in items:
            if not isinstance(b, dict):
                continue
            unified.append({
                "bug_id": b.get("bug_id") or b.get("id") or "",
                "tier": "B1_Local_ExecVerified_28",
                "source_artifact": "strict_unseen_v2/benchmark_new10_strict.json",
                "repo": b.get("repo") or b.get("framework") or "",
                "pr_number": str(b.get("pr_number") or b.get("pr") or ""),
                "title": b.get("title") or b.get("summary") or "",
                "target_files": b.get("target_file") or b.get("file") or "",
                "exec_verified_f2p": "YES",
                "pr_url": b.get("pr_url") or b.get("url") or "",
            })

    # B2 & B3: 120 stratified PRs from Phase 1 selection (14 T1 ExecVerified + 106 T2 BugFix)
    p_pr120 = ROOT / "quantum_testgen_selection" / "selected_prs_stratified_seed42.csv"
    with p_pr120.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            is_t1 = r["selection_tier"].startswith("T1")
            unified.append({
                "bug_id": f"{r['repo'].split('/')[-1]}#{r['pr_number']}",
                "tier": "B2_MultiFramework_T1_ExecVerified_14" if is_t1 else "B3_Stratified_12Repo_BugFix_Queue_106",
                "source_artifact": "quantum_testgen_selection/selected_prs_stratified_seed42.csv",
                "repo": r["repo"],
                "pr_number": str(r["pr_number"]),
                "title": r["title"],
                "target_files": r["py_src_files"],
                "exec_verified_f2p": "YES" if is_t1 else "PENDING_ENV_CHECK",
                "pr_url": r["pr_url"],
            })
    return unified


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    qiskit_root = ROOT / ".venv-quantum" / "Lib" / "site-packages" / "qiskit"
    qutip_root = ROOT / ".venv-qutip" / "Lib" / "site-packages" / "qutip"
    stdlib_root = Path(sys.base_prefix) / "Lib"

    # Core quantum computation subpackages (explicitly documented, zero cherry-picking)
    qiskit_core_subpkgs = {"circuit", "quantum_info", "transpiler", "synthesis", "primitives", "dagcircuit"}
    qutip_core_subpkgs = {"core", "solver", "measurement"}

    q_audit, q_sel = scan_quantum_package("qiskit", "2.5.2", ".venv-quantum", qiskit_root, qiskit_core_subpkgs)
    t_audit, t_sel = scan_quantum_package("qutip", "5.3.1", ".venv-qutip", qutip_root, qutip_core_subpkgs)

    all_m_audit = q_audit + t_audit
    all_m_sel = q_sel + t_sel

    c_sel, c_elig_cnt = scan_classical_control_stdlib(stdlib_root)
    b_unified = build_track_b_real_bugs()

    p_m_audit = BENCH_DIR / "track_m_all_scanned_audit.csv"
    p_m_sel = BENCH_DIR / "track_m_quantum_modules_60.csv"
    p_c_sel = BENCH_DIR / "track_c_classical_control_30.csv"
    p_b_uni = BENCH_DIR / "track_b_real_bugs_unified.csv"
    p_manifest = BENCH_DIR / "benchmark_manifest_hashes.json"

    write_csv(p_m_audit, all_m_audit)
    write_csv(p_m_sel, all_m_sel)
    write_csv(p_c_sel, c_sel)
    write_csv(p_b_uni, b_unified)

    def avg(rows, key):
        return round(sum(r[key] for r in rows) / max(len(rows), 1), 1)

    summary = {
        "benchmark_version": "Quantum-TestGen-Bench-v1.0",
        "random_seed": RANDOM_SEED,
        "module_filter_bounds": {
            "min_exec_loc": MIN_EXEC_LOC,
            "max_exec_loc": MAX_EXEC_LOC,
            "min_branches": MIN_BRANCHES,
            "min_quantum_dims": 2,
        },
        "track_m_quantum_modules": {
            "total_scanned": len(all_m_audit),
            "funnel_counts": dict(Counter(r["rule_code"] for r in all_m_audit)),
            "selected_count": len(all_m_sel),
            "by_framework": dict(Counter(r["framework"] for r in all_m_sel)),
            "by_subpackage": dict(Counter(f"{r['framework']}.{r['subpackage']}" for r in all_m_sel)),
            "quantum_dim_prevalence": dict(Counter(d for r in all_m_sel for d in r["quantum_dims"].split("|") if d)),
            "avg_exec_loc": avg(all_m_sel, "exec_loc"),
            "avg_branches": avg(all_m_sel, "num_branches"),
        },
        "track_c_classical_control": {
            "eligible_stdlib_count": c_elig_cnt,
            "selected_count": len(c_sel),
            "avg_exec_loc": avg(c_sel, "exec_loc"),
            "avg_branches": avg(c_sel, "num_branches"),
        },
        "track_b_real_bugs": {
            "total_entries": len(b_unified),
            "by_tier": dict(Counter(r["tier"] for r in b_unified)),
            "already_exec_verified_f2p": sum(1 for r in b_unified if r["exec_verified_f2p"] == "YES"),
        },
        "output_sha256": {
            p_m_audit.name: sha256_file(p_m_audit),
            p_m_sel.name: sha256_file(p_m_sel),
            p_c_sel.name: sha256_file(p_c_sel),
            p_b_uni.name: sha256_file(p_b_uni),
        },
    }
    p_manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
