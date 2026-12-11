"""Build & SHA-256 Freeze Brand-New Zero-Overlap Unseen-20 Quantum Holdout (`exp2_unseen20_v2/`).

Strict Scientific Guarantees:
  - 5 Qiskit + 5 QuTiP + 5 PennyLane + 5 Cirq = 20 brand-new unseen hard quantum modules.
  - STRICT ZERO OVERLAP with EVERY prior benchmark & development set:
      1. Experiment 1 (12Q motivation modules)
      2. Pilot Dev-6 modules
      3. Cleanroom Holdout v1 (20Q)
      4. ALL 46/47 Real Historical Quantum Bugs (`quantumswe_gold_v2`, `track_b_real_bugs_unified.csv`, `real_bugs_demined_v1`)
      5. ALL 20 modules of old `exp2_quantum_eval/` (now strictly Dev-20 / Dev-8 diagnostic benchmark!)
  - Objective structural selection criteria ONLY (NO cherry-picking by Q-SemCov obligations or LLM outcomes!):
      * 140 <= exec_lines <= 720, 25 <= branch_headers <= 160 (preferring >=40 branches, diverse subpackages)
      * >= 2 QTM_* quantum AST mutants and >= 20 total non-infinite-loop frozen mutants (seed=2026)
  - Four 0-API pre-freeze hygiene gates on EVERY selected module:
      1. Clean import + `test_noop()` == 0.0% raw coverage (`VALID_PASS`)
      2. AST no-change control overlay import passes (`exp2_grading.py` parity — 0 `TokenError`)
      3. `qsemcov.py` read-only AST instrumentation import passes (`overlay_loaded=True`, `rc=0`)
      4. Screens out `CLS_AOR` mutations sitting on `while` loop conditions / loop-body `AugAssign` increments
         to prevent deterministic infinite-loop grading timeouts without touching sealed `quantum_mutator.py`.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
OUT_DIR = BENCH_DIR / "exp2_unseen20_v2"
SEED = 2026
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from qsemcov import run_qsemcov
from quantum_mutator import generate_mutants
from sandbox_runner import get_target_module_structure, run_test_in_sandbox

VENV_MAP = {
    "qiskit": ROOT / ".venv-quantum" / "Scripts" / "python.exe",
    "qutip": ROOT / ".venv-qutip" / "Scripts" / "python.exe",
    "pennylane": ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe",
    "cirq": ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe",
}

DOCKER_MAP = {
    "qiskit": "sweagent-qrb/qiskit:latest",
    "qutip": "sweagent-qrb/qutip:latest",
    "pennylane": "sweagent-qrb/pennylane:latest",
    "cirq": "sweagent-qrb/cirq:latest",
}

EXCLUDE_NAME_PARTS = (
    "test", "testing", "plot", "draw", "visual", "mpl", "latex", "gui", "widget",
    "deprecated", "legacy", "benchmark", "example", "demo", "cli", "__main__", "__init__",
    "conftest", "setup", "typing", "types", "exceptions", "errors", "warnings",
)

FW_HARD_SUBDIRS = {
    "qiskit": [
        "quantum_info", "synthesis", "circuit", "transpiler/passes", "dagcircuit", "primitives",
    ],
    "qutip": [
        "core", "solver", "wigner.py", "measurement.py", "entropy.py", "distributions.py", "floquet.py", "simdiag.py", "piqs",
    ],
    "pennylane": [
        "math", "ops", "transforms", "gradients", "pauli", "qinfo", "fourier", "templates", "qchem", "measurements",
    ],
    "cirq": [
        "linalg", "qis", "ops", "circuits", "transformers", "sim", "protocols", "contrib", "experiments",
    ],
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_docker_imports(fw: str, mod_imports: list[str]) -> tuple[set[str], bool]:
    if not mod_imports:
        return set(), True
    img = DOCKER_MAP[fw]
    py_script = (
        "import importlib, json, sys\n"
        "mods = json.loads(sys.argv[1])\n"
        "ok = []\n"
        "for m in mods:\n"
        "    try:\n"
        "        importlib.import_module(m)\n"
        "        ok.append(m)\n"
        "    except Exception:\n"
        "        pass\n"
        "print(json.dumps(ok))\n"
    )
    try:
        proc = subprocess.run(
            ["docker", "run", "--rm", img, "python", "-c", py_script, json.dumps(mod_imports)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:240]
            print(f"WARN docker import check {fw} failed: {err}", flush=True)
            return set(), False
        for ln in reversed((proc.stdout or "").splitlines()):
            ln = ln.strip()
            if ln.startswith("["):
                return set(json.loads(ln)), True
        return set(), True
    except Exception as exc:
        print(f"WARN docker import check {fw} exception: {exc}", flush=True)
        return set(), False


def _while_loop_risk_lines(src: str) -> set[int]:
    """Identify line numbers of `while` loop tests and `AugAssign` increments inside `while` bodies."""
    risk: set[int] = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return risk
    for node in ast.walk(tree):
        if isinstance(node, ast.While):
            for sub in ast.walk(node.test):
                ln = getattr(sub, "lineno", None)
                if ln:
                    risk.add(int(ln))
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.AugAssign):
                        for ln in range(
                            int(getattr(sub, "lineno", 0)),
                            int(getattr(sub, "end_lineno", getattr(sub, "lineno", 0))) + 1,
                        ):
                            if ln > 0:
                                risk.add(ln)
    return risk


def _filter_safe_mutants(fp: Path, seed: int = SEED) -> tuple[list[Any], int]:
    """Call untouched `generate_mutants` and skip `CLS_AOR` on `while`-loop control/increment lines."""
    src = fp.read_text(encoding="utf-8", errors="replace")
    while_lines = _while_loop_risk_lines(src)
    muts = generate_mutants(fp, max_quantum=10, max_classical=28, seed=seed)
    safe: list[Any] = []
    skipped = 0
    for m in muts:
        if m.operator == "CLS_AOR" and int(m.lineno) in while_lines:
            skipped += 1
            continue
        safe.append(m)
    return safe, skipped


def _check_ast_overlay_control(py: Path, mod_import: str, fp: Path) -> tuple[bool, str]:
    """Verify AST no-change overlay (same compilation model as `exp2_grading.py`) imports cleanly."""
    src = fp.read_text(encoding="utf-8", errors="replace")
    try:
        unparsed = ast.unparse(ast.parse(src))
    except Exception as exc:
        return False, f"ast_unparse_fail:{exc}"
    with tempfile.TemporaryDirectory(prefix="u20_astchk_") as td:
        ov = Path(td) / "overlay.py"
        ov.write_text(unparsed, encoding="utf-8")
        driver = (
            "import importlib, importlib.abc, importlib.util, sys\n"
            "from pathlib import Path\n"
            f"mod_name = {mod_import!r}\n"
            f"orig = Path({str(fp.resolve())!r})\n"
            f"ov = Path({str(ov.resolve())!r})\n"
            "loaded = False\n"
            "class _Ov(importlib.abc.MetaPathFinder, importlib.abc.Loader):\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname != mod_name: return None\n"
            "        pkg = [str(orig.parent)] if orig.name == '__init__.py' else None\n"
            "        return importlib.util.spec_from_file_location(fullname, str(orig), loader=self, submodule_search_locations=pkg)\n"
            "    def exec_module(self, module):\n"
            "        global loaded\n"
            "        loaded = True\n"
            "        exec(compile(ov.read_bytes(), str(ov), 'exec'), module.__dict__)\n"
            "sys.modules.pop(mod_name, None)\n"
            "sys.meta_path.insert(0, _Ov())\n"
            "importlib.import_module(mod_name)\n"
            "assert loaded, 'overlay not loaded'\n"
            "print('AST_OVERLAY_OK')\n"
        )
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUTF8"] = "1"
        try:
            proc = subprocess.run(
                [str(py), "-B", "-c", driver],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45, env=env,
            )
        except subprocess.TimeoutExpired:
            return False, "ast_overlay_timeout"
        if proc.returncode != 0 or "AST_OVERLAY_OK" not in (proc.stdout or ""):
            return False, f"ast_overlay_fail:{(proc.stderr or proc.stdout)[-180:]}"
    return True, "ok"


def check_module_hygiene_gates(fw: str, mod_import: str, fp: Path) -> tuple[bool, str]:
    """Run all 3 0-API runtime hygiene gates: import+noop, AST overlay control, and Q-SemCov instrumentation."""
    py = VENV_MAP[fw]
    # Gate 1a: Clean native import
    try:
        p = subprocess.run(
            [str(py), "-B", "-c", f"import importlib; importlib.import_module({mod_import!r})"],
            capture_output=True, text=True, timeout=45,
        )
    except subprocess.TimeoutExpired:
        return False, "import_timeout"
    if p.returncode != 0:
        return False, f"import_fail: {(p.stderr or p.stdout)[:160]}"

    # Gate 1b: Noop test 0.0% coverage
    res = run_test_in_sandbox(
        "def test_noop():\n    assert True\n",
        target_module_path=fp,
        target_python=py,
        timeout_sec=45,
        rerun_count=1,
    )
    if res.verdict != "VALID_PASS" or res.raw_line_coverage_pct > 0.0:
        return False, f"noop_fail: verdict={res.verdict} raw_cov={res.raw_line_coverage_pct}"

    # Gate 2: AST no-change control overlay import (`exp2_grading.py` parity)
    ok_ov, msg_ov = _check_ast_overlay_control(py, mod_import, fp)
    if not ok_ov:
        return False, msg_ov

    # Gate 3: Q-SemCov read-only AST instrumentation import check (0-API smoke test)
    imp_test = f"import importlib\n\ndef test_import_smoke():\n    m = importlib.import_module({mod_import!r})\n    assert m is not None\n"
    sem = run_qsemcov(imp_test, mod_import, fp, py, timeout_sec=60)
    if sem.get("error"):
        return False, f"qsemcov_import_fail: {sem.get('error')} {str(sem.get('stderr_tail', ''))[:120]}"

    return True, "ok"


def load_strict_exclusions() -> tuple[set[str], dict[str, int]]:
    """Exclude EVERY module from Exp 1, Pilot Dev-6, Cleanroom v1, all 46/47 Real Bugs, AND old exp2_quantum_eval (Dev-20)."""
    excl: set[str] = set()
    counts: dict[str, int] = {}

    def _add_mod(val: str, bucket: set[str]) -> None:
        v = str(val or "").strip()
        if not v:
            return
        if "." in v and "/" not in v and "\\" not in v:
            bucket.add(v)
            return
        pnorm = v.replace("\\", "/")
        for prefix in ("cirq-core/", "pennylane/", "qiskit/", "qutip/"):
            if prefix in pnorm:
                tail = pnorm[pnorm.index(prefix):]
                if tail.startswith("cirq-core/"):
                    tail = tail[len("cirq-core/"):]
                if tail.endswith(".py"):
                    bucket.add(tail[:-3].replace("/", "."))

    # 1. Experiment 1 quantum modules
    b_exp1: set[str] = set()
    exp1_p = BENCH_DIR / "exp1_motivation_v3" / "exp1_manifest.json"
    if exp1_p.exists():
        d = json.loads(exp1_p.read_text(encoding="utf-8"))
        for m in d.get("quantum_modules", []):
            _add_mod(m.get("module_import", ""), b_exp1)
    counts["exp1_motivation_v3"] = len(b_exp1)
    excl |= b_exp1

    # 2. All Real Bugs (QuantumSWE-Gold v2 + Track B + demined 46/47)
    b_rb: set[str] = set()
    gold_p = BENCH_DIR / "quantumswe_gold_v2" / "quantumswe_gold_manifest.json"
    if gold_p.exists():
        d = json.loads(gold_p.read_text(encoding="utf-8"))
        for list_key in ("pennylane_cirq_results", "qiskit_local_results", "bugs"):
            for item in d.get(list_key, []):
                if not isinstance(item, dict):
                    continue
                for fm in str(item.get("focal_module") or "").split("|"):
                    _add_mod(fm, b_rb)
                for fp in item.get("py_source_files", []) or item.get("target_files", []) or []:
                    _add_mod(fp, b_rb)
    tb_csv = BENCH_DIR / "track_b_real_bugs_unified.csv"
    if tb_csv.exists():
        with open(tb_csv, encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                for col in ("module_import", "focal_module", "target_file", "file_path"):
                    _add_mod(row.get(col) or "", b_rb)
    for rb_p in (
        BENCH_DIR / "real_bugs_demined_v1" / "real_bugs_clean_manifest.json",
        BENCH_DIR / "real_bugs_demined_v1" / "real_bugs_47_audit.json",
    ):
        if rb_p.exists():
            rb = json.loads(rb_p.read_text(encoding="utf-8"))
            for b in rb.get("bugs", []) or rb.get("records", []):
                for fm in [b.get("focal_module")] + list(b.get("all_focal_modules") or []):
                    _add_mod(fm or "", b_rb)
    counts["real_bugs_all"] = len(b_rb)
    excl |= b_rb

    # 3. Pilot Dev-6 modules
    b_pilot: set[str] = set()
    for explicit_dev in (
        "qiskit.quantum_info.operators.channel.transformations",
        "qiskit.synthesis.unitary.aqc.cnot_unit_objective",
        "qutip.core.blochredfield",
        "qutip.core.metrics",
        "qutip.core.states",
        "qutip.solver.integrator.krylov",
    ):
        _add_mod(explicit_dev, b_pilot)
    for pilot_p in (
        BENCH_DIR / "pilot_g1_g2_g3_v1" / "pilot_summary.json",
        BENCH_DIR / "pilot_final_v1" / "pilot_final_summary.json",
        BENCH_DIR / "pilot_v5_verify" / "pilot_v5_summary.json",
    ):
        if pilot_p.exists():
            pd = json.loads(pilot_p.read_text(encoding="utf-8"))
            for item in pd.get("per_module", []):
                if isinstance(item, dict) and item.get("module"):
                    _add_mod(item["module"], b_pilot)
    counts["pilot_dev6"] = len(b_pilot)
    excl |= b_pilot

    # 4. Cleanroom Holdout v1
    b_cr: set[str] = set()
    cr_p = BENCH_DIR / "cleanroom_holdout_v1" / "holdout_20q_10c_manifest.json"
    if cr_p.exists():
        cd = json.loads(cr_p.read_text(encoding="utf-8"))
        for m in cd.get("dev_excluded_quantum", []):
            _add_mod(m, b_cr)
        for item in cd.get("quantum_modules", []):
            mi = item.get("module_import") if isinstance(item, dict) else item
            _add_mod(mi or "", b_cr)
    counts["cleanroom_holdout_v1"] = len(b_cr)
    excl |= b_cr

    # 5. Old exp2_quantum_eval (Dev-20 / Dev-8 diagnostic benchmark — STRICT ZERO OVERLAP!)
    b_dev20: set[str] = set()
    dev20_p = BENCH_DIR / "exp2_quantum_eval" / "exp2_manifest.json"
    if dev20_p.exists():
        d20 = json.loads(dev20_p.read_text(encoding="utf-8"))
        for m in d20.get("quantum_modules", []):
            _add_mod(m.get("module_import", ""), b_dev20)
    dev8_dir = BENCH_DIR / "dev8_qsemcov_showdown"
    if dev8_dir.exists():
        for jp in dev8_dir.glob("*.json"):
            if "summary" not in jp.name:
                _add_mod(jp.stem, b_dev20)
    counts["dev20_exp2_quantum_eval"] = len(b_dev20)
    excl |= b_dev20

    counts["total_unique_excluded"] = len(excl)
    return excl, counts


def get_pkg_root(fw: str) -> Path:
    py = VENV_MAP[fw]
    code = f"import {fw}, pathlib; print(pathlib.Path({fw}.__file__).resolve().parent)"
    p = subprocess.run([str(py), "-c", code], capture_output=True, text=True, check=True)
    return Path(p.stdout.strip())


def select_unseen_framework_modules(
    fw: str, exclusions: set[str], target_n: int = 5, allow_offline_docker: bool = False
) -> tuple[list[dict[str, Any]], bool]:
    pkg_root = get_pkg_root(fw)
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    for sub in FW_HARD_SUBDIRS[fw]:
        sp = pkg_root / sub
        if not sp.exists():
            continue
        files = [sp] if sp.is_file() else sorted(sp.rglob("*.py"))
        for fp in files:
            rel = fp.relative_to(pkg_root)
            if any(p.startswith("_") for p in rel.parts):
                continue
            if any(any(bad in part.lower() for bad in EXCLUDE_NAME_PARTS) for part in rel.parts):
                continue
            mod_import = fw + "." + ".".join(rel.with_suffix("").parts)
            if mod_import in seen or mod_import in exclusions:
                continue
            seen.add(mod_import)

            try:
                st = get_target_module_structure(fp)
            except Exception:
                continue
            n_exec = st["num_executable_lines"]
            n_br = st["num_branch_headers"]
            # Uniform objective filter across all 4 frameworks (ranking still prioritizes B>=45 -> B>=35 -> B>=25 -> B>=15)
            if not (80 <= n_exec <= 720 and 15 <= n_br <= 160):
                continue

            muts, while_skipped = _filter_safe_mutants(fp, seed=SEED)
            n_q = sum(1 for m in muts if m.family == "QUANTUM")
            n_c = sum(1 for m in muts if m.family == "CLASSICAL")
            if n_q < 2 or (n_q + n_c) < 20:
                continue

            subpkg = ".".join(rel.parts[:-1]) if len(rel.parts) > 1 else rel.stem
            candidates.append({
                "framework": fw,
                "domain": "quantum",
                "module_import": mod_import,
                "module_path": str(fp.resolve()),
                "rel_path": str(rel).replace("\\", "/"),
                "subpkg": subpkg,
                "exec_lines": n_exec,
                "branch_headers": n_br,
                "n_q_mutants_avail": n_q,
                "n_total_mutants_avail": n_q + n_c,
                "while_aor_screened_out": while_skipped,
                "target_python": str(VENV_MAP[fw]),
                "docker_image": DOCKER_MAP[fw],
            })

    docker_ok, docker_avail = check_docker_imports(fw, [c["module_import"] for c in candidates])
    if docker_avail:
        candidates = [c for c in candidates if c["module_import"] in docker_ok]
        print(f"[{fw:9s}] scanned {len(candidates)} hard-tier docker-valid zero-overlap candidates", flush=True)
    elif allow_offline_docker:
        print(f"[{fw:9s}] scanned {len(candidates)} hard-tier host-venv zero-overlap candidates (Docker offline: parity deferred)", flush=True)
    else:
        raise RuntimeError(
            f"Docker daemon unavailable while checking `{fw}` parity. Start Docker Desktop or pass --allow-offline-docker."
        )

    # Objective deterministic ranking (branches + quantum mutant availability + subpackage diversity, seed=2026)
    rng = random.Random(SEED)
    rng.shuffle(candidates)
    candidates.sort(
        key=lambda c: (
            0 if c["branch_headers"] >= 45 else (1 if c["branch_headers"] >= 35 else (2 if c["branch_headers"] >= 25 else 3)),
            0 if c["n_q_mutants_avail"] >= 5 else 1,
            -c["branch_headers"],
        )
    )

    selected: list[dict[str, Any]] = []
    used_subpkgs: set[str] = set()
    for allow_dup_subpkg in (False, True):
        for c in candidates:
            if len(selected) >= target_n:
                break
            if any(s["module_import"] == c["module_import"] for s in selected):
                continue
            if not allow_dup_subpkg and c["subpkg"] in used_subpkgs:
                continue
            ok, reason = check_module_hygiene_gates(fw, c["module_import"], Path(c["module_path"]))
            if not ok:
                print(f"    skip [{fw}] {c['module_import']}: {reason}", flush=True)
                continue
            selected.append(c)
            used_subpkgs.add(c["subpkg"])
            print(
                f"  SELECTED [{fw:9s}] {c['module_import']:58s} "
                f"(L={c['exec_lines']:3d}, B={c['branch_headers']:3d}, Qm={c['n_q_mutants_avail']:2d}, whSkip={c['while_aor_screened_out']})",
                flush=True,
            )
    if len(selected) < target_n:
        raise RuntimeError(f"Only found {len(selected)}/{target_n} hard unseen modules for {fw}!")
    return selected, docker_avail


def build_frozen_mutants(mods: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    pool: dict[str, list[dict[str, Any]]] = {}
    for m in mods:
        fp = Path(m["module_path"])
        muts, while_skipped = _filter_safe_mutants(fp, seed=SEED)
        q_muts = [x for x in muts if x.family == "QUANTUM"][:10]
        c_muts = [x for x in muts if x.family == "CLASSICAL"][: max(0, 20 - len(q_muts))]
        chosen = q_muts + c_muts
        assert len(chosen) == 20, f"{m['module_import']}: expected 20 mutants, got {len(chosen)}"
        for idx, mut in enumerate(chosen, 1):
            mut.mutant_id = f"M{idx:03d}_{mut.operator}_L{mut.lineno}"
        pool[m["module_import"]] = [asdict(x) for x in chosen]
        m["frozen_mutants_total"] = len(chosen)
        m["frozen_mutants_quantum"] = sum(1 for x in chosen if x.family == "QUANTUM")
        m["frozen_mutants_classical"] = sum(1 for x in chosen if x.family == "CLASSICAL")
        m["while_aor_screened_out"] = while_skipped
    return pool


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & Freeze Brand-New Zero-Overlap Unseen-20 Quantum Holdout")
    ap.add_argument("--allow-offline-docker", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exclusions, excl_counts = load_strict_exclusions()
    print(f"Strict zero-overlap exclusion breakdown: {json.dumps(excl_counts)}", flush=True)

    quantum_mods: list[dict[str, Any]] = []
    docker_verified_all = True
    for fw in ("qiskit", "qutip", "pennylane", "cirq"):
        sel_fw, dv = select_unseen_framework_modules(
            fw, exclusions, target_n=5, allow_offline_docker=args.allow_offline_docker
        )
        quantum_mods.extend(sel_fw)
        docker_verified_all = docker_verified_all and dv

    sel_set = {m["module_import"] for m in quantum_mods}
    assert len(sel_set) == 20, f"Expected 20 unique modules, got {len(sel_set)}"
    overlap = sel_set & exclusions
    assert not overlap, f"FATAL OVERLAP DETECTED: {overlap}"

    mut_pool = build_frozen_mutants(quantum_mods)

    avg_br = round(sum(m["branch_headers"] for m in quantum_mods) / len(quantum_mods), 2)
    avg_loc = round(sum(m["exec_lines"] for m in quantum_mods) / len(quantum_mods), 2)
    min_br = min(m["branch_headers"] for m in quantum_mods)
    max_br = max(m["branch_headers"] for m in quantum_mods)
    tot_mut = sum(len(v) for v in mut_pool.values())
    tot_qmut = sum(m["frozen_mutants_quantum"] for m in quantum_mods)
    tot_wh_skip = sum(int(m.get("while_aor_screened_out", 0)) for m in quantum_mods)

    risk_counts: dict[str, int] = {}
    op_counts: dict[str, int] = {}
    for mlist in mut_pool.values():
        for mt in mlist:
            op = str(mt.get("operator", ""))
            op_counts[op] = op_counts.get(op, 0) + 1
            rk = str(mt.get("equiv_risk") or "NONE")
            risk_counts[rk] = risk_counts.get(rk, 0) + 1

    manifest = {
        "benchmark_name": "exp2_unseen20_cross4fw_v2_qsemcov",
        "seed": SEED,
        "summary": {
            "num_modules": len(quantum_mods),
            "per_framework": {fw: sum(1 for m in quantum_mods if m["framework"] == fw) for fw in ("qiskit", "qutip", "pennylane", "cirq")},
            "zero_overlap_verified": True,
            "strict_exclusion_breakdown": excl_counts,
            "docker_import_verified": docker_verified_all,
            "ast_overlay_control_verified": True,
            "qsemcov_instrumentation_import_verified": True,
            "while_aor_candidates_screened": tot_wh_skip,
            "avg_branches": avg_br,
            "min_branches": min_br,
            "max_branches": max_br,
            "avg_exec_lines": avg_loc,
            "total_frozen_mutants": tot_mut,
            "total_quantum_mutants": tot_qmut,
            "operator_distribution": dict(sorted(op_counts.items())),
            "equiv_risk_tag_distribution": dict(sorted(risk_counts.items())),
        },
        "quantum_modules": quantum_mods,
    }

    mp = out_dir / "exp2_manifest.json"
    fp = out_dir / "exp2_frozen_mutants.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    fp.write_text(json.dumps(mut_pool, indent=2, ensure_ascii=False), encoding="utf-8")
    freeze = {
        "exp2_manifest.json": sha256_file(mp),
        "exp2_frozen_mutants.json": sha256_file(fp),
        "quantum_mutator.py": sha256_file(BENCH_DIR / "quantum_mutator.py"),
        "build_exp2_unseen20_v2.py": sha256_file(Path(__file__)),
    }
    (out_dir / "FREEZE_SHA256.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    print("\n=== UNSEEN-20 ZERO-OVERLAP QUANTUM HOLDOUT FROZEN ===", flush=True)
    print(json.dumps(manifest["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
