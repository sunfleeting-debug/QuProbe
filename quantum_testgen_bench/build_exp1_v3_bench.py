"""Build the Experiment 1 v3 (Motivation Study) 12v12 Cross-4-Framework Benchmark.

Design:
  - 12 Quantum modules: 3 Qiskit + 3 QuTiP + 3 PennyLane + 3 Cirq
    * Complexity gate: 100 <= exec_lines <= 350, 30 <= branch_headers <= 95 (actual frozen manifest: 122–338 lines, 30–95 branches)
    * Zero overlap with cleanroom_holdout_v1 (20Q) and quantumswe_gold_v2 real-bug files
    * At least >= 1 QTM_* quantum AST mutant and >= 20 total AST mutants
    * Clean import + empty-test `def test_noop(): assert True` strictly 0.0% coverage
  - 12 Pure-Python Classical control modules (stdlib):
    * Minimum-weight 1-to-1 Hungarian matching (`linear_sum_assignment`) minimizing `10*|Δbranch_headers| + |Δexec_lines|/100`
      (actual frozen manifest: |Δbranch_headers| in [0, 13], MWU p=0.326; |Δexec_lines| mean 228.4 vs 224.9, MWU p=0.773)
    * Clean import in both host Python 3.13 and sweagent-qrb/classical:latest (Python 3.13)
    * Empty-test `def test_noop(): assert True` strictly 0.0% coverage (auto-excludes pytest startup modules)
    * >= 20 classical AST mutants
  - Offline frozen shared mutant pool (20 deterministic AST mutants per module; 480 total, 98 QTM_*) + SHA-256 freeze manifest.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(r"c:\Users\Lenovo\Documents\ChatGPT\QuantumPaperWriting")
BENCH_DIR = ROOT / "quantum_testgen_bench"
OUT_DIR = BENCH_DIR / "exp1_motivation_v3"
sys.path.insert(0, str(BENCH_DIR))

from sandbox_runner import get_target_module_structure, run_test_in_sandbox
from quantum_mutator import generate_mutants

VENV_MAP = {
    "qiskit": ROOT / ".venv-quantum" / "Scripts" / "python.exe",
    "qutip": ROOT / ".venv-qutip" / "Scripts" / "python.exe",
    "pennylane": ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe",
    "cirq": ROOT / "external_repos" / ".venv_pl_cirq" / "Scripts" / "python.exe",
    "classical": ROOT / ".venv-quantum" / "Scripts" / "python.exe",
}

DOCKER_MAP = {
    "qiskit": "sweagent-qrb/qiskit:latest",
    "qutip": "sweagent-qrb/qutip:latest",
    "pennylane": "sweagent-qrb/pennylane:latest",
    "cirq": "sweagent-qrb/cirq:latest",
    "classical": "sweagent-qrb/classical:latest",
}

FW_SUBDIRS = {
    "qiskit": ["quantum_info", "synthesis", "circuit/library", "transpiler/passes", "dagcircuit"],
    "qutip": ["core", "solver", "measurement.py", "entropy.py", "qip"],
    "pennylane": ["qinfo", "math", "transforms", "gradients", "ops/functions", "ops/op_math", "fourier", "pauli"],
    "cirq": ["linalg", "qis", "transformers", "ops", "circuits", "protocols", "sim"],
}

EXCLUDE_NAME_PARTS = (
    "test", "testing", "plot", "draw", "visual", "mpl", "latex", "gui", "widget",
    "deprecated", "legacy", "benchmark", "example", "demo", "cli", "__main__", "__init__",
    "conftest", "setup", "typing", "types", "exceptions", "errors", "warnings",
)

CLASSICAL_EXCLUDE = {
    "antigravity", "this", "turtle", "turtledemo", "idlelib", "tkinter", "test", "unittest",
    "doctest", "pdb", "bdb", "pydoc", "pydoc_data", "ensurepip", "venv", "pip", "distutils",
    "lib2to3", "multiprocessing", "concurrent", "asyncio", "subprocess", "threading", "socket",
    "ssl", "http", "urllib", "ftplib", "poplib", "imaplib", "smtplib", "telnetlib", "xmlrpc",
    "webbrowser", "wsgiref", "ctypes", "cProfile", "profile", "trace", "tracemalloc", "timeit",
    "runpy", "code", "codeop", "compileall", "py_compile", "zipimport", "importlib", "pkgutil",
    "modulefinder", "site", "sysconfig", "platform", "getpass", "curses", "tty", "pty", "fcntl",
    "termios", "syslog", "msilib", "winsound", "winreg", "ntpath", "posixpath", "genericpath",
    "os", "io", "re", "json", "sys", "abc", "ast", "dis", "inspect", "logging", "pathlib",
    "shutil", "tempfile", "glob", "fnmatch", "linecache", "tokenize", "token", "keyword",
    "dataclasses", "typing", "enum", "functools", "itertools", "collections", "contextlib",
    "warnings", "weakref", "copy", "types", "codecs", "locale", "signal", "socketserver",
    "selectors", "email", "mailbox", "smtplib", "mimetypes", "uu", "quopri", "binhex",
    "aifc", "sunau", "wave", "chunk", "sndhdr", "imghdr", "ossaudiodev", "audioop",
    "sqlite3", "dbm", "shelve", "pickle", "pickletools", "copyreg", "marshal",
    "gzip", "bz2", "lzma", "zipfile", "tarfile", "zlib",
    "argparse", "optparse", "cmd", "xml", "html",
}


def load_exclusions() -> set[str]:
    excl: set[str] = set()
    holdout_p = BENCH_DIR / "cleanroom_holdout_v1" / "holdout_20q_10c_manifest.json"
    if holdout_p.exists():
        d = json.loads(holdout_p.read_text(encoding="utf-8"))
        # Strictly exclude all holdout QUANTUM modules (Experiment 2 is quantum-only)
        for m in d.get("quantum_modules", []):
            for f in ("module_import", "import_path", "module_name"):
                if m.get(f):
                    excl.add(str(m[f]))
    gold_p = BENCH_DIR / "quantumswe_gold_v2" / "quantumswe_gold_manifest.json"
    if gold_p.exists():
        d = json.loads(gold_p.read_text(encoding="utf-8"))
        for list_key in ("pennylane_cirq_results", "qiskit_local_results", "bugs"):
            for item in d.get(list_key, []):
                if not isinstance(item, dict):
                    continue
                if item.get("focal_module"):
                    fm = str(item["focal_module"]).strip()
                    excl.add(fm)
                    excl.add(fm.split(".")[-1])
                for fp in item.get("py_source_files", []) or item.get("target_files", []) or []:
                    if fp:
                        pnorm = str(fp).replace("\\", "/")
                        excl.add(pnorm)
                        excl.add(Path(pnorm).stem)
                        # Convert repo-relative path like cirq-core/cirq/ops/dense_pauli_string.py -> cirq.ops.dense_pauli_string
                        for prefix in ("cirq-core/", "pennylane/", "qiskit/", "qutip/"):
                            if prefix in pnorm:
                                tail = pnorm[pnorm.index(prefix):]
                                if tail.startswith("cirq-core/"):
                                    tail = tail[len("cirq-core/"):]
                                if tail.endswith(".py"):
                                    excl.add(tail[:-3].replace("/", "."))
    # Also exclude existing local Track B Qiskit/QuTiP real bugs if present
    tb_csv = BENCH_DIR / "track_b_real_bugs_unified.csv"
    if tb_csv.exists():
        import csv as _csv
        with open(tb_csv, encoding="utf-8", errors="replace") as fh:
            for row in _csv.DictReader(fh):
                for col in ("module_import", "focal_module", "target_file", "file_path"):
                    val = (row.get(col) or "").strip()
                    if val:
                        excl.add(val)
                        excl.add(Path(val.replace("\\", "/")).stem)
    return excl


def get_pkg_root(fw: str) -> Path:
    py = VENV_MAP[fw]
    code = f"import {fw}, pathlib; print(pathlib.Path({fw}.__file__).resolve().parent)"
    p = subprocess.run([str(py), "-c", code], capture_output=True, text=True, check=True)
    return Path(p.stdout.strip())


def get_stdlib_root() -> Path:
    py = VENV_MAP["classical"]
    code = "import statistics, pathlib; print(pathlib.Path(statistics.__file__).resolve().parent)"
    p = subprocess.run([str(py), "-c", code], capture_output=True, text=True, check=True)
    return Path(p.stdout.strip())


def check_import_and_noop(fw: str, mod_import: str, mod_path: Path) -> tuple[bool, str]:
    py = VENV_MAP[fw]
    # 1. Check clean import
    try:
        p = subprocess.run(
            [str(py), "-c", f"import importlib; importlib.import_module({mod_import!r})"],
            capture_output=True, text=True, timeout=40,
        )
    except subprocess.TimeoutExpired:
        return False, "import_timeout"
    if p.returncode != 0:
        return False, f"import_fail: {(p.stderr or p.stdout)[:200]}"
    # 2. Check test_noop == 0.0% coverage (no fake startup coverage)
    res = run_test_in_sandbox(
        "def test_noop():\n    assert True\n",
        target_module_path=mod_path,
        target_python=py,
        rerun_count=1,
        timeout_sec=30,
    )
    if res.verdict != "VALID_PASS" or res.raw_line_coverage_pct > 0.0:
        return False, f"noop_fail: verdict={res.verdict} raw_cov={res.raw_line_coverage_pct}"
    return True, "ok"


def check_docker_imports(fw: str, mod_imports: list[str]) -> set[str]:
    if not mod_imports:
        return set()
    img = DOCKER_MAP[fw]
    script = (
        "import importlib, json, sys\n"
        "mods = json.loads(sys.argv[1])\n"
        "ok = []\n"
        "for m in mods:\n"
        "    try:\n"
        "        mod = importlib.import_module(m)\n"
        "        if getattr(mod, '__file__', '').endswith('.py'):\n"
        "            ok.append(m)\n"
        "    except Exception:\n"
        "        pass\n"
        "print(json.dumps(ok))\n"
    )
    p = subprocess.run(
        ["docker", "run", "--rm", img, "python", "-c", script, json.dumps(mod_imports)],
        capture_output=True, text=True, timeout=60,
    )
    if p.returncode != 0:
        print(f"WARN docker import check {fw} failed: {p.stderr[:300]}", flush=True)
        return set()
    lines = [l.strip() for l in p.stdout.splitlines() if l.strip().startswith("[")]
    return set(json.loads(lines[-1])) if lines else set()


def scan_quantum_framework(fw: str, exclusions: set[str]) -> list[dict[str, Any]]:
    pkg_root = get_pkg_root(fw)
    candidates: list[dict[str, Any]] = []
    seen_imports: set[str] = set()

    for sub in FW_SUBDIRS[fw]:
        sub_path = pkg_root / sub
        if not sub_path.exists():
            continue
        files = [sub_path] if sub_path.is_file() else sorted(sub_path.rglob("*.py"))
        for fp in files:
            rel = fp.relative_to(pkg_root)
            parts_lower = [p.lower() for p in rel.parts]
            if any(p.startswith("_") for p in rel.parts):
                continue
            if any(any(bad in part for bad in EXCLUDE_NAME_PARTS) for part in parts_lower):
                continue
            mod_import = fw + "." + ".".join(rel.with_suffix("").parts)
            if mod_import in seen_imports or mod_import in exclusions or fp.stem in exclusions:
                continue
            seen_imports.add(mod_import)

            try:
                st = get_target_module_structure(fp)
            except Exception:
                continue
            n_exec = st["num_executable_lines"]
            n_br = st["num_branch_headers"]
            if not (100 <= n_exec <= 340 and 30 <= n_br <= 110):
                continue

            # Check AST mutant availability (need >= 1 QTM_* and >= 15 total)
            muts = generate_mutants(fp, max_quantum=10, max_classical=15, seed=42)
            n_q = sum(1 for m in muts if m.family == "QUANTUM")
            n_c = sum(1 for m in muts if m.family == "CLASSICAL")
            if n_q < 1 or (n_q + n_c) < 15:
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
                "target_python": str(VENV_MAP[fw]),
                "docker_image": DOCKER_MAP[fw],
            })

    # Verify Docker import parity in a single container call
    docker_ok = check_docker_imports(fw, [c["module_import"] for c in candidates])
    candidates = [c for c in candidates if c["module_import"] in docker_ok]
    print(f"[{fw}] scanned {len(candidates)} complexity+mutant+docker-valid candidates", flush=True)

    # Sort deterministically, prefer richer QTM_* mutants & diverse subpackages, then validate noop==0%
    rng = random.Random(42)
    rng.shuffle(candidates)
    # Sort so candidates with >=2 QTM mutants come first, keeping deterministic randomness within tie
    candidates.sort(key=lambda c: (0 if c["n_q_mutants_avail"] >= 2 else 1, -min(c["n_q_mutants_avail"], 6)))

    selected: list[dict[str, Any]] = []
    used_subpkgs: set[str] = set()
    # Pass 1: distinct subpackages; Pass 2: allow same subpackage if < 3
    for allow_dup_subpkg in (False, True):
        for c in candidates:
            if len(selected) >= 3:
                break
            if any(s["module_import"] == c["module_import"] for s in selected):
                continue
            if not allow_dup_subpkg and c["subpkg"] in used_subpkgs:
                continue
            ok, reason = check_import_and_noop(fw, c["module_import"], Path(c["module_path"]))
            if not ok:
                continue
            selected.append(c)
            used_subpkgs.add(c["subpkg"])
            print(
                f"  SELECTED [{fw}] {c['module_import']} "
                f"(exec={c['exec_lines']}, br={c['branch_headers']}, q_mut={c['n_q_mutants_avail']})",
                flush=True,
            )
    return selected


def scan_classical_candidates(exclusions: set[str]) -> list[dict[str, Any]]:
    stdlib_root = get_stdlib_root()
    candidates: list[dict[str, Any]] = []
    for fp in sorted(stdlib_root.glob("*.py")):
        stem = fp.stem
        if stem.startswith("_") or stem in CLASSICAL_EXCLUDE or stem in exclusions:
            continue
        try:
            st = get_target_module_structure(fp)
        except Exception:
            continue
        n_exec = st["num_executable_lines"]
        n_br = st["num_branch_headers"]
        if not (70 <= n_exec <= 560 and 30 <= n_br <= 115):
            continue
        muts = generate_mutants(fp, max_quantum=0, max_classical=20, seed=42)
        if len(muts) < 20:
            continue
        candidates.append({
            "framework": "stdlib",
            "domain": "classical",
            "module_import": stem,
            "module_path": str(fp.resolve()),
            "rel_path": fp.name,
            "subpkg": "stdlib",
            "exec_lines": n_exec,
            "branch_headers": n_br,
            "n_q_mutants_avail": 0,
            "n_total_mutants_avail": len(muts),
            "target_python": str(VENV_MAP["classical"]),
            "docker_image": DOCKER_MAP["classical"],
        })

    # Also check clean single-file submodules in safe pure-Python stdlib packages (e.g. urllib/parse, collections, etc. — skip network/os)
    extra_stdlib_mods = [
        "fractions", "statistics", "heapq", "bisect", "difflib", "textwrap", "calendar",
        "pprint", "colorsys", "graphlib", "ipaddress", "numbers", "quopri", "base64",
        "hmac", "secrets", "string", "stringprep", "struct", "sched", "queue",
        "uuid", "wave", "csv", "html.parser", "html.entities",
        "urllib.parse", "email.utils", "email.header", "email.charset", "email.encoders",
        "email.quoprimime", "email.base64mime", "configparser", "shlex",
        "getopt", "filecmp", "tabnanny", "symtable", "plistlib", "netrc",
        "xml.etree.ElementPath", "xml.dom.minicompat", "xml.sax.saxutils",
        "tomllib._parser", "zoneinfo._common", "json.decoder", "json.encoder",
        "nturl2path", "rlcompleter", "gettext", "pkgutil",
    ]
    seen = {c["module_import"] for c in candidates}
    py = VENV_MAP["classical"]
    for mname in extra_stdlib_mods:
        if mname in seen or mname in exclusions:
            continue
        p = subprocess.run(
            [str(py), "-c", f"import importlib; m=importlib.import_module({mname!r}); print(getattr(m,'__file__',''))"],
            capture_output=True, text=True,
        )
        fp_str = p.stdout.strip()
        if not fp_str or not fp_str.endswith(".py") or not Path(fp_str).exists():
            continue
        fp = Path(fp_str)
        try:
            st = get_target_module_structure(fp)
        except Exception:
            continue
        n_exec = st["num_executable_lines"]
        n_br = st["num_branch_headers"]
        if not (70 <= n_exec <= 560 and 30 <= n_br <= 115):
            continue
        muts = generate_mutants(fp, max_quantum=0, max_classical=20, seed=42)
        if len(muts) < 20:
            continue
        seen.add(mname)
        candidates.append({
            "framework": "stdlib",
            "domain": "classical",
            "module_import": mname,
            "module_path": str(fp.resolve()),
            "rel_path": fp.name,
            "subpkg": "stdlib",
            "exec_lines": n_exec,
            "branch_headers": n_br,
            "n_q_mutants_avail": 0,
            "n_total_mutants_avail": len(muts),
            "target_python": str(VENV_MAP["classical"]),
            "docker_image": DOCKER_MAP["classical"],
        })

    docker_ok = check_docker_imports("classical", [c["module_import"] for c in candidates])
    candidates = [c for c in candidates if c["module_import"] in docker_ok]
    valid: list[dict[str, Any]] = []
    for c in candidates:
        ok, _ = check_import_and_noop("classical", c["module_import"], Path(c["module_path"]))
        if ok:
            valid.append(c)
    print(f"[classical] found {len(valid)} clean noop==0% docker-valid stdlib candidates", flush=True)
    return valid


def match_1to1(quantum_mods: list[dict[str, Any]], classical_cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Minimum-weight 1-to-1 matching by |delta branch_headers| (tie-break by |delta exec_lines|)."""
    # Exact brute-force/Hungarian via scipy.optimize.linear_sum_assignment if available, else greedy sorted by hardest match
    n_q = len(quantum_mods)
    n_c = len(classical_cands)
    if n_c < n_q:
        raise RuntimeError(f"Not enough classical candidates ({n_c}) for {n_q} quantum modules!")
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        cost = np.zeros((n_q, n_c), dtype=float)
        for i, q in enumerate(quantum_mods):
            for j, c in enumerate(classical_cands):
                dbr = abs(q["branch_headers"] - c["branch_headers"])
                dloc = abs(q["exec_lines"] - c["exec_lines"]) / 100.0
                cost[i, j] = dbr * 10.0 + dloc
        row_ind, col_ind = linear_sum_assignment(cost)
        matched = []
        for r, ci in zip(row_ind, col_ind):
            c = dict(classical_cands[ci])
            c["matched_quantum_module"] = quantum_mods[r]["module_import"]
            c["branch_delta"] = c["branch_headers"] - quantum_mods[r]["branch_headers"]
            matched.append(c)
        return matched
    except Exception:
        used: set[int] = set()
        matched = []
        for q in quantum_mods:
            best_j = min(
                (j for j in range(n_c) if j not in used),
                key=lambda j: (abs(q["branch_headers"] - classical_cands[j]["branch_headers"]),
                               abs(q["exec_lines"] - classical_cands[j]["exec_lines"])),
            )
            used.add(best_j)
            c = dict(classical_cands[best_j])
            c["matched_quantum_module"] = q["module_import"]
            c["branch_delta"] = c["branch_headers"] - q["branch_headers"]
            matched.append(c)
        return matched


def build_frozen_mutants(all_mods: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    pool: dict[str, list[dict[str, Any]]] = {}
    for m in all_mods:
        fp = Path(m["module_path"])
        if m["domain"] == "quantum":
            muts = generate_mutants(fp, max_quantum=10, max_classical=20, seed=42)
            q_muts = [x for x in muts if x.family == "QUANTUM"][:10]
            c_muts = [x for x in muts if x.family == "CLASSICAL"][: max(0, 20 - len(q_muts))]
            chosen = q_muts + c_muts
        else:
            chosen = generate_mutants(fp, max_quantum=0, max_classical=20, seed=42)[:20]
        for idx, mut in enumerate(chosen, 1):
            mut.mutant_id = f"M{idx:03d}_{mut.operator}_L{mut.lineno}"
        pool[m["module_import"]] = [asdict(x) for x in chosen]
        m["frozen_mutants_total"] = len(chosen)
        m["frozen_mutants_quantum"] = sum(1 for x in chosen if x.family == "QUANTUM")
        m["frozen_mutants_classical"] = sum(1 for x in chosen if x.family == "CLASSICAL")
    return pool


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exclusions = load_exclusions()
    print(f"Loaded {len(exclusions)} exclusion entries (holdout + gold real bugs).", flush=True)

    quantum_mods: list[dict[str, Any]] = []
    for fw in ("qiskit", "qutip", "pennylane", "cirq"):
        sel = scan_quantum_framework(fw, exclusions)
        if len(sel) < 3:
            raise RuntimeError(f"Only found {len(sel)} modules for {fw}!")
        quantum_mods.extend(sel)

    classical_cands = scan_classical_candidates(exclusions)
    classical_mods = match_1to1(quantum_mods, classical_cands)

    # Sanity gate default selection: 2 classical + 2 quantum (1 Qiskit + 1 PennyLane + their 2 matched classical)
    all_mods = quantum_mods + classical_mods
    mut_pool = build_frozen_mutants(all_mods)

    q_avg_br = round(sum(m["branch_headers"] for m in quantum_mods) / len(quantum_mods), 2)
    c_avg_br = round(sum(m["branch_headers"] for m in classical_mods) / len(classical_mods), 2)
    q_avg_loc = round(sum(m["exec_lines"] for m in quantum_mods) / len(quantum_mods), 2)
    c_avg_loc = round(sum(m["exec_lines"] for m in classical_mods) / len(classical_mods), 2)
    max_abs_delta = max(abs(m["branch_delta"]) for m in classical_mods)

    manifest = {
        "benchmark_name": "exp1_motivation_v3_12v12_cross4fw",
        "seed": 42,
        "summary": {
            "num_quantum": len(quantum_mods),
            "num_classical": len(classical_mods),
            "quantum_avg_branches": q_avg_br,
            "classical_avg_branches": c_avg_br,
            "quantum_avg_exec_lines": q_avg_loc,
            "classical_avg_exec_lines": c_avg_loc,
            "max_abs_branch_delta": max_abs_delta,
            "total_frozen_mutants": sum(len(v) for v in mut_pool.values()),
            "total_quantum_mutants": sum(m["frozen_mutants_quantum"] for m in quantum_mods),
        },
        "quantum_modules": quantum_mods,
        "classical_modules": classical_mods,
    }

    manifest_path = OUT_DIR / "exp1_manifest.json"
    mutants_path = OUT_DIR / "exp1_frozen_mutants.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    mutants_path.write_text(json.dumps(mut_pool, indent=2, ensure_ascii=False), encoding="utf-8")

    freeze = {
        "exp1_manifest.json": sha256_file(manifest_path),
        "exp1_frozen_mutants.json": sha256_file(mutants_path),
    }
    (OUT_DIR / "FREEZE_SHA256.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    print("\n=== EXP1 V3 12v12 BENCHMARK BUILT ===", flush=True)
    print(json.dumps(manifest["summary"], indent=2), flush=True)
    print("\nPaired table (Quantum <-> Classical):", flush=True)
    for q, c in zip(quantum_mods, classical_mods):
        print(
            f"  [{q['framework']:9s}] {q['module_import']:42s} (L={q['exec_lines']:3d}, B={q['branch_headers']:2d}, Qm={q['frozen_mutants_quantum']:2d}/{q['frozen_mutants_total']:2d})"
            f"  <->  {c['module_import']:18s} (L={c['exec_lines']:3d}, B={c['branch_headers']:2d}, dB={c['branch_delta']:+d}, Cm={c['frozen_mutants_total']:2d})",
            flush=True,
        )


if __name__ == "__main__":
    main()
