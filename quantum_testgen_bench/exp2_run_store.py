"""Durable generation checkpoints and complete Experiment 2 grade records."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

SCHEMA = 1
FREEZE = "PRE_RUN_FREEZE_SHA256.json"
FINAL = "POST_RUN_FINAL_SHA256.json"


class InvalidCache(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidCache(message)


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
        try:
            stream.write(value.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def exclusive_directory(directory):
    """OS releases the lock on crash. Leave its inode in place across invocations."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".exp2.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another Experiment 2 invocation is using {directory}") from exc
        yield


def arms(method):
    if method == "B9_advertest":
        return ["B9_advertest_raw", "B9_advertest"]
    return [method]


def path_for(root, arm, module, suffix):
    # Module import paths are identifiers. Keep dots literal for historical filenames.
    require(all(part.isidentifier() for part in module.split(".")), "invalid module import")
    require(arm.isidentifier(), "invalid arm name")
    return root / arm / (module + suffix)


def checkpoint(root, method, module, codes, meta, freeze_id, *, base_id=None, state=None):
    entry = dict(schema=SCHEMA, generation_id=uuid.uuid4().hex, method=method,
                 module_import=module, freeze_id=freeze_id, base_id=base_id,
                 codes=codes, gen_meta=meta, base_state=state)
    entry["sha256"] = digest(entry)
    atomic_json(path_for(root, method, module, ".generated.json"), entry)
    return entry


def load_checkpoint(root, method, module, freeze_id, base_id=None):
    path = path_for(root, method, module, ".generated.json")
    entry = read_json(path)
    require(isinstance(entry, dict) and entry.get("schema") == SCHEMA and
            entry.get("method") == method and entry.get("module_import") == module and
            entry.get("freeze_id") == freeze_id and entry.get("base_id") == base_id,
            f"{path.name}: generation identity, freeze or shared BASE mismatch")
    require(entry.get("sha256") == digest({k: v for k, v in entry.items() if k != "sha256"}),
            f"{path.name}: generation checksum mismatch")
    require(isinstance(entry.get("gen_meta"), dict) and isinstance(entry.get("codes"), dict)
            and set(entry["codes"]) == set(arms(method))
            and all(isinstance(code, str) for code in entry["codes"].values()), "invalid generated suites")
    if method == "BASE":
        state = entry.get("base_state")
        require(isinstance(state, dict) and state.get("base_code") == entry["codes"]["BASE"]
                and state.get("module_import") == module and state.get("base_meta") == entry["gen_meta"]
                and all(isinstance(state.get(k), list) for k in ("accepted_snippets", "covered_lines", "base_test_names"))
                and all(isinstance(state.get(k), dict) for k in ("exc_cache", "fp_cache")),
                "invalid BASE continuation state")
    return entry


def validate_eq(eq, code, transforms):
    require(isinstance(eq, dict), "missing EqFP result")
    error = eq.get("error")
    if error or eq.get("incomplete") is not False:
        # Worker errors may contain untrusted output. Preserve only the category.
        raise InvalidCache(f"EqFP evaluation failed ({str(error or 'incomplete').partition(':')[0][:64]})")
    no_baseline = eq.get("status") == "not_applicable"
    if no_baseline:
        require(eq.get("reason") == ("no_valid_baseline" if code.strip() else "empty_test_code"),
                "invalid EqFP inapplicability reason")
    per = eq.get("per_transform")
    require(isinstance(per, dict) and set(per) == (set() if no_baseline else set(transforms)),
            "incomplete EqFP transforms")
    def counts(row):
        require(isinstance(row, dict) and not row.get("error"), "invalid EqFP transform")
        tr, fp = row.get("triggered_tests"), row.get("false_positive_tests")
        require(type(tr) is int and type(fp) is int and 0 <= fp <= tr, "invalid EqFP counts")
        return tr, fp
    counts(eq.get("uncertain_contract_audit"))
    totals = [counts(row) for row in per.values()]
    for key, idx in (("total_triggered_checks", 0), ("total_false_positives", 1)):
        require(type(eq.get(key)) is int and eq[key] == sum(row[idx] for row in totals),
                f"invalid {key}")
    for row in per.values():
        for key, n in (("triggered_test_names", row["triggered_tests"]), ("failing_tests", row["false_positive_tests"])):
            require(isinstance(row.get(key), list) and len(row[key]) == n
                    and all(isinstance(v, str) for v in row[key]), "missing EqFP test names")
        require(set(row["failing_tests"]) <= set(row["triggered_test_names"]), "invalid EqFP failing tests")


def validate_metrics(rec, mutants):
    expected = {m["mutant_id"]: m for m in mutants}
    require(len(expected) == len(mutants), "duplicate frozen mutant ID")
    for prefix in ("", "passing_only_"):
        sb = rec.get(prefix + "sandbox")
        require(isinstance(sb, dict) and sb.get("verdict") in {
            "VALID_PASS", "EMPTY_OUTPUT", "STATISTICAL_FLAKY", "TIMEOUT", "SYNTAX_OR_IMPORT_ERROR",
            "ASSERTION_FAIL", "RUNTIME_ERROR"}, "invalid sandbox verdict")
        passed = sb.get("passed_runs")
        require(sb.get("total_runs") == 3 and type(passed) is int and 0 <= passed <= 3
                and (passed == 3) == (sb["verdict"] == "VALID_PASS"), "invalid 3-run sandbox evidence")
        for key in ("valid_line_coverage_pct", "valid_branch_coverage_pct"):
            require(type(sb.get(key)) in (int, float) and 0 <= sb[key] <= 100, f"invalid {key}")
        mu = rec.get(prefix + "mutation")
        details = rec.get(prefix + "mutation_details")
        require(isinstance(mu, dict) and isinstance(details, list) and len(details) == len(expected),
                "incomplete mutation details")
        require(all(isinstance(d, dict) for d in details) and
                {d.get("mutant_id") for d in details} == set(expected), "incorrect frozen mutant IDs")
        for d in details:
            template = expected[d["mutant_id"]]
            require(d.get("family") == template["family"] and d.get("operator") == template["operator"]
                    and type(d.get("killed")) is bool and type(d.get("is_line_covered")) is bool
                    and d.get("status") in {"KILLED", "KILLED_COLLECTION", "SURVIVED", "SUITE_FAILED"}
                    and d["killed"] == d["status"].startswith("KILLED"), "invalid mutant outcome")
            require((d["status"] == "SUITE_FAILED") == (sb["verdict"] != "VALID_PASS"),
                    "mutation status contradicts sandbox verdict")
        quantum = [d for d in details if d["family"] == "QUANTUM"]
        classical = [d for d in details if d["family"] == "CLASSICAL"]
        covered = [d for d in details if d["is_line_covered"]]
        for group, total, killed, pct, empty in (
            (details, "total_fixed_mutants", "killed_total", "fixed_mutation_score_pct", 0.0),
            (quantum, "quantum_fixed_mutants", "quantum_killed", "fixed_quantum_mutation_score_pct", None),
            (classical, "classical_fixed_mutants", "classical_killed", "fixed_classical_mutation_score_pct", None),
            (covered, "covered_fixed_mutants", "killed_on_covered", "cond_mutation_score_pct", 0.0),
        ):
            hits = sum(d["killed"] for d in group)
            require(type(mu.get(total)) is int and mu[total] == len(group)
                    and type(mu.get(killed)) is int and mu[killed] == hits, f"invalid {total}/{killed}")
            score = mu.get(pct)
            expected_pct = 100 * hits / len(group) if group else empty
            require(pct in mu and ((score is None and expected_pct is None) or
                    (type(score) in (int, float) and expected_pct is not None and
                     math.isclose(score, expected_pct, abs_tol=0.005001))), f"invalid {pct}")


def make_record(entry, arm, mod, grade, eq):
    rec = {k: mod[k] for k in ("module_import", "framework", "domain", "exec_lines", "branch_headers")}
    rec.update(schema=SCHEMA, status="complete", baseline=arm, freeze_id=entry["freeze_id"],
               generation_sha256=entry["sha256"], gen_meta=entry["gen_meta"], equiv_fp=eq,
               testcase_stats=grade["testcase_stats"])
    for prefix in ("", "passing_only_"):
        rec[prefix + "sandbox"] = grade[prefix + "sandbox"]
        scores = grade[prefix + "mutation"]
        rec[prefix + "mutation"] = {k: v for k, v in scores.items() if k != "details"}
        rec[prefix + "mutation_details"] = scores["details"]
    return rec


def validate_record(rec, entry, arm, mod, mutants, transforms):
    require(isinstance(rec, dict) and rec.get("schema") == SCHEMA and rec.get("status") == "complete"
            and rec.get("baseline") == arm and all(rec.get(k) == mod[k] for k in
                ("module_import", "framework", "domain", "exec_lines", "branch_headers"))
            and rec.get("generation_sha256") == entry["sha256"] and rec.get("freeze_id") == entry["freeze_id"]
            and rec.get("gen_meta") == entry["gen_meta"], "grade identity, schema or generation mismatch")
    require(rec.get("record_sha256") == digest({k: v for k, v in rec.items() if k != "record_sha256"}),
            "grade checksum mismatch")
    code = entry["codes"][arm]
    require(rec.get("suite_sha256") == hashlib.sha256(code.encode()).hexdigest(), "suite checksum mismatch")
    validate_metrics(rec, mutants)
    validate_eq(rec.get("equiv_fp"), code, transforms)
    if rec["equiv_fp"].get("status") == "not_applicable":
        require(rec["sandbox"]["verdict"] != "VALID_PASS" and rec["testcase_stats"]["passed"] == 0,
                "EqFP inapplicable despite passing tests")
    if entry.get("base_id"):
        require(isinstance(rec.get("p3_equiv_fp"), dict) and
                all(type(rec["p3_equiv_fp"].get(k)) is int for k in ("p3_total_fp", "p3_total_triggered")),
                "missing phase 3 EqFP")
    stats = rec.get("testcase_stats")
    require(isinstance(stats, dict) and all(type(stats.get(k)) is int and stats[k] >= 0
            for k in ("passed", "failed", "errors", "total"))
            and stats["passed"] + stats["failed"] + stats["errors"] == stats["total"], "invalid testcase stats")

