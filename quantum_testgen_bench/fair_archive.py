"""Recover only complete suites observed by the host inside the trial window."""
import hashlib
import re
import time
from pathlib import Path
from exp2_run_store import atomic_json, read_json, require

class Archive:
    def __init__(self, folder, trial):
        require(bool(re.fullmatch("[a-f0-9]{32}",trial)), "bad trial id")
        self.root = Path(folder)/"snapshots"/trial
        self.trial = trial
        self.index = 0

    def save(self, code):
        observed = time.monotonic_ns()
        self.index += 1
        path = self.root/f"{self.index:08d}.json"
        require(not path.exists(),"snapshot reuse")
        atomic_json(path, dict(trial=self.trial, observed=observed, code=code,
                               sha256=hashlib.sha256(code.encode()).hexdigest()))

    def recover(self, start, deadline):
        from agent_relay import SuiteSnapshots
        require(0 < start < deadline,"bad interval")
        eligible = []
        for path in self.root.glob("*.json"):
            row = read_json(path)
            require(row["trial"]==self.trial,"snapshot trial mismatch")
            if not start <= row["observed"] < deadline:
                continue
            code = row["code"]
            require(hashlib.sha256(code.encode()).hexdigest()==row["sha256"],"snapshot checksum")
            check = SuiteSnapshots()
            check.observe(code)
            require(bool(check.latest),"invalid suite")
            eligible.append((row["observed"],path.name,row))
        return max(eligible)[2] if eligible else None

from contextvars import ContextVar
current = ContextVar("trial_archive", default=None)

def save_full(snippets=None, *, code=None):
    archive=current.get()
    if archive is None:
        return
    if code is None:
        from run_exp2_eval import merge_test_snippets_safe
        code=merge_test_snippets_safe(list(snippets))
    from agent_relay import SuiteSnapshots
    SuiteSnapshots(archive).observe(code)

def ledger(archive, guard, method):
    if archive is None:
        return
    atomic_json(archive.root/"usage.state",dict(
        trial=archive.trial,method=method,limit=guard.limit,settled=guard.used,
        pending=guard.pending,violations=guard.violations,
        total_tokens=None if guard.pending or guard.violations else guard.used))

def usage(archive):
    path=archive.root/"usage.state"
    if not path.exists():
        return dict(status="unknown",total_tokens=None)
    row=read_json(path)
    require(row["trial"]==archive.trial,"usage trial mismatch")
    row["status"]="unresolved" if row["total_tokens"] is None else "settled"
    return row
