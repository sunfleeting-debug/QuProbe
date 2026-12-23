#!/usr/bin/env python3
"""Master Overnight Coordinator: Runs Stages 1 -> 2 -> 3 -> 4 sequentially (292 runs total).

Each stage is independently checkpointed, writes strictly to its own isolated output directory,
seals its own `POST_RUN_FINAL_SHA256.json`, and NEVER modifies any of the 10 existing sealed archives.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"
os.environ["PYTHONUTF8"] = "1"

BENCH_DIR = Path(__file__).resolve().parent

STAGES = [
    ("Stage 1: Qwen NoObs (20) + B5_200t+Q (20)", ["run_overnight_stage1.py", "--workers", "5"]),
    ("Stage 2: Real-Bugs-46 B2_coverup + B10_ach (92)", ["run_overnight_stage2_realbugs_sota.py", "--workers", "5"]),
    ("Stage 3: Unseen-20 Multi-Seed s101/s202 NoObs vs Full (80)", ["run_overnight_stage3_multiseed.py", "--workers", "5"]),
    ("Stage 4: Qwen 4 Top-Venue SOTA on Unseen-20 (80)", ["run_overnight_stage4_qwen_sota.py", "--workers", "5"]),
]


def main() -> int:
    t_all = time.perf_counter()
    results = []
    for title, cmd_tail in STAGES:
        print(f"\n{'='*78}\n[{datetime.now().isoformat(timespec='seconds')}] STARTING {title}\n{'='*78}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-B", "-u", str(BENCH_DIR / cmd_tail[0]), *cmd_tail[1:]],
            env=os.environ.copy(),
        )
        dt = (time.perf_counter() - t0) / 60.0
        results.append((title, proc.returncode, round(dt, 1)))
        print(f"\n[{datetime.now().isoformat(timespec='seconds')}] FINISHED {title} -> rc={proc.returncode} ({dt:.1f} min)", flush=True)
    tot_min = (time.perf_counter() - t_all) / 60.0
    print(f"\n{'='*78}\n[OVERNIGHT MASTER SUMMARY] total={tot_min:.1f} min", flush=True)
    for title, rc, dt in results:
        print(f"  rc={rc} | {dt:5.1f} min | {title}", flush=True)
    return 0 if all(rc == 0 for _, rc, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
