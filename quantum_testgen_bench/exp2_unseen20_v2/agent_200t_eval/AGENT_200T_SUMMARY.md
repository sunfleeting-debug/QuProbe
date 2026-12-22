# Unseen-20 B7 & B5 Relaxed Budget (200 Turns / 1800s, Windows Local 5-Key Proxy) Final Report

- Generated: `2026-12-22T09:32:00`
- Protocol: `Unseen-20` frozen 400 mutants (`114 QTM` + `286 CLS`), `DeepSeek`, `max_turns=200`, `timeout=1800s`, 5-key AIMD proxy (no CC Switch), isolated Docker (`sweagent-qrb/*`).
- Audit transparency: `B7_claude_code_200t / cirq.transformers.routing.route_circuit_cqc` hits a deterministic infinite loop on classical mutant `M017_CLS_LCR_L425` (`or` -> `and` disables SWAP-cycle breaker); 0 `QTM_*` mutants affected. Both strict `19/20` and audited `20/20` (conservative `M017=0`; upper-bound if `M017=1` adds +1 classical mutant only) are reported below.

## Table 1: Overall Scores

| Arm | VP | LC / BC | PO-Mut (400) | PO-QMut Micro / Macro (114) | Cond-QTM | CLS-QTM | Q-SemCov% | All-EqFP | Avg Calls (Hit>=200) | Empty / Leak | Avg Tok | QTM / 100k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B7_claude_code_200t (strict 19/20)` | 16/19 | 82.5% / 78.5% | **73.4%** (279/380) | **68.5%** / 67.6% (76/111) | 76/89 (85.4%) | +7.0pp | 70.0% (n=16) | 41.3% (85/206) | 53.4 (0/19) | 3 / 0 | 1705.5k | **0.23** |
| `B7_claude_code_200t (audited 20/20, M017=0)` | 17/20 | 83.3% / 79.5% | **74.0%** (296/400) | **69.3%** / 69.2% (79/114) | 79/92 (85.9%) | +6.6pp | 70.0% (n=16) | 38.4% (98/255) | 53.8 (0/20) | 3 / 0 | 1720.0k | **0.23** |
| `B5_swe_agent_200t (20/20)` | 11/20 | 63.9% / 61.1% | **57.0%** (228/400) | **47.4%** / 54.4% (54/114) | 54/63 (85.7%) | +13.5pp | 73.3% (n=11) | 26.6% (33/124) | 86.9 (0/20) | 7 / 0 | 3027.5k | **0.09** |

## Table 2: Paired Statistical Tests (Exact 20/20 Mutant Details)

| Comparison | ΔPO-QMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `QSemCov_Full vs B7_claude_code_200t (20/20 audited)` | +9.07pp `[-11.94, 31.14]` | `0.524475` | 8W/5T/7L | `53:55` (`p=0.9234`) | **`27:15`** (`p=0.08843`) |
| `QSemCov_Full vs B5_swe_agent_200t (20/20)` | +23.91pp `[4.33, 44.91]` | `0.032227` | 8W/9T/3L | `89:23` (`p=2.38e-10`) | **`42:5`** (`p=2.458e-08`) |
| `B7_claude_code_200t vs B7_claude_code_30t (20/20)` | +25.60pp `[5.75, 45.02]` | `0.026855` | 11W/8T/1L | `77:20` (`p=4.591e-09`) | **`31:3`** (`p=7.66e-07`) |
| `B5_swe_agent_200t vs B5_swe_agent_30t (20/20)` | +8.72pp `[-9.33, 27.5]` | `0.469727` | 7W/8T/5L | `54:54` (`p=1`) | **`18:16`** (`p=0.8642`) |
