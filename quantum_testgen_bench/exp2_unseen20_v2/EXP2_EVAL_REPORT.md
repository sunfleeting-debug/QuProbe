# Experiment 2 — Hard-Tier Quantum Evaluation Report (`DeepSeek`)

- **Generated**: `2026-12-11T14:09:13` | **Modules**: `20` | **Status**: complete (0 missing or invalid pairs)
- **Frozen Mutant Pool**: `400` total (`114` `QTM_*` quantum + `286` `CLS_*` classical), generated with Bug #2-fixed `quantum_mutator.py`
- **Grading Protocol**: Bug #1 v2 expression-line conditional coverage (`raw_executed_lines` + AST span), 3x isolated rerun (`Suite 3/3`), Passing-Only (`PO-*`), AND Independent Semantic-Equivalence False-Positive Rate (`Equiv-FP%` with disjoint angles `0.91` / `0.77,-1.11` + unseen `EQ_CIRCUIT_TRANSPILE_REWRITE`).

## Table 1: Overall Main Results (RQ1 & RQ2 Ablation Ladder)

| Method | n | Suite 3/3 | PO-LCov / BCov | **PO-Mut Micro (Macro)** | **PO-QMut Micro (Macro)** | **PO-Cond (Cond-QTM)** | All-EqFP | P3-EqFP | Unseen Transpile-FP | Avg Tok (P3 Tok) | Diag(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 20 | 100.0% | 86.0% / 76.8% | **62.0%** (248/400; macro 62.0%) | **55.3%** (63/114; macro 53.1%) | 71.0% (64.3%) | 146/252 (57.9%) | N/A | 2/67 (3.0%) | 56.8k | 0.0s |
| `BASE_Extra4` | 20 | 100.0% | 86.8% / 77.5% | **63.2%** (253/400; macro 63.2%) | **56.1%** (64/114; macro 54.1%) | 68.9% (62.7%) | 161/292 (55.1%) | 15/40 (37.5%) | 3/78 (3.8%) | 80.9k (24.1k) | 0.0s |
| `G2_clean_fresh` | 20 | 100.0% | 86.1% / 77.0% | **66.2%** (265/400; macro 66.2%) | **65.8%** (75/114; macro 65.0%) | 75.7% (76.5%) | 166/291 (57.0%) | 20/39 (51.3%) | 2/75 (2.7%) | 87.5k (30.7k) | 0.0s |
| `FixedContract_EqGate` | 20 | 100.0% | 88.1% / 79.0% | **69.2%** (277/400; macro 69.2%) | **70.2%** (80/114; macro 68.2%) | 75.3% (78.4%) | 146/283 (51.6%) | 0/31 (0.0%) | 2/75 (2.7%) | 90.5k (33.7k) | 12.0s |
| `QSemCov_no_EqGate` | 20 | 100.0% | 89.4% / 81.9% | **73.8%** (295/400; macro 73.8%) | **79.0%** (90/114; macro 79.2%) | 82.1% (86.5%) | 177/525 (33.7%) | 31/273 (11.4%) | 6/175 (3.4%) | 112.5k (55.7k) | 20.5s |
| `QSemCov_Full` | 20 | 100.0% | 91.9% / 84.4% | **73.5%** (294/400; macro 73.5%) | **79.8%** (91/114; macro 78.3%) | 77.5% (82.0%) | 147/475 (30.9%) | 1/223 (0.4%) | 3/158 (1.9%) | 113.6k (56.8k) | 30.5s |

## Table 2: Paired Statistical Comparisons (`QSemCov_Full` vs Every Competitor)

| Comparator | Shared n | ΔPO-QMut [95% Boot CI] | Wilc p (Holm / BH-FDR) | ΔPO-Mut [95% Boot CI] | McNemar Total (only_QSemCov_Full : only_other, p) | McNemar QTM (only_QSemCov_Full : only_other, p) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 20 (Q=20) | +25.2pp [+12.5, +38.8] | 0.001953 (0.009766 / 0.004883) | +11.5pp [+6.2, +17.2] | 46:0 (p=2.842e-14) | 28:0 (p=7.451e-09) |
| `BASE_Extra4` | 20 (Q=20) | +24.2pp [+11.8, +37.7] | 0.001953 (0.009766 / 0.004883) | +10.2pp [+5.0, +16.0] | 43:2 (p=5.889e-11) | 27:0 (p=1.49e-08) |
| `G2_clean_fresh` | 20 (Q=20) | +13.3pp [+3.5, +24.0] | 0.03125 (0.09375 / 0.05208) | +7.2pp [+3.2, +11.8] | 31:2 (p=1.309e-07) | 17:1 (p=0.000145) |
| `FixedContract_EqGate` | 20 (Q=20) | +10.2pp [+1.5, +19.7] | 0.04688 (0.09375 / 0.05859) | +4.2pp [-0.5, +9.2] | 25:8 (p=0.004551) | 14:3 (p=0.01273) |
| `QSemCov_no_EqGate` | 20 (Q=20) | -0.9pp [-7.0, +4.5] | 1 (1 / 1) | -0.2pp [-5.5, +4.2] | 15:16 (p=1) | 6:5 (p=1) |

## Table 3: Within-Quantum `CLS` vs `QTM_*` Gap Closing

| Method | Pooled `CLS` Kill | Pooled `QTM_*` Kill | **Within-Quantum Gap (`CLS − QTM`)** |
| :--- | :---: | :---: | :---: |
| `BASE` | 185/286 (64.7%) | 63/114 (55.3%) | **+9.4pp** |
| `BASE_Extra4` | 189/286 (66.1%) | 64/114 (56.1%) | **+9.9pp** |
| `G2_clean_fresh` | 190/286 (66.4%) | 75/114 (65.8%) | **+0.6pp** |
| `FixedContract_EqGate` | 197/286 (68.9%) | 80/114 (70.2%) | **-1.3pp** |
| `QSemCov_no_EqGate` | 205/286 (71.7%) | 90/114 (79.0%) | **-7.3pp** |
| `QSemCov_Full` | 203/286 (71.0%) | 91/114 (79.8%) | **-8.8pp** |

## Table 4: Per-Quantum-Operator Kill Breakdown

| Method | `QTM_CONJ_DAG_DROP` | `QTM_GATE_SWAP` | `QTM_PHASE_SIGN_FLIP` | `QTM_QUBIT_ARG_SWAP` |
| :--- | :---: | :---: | :---: | :---: |
| `BASE` | 16/37 (43.2%) | 17/25 (68.0%) | 28/48 (58.3%) | 2/4 (50.0%) |
| `BASE_Extra4` | 17/37 (45.9%) | 17/25 (68.0%) | 28/48 (58.3%) | 2/4 (50.0%) |
| `G2_clean_fresh` | 20/37 (54.1%) | 18/25 (72.0%) | 35/48 (72.9%) | 2/4 (50.0%) |
| `FixedContract_EqGate` | 23/37 (62.2%) | 17/25 (68.0%) | 38/48 (79.2%) | 2/4 (50.0%) |
| `QSemCov_no_EqGate` | 30/37 (81.1%) | 20/25 (80.0%) | 38/48 (79.2%) | 2/4 (50.0%) |
| `QSemCov_Full` | 27/37 (73.0%) | 22/25 (88.0%) | 40/48 (83.3%) | 2/4 (50.0%) |

## Table 5: Documented-Contract Equivalence Breakdown (`FP/Checks (TrigMods)` + Separate `CONTRACT_UNCERTAIN`)

| Method | Gauge-Free State (`0.91`) | Degenerate Eigenspace `U(m)` | Circuit Phase (`0.91`) | Kraus Mix (`0.77,-1.11`) | **Unseen Transpile Rewrite** | `CONTRACT_UNCERTAIN` *(Disputed, Non-FP)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 0/0 (m=0) | 0/0 (m=0) | 138/160 (86.2%, m=3) | 6/25 (24.0%, m=1) | 2/67 (3.0%, m=1) | 2/13 (m=2) |
| `BASE_Extra4` | 0/0 (m=0) | 0/0 (m=0) | 148/181 (81.8%, m=3) | 10/33 (30.3%, m=1) | 3/78 (3.8%, m=1) | 4/21 (m=2) |
| `G2_clean_fresh` | 0/0 (m=0) | 0/0 (m=0) | 153/183 (83.6%, m=3) | 11/33 (33.3%, m=1) | 2/75 (2.7%, m=1) | 2/19 (m=2) |
| `FixedContract_EqGate` | 0/0 (m=0) | 0/0 (m=0) | 138/174 (79.3%, m=3) | 6/34 (17.6%, m=1) | 2/75 (2.7%, m=1) | 3/21 (m=2) |
| `QSemCov_no_EqGate` | 0/0 (m=0) | 0/0 (m=0) | 150/295 (50.8%, m=3) | 21/55 (38.2%, m=1) | 6/175 (3.4%, m=1) | 2/37 (m=2) |
| `QSemCov_Full` | 0/0 (m=0) | 0/0 (m=0) | 138/276 (50.0%, m=3) | 6/41 (14.6%, m=1) | 3/158 (1.9%, m=1) | 7/30 (m=2) |

## Table 6: Equivalent-Mutant Sensitivity Analysis

- Clean non-flagged `QTM_*` (excluding `HERMITIAN_CONTRACT_REVIEW`/`SUB_EPSILON_REVIEW`): **`113/114`** | Provably-killable union `QTM_*` (`>=1` method killed): **`99/114`**

| Method | Full `QTM_*` | Clean Non-Flagged `QTM_*` | Provably-Killable Union `QTM_*` |
| :--- | :---: | :---: | :---: |
| `BASE` | 63/114 (55.3%) | 63/113 (55.8%) | 63/99 (63.6%) |
| `BASE_Extra4` | 64/114 (56.1%) | 64/113 (56.6%) | 64/99 (64.7%) |
| `G2_clean_fresh` | 75/114 (65.8%) | 75/113 (66.4%) | 75/99 (75.8%) |
| `FixedContract_EqGate` | 80/114 (70.2%) | 80/113 (70.8%) | 80/99 (80.8%) |
| `QSemCov_no_EqGate` | 90/114 (79.0%) | 90/113 (79.7%) | 90/99 (90.9%) |
| `QSemCov_Full` | 91/114 (79.8%) | 91/113 (80.5%) | 91/99 (91.9%) |

## Table 7: Per-Framework Breakdown (`PO-Mut / PO-QMut`)

| Method | pennylane | qutip | qiskit | cirq |
| :--- | :---: | :---: | :---: | :---: |
| `BASE` | 64.0% / 61.0% (5) | 46.0% / 22.9% (5) | 59.0% / 44.0% (5) | 79.0% / 84.7% (5) |
| `BASE_Extra4` | 65.0% / 61.0% (5) | 47.0% / 22.9% (5) | 60.0% / 48.0% (5) | 81.0% / 84.7% (5) |
| `G2_clean_fresh` | 66.0% / 65.0% (5) | 56.0% / 45.0% (5) | 62.0% / 52.0% (5) | 81.0% / 98.0% (5) |
| `FixedContract_EqGate` | 66.0% / 65.0% (5) | 63.0% / 53.6% (5) | 65.0% / 56.0% (5) | 83.0% / 98.0% (5) |
| `QSemCov_no_EqGate` | 70.0% / 73.0% (5) | 66.0% / 72.0% (5) | 75.0% / 74.0% (5) | 84.0% / 98.0% (5) |
| `QSemCov_Full` | 75.0% / 79.0% (5) | 66.0% / 68.3% (5) | 71.0% / 68.0% (5) | 82.0% / 98.0% (5) |

## Table 8: `QSemCov_Full` White-Box Semantic Coverage & Execution-Side EqGate Telemetry

- Modules with Q-SemCov obligations: `19` | Mean Q-SemCov: `52.6%` (`BASE`) → **`74.2%`** (`QSemCov_Full`) | Observer errors: `0` | EqGate rejected tests routed to repair: `33` | Gate statuses: `{"NOT_RUN": 16, "NOT_TRIGGERED": 54, "VERIFIED_CLEAN": 2, "REJECTED_SOME": 8}`

## Reproducibility Bundle (0-API Offline Verification)

- Rebuild command: `python quantum_testgen_bench/run_exp2_eval.py --report-only --out-dir <DIR>`

