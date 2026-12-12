# Experiment 2 — Hard-Tier Quantum Evaluation Report (`DeepSeek`)

- **Generated**: `2026-12-12T06:34:01` | **Modules**: `20` | **Status**: incomplete (4 missing or invalid pairs)
- **Frozen Mutant Pool**: `400` total (`114` `QTM_*` quantum + `286` `CLS_*` classical), generated with Bug #2-fixed `quantum_mutator.py`
- **Grading Protocol**: Bug #1 v2 expression-line conditional coverage (`raw_executed_lines` + AST span), 3x isolated rerun (`Suite 3/3`), Passing-Only (`PO-*`), AND Independent Semantic-Equivalence False-Positive Rate (`Equiv-FP%` with disjoint angles `0.91` / `0.77,-1.11` + unseen `EQ_CIRCUIT_TRANSPILE_REWRITE`).

## Table 1: Overall Main Results (RQ1 & RQ2 Ablation Ladder)

| Method | n | Suite 3/3 | PO-LCov / BCov | **PO-Mut Micro (Macro)** | **PO-QMut Micro (Macro)** | **PO-Cond (Cond-QTM)** | All-EqFP | P3-EqFP | Unseen Transpile-FP | Avg Tok (P3 Tok) | Diag(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | 20 | 100.0% | 92.2% / 86.8% | **57.5%** (230/400; macro 57.5%) | **46.5%** (53/114; macro 45.5%) | 63.2% (52.5%) | 28/354 (7.9%) | N/A | 3/149 (2.0%) | 317.8k | 0.0s |
| `B3_testweaver` | 19 | 100.0% | 94.7% / 88.2% | **61.0%** (232/380; macro 61.0%) | **56.0%** (61/109; macro 53.1%) | 66.2% (64.2%) | 24/133 (18.0%) | N/A | 0/36 (0.0%) | 223.4k | 0.0s |
| `B9_advertest_raw` | 17 | 5.9% | 91.6% / 83.0% | **67.7%** (230/340; macro 67.7%) | **52.6%** (51/97; macro 52.5%) | 72.0% (59.3%) | 44/238 (18.5%) | N/A | 4/77 (5.2%) | 385.8k | 0.0s |
| `B9_advertest` | 17 | 100.0% | 91.6% / 83.0% | **67.3%** (229/340; macro 67.3%) | **52.6%** (51/97; macro 52.5%) | 71.7% (59.3%) | 44/238 (18.5%) | N/A | 4/77 (5.2%) | 385.8k | 0.0s |
| `B10_ach` | 20 | 100.0% | 87.6% / 78.0% | **62.2%** (249/400; macro 62.2%) | **53.5%** (61/114; macro 47.9%) | 67.8% (61.0%) | 54/175 (30.9%) | N/A | 0/56 (0.0%) | 110.5k | 0.0s |

## Table 3: Within-Quantum `CLS` vs `QTM_*` Gap Closing

| Method | Pooled `CLS` Kill | Pooled `QTM_*` Kill | **Within-Quantum Gap (`CLS − QTM`)** |
| :--- | :---: | :---: | :---: |
| `B2_coverup` | 177/286 (61.9%) | 53/114 (46.5%) | **+15.4pp** |
| `B3_testweaver` | 171/271 (63.1%) | 61/109 (56.0%) | **+7.1pp** |
| `B9_advertest_raw` | 179/243 (73.7%) | 51/97 (52.6%) | **+21.1pp** |
| `B9_advertest` | 178/243 (73.2%) | 51/97 (52.6%) | **+20.7pp** |
| `B10_ach` | 188/286 (65.7%) | 61/114 (53.5%) | **+12.2pp** |

## Table 4: Per-Quantum-Operator Kill Breakdown

| Method | `QTM_CONJ_DAG_DROP` | `QTM_GATE_SWAP` | `QTM_PHASE_SIGN_FLIP` | `QTM_QUBIT_ARG_SWAP` |
| :--- | :---: | :---: | :---: | :---: |
| `B2_coverup` | 16/37 (43.2%) | 13/25 (52.0%) | 22/48 (45.8%) | 2/4 (50.0%) |
| `B3_testweaver` | 14/36 (38.9%) | 17/25 (68.0%) | 28/44 (63.6%) | 2/4 (50.0%) |
| `B9_advertest_raw` | 16/33 (48.5%) | 15/25 (60.0%) | 19/35 (54.3%) | 1/4 (25.0%) |
| `B9_advertest` | 16/33 (48.5%) | 15/25 (60.0%) | 19/35 (54.3%) | 1/4 (25.0%) |
| `B10_ach` | 16/37 (43.2%) | 12/25 (48.0%) | 31/48 (64.6%) | 2/4 (50.0%) |

## Table 5: Documented-Contract Equivalence Breakdown (`FP/Checks (TrigMods)` + Separate `CONTRACT_UNCERTAIN`)

| Method | Gauge-Free State (`0.91`) | Degenerate Eigenspace `U(m)` | Circuit Phase (`0.91`) | Kraus Mix (`0.77,-1.11`) | **Unseen Transpile Rewrite** | `CONTRACT_UNCERTAIN` *(Disputed, Non-FP)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | 0/0 (m=0) | 0/0 (m=0) | 8/173 (4.6%, m=3) | 17/32 (53.1%, m=1) | 3/149 (2.0%, m=1) | 5/11 (m=2) |
| `B3_testweaver` | 0/0 (m=0) | 0/0 (m=0) | 8/51 (15.7%, m=2) | 16/46 (34.8%, m=1) | 0/36 (0.0%, m=1) | 6/21 (m=2) |
| `B9_advertest_raw` | 0/0 (m=0) | 0/0 (m=0) | 19/124 (15.3%, m=2) | 21/37 (56.8%, m=1) | 4/77 (5.2%, m=1) | 0/5 (m=1) |
| `B9_advertest` | 0/0 (m=0) | 0/0 (m=0) | 19/124 (15.3%, m=2) | 21/37 (56.8%, m=1) | 4/77 (5.2%, m=1) | 0/5 (m=1) |
| `B10_ach` | 0/0 (m=0) | 0/0 (m=0) | 38/76 (50.0%, m=3) | 16/43 (37.2%, m=1) | 0/56 (0.0%, m=1) | 2/20 (m=2) |

## Table 6: Equivalent-Mutant Sensitivity Analysis

- Clean non-flagged `QTM_*` (excluding `HERMITIAN_CONTRACT_REVIEW`/`SUB_EPSILON_REVIEW`): **`113/114`** | Provably-killable union `QTM_*` (`>=1` method killed): **`84/114`**

| Method | Full `QTM_*` | Clean Non-Flagged `QTM_*` | Provably-Killable Union `QTM_*` |
| :--- | :---: | :---: | :---: |
| `B2_coverup` | 53/114 (46.5%) | 53/113 (46.9%) | 53/84 (63.1%) |
| `B3_testweaver` | 61/109 (56.0%) | 61/108 (56.5%) | 61/84 (72.6%) |
| `B9_advertest_raw` | 51/97 (52.6%) | 51/96 (53.1%) | 51/77 (66.2%) |
| `B9_advertest` | 51/97 (52.6%) | 51/96 (53.1%) | 51/77 (66.2%) |
| `B10_ach` | 61/114 (53.5%) | 61/113 (54.0%) | 61/84 (72.6%) |

## Table 7: Per-Framework Breakdown (`PO-Mut / PO-QMut`)

| Method | pennylane | qutip | qiskit | cirq |
| :--- | :---: | :---: | :---: | :---: |
| `B2_coverup` | 49.0% / 38.3% (5) | 47.0% / 24.9% (5) | 58.0% / 44.0% (5) | 76.0% / 74.7% (5) |
| `B3_testweaver` | 57.0% / 46.3% (5) | 41.2% / 19.4% (4) | 66.0% / 52.0% (5) | 76.0% / 88.0% (5) |
| `B9_advertest_raw` | 61.0% / 46.3% (5) | 61.7% / 57.1% (3) | 67.0% / 48.0% (5) | 81.2% / 62.5% (4) |
| `B9_advertest` | 61.0% / 46.3% (5) | 60.0% / 57.1% (3) | 67.0% / 48.0% (5) | 81.2% / 62.5% (4) |
| `B10_ach` | 59.0% / 56.6% (5) | 51.0% / 28.9% (5) | 60.0% / 48.0% (5) | 79.0% / 58.0% (5) |

## Reproducibility Bundle (0-API Offline Verification)

- Rebuild command: `python quantum_testgen_bench/run_exp2_eval.py --report-only --out-dir <DIR>`

