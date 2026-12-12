# Battlefield 2A — Real Historical Quantum Bugs (progress, `DeepSeek`)

- Generated 2026-12-11T22:27:45. Selected 46 bugs across 4 arms. Recorded 13 evaluation issues and 0 legacy records.
- **Protocol**: Explicitly **Regression Protection** (`Post-Fix -> Pre-Fix Replay`, same as DSpot / Meta ACH). Generators see ONLY `fix_commit` focal source; strict `3/3 PASS` on `fix_commit` -> `3/3 clean FAIL (rc==1)` on `base_commit` + `Equiv-FP%` on `fix_commit`.

## Table 1: Overall & Stratified Detection (`PO 3/3 P->F` & `Full 3/3 P->F` & `Equiv-FP%`)

| Arm | n | Fix 3/3 PASS | **All (PO / Full)** | Quantum-core | Framework-eng | Disjoint | All-EqFP | P3-EqFP | Avg Tok (P3) | Diag(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 44 | 44/44 (100.0%) | **15/44 (34.1%)** / 15 | **10/29 (34.5%)** | 5/15 (33.3%) | 13/42 (31.0%) | 40/229 (17.5%) | N/A | 58.3k | 0.0s |
| `FixedContract_EqGate` | 44 | 44/44 (100.0%) | **16/44 (36.4%)** / 16 | **11/29 (37.9%)** | 5/15 (33.3%) | 14/42 (33.3%) | incomplete (1/44) | incomplete (1/44) | 88.7k (30.4k) | 10.0s |
| `QSemCov_no_EqGate` | 41 | 41/41 (100.0%) | **15/41 (36.6%)** / 15 | **9/26 (34.6%)** | 6/15 (40.0%) | 13/39 (33.3%) | 315/826 (38.1%) | 275/597 (46.1%) | 120.5k (63.1k) | 15.2s |
| `QSemCov_Full` | 43 | 43/43 (100.0%) | **18/43 (41.9%)** / 18 | **11/28 (39.3%)** | 7/15 (46.7%) | 16/41 (39.0%) | 42/449 (9.4%) | 2/220 (0.9%) | 118.4k (58.9k) | 26.4s |

## Table 2: Paired Exact McNemar Tests (`QSemCov_Full` vs Every Competitor, `PO 3/3 P->F`)

| Comparator | Shared n | All Bugs (both / only_QSemCov_Full : only_other, p) | **`quantum-core` (only_QSemCov_Full : only_other, p)** | `framework-eng` (only_QSemCov_Full : only_other, p) |
| :--- | :---: | :---: | :---: | :---: |
| `BASE` | 43 | 14 / **4:0** (`p=0.1250`) | **2:0** (`p=0.5000`) | 2:0 (`p=0.5000`) |
| `FixedContract_EqGate` | 43 | 14 / **4:1** (`p=0.3750`) | **2:1** (`p=1.0000`) | 2:0 (`p=0.5000`) |
| `QSemCov_no_EqGate` | 41 | 15 / **3:0** (`p=0.2500`) | **2:0** (`p=0.5000`) | 1:0 (`p=1.0000`) |

## Table 3: Breakdown by Framework & Replay Tier (`PO 3/3 P->F`)

| Arm | Qiskit | QuTiP | PennyLane | Cirq | T1 Dual-Commit | T2A Rev-Patch | T2B Local |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 6/20 | 4/12 | 3/8 | 2/4 | 5/12 | 2/6 | 8/26 |
| `FixedContract_EqGate` | 6/20 | 5/12 | 3/8 | 2/4 | 5/12 | 2/6 | 9/26 |
| `QSemCov_no_EqGate` | 6/19 | 4/10 | 3/8 | 2/4 | 5/12 | 3/6 | 7/23 |
| `QSemCov_Full` | 8/19 | 4/12 | 4/8 | 2/4 | 6/12 | 3/6 | 9/25 |

