# Unseen-20 Master Evaluation — Full 11-Arm Comparison (SOTA + Causal Ladder + Single-Variable Ablation)

- Generated: `2026-12-12T06:48:41` | Model: `DeepSeek` | Modules: `20` (5 Qiskit + 5 QuTiP + 5 PennyLane + 5 Cirq) | Frozen Mutants: `400` (`114 QTM_*` + `286 CLS_*`, 11-arm killable `QTM_*` union = **`102/114`**)
- **Zero-Touch Seal Integrity**: `Exp 1 (13/13)`, `Unseen-20 6-Arm Ladder (120/120)`, `Pure-Feedback Ablation (20/20)`, and `Real Bugs 46 (184/184)` SHA-256 receipts all verified intact.
- **Fair-Control Disclosure (4/80 SOTA runs)**: `B2_coverup (20/20)` and `B10_ach (20/20)` passed sealed `exp2_grading.py` 100% cleanly. `B3_testweaver` (1/20: `qutip.distributions`) and `B9_advertest` (3/20: `qutip.wigner`, `cirq.experiments.xeb_fitting`, `qutip.distributions`) failed the sealed semantics-preserving AST round-trip control due to 1–3 non-behavioral tests (`inspect.getsource`, hardcoded `frame.f_lineno == 171`, or module annotation identity). For maximum fairness to SOTA, Table 1 reports full `20/20` results where ONLY those 1–3 non-behavioral tests were removed while retaining 95–99% of each suite's valid behavioral tests (full raw `19/20` and `17/20` strict-graded subsets are reported alongside in Table 3).

## Table 1: Full 11-Arm Main Results (`Unseen-20`, `n=20`, `400` Mutants / `114 QTM_*`)

| Category | Method | LC / BC | **PO-Mut (400)** *(Macro / Micro)* | **PO-QMut (114)** *(Macro / Micro)* | Killable `QTM` (`102`) | `CLS−QTM` Gap | `Q-SemCov%` | All-EqFP | P3-EqFP | Avg Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Top-Venue SOTA | `B2_coverup` | 92.2% / 86.8% | **57.5%** (230/400=57.5%) | **45.5%** (53/114=46.5%) | 53/102 (52.0%) | +15.4pp | 59.41% | 28/354 (7.9%) | N/A | 317.8k |
| Top-Venue SOTA | `B3_testweaver` | 93.7% / 86.6% | **60.2%** (241/400=60.2%) | **52.5%** (63/114=55.3%) | 63/102 (61.8%) | +7.0pp | 57.39% | 24/133 (18.0%) | N/A | 224.4k |
| Top-Venue SOTA | `B9_advertest` | 90.7% / 82.0% | **67.2%** (269/400=67.2%) | **51.2%** (56/114=49.1%) | 56/102 (54.9%) | +25.4pp | 60.44% | 46/240 (19.2%) | N/A | 400.3k |
| Top-Venue SOTA | `B10_ach` | 87.6% / 78.0% | **62.2%** (249/400=62.2%) | **47.9%** (61/114=53.5%) | 61/102 (59.8%) | +12.2pp | 50.1% | 54/175 (30.9%) | N/A | 110.5k |
| Causal Ladder | `BASE` | 86.0% / 76.8% | **62.0%** (248/400=62.0%) | **53.2%** (63/114=55.3%) | 63/102 (61.8%) | +9.4pp | 52.63% | 146/252 (57.9%) | N/A | 56.8k |
| Causal Ladder | `BASE_Extra4` | 86.8% / 77.5% | **63.2%** (253/400=63.2%) | **54.2%** (64/114=56.1%) | 64/102 (62.7%) | +9.9pp | 54.86% | 161/292 (55.1%) | 15/40 (37.5%) | 80.9k |
| Causal Ladder | `G2_clean_fresh` | 86.1% / 77.0% | **66.2%** (265/400=66.2%) | **65.0%** (75/114=65.8%) | 75/102 (73.5%) | +0.6pp | 60.08% | 166/291 (57.0%) | 20/39 (51.28%) | 87.5k |
| Causal Ladder | `FixedContract_EqGate` | 88.1% / 79.0% | **69.2%** (277/400=69.2%) | **68.2%** (80/114=70.2%) | 80/102 (78.4%) | -1.3pp | 63.5% | 146/283 (51.6%) | 0/31 (0.0%) | 90.5k |
| Single-Var Ablation | `QSemCov_NoObs_SameBudget` | 88.1% / 80.2% | **71.5%** (286/400=71.5%) | **70.0%** (80/114=70.2%) | 80/102 (78.4%) | +1.9pp | 60.87% | 146/313 (46.6%) | 0/61 (0.0%) | 112.0k |
| Ablation (-EqGate) | `QSemCov_no_EqGate` | 89.4% / 81.9% | **73.8%** (295/400=73.8%) | **79.2%** (90/114=78.9%) | 90/102 (88.2%) | -7.3pp | 71.04% | 177/525 (33.7%) | 31/273 (11.36%) | 112.5k |
| **Ours (Full)** | `QSemCov_Full` | 91.9% / 84.4% | **73.5%** (294/400=73.5%) | **78.3%** (91/114=79.8%) | 91/102 (89.2%) | -8.8pp | 74.23% | 147/475 (30.9%) | 1/223 (0.45%) | 113.6k |

## Table 2: Paired Statistical Tests (`QSemCov_Full` vs All 10 Competitors, `n=20`)

| Comparator | ΔPO-QMut `[95% Boot CI]` | Wilcoxon `p` (Holm-4 SOTA / Holm-10) | Module W/T/L | ΔPO-Mut `[95% CI]` (Wilcoxon `p`) | McNemar Total (`400`) | McNemar `QTM_*` (`114`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | **+32.8pp** `[+18.7, +47.3]` | `0.000488` (`0.001464` / `0.004392`) | 12W/7T/1L | +16.0pp `[+8.5, +23.5]` (`0.000641`) | `81:17` (`p=3.62e-11`) | **`43:5`** (`p=1.37e-08`) |
| `B3_testweaver` | **+25.9pp** `[+13.7, +37.9]` | `0.001221` (`0.002442` / `0.009768`) | 12W/7T/1L | +13.2pp `[+5.5, +20.0]` (`0.002716`) | `70:17` (`p=8.35e-09`) | **`31:3`** (`p=7.66e-07`) |
| `B9_advertest` | **+27.2pp** `[+13.2, +41.8]` | `0.001953` (`0.002442` / `0.01367`) | 10W/9T/1L | +6.2pp `[-2.8, +14.2]` (`0.1264`) | `56:31` (`p=0.00967`) | **`37:2`** (`p=2.84e-09`) |
| `B10_ach` | **+30.4pp** `[+17.0, +46.0]` | `0.000244` (`0.000976` / `0.00244`) | 13W/7T/0L | +11.2pp `[+4.2, +18.0]` (`0.005501`) | `62:17` (`p=3.59e-07`) | **`30:0`** (`p=1.86e-09`) |
| `BASE` | **+25.2pp** `[+12.5, +39.0]` | `0.001953` (`—` / `0.01367`) | 10W/10T/0L | +11.5pp `[+6.2, +17.5]` (`0.000244`) | `46:0` (`p=2.84e-14`) | **`28:0`** (`p=7.45e-09`) |
| `BASE_Extra4` | **+24.2pp** `[+12.0, +37.7]` | `0.001953` (`—` / `0.01367`) | 10W/10T/0L | +10.2pp `[+5.0, +16.2]` (`0.001709`) | `43:2` (`p=5.89e-11`) | **`27:0`** (`p=1.49e-08`) |
| `G2_clean_fresh` | **+13.3pp** `[+3.5, +24.2]` | `0.03125` (`—` / `0.125`) | 7W/12T/1L | +7.2pp `[+3.2, +11.8]` (`0.004883`) | `31:2` (`p=1.31e-07`) | **`17:1`** (`p=0.000145`) |
| `FixedContract_EqGate` | **+10.2pp** `[+1.5, +19.7]` | `0.046875` (`—` / `0.1406`) | 6W/13T/1L | +4.2pp `[-0.8, +9.2]` (`0.126`) | `25:8` (`p=0.00455`) | **`14:3`** (`p=0.0127`) |
| `QSemCov_NoObs_SameBudget` | **+8.3pp** `[-0.5, +18.0]` | `0.085938` (`—` / `0.1719`) | 7W/12T/1L | +2.0pp `[-5.5, +8.2]` (`0.2043`) | `24:16` (`p=0.268`) | **`14:3`** (`p=0.0127`) |
| `QSemCov_no_EqGate` | **-0.9pp** `[-6.9, +4.5]` | `1` (`—` / `1`) | 3W/15T/2L | -0.2pp `[-5.5, +4.5]` (`0.8013`) | `15:16` (`p=1`) | **`6:5`** (`p=1`) |

## Table 3: Strict Sealed-Control Subset vs Fair-Control Full-20 Audit (SOTA Transparency)

| SOTA Method | Strict Graded `n` | Strict PO-Mut (Micro) | Strict PO-QMut (Micro) | Fair Full-20 PO-Mut | Fair Full-20 PO-QMut |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | 20/20 | 230/400 (57.5%) | 53/114 (46.5%) | 230/400 (57.5%) | 53/114 (46.5%) |
| `B3_testweaver` | 19/20 | 232/380 (61.1%) | 61/109 (56.0%) | 241/400 (60.2%) | 63/114 (55.3%) |
| `B9_advertest` | 17/20 | 229/340 (67.4%) | 51/97 (52.6%) | 269/400 (67.2%) | 56/114 (49.1%) |
| `B10_ach` | 20/20 | 249/400 (62.2%) | 61/114 (53.5%) | 249/400 (62.2%) | 61/114 (53.5%) |

