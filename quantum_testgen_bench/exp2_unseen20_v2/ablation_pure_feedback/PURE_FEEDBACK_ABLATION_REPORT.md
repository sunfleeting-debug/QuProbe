# Pure White-Box Feedback Single-Variable Ablation (`QSemCov_Full` vs `QSemCov_NoObs_SameBudget`)

- **Status**: `complete` (`20/20` modules) | **Generated**: `2026-12-11T15:52:29`
- **Matched Controls**: Identical frozen `BASE`, `p3_budget=4`, Attempt-2 continuation after pass, Round-2 uncovered-branch hints, generic semantic non-degeneracy rules, `SHARED_QUANTUM_TOOLBOX`, `EQUIVALENCE_SAFE_ASSERTION_RULES`, and Stage 3b `EqGate`. **ONLY difference**: live white-box `Q-SemCov` per-line/per-key dynamic runtime feedback!

| Arm | PO-LCov / BCov | **PO-Mut (`400`)** | **PO-QMut (`114`)** | P3-EqFP | Avg P3 Calls | **Avg P3 Tok** | Diag(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 86.0% / 76.8% | **62.0%** (248/400) | **55.3%** (63/114; macro 53.1%) | N/A | 0.00 | **0.0k** | 0.0s |
| `FixedContract_EqGate` | 88.1% / 79.0% | **69.2%** (277/400) | **70.2%** (80/114; macro 68.2%) | 0/31 (0.0%) | 3.90 | **33.7k** | 12.0s |
| `QSemCov_NoObs_SameBudget` | 88.1% / 80.2% | **71.5%** (286/400) | **70.2%** (80/114; macro 70.0%) | 0/61 (0.0%) | 4.00 | **55.2k** | 10.9s |
| `QSemCov_Full` | 91.9% / 84.4% | **73.5%** (294/400) | **79.8%** (91/114; macro 78.3%) | 1/223 (0.5%) | 4.00 | **56.8k** | 30.5s |

## Paired Attribution (`QSemCov_Full` vs `QSemCov_NoObs_SameBudget`)
- **ΔPO-QMut**: `+8.3pp` `95% CI [-0.5, +18.0]`, Wilcoxon `p = 0.085938`, Module W/T/L = `7W / 12T / 1L`
- **ΔPO-Mut**: `+2.0pp` `95% CI [-5.5, +8.2]`, Wilcoxon `p = 0.20435`
- **McNemar Total**: `24 : 16` (`p = 0.26819`)
- **McNemar QTM**: `14 : 3` (`p = 0.012726`)

