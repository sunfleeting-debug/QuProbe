# QuProbe Cross-Model Supplemental Experiment — Complete 7-Profile (5-Family, 336-Run) Master Report

- **Generated**: `2026-12-25T01:37:08` | **Status**: `COMPLETE (7/7 profiles, 336/336 runs, 336/336 VALID_PASS, 0 LLM errors)`
- **Design Scope (per `design/README.md`)**: 12 purposively selected modules (3 per framework × 4 frameworks; 240 frozen mutants: 71 `QTM_*` + 169 `CLS_*`). Evaluates cross-model transferability across **7 model configurations spanning 5 independent model families** (`Claude`, `GLM`, `GPT` ×3, `DeepSeek`, `Qwen`). **Per protocol**: the 3 GPT configurations are listed separately alongside the 5-family grouping, and the 84 profile×module combinations are NEVER pooled as 84 independent modules.
- **Total Actual Billed Tokens (all 7 profiles, BASE counted once per profile + 3 P3 branches)**: `20,776,484`
- **SHA-256 Sealing**: All `7/7` profiles individually audited (`0` secret hits across all files) and sealed via `runs/<profile>/POST_RUN_FINAL_SHA256.json`.

---

## Table 1: Model Effect Table (Primary: `Full` vs `NoObs` with Holm-7 Correction; Overall: `Full` vs `BASE`)

| Profile (Family) | Returned Model | `BASE` QTM (`/71` · Mac) | `NoObs` QTM (`/71` · Mac) | **`Full` QTM (`/71` · Mac)** | **`Full` Mut (`/240`)** | `Full` LC / BC | **`Full − NoObs` ΔMac `[95% CI]`** | **W/T/L** | **Wilc `p` (`Holm-7`)** | QTM McNemar (`+:-`) | `Full − BASE` ΔMac (`Wilc p` / `H7`) | Billed Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`claude`** (Claude) | `claude-sonnet-5` | 40/71 (55.3%) | 50/71 (75.3%) | **64/71 (93.3%)** | 201/240 (83.8%) | 95.4/91.3 | **`+18.06pp`** `[5.83, 33.06]` | `6W/6T/0L` | `0.03125` (`0.2188`) | `14:0` | `+38.06pp` (`0.007812`/`0.04688`) | 4.84M |
| **`glm`** (GLM) | `glm-5.3` | 31/71 (41.9%) | 43/71 (59.4%) | **47/71 (69.2%)** | 154/240 (64.2%) | 90.4/80.8 | **`+9.72pp`** `[-10.83, 33.06]` | `4W/6T/2L` | `0.5625` (`1`) | `8:4` | `+27.22pp` (`0.007812`/`0.04688`) | 3.17M |
| **`gpt_luna`** (GPT) | `gpt-6-sol` | 50/71 (74.9%) | 56/71 (85.0%) | **59/71 (88.3%)** | 192/240 (80.0%) | 96.4/91.5 | **`+3.33pp`** `[0.0, 7.5]` | `3W/9T/0L` | `0.25` (`1`) | `3:0` | `+13.47pp` (`0.0625`/`0.25`) | 1.68M |
| **`gpt_sol`** (GPT) | `gpt-6.1-sol` | 53/71 (80.4%) | 58/71 (86.2%) | **62/71 (90.8%)** | 211/240 (87.9%) | 96.4/92.6 | **`+4.58pp`** `[0.0, 10.0]` | `3W/9T/0L` | `0.25` (`1`) | `4:0` | `+10.42pp` (`0.125`/`0.375`) | 2.38M |
| **`gpt_astra`** (GPT) | `gpt-6-astra` | 66/71 (94.2%) | 68/71 (95.8%) | **68/71 (95.8%)** | 230/240 (95.8%) | 99.3/96.0 | **`+0.00pp`** `[0.0, 0.0]` | `0W/12T/0L` | `1` (`1`) | `0:0` | `+1.67pp` (`1`/`1`) | 3.17M |
| **`deepseek`** (DeepSeek) | `DeepSeek` | 36/71 (47.8%) | 44/71 (58.3%) | **41/71 (54.0%)** | 151/240 (62.9%) | 83.1/73.5 | **`-4.31pp`** `[-18.33, 7.08]` | `3W/6T/3L` | `0.8438` (`1`) | `5:8` | `+6.25pp` (`0.125`/`0.375`) | 2.44M |
| **`qwen`** (Qwen) | `Qwen` | 24/71 (29.4%) | 34/71 (48.5%) | **39/71 (57.1%)** | 141/240 (58.8%) | 80.0/69.8 | **`+8.61pp`** `[1.67, 17.22]` | `4W/8T/0L` | `0.125` (`0.75`) | `5:0` | `+27.64pp` (`0.003906`/`0.02734`) | 3.10M |

> **Direction Summary**: `Full > BASE` holds on **`7/7` profiles (`5/5` families)** with **ZERO module regressions across all 84 profile×module pairs** (`0L` on all 7 profiles; Holm-7 significant `p ≤ 0.047` on `qwen`, `claude`, and `glm`). For the strict single-variable white-box observation ablation (`Full` vs `NoObs`), `Full > NoObs` on **`5/7` profiles (`4/5` families)** (`claude +18.06pp`, `glm +9.72pp`, `qwen +8.61pp`, `gpt_sol +4.58pp`, `gpt_luna +3.33pp`), ties at ceiling on `gpt_astra` (`+0.00pp`, `68/71` on both), and shows a small negative fluctuation on `deepseek` 1214 (`−4.31pp`, `3W/6T/3L`, `p=0.844`; `5:5` tie excluding `qsd`). At `n=12` modules per profile with Holm-7 multiplicity adjustment, `claude` attains raw `p=0.03125` (`Holm-7 p=0.219`); directional consistency across independent model families is the primary transfer signal.

---

## Table 2: Equivalence Gating (`EqGate`) & Detection-Loss Table (`Full` vs `NoGate`, All 12 & Excl. `qsd`)

| Profile (Family) | `BASE` All-EqFP | `NoGate` Modeled `P3-EqFP` | **`Full` Modeled `P3-EqFP`** | `Full` Unseen Transpile `P3-EqFP` | `Full` `EqGate` Rej | `Full` vs `NoGate` ΔQMut (`W/T/L`) | Excl. `qsd` (`n=11`) `NoGate→Full` Mod `P3-EqFP` | `Full` `Q-SemCov%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`claude`** (Claude) | 21/92 (22.8%) | 23/57 (4m) | **0/47** (3m) | 3/37 | 13 | `+10.00pp` (`3W/9T/0L`) | `22/27` → **`0/6`** | 43.1%→**77.0%** |
| **`glm`** (GLM) | 21/47 (44.7%) | 8/23 (4m) | **0/11** (4m) | 1/5 | 18 | `-4.58pp` (`1W/9T/2L`) | `4/12` → **`0/5`** | 42.6%→**70.2%** |
| **`gpt_luna`** (GPT) | 27/93 (29.0%) | 7/22 (3m) | **0/16** (3m) | 0/9 | 7 | `-0.83pp` (`0W/11T/1L`) | `4/15` → **`0/6`** | 62.1%→**73.7%** |
| **`gpt_sol`** (GPT) | 150/241 (62.2%) | 8/81 (4m) | **6/74** (3m) | 0/18 | 0 | `+0.00pp` (`0W/12T/0L`) | `8/55` → **`6/53`** | 69.4%→**74.8%** |
| **`gpt_astra`** (GPT) | 157/246 (63.8%) | 7/160 (4m) | **0/135** (2m) | 0/6 | 6 | `+0.00pp` (`0W/12T/0L`) | `7/152` → **`0/129`** | 75.9%→**77.3%** |
| **`deepseek`** (DeepSeek) | 60/147 (40.8%) | 31/127 (4m) | **0/76** (3m) | 1/69 | 23 | `-6.39pp` (`1W/8T/3L`) | `17/31` → **`0/5`** | 45.6%→**47.5%** |
| **`qwen`** (Qwen) | 47/126 (37.3%) | 65/180 (4m) | **0/112** (4m) | 4/61 | 39 | `-0.83pp` (`1W/10T/1L`) | `33/66` → **`0/43`** | 41.0%→**57.4%** |
| **Aggregate across 7 profiles** *(descriptive sum; check sets differ across models)* | — | **149/650 (22.9%)** | **6/471 (1.27%)** | **9/205 (4.4%)** | **106** | — | — | — |

> **Critical Frontier Insight**: Stronger frontier models do **NOT** eliminate quantum equivalence fragility—in fact `BASE` `All-EqFP%` is *highest* on the strongest reasoning models (`gpt_astra 63.8%`, `gpt_sol 62.2%`, `glm 44.7%`, `deepseek 40.8%`, `qwen 37.3%`, `gpt_luna 29.0%`, `claude 22.8%`). Enabling `EqGate` cuts modeled `P3-EqFP` to **`0.0%` on `6/7` profiles** (`0/47`, `0/11`, `0/16`, `0/135`, `0/76`, `0/112`), and on the 7th (`gpt_sol`) achieves `0/64` on `kraus+qsd` while exposing one concrete engineering gap (`@pytest.mark.parametrize` nodeid suffix `[both]` escaping AST name-match on `route_circuit_cqc`, accounting for all `6/74`). On held-out unseen `EQ_CIRCUIT_TRANSPILE_REWRITE`, `Full` maintains low `P3-EqFP` (`9/205 = 4.4%`), including `0/9` (`gpt_luna`), `0/18` (`gpt_sol`), and `0/6` (`gpt_astra`).

---

## Table 3: Per-Module `Full − NoObs` `ΔPO-QMut` (pp) Across All 7 Profiles

| Module | FW | QTM | `claude` | `glm` | `gpt_luna` | `gpt_sol` | `gpt_astra` | `deepseek` | `qwen` | Wins / Losses (`>0` / `<0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.qsd` | `qiskit` | 10 | 0 | 0 | 0 | 0 | 0 | -30 | 0 | `0W / 1L` |
| `qiskit.kraus` | `qiskit` | 5 | **+20** | 0 | 0 | 0 | 0 | 0 | **+40** | `2W / 0L` |
| `qiskit.quad_form` | `qiskit` | 5 | **+20** | -40 | 0 | 0 | 0 | 0 | 0 | `1W / 1L` |
| `qutip.wigner` | `qutip` | 10 | **+20** | 0 | **+10** | **+10** | 0 | -10 | 0 | `3W / 1L` |
| `qutip.meas` | `qutip` | 3 | **+67** | **+67** | 0 | 0 | 0 | -67 | **+33** | `3W / 1L` |
| `qutip.rouchon` | `qutip` | 4 | 0 | -50 | 0 | 0 | 0 | 0 | 0 | `0W / 1L` |
| `pl.param_1q` | `pennylane` | 10 | **+70** | **+20** | **+10** | **+20** | 0 | **+10** | **+10** | `6W / 0L` |
| `pl.pauli_conv` | `pennylane` | 5 | **+20** | **+20** | **+20** | 0 | 0 | **+20** | **+20** | `5W / 0L` |
| `pl.tapering` | `pennylane` | 4 | 0 | 0 | 0 | **+25** | 0 | **+25** | 0 | `2W / 0L` |
| `cirq.xeb` | `cirq` | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `0W / 0L` |
| `cirq.route_cqc` | `cirq` | 3 | 0 | **+100** | 0 | 0 | 0 | 0 | 0 | `1W / 0L` |
| `cirq.phased_xz` | `cirq` | 10 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | `0W / 0L` |

---

## Table 4: Transparency, Failure, Retry & Truncation Ledger (All 336 Runs)

| Profile | Returned Model | 3/3 `VALID_PASS` | LLM Errors | Length Truncs | Infra Retries (Recovered) | Billed Tokens | Protocol Notes |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| `claude` | `claude-sonnet-5` | `48/48` | `0` | `0` | BASE/cirq.xeb(×1), QSemCov_NoObs_SameBudget/cirq.xeb(×1), QSemCov_Full/pl.param_1q(×1) | `4,837,988` | 1 transient mutant-grade subprocess retry on wigner NoGate (single-worker clean) |
| `glm` | `glm-5.3` | `48/48` | `0` | `28` | None | `3,172,066` | qsd graded via GLM_QSD_CLEAN_GRADE.json (BASE KeyError:'rz' under unseen transpile) |
| `gpt_luna` | `gpt-6-sol` | `48/48` | `0` | `2` | None | `1,684,581` | Requested gpt-6-luna; endpoint returned gpt-6-sol |
| `gpt_sol` | `gpt-6.1-sol` | `48/48` | `0` | `59` | BASE/qutip.wigner(×1), QSemCov_NoObs_SameBudget/qiskit.qsd(×1) | `2,376,959` | 1 parametrized test slipped EqGate name-match on route_circuit_cqc (6/10 P3-EqFP) |
| `gpt_astra` | `gpt-6-astra` | `48/48` | `0` | `35` | None | `3,169,529` | reasoning.effort=xhigh; BASE already near-ceiling (93.0% QTM) |
| `deepseek` | `DeepSeek` | `48/48` | `0` | `12` | None | `2,436,502` | New CSU 1214 checkpoint (kept separate from prior 1017 Unseen-20 study) |
| `qwen` | `Qwen` | `48/48` | `0` | `20` | None | `3,098,859` | New CSU 1214 checkpoint (kept separate from prior 1017 Unseen-20 study) |
