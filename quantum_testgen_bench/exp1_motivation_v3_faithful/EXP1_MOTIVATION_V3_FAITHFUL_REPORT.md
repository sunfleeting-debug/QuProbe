# Experiment 1 (v3-Faithful) Merged 10-Baseline Motivation Study Report

- **Generated**: `2026-12-09T17:43:06`
- **Benchmark**: 12 Quantum (`3 Qiskit + 3 QuTiP + 3 PennyLane + 3 Cirq`) vs 12 Classical Python stdlib (`480` frozen AST mutants, `98` `QTM_*`)
- **Controlled Backbone**: All 10 baselines share the exact same LLM backbone (`DeepSeek-V4.1-Flash-1017`); `B7_claude_code` and `B8_codex_cli` denote `Claude Code CLI (DeepSeek)` and `Codex CLI (DeepSeek)`.
- **Frozen Carryover (Read-Only from `exp1_motivation_v3/`)**: `B1_vanilla_llm`, `B4_agentless`, `B5_swe_agent`, plus unchanged (`timed_out=False` & non-truncated) runs of `B6` (`12/24` under `600s/16k`), `B7` (`17/24` under `600s`), `B8` (`10/24` under `600s`)
- **Newly Patched / Upgraded (in `exp1_motivation_v3_faithful/`)**: `B2_coverup` *(FSE'25 faithful)*, `B3_testweaver` *(ICSE'26 faithful, `VALID_PASS`-only)*, `B9_advertest` *(ISSTA'26 zero-leakage)*, `B10_ach` *(FSE'25 Meta ACH zero-leakage)*, plus `B6_deepseek_harness` (`10/24` upgraded `1800s/16k` + `2/24` upgraded `1800s/32k` for `pkgutil` & `tabnanny`), `B7_claude_code` (`7/24` under `1800s`), `B8_codex_cli` (`14/24` under `1800s`)
- **Conditional Coverage Grader**: `v2 expression-line overlay applied (0-API regrade; frozen dir 0 bytes altered)`

## Classical Group (n=12)

| Baseline | n | Suite 3/3 | TC-Pass | PO-LCov | PO-BCov | **PO-Mut** | **PO-QMut** *(macro)* | **PO-Cond** *(cov-killed)* | In/Out/Tot Tok(k) | Avg Time(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 12 | 83.3% | 99.4% | 83.1% | 69.1% | **60.0%** | **N/A** | **77.1%** | 20.8/11.7/32.4k | 226.0s |
| `B2_coverup` *(new)* | 12 | 100.0% | 100.0% | 87.0% | 77.4% | **71.2%** | **N/A** | **83.9%** | 123.0/23.3/146.3k | 457.2s |
| `B3_testweaver` *(new)* | 12 | 100.0% | 100.0% | 93.6% | 82.2% | **80.0%** | **N/A** | **85.5%** | 40.1/92.5/132.6k | 1884.3s |
| `B4_agentless` | 12 | 100.0% | 100.0% | 94.7% | 86.0% | **85.4%** | **N/A** | **90.6%** | 119.8/70.2/190.0k | 815.5s |
| `B5_swe_agent` | 12 | 75.0% | 97.0% | 89.2% | 78.7% | **76.2%** | **N/A** | **85.3%** | 342.7/1.1/343.8k | 289.0s |
| `B6_deepseek_harness` | 12 | 41.7% | 93.2% | 92.8% | 83.3% | **82.9%** | **N/A** | **89.5%** | 992.0/31.9/1023.9k | 605.4s |
| `B7_claude_code` | 12 | 50.0% | 90.7% | 86.6% | 77.0% | **77.9%** | **N/A** | **86.7%** | 464.7/28.5/493.2k | 526.2s |
| `B8_codex_cli` | 12 | 91.7% | 96.2% | 91.9% | 81.6% | **86.7%** | **N/A** | **91.5%** | 1279.5/28.5/1308.0k | 567.1s |
| `B9_advertest` *(new)* | 12 | 100.0% | 100.0% | 93.9% | 83.6% | **83.3%** | **N/A** | **88.3%** | 189.0/61.9/250.9k | 1876.9s |
| `B9_advertest_raw` *(new)* | 12 | 33.3% | 97.9% | 93.9% | 83.6% | **83.3%** | **N/A** | **88.3%** | 189.0/61.9/250.9k | 1876.9s |
| `B10_ach` *(new)* | 12 | 100.0% | 100.0% | 89.2% | 76.9% | **69.6%** | **N/A** | **82.7%** | 61.7/29.9/91.6k | 560.8s |

## Quantum Group (n=12)

| Baseline | n | Suite 3/3 | TC-Pass | PO-LCov | PO-BCov | **PO-Mut** | **PO-QMut** *(macro)* | **PO-Cond** *(cov-killed)* | In/Out/Tot Tok(k) | Avg Time(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 12 | 41.7% | 95.3% | 81.4% | 73.0% | **52.9%** | **33.5%** | **60.1%** | 40.4/14.5/55.0k | 205.2s |
| `B2_coverup` *(new)* | 12 | 100.0% | 100.0% | 87.0% | 82.8% | **66.7%** | **49.7%** | **71.4%** | 242.9/35.0/278.0k | 1562.6s |
| `B3_testweaver` *(new)* | 12 | 100.0% | 100.0% | 89.9% | 83.7% | **66.2%** | **48.8%** | **72.6%** | 61.2/110.3/171.5k | 2816.0s |
| `B4_agentless` | 12 | 100.0% | 100.0% | 91.6% | 88.1% | **60.4%** | **38.4%** | **66.1%** | 145.3/67.4/212.7k | 837.6s |
| `B5_swe_agent` | 12 | 66.7% | 81.7% | 72.5% | 69.1% | **58.8%** | **48.9%** | **64.8%** | 407.3/0.7/408.0k | 240.6s |
| `B6_deepseek_harness` | 12 | 91.7% | 91.7% | 82.6% | 80.9% | **70.8%** | **59.5%** | **76.7%** | 1852.3/40.2/1892.4k | 693.3s |
| `B7_claude_code` | 12 | 25.0% | 55.5% | 51.5% | 46.5% | **42.9%** | **31.6%** | **51.5%** | 595.6/25.2/620.9k | 482.6s |
| `B8_codex_cli` | 12 | 91.7% | 91.7% | 84.8% | 81.5% | **70.4%** | **55.7%** | **75.0%** | 2535.4/34.0/2569.4k | 965.8s |
| `B9_advertest` *(new)* | 12 | 100.0% | 100.0% | 89.1% | 82.9% | **61.7%** | **36.5%** | **65.7%** | 224.7/58.7/283.4k | 3548.8s |
| `B9_advertest_raw` *(new)* | 12 | 8.3% | 84.4% | 89.6% | 84.0% | **62.9%** | **37.5%** | **67.0%** | 224.7/58.7/283.4k | 3548.8s |
| `B10_ach` *(new)* | 12 | 100.0% | 100.0% | 89.1% | 83.6% | **64.6%** | **51.0%** | **72.1%** | 89.9/29.9/119.8k | 988.4s |

> *Token accounting note*: `In/Out/Tot` are recorded cumulative prompt/completion/total tokens across all turns (including cached prompt re-reads in multi-turn CLI agents `B6–B8`); they reflect recorded token volume, not direct dollar cost. `B5_swe_agent` LiteLLM logs under-report `out_tok` (`~1k`); interpret `B5` total tokens primarily via `in_tok`.

## Paired Classical vs Quantum Degradation (Wilcoxon + Holm10/20 + BH-FDR + Paired 95% CI + Cliff's δ)

> *Statistical note*: All 10 primary baselines share the same 12 matched module pairs (not 10 independent replicates). Below we report raw two-sided Wilcoxon `p`, per-metric 10-test Holm (`H10`), joint 20-test Holm (`H20`), per-metric BH-FDR (`q`), paired 95% bootstrap CI (`10k` resamples), and marginal Cliff's `δ`. Raw `p < 0.05`: `5/10` (`PO-Mut`), `5/10` (`PO-Cond`); under `H10`: `2/10` (`B4, B9` for `PO-Mut`) and `2/10` (`B4, B9` for `PO-Cond`) remain `< 0.05`; under `H20`: `0/20` remain `< 0.05` (minimum adjusted `p = 0.0580`); under `BH-FDR`: `3/10` (`PO-Mut`) and `3/10` (`PO-Cond`) remain `< 0.05`.

| Baseline | ΔPO-LCov | **ΔPO-Mut** (paired 95% CI; p / H10 / H20 / q; δ) | **ΔPO-Cond** (paired 95% CI; p / H10 / H20 / q; δ) |
| :--- | :---: | :---: | :---: |
| `B1_vanilla_llm` | -1.8pp | **-7.1pp** [-22.9, +11.2] (p=0.4097, H10=1.0000, H20=1.0000, q=0.4552; δ=-0.139) | **-17.0pp** [-33.9, -0.3] (p=0.1099, H10=0.3297, H20=0.8792, q=0.1374; δ=-0.382) |
| `B2_coverup` | -0.0pp | **-4.6pp** [-18.8, +10.4] (p=0.5566, H10=1.0000, H20=1.0000, q=0.5566; δ=-0.153) | **-12.5pp** [-21.5, -1.9] (p=0.0659, H10=0.2685, H20=0.5931, q=0.0941; δ=-0.507) |
| `B3_testweaver` | -3.7pp | **-13.8pp** [-25.0, -2.1] (p=0.0425, H10=0.2550, H20=0.4675, q=0.0850; δ=-0.382) | **-12.9pp** [-20.2, -5.3] (p=0.0122, H10=0.0976, H20=0.1952, q=0.0407; δ=-0.5) |
| `B4_agentless` | -3.1pp | **-25.0pp** [-36.7, -13.8] (p=0.0029, H10=0.0290, H20=0.0580, q=0.0145; δ=-0.75) | **-24.5pp** [-37.0, -12.5] (p=0.0034, H10=0.0340, H20=0.0612, q=0.0245; δ=-0.667) |
| `B5_swe_agent` | -16.7pp | **-17.5pp** [-37.5, +1.7] (p=0.1240, H10=0.6200, H20=0.8792, q=0.2067; δ=-0.375) | **-20.5pp** [-38.5, -3.2] (p=0.0537, H10=0.2685, H20=0.5370, q=0.0895; δ=-0.389) |
| `B6_deepseek_harness` | -10.1pp | **-12.1pp** [-30.8, +5.0] (p=0.2168, H10=0.8672, H20=0.9910, q=0.3097; δ=-0.375) | **-12.9pp** [-29.2, +0.2] (p=0.1982, H10=0.3297, H20=0.9910, q=0.1982; δ=-0.257) |
| `B7_claude_code` | -35.2pp | **-35.0pp** [-57.1, -13.3] (p=0.0122, H10=0.0976, H20=0.1952, q=0.0407; δ=-0.569) | **-35.2pp** [-59.2, -11.2] (p=0.0269, H10=0.1883, H20=0.3766, q=0.0586; δ=-0.639) |
| `B8_codex_cli` | -7.1pp | **-16.2pp** [-30.0, -5.0] (p=0.0312, H10=0.2184, H20=0.3809, q=0.0780; δ=-0.403) | **-16.5pp** [-31.2, -3.8] (p=0.0293, H10=0.1883, H20=0.3809, q=0.0586; δ=-0.389) |
| `B9_advertest` | -4.8pp | **-21.7pp** [-35.0, -10.0] (p=0.0029, H10=0.0290, H20=0.0580, q=0.0145; δ=-0.618) | **-22.6pp** [-33.4, -11.3] (p=0.0049, H10=0.0441, H20=0.0833, q=0.0245; δ=-0.792) |
| `B9_advertest_raw` | -4.2pp | **-20.4pp** [-33.3, -9.6] (p=0.0029; δ=-0.618) | **-21.3pp** [-31.1, -10.8] (p=0.0049; δ=-0.792) |
| `B10_ach` | -0.0pp | **-5.0pp** [-14.6, +5.4] (p=0.3516, H10=1.0000, H20=1.0000, q=0.4395; δ=-0.083) | **-10.7pp** [-22.4, +0.5] (p=0.1475, H10=0.3297, H20=0.8850, q=0.1639; δ=-0.319) |

## Cross-Domain Classical-Operators-Only Control (`Quantum CLS-Only` vs `Classical CLS`)

> Comparing only classical AST operators (`CLS_*`) across both domains shows that `B1`, `B2`, and `B10` **reverse direction** (`Quantum CLS > Classical CLS` by `+3.1pp` to `+4.8pp`), indicating that operator composition (`CLS_*` vs `QTM_*`) strongly influences the observed cross-domain gaps rather than uniform unfamiliarity with quantum libraries alone.

| Baseline | Classical `PO-Mut` *(all CLS)* | Quantum `PO-Mut` *(all ops)* | Quantum `PO-CLS-Only` | `ΔAll` (Q − C) | **`ΔCLS-Only` (Q_CLS − C)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 60.0% | 52.9% | 63.3% | -7.08pp | **+3.26pp** |
| `B2_coverup` | 71.2% | 66.7% | 76.1% | -4.58pp | **+4.81pp** |
| `B3_testweaver` | 80.0% | 66.2% | 75.9% | -13.75pp | **-4.06pp** |
| `B4_agentless` | 85.4% | 60.4% | 74.5% | -25.00pp | **-10.90pp** |
| `B5_swe_agent` | 76.2% | 58.8% | 64.2% | -17.50pp | **-12.09pp** |
| `B6_deepseek_harness` | 82.9% | 70.8% | 77.2% | -12.08pp | **-5.74pp** |
| `B7_claude_code` | 77.9% | 42.9% | 48.6% | -35.00pp | **-29.28pp** |
| `B8_codex_cli` | 86.7% | 70.4% | 78.8% | -16.25pp | **-7.82pp** |
| `B9_advertest` | 83.3% | 61.7% | 77.2% | -21.67pp | **-6.10pp** |
| `B10_ach` | 69.6% | 64.6% | 72.7% | -5.00pp | **+3.10pp** |

## Within-Quantum Controlled Comparison (`CLS` vs `QTM_*` in the Same 12 Quantum Modules)

> *Core Motivation Finding*: Explicitly separates **Micro (mutant-pooled across 142 `CLS` vs 98 `QTM_*`)** from **Macro (module-averaged across `n=12` modules, matching `PO-QMut` in Table 2)**. **10/10** baselines show the same-direction pooled gap (`+11.4pp` to `+35.3pp` fewer `QTM_*` than `CLS` killed inside the exact same quantum modules); on `n=12` module-level paired Wilcoxon tests, `7/10` reach raw `p < 0.05`, **`2/10`** (`B4, B9`) remain `< 0.05` after 10-test Holm (`H10`) correction, and `6/10` remain `< 0.05` under BH-FDR (`q`).

| Baseline | Micro `CLS` (142) | Micro `QTM_*` (98) | Covered `QTM_*` | **Micro Cond-`QTM_*`** | **Micro Gap (`CLS−QTM`)** | Macro `CLS → QTM` (n=12; Paired 95% CI; p / H10 / q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 91/142 (64.1%) | 36/98 (36.7%) | 86/98 (87.8%) | **36/86 (41.9%)** | **+27.4pp** | 63.3% → 33.5% ([-47.2, -12.3], p=0.0137, H10=0.0822, q=0.0268) |
| `B2_coverup` | 107/142 (75.4%) | 53/98 (54.1%) | 91/98 (92.9%) | **53/91 (58.2%)** | **+21.3pp** | 76.1% → 49.7% ([-37.6, -13.5], p=0.0078, H10=0.0624, q=0.0245) |
| `B3_testweaver` | 107/142 (75.4%) | 52/98 (53.1%) | 90/98 (91.8%) | **52/90 (57.8%)** | **+22.3pp** | 75.9% → 48.8% ([-42.9, -10.7], p=0.0161, H10=0.0822, q=0.0268) |
| `B4_agentless` | 106/142 (74.6%) | 39/98 (39.8%) | 95/98 (96.9%) | **39/95 (41.1%)** | **+34.8pp** | 74.5% → 38.4% ([-50.4, -21.4], p=0.0020, H10=0.0200, q=0.0120) |
| `B5_swe_agent` | 90/142 (63.4%) | 51/98 (52.0%) | 78/98 (79.6%) | **51/78 (65.4%)** | **+11.4pp** | 64.2% → 48.9% ([-30.3, +0.3], p=0.1113, H10=0.1875, q=0.1113) |
| `B6_deepseek_harness` | 110/142 (77.5%) | 60/98 (61.2%) | 85/98 (86.7%) | **60/85 (70.6%)** | **+16.3pp** | 77.2% → 59.5% ([-32.5, -3.2], p=0.0742, H10=0.1875, q=0.0824) |
| `B7_claude_code` | 68/142 (47.9%) | 35/98 (35.7%) | 55/98 (56.1%) | **35/55 (63.6%)** | **+12.2pp** | 48.6% → 31.6% ([-32.0, -4.3], p=0.0625, H10=0.1875, q=0.0781) |
| `B8_codex_cli` | 112/142 (78.9%) | 57/98 (58.2%) | 85/98 (86.7%) | **57/85 (67.1%)** | **+20.7pp** | 78.8% → 55.7% ([-35.8, -10.6], p=0.0098, H10=0.0686, q=0.0245) |
| `B9_advertest` | 108/142 (76.1%) | 40/98 (40.8%) | 92/98 (93.9%) | **40/92 (43.5%)** | **+35.3pp** | 77.2% → 36.5% ([-56.1, -23.9], p=0.0024, H10=0.0216, q=0.0120) |
| `B10_ach` | 103/142 (72.5%) | 52/98 (53.1%) | 91/98 (92.9%) | **52/91 (57.1%)** | **+19.4pp** | 72.7% → 51.0% ([-36.8, -5.5], p=0.0439, H10=0.1756, q=0.0627) |

## Zero-Denominator `PO-Cond` Sensitivity Check (`covered_fixed_mutants == 0`)

> `PO-Cond` is defined as `killed_on_covered / covered_fixed_mutants` (set to `0.0%` when `covered_fixed_mutants == 0`). Across all 240 merged runs, **8** records have zero covered mutants (`0` in Classical, `8` in Quantum: `B5:2, B6:1, B7:4, B8:1`).

| Baseline | Zero-Denom Count (C / Q) | Standard `PO-Cond` (C → Q, Δ) | **Non-Zero-Denom Only `PO-Cond` (C → Q, Δ)** |
| :--- | :---: | :---: | :---: |
| `B1_vanilla_llm` | 0 / 0 | 77.1% → 60.1% (-17.0pp) | **77.1% → 60.1% (-17.0pp)** (n_Q=12) |
| `B2_coverup` | 0 / 0 | 83.9% → 71.4% (-12.5pp) | **83.9% → 71.4% (-12.5pp)** (n_Q=12) |
| `B3_testweaver` | 0 / 0 | 85.5% → 72.6% (-12.9pp) | **85.5% → 72.6% (-12.9pp)** (n_Q=12) |
| `B4_agentless` | 0 / 0 | 90.6% → 66.1% (-24.5pp) | **90.6% → 66.1% (-24.5pp)** (n_Q=12) |
| `B5_swe_agent` | 0 / 2 | 85.3% → 64.8% (-20.5pp) | **85.3% → 77.7% (-7.6pp)** (n_Q=10) |
| `B6_deepseek_harness` | 0 / 1 | 89.5% → 76.7% (-12.8pp) | **89.5% → 83.6% (-5.9pp)** (n_Q=11) |
| `B7_claude_code` | 0 / 4 | 86.7% → 51.5% (-35.2pp) | **86.7% → 77.3% (-9.4pp)** (n_Q=8) |
| `B8_codex_cli` | 0 / 1 | 91.5% → 75.0% (-16.5pp) | **91.5% → 81.8% (-9.7pp)** (n_Q=11) |
| `B9_advertest` | 0 / 0 | 88.3% → 65.7% (-22.6pp) | **88.3% → 65.7% (-22.6pp)** (n_Q=12) |
| `B10_ach` | 0 / 0 | 82.7% → 72.1% (-10.6pp) | **82.7% → 72.1% (-10.6pp)** (n_Q=12) |

## Agent Budget-Protocol Sensitivity (`B6` / `B7` / `B8`: Frozen `600s/16k` vs Upgraded)

> Transparently shows how relaxing the artificial `600s` wall-clock cap to `1800s` (for all `timed_out=True` runs) and `B6` `defaultMaxTokens` from `16384` to `32768` (for the 2 `reason.kind == max-tokens` truncated runs `pkgutil` & `tabnanny`) affected `B6`, `B7`, and `B8`. Notably, replacing those 2 `0%` classical truncations in `B6` with their `95%` scores shifts Classical `PO-Mut` by `+15.83pp`, flipping `B6` from `+3.8pp` (1800s/16k) to `-12.1pp` (final mixed: `12×600s/16k + 10×1800s/16k + 2×1800s/32k`). See `RUN_PROVENANCE_MANIFEST.json` for exact per-run budget & trigger provenance.

| Baseline | Protocol | Classical `PO-Mut / Cond` | Quantum `PO-Mut / Cond` | **ΔPO-Mut** | **ΔPO-Cond** | `EMPTY_OUTPUT` (C/Q) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `B6_deepseek_harness` | Frozen `600s / 16k` | 63.8% / 67.4% | 65.0% / 70.8% | +1.2pp | +3.4pp | 3 / 2 |
| `B6_deepseek_harness` | Final mixed (`12×600s/16k + 10×1800s/16k + 2×1800s/32k`) | 82.9% / 89.5% | 70.8% / 76.7% | **-12.1pp** | **-12.8pp** | 0 / 0 |
| `B7_claude_code` | Frozen `600s / 16k` | 70.8% / 82.4% | 41.2% / 44.9% | -29.6pp | -37.5pp | 0 / 2 |
| `B7_claude_code` | Final (`17×600s + 7×1800s`) | 77.9% / 86.7% | 42.9% / 51.5% | **-35.0pp** | **-35.2pp** | 0 / 3 |
| `B8_codex_cli` | Frozen `600s / 16k` | 62.5% / 67.3% | 69.2% / 73.8% | +6.7pp | +6.5pp | 3 / 1 |
| `B8_codex_cli` | Final (`10×600s + 14×1800s`) | 86.7% / 91.5% | 70.4% / 75.0% | **-16.3pp** | **-16.5pp** | 0 / 0 |

## Equivalent-Mutant Sensitivity Check (Provably-Killable Subset: Killed by ≥1/10 Baselines)

- 10-Baseline Union Killable Pool: Classical `227/240` (94.6%), Quantum-CLS `127/142` (89.4%), Quantum-QTM `80/98` (81.6%) *(excludes all 18 0/10-killed `QTM_*` mutants, incl. ~9 manually audited equivalent/dtype-only/symmetrization mutants)*

| Baseline *(100% VALID_PASS / Raw-Suite Union)* | Killable `Q-CLS` | Killable `Q-QTM` | **Killable Within-Q Gap** |
| :--- | :---: | :---: | :---: |
| `B1_vanilla_llm` | 28/127 (22.0%) | 21/80 (26.2%) | **-4.2pp** |
| `B2_coverup` | 107/127 (84.3%) | 53/80 (66.2%) | **+18.1pp** |
| `B3_testweaver` | 107/127 (84.3%) | 52/80 (65.0%) | **+19.3pp** |
| `B4_agentless` | 106/127 (83.5%) | 39/80 (48.8%) | **+34.7pp** |
| `B5_swe_agent` | 70/127 (55.1%) | 47/80 (58.8%) | **-3.7pp** |
| `B6_deepseek_harness` | 110/127 (86.6%) | 60/80 (75.0%) | **+11.6pp** |
| `B7_claude_code` | 22/127 (17.3%) | 11/80 (13.8%) | **+3.5pp** |
| `B8_codex_cli` | 112/127 (88.2%) | 57/80 (71.2%) | **+17.0pp** |
| `B9_advertest` | 108/127 (85.0%) | 40/80 (50.0%) | **+35.0pp** |
| `B10_ach` | 103/127 (81.1%) | 52/80 (65.0%) | **+16.1pp** |

## Per-Framework Breakdown (Quantum Group, PO-Mut / PO-QMut)

| Baseline | Qiskit (3) | QuTiP (3) | PennyLane (3) | Cirq (3) |
| :--- | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 65.0% / 42.2% (3) | 61.7% / 44.7% (3) | 26.7% / 6.7% (3) | 58.3% / 40.3% (3) |
| `B2_coverup` | 78.3% / 64.4% (3) | 60.0% / 35.0% (3) | 61.7% / 45.8% (3) | 66.7% / 53.5% (3) |
| `B3_testweaver` | 73.3% / 62.2% (3) | 63.3% / 33.2% (3) | 61.7% / 43.3% (3) | 66.7% / 56.5% (3) |
| `B4_agentless` | 78.3% / 61.1% (3) | 63.3% / 31.7% (3) | 38.3% / 20.0% (3) | 61.7% / 40.6% (3) |
| `B5_swe_agent` | 55.0% / 50.0% (3) | 65.0% / 38.0% (3) | 65.0% / 63.3% (3) | 50.0% / 44.3% (3) |
| `B6_deepseek_harness` | 58.3% / 44.4% (3) | 75.0% / 54.2% (3) | 65.0% / 63.3% (3) | 85.0% / 76.0% (3) |
| `B7_claude_code` | 61.7% / 51.1% (3) | 26.7% / 23.3% (3) | 20.0% / 12.5% (3) | 63.3% / 39.5% (3) |
| `B8_codex_cli` | 60.0% / 50.0% (3) | 71.7% / 48.4% (3) | 68.3% / 63.3% (3) | 81.7% / 61.0% (3) |
| `B9_advertest` | 71.7% / 54.4% (3) | 63.3% / 41.3% (3) | 41.7% / 10.8% (3) | 70.0% / 39.5% (3) |
| `B9_advertest_raw` | 71.7% / 54.4% (3) | 65.0% / 45.0% (3) | 45.0% / 10.8% (3) | 70.0% / 39.5% (3) |
| `B10_ach` | 86.7% / 78.9% (3) | 60.0% / 31.3% (3) | 48.3% / 42.5% (3) | 63.3% / 51.4% (3) |

## Faithfulness Telemetry & Before/After Audit

- **`B2_coverup`**: `{"classical": {"n": 12, "get_info_calls": 594, "get_info_hits": 551, "tools_fallback_mods": 0, "flaky_rejected": 0}, "quantum": {"n": 12, "get_info_calls": 1067, "get_info_hits": 490, "tools_fallback_mods": 0, "flaky_rejected": 1}}`
- **`B3_testweaver`**: `{"classical": {"n": 12, "p3_trace_calls": 95, "trace_nonzero_mods": 10, "masked_objects": 99, "no_change": 1347, "cdg_hits": 56, "ae_repaired": 34, "ae_discarded": 39, "top_masked_types": {"bytes": 34, "BytesIO": 14, "_Chunk": 10, "builtin_function_or_method": 7, "module": 7, "Module": 5, "TextIOWrapper": 4, "generator": 4, "builtin_method": 2, "ModuleSpec": 2}}, "quantum": {"n": 12, "p3_trace_calls": 120, "trace_nonzero_mods": 8, "masked_objects": 168, "no_change": 1334, "cdg_hits": 79, "ae_repaired": 27, "ae_discarded": 66, "top_masked_types": {"ndarray": 29, "property": 21, "Qobj": 21, "CSR": 19, "type": 14, "Instruction": 12, "classmethod": 8, "Dense": 8, "QuantumRegister": 6, "staticmethod": 4}}}`
- **`B9_advertest`**: `{"classical": {"n": 12, "total_muts_gen": 637, "total_muts_valid": 625, "total_muts_killed": 435, "tc_added": 478, "mt_added": 399}, "quantum": {"n": 12, "total_muts_gen": 608, "total_muts_valid": 456, "total_muts_killed": 310, "tc_added": 331, "mt_added": 331}}`
- **`B10_ach`**: `{"classical": {"n": 12, "muts_valid": 131, "already_killed": 71, "comment_or_ast_equiv_dropped": 7, "judge_yes_dropped": 2, "judge_no_kept": 51, "judge_unsure_kept": 0, "hardening_tests_accepted": 33}, "quantum": {"n": 12, "muts_valid": 123, "already_killed": 62, "comment_or_ast_equiv_dropped": 9, "judge_yes_dropped": 1, "judge_no_kept": 51, "judge_unsure_kept": 0, "hardening_tests_accepted": 21}}`

## Patch Integrity, Operational Audit & Reproducibility Manifest

- Completed faithful patch runs (`B2/B3/B9/B10`): **`96/96`** | Records with `llm_error_count > 0`: **`0`** | Zero-token records: **`0`**
- Agent budget-patch upgraded (`B6`: `10` `600s`-timeout + `2` `16k max-tokens` [`12×600s/16k + 10×1800s/16k + 2×1800s/32k`]; `B7`: `7` `600s`-timeout; `B8`: `14` `600s`-timeout): `{"B6_deepseek_harness": 12, "B7_claude_code": 7, "B8_codex_cli": 14}` | Remaining generation `timed_out`: `{"B6_deepseek_harness": 0, "B7_claude_code": 0, "B8_codex_cli": 0}` | Remaining `EMPTY_OUTPUT`: `{"B6_deepseek_harness": 0, "B7_claude_code": 3, "B8_codex_cli": 0}`
- **Conditional Coverage v2 Re-Grade (Bug #1 Fix, 0-API)**: Re-evaluated `163` records across the `13/24` structurally affected modules using runtime `raw_executed_lines` + AST expression-line span propagation (`compute_mutant_covered_lines`, frozen `exp1_motivation_v3/` 0 bytes altered). Primary-10 `killed_yet_uncovered` anomalies dropped from **`228` (`87` QTM)** → **`13` (`0` QTM)**.
- Sandbox 30s pytest-execution `TIMEOUT` records (distinct from generation `timed_out=False`): **`3/240`** -> `['B6_deepseek_harness/qiskit.synthesis.multi_controlled.mcx_synthesis', 'B7_claude_code/pennylane.math.matrix_manipulation', 'B8_codex_cli/qiskit.synthesis.multi_controlled.mcx_synthesis']`
- Leakage audit (narrowed scope): historical regex flagged `4` runs (`['B5_swe_agent/qutip.solver.steadystate', 'B5_swe_agent/qutip.core.superoperator', 'B5_swe_agent/qutip.entropy', 'B8_codex_cli/qiskit.circuit.library.data_preparation.state_preparation']`); re-auditing their saved flag snippets under the tightened regex confirmed **`0/4`** true leaks (all `4` were pytest traceback false positives). The remaining `236` runs had `leakage_detected=False` under the original regex and their raw container stdout was not re-scanned.
- **Zero-API Reproducibility Bundle** (in `exp1_motivation_v3_faithful/`): `PRE_RUN_FREEZE_SHA256.json` *(historical pre-run receipt, untouched)*, `POST_RUN_FINAL_SHA256.json` *(final code, overlay & frozen-benchmark SHA-256)*, `EXP1_COND_COVERAGE_V2_OVERLAY.json` *(0-API Bug #1 conditional-coverage regrade overlay)*, `RUN_PROVENANCE_MANIFEST.json` & `.csv` *(per-run source, budget & trigger for all 240 merged runs)*, `ENV_LOCK_SUMMARY.json` *(Python/framework versions + immutable Docker image `sha256` IDs)*.
- **One-Command Zero-API Table Rebuild**: `python quantum_testgen_bench/run_exp1_v3_faithful_patch.py --report-only` (supports `--frozen-dir`, `--faithful-runs-dir`, `--overlay-path`, `--out-dir` for clean-directory offline verification).
