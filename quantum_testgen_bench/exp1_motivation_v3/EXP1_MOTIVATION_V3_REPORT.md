# Experiment 1 (v3) Empirical / Motivation Study Report

- **Benchmark**: 12 Quantum (`3 Qiskit + 3 QuTiP + 3 PennyLane + 3 Cirq`) vs 12 Classical Python stdlib modules (`480` frozen AST mutants, `98` quantum `QTM_*` mutants)
- **Complexity Balance**: Quantum avg `45.83` branches / `224.92` exec lines vs Classical avg `51.08` branches / `228.42` exec lines
- **Backbone Model**: CSU HPC `DeepSeek-V4.1-Flash-1017` across all 8 baselines (no artificial token cap; Dual-Protocol grading)

## Classical Group (n=12)

| Baseline | n | Suite 3/3 | TC-Pass | PO-LCov | PO-BCov | **PO-Mut** | **PO-QMut** | **PO-Cond** | Avg Tok(k) | Avg Time(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 12 | 83.3% | 99.4% | 83.1% | 69.1% | **60.0%** | **N/A** | **76.5%** | 32.4k | 226.0s |
| `B2_coverup` | 12 | 100.0% | 100.0% | 94.8% | 85.6% | **82.1%** | **N/A** | **86.6%** | 71.1k | 470.5s |
| `B3_testweaver_filtered` | 12 | 100.0% | 100.0% | 94.2% | 82.9% | **74.6%** | **N/A** | **77.8%** | 62.4k | 295.9s |
| `B3_testweaver_raw` | 12 | 16.7% | 94.8% | 86.2% | 76.1% | **67.1%** | **N/A** | **70.4%** | 62.4k | 295.9s |
| `B4_agentless` | 12 | 100.0% | 100.0% | 94.8% | 86.0% | **85.4%** | **N/A** | **90.4%** | 190.0k | 815.5s |
| `B5_swe_agent` | 12 | 75.0% | 97.0% | 89.2% | 78.7% | **76.2%** | **N/A** | **85.6%** | 343.8k | 289.0s |
| `B6_deepseek_harness` | 12 | 41.7% | 74.1% | 71.0% | 64.7% | **63.8%** | **N/A** | **67.2%** | 599.7k | 528.7s |
| `B7_claude_code` | 12 | 41.7% | 84.0% | 85.9% | 74.2% | **70.8%** | **N/A** | **82.1%** | 538.8k | 490.3s |
| `B8_codex_cli` | 12 | 66.7% | 74.4% | 69.7% | 63.3% | **62.5%** | **N/A** | **67.1%** | 736.2k | 528.5s |

## Quantum Group (n=12)

| Baseline | n | Suite 3/3 | TC-Pass | PO-LCov | PO-BCov | **PO-Mut** | **PO-QMut** | **PO-Cond** | Avg Tok(k) | Avg Time(s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 12 | 41.7% | 95.3% | 81.4% | 73.0% | **52.9%** | **33.5%** | **62.3%** | 55.0k | 205.2s |
| `B2_coverup` | 12 | 100.0% | 100.0% | 82.0% | 77.1% | **64.6%** | **48.1%** | **68.9%** | 140.3k | 958.4s |
| `B3_testweaver_filtered` | 12 | 100.0% | 100.0% | 89.2% | 83.6% | **58.8%** | **37.4%** | **71.0%** | 88.4k | 871.5s |
| `B3_testweaver_raw` | 12 | 0.0% | 86.1% | 89.2% | 83.6% | **58.8%** | **37.4%** | **71.0%** | 88.4k | 871.5s |
| `B4_agentless` | 12 | 100.0% | 100.0% | 91.6% | 88.1% | **60.4%** | **38.4%** | **71.6%** | 212.7k | 837.6s |
| `B5_swe_agent` | 12 | 66.7% | 81.7% | 72.5% | 69.1% | **58.8%** | **48.9%** | **64.7%** | 408.0k | 240.6s |
| `B6_deepseek_harness` | 12 | 66.7% | 82.8% | 75.0% | 73.6% | **65.0%** | **56.5%** | **71.2%** | 1303.8k | 538.9s |
| `B7_claude_code` | 12 | 25.0% | 55.5% | 50.0% | 45.8% | **41.2%** | **28.9%** | **44.9%** | 617.1k | 426.7s |
| `B8_codex_cli` | 12 | 50.0% | 88.5% | 83.8% | 80.7% | **69.2%** | **57.0%** | **72.4%** | 462.9k | 544.3s |

## Paired Classical vs Quantum Degradation (Wilcoxon + Cliff's δ)

| Baseline | Pairs | ΔPO-LCov | ΔPO-BCov | **ΔPO-Mut** (p / δ) | **ΔPO-Cond** (p / δ) | Quantum QTM_* Mut |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 12 | -1.8pp | +4.0pp | **-7.1pp** (p=0.4097, δ=-0.139 negligible) | **-14.2pp** (p=0.1602, δ=-0.264 small) | **33.5%** |
| `B2_coverup` | 12 | -12.8pp | -8.5pp | **-17.5pp** (p=0.0146, δ=-0.549 large) | **-17.8pp** (p=0.0161, δ=-0.618 large) | **48.1%** |
| `B3_testweaver_filtered` | 12 | -5.0pp | +0.7pp | **-15.8pp** (p=0.0107, δ=-0.486 large) | **-6.8pp** (p=0.2036, δ=-0.292 small) | **37.4%** |
| `B3_testweaver_raw` | 12 | +3.1pp | +7.5pp | **-8.3pp** (p=0.1436, δ=-0.326 small) | **+0.6pp** (p=0.7334, δ=-0.139 negligible) | **37.4%** |
| `B4_agentless` | 12 | -3.1pp | +2.1pp | **-25.0pp** (p=0.0029, δ=-0.75 large) | **-18.8pp** (p=0.0049, δ=-0.639 large) | **38.4%** |
| `B5_swe_agent` | 12 | -16.7pp | -9.6pp | **-17.5pp** (p=0.124, δ=-0.375 medium) | **-20.9pp** (p=0.0537, δ=-0.382 medium) | **48.9%** |
| `B6_deepseek_harness` | 12 | +3.9pp | +8.9pp | **+1.2pp** (p=0.9258, δ=-0.146 negligible) | **+4.0pp** (p=1.0, δ=-0.083 negligible) | **56.5%** |
| `B7_claude_code` | 12 | -35.8pp | -28.4pp | **-29.6pp** (p=0.0435, δ=-0.444 medium) | **-37.2pp** (p=0.0522, δ=-0.542 large) | **28.9%** |
| `B8_codex_cli` | 12 | +14.2pp | +17.3pp | **+6.7pp** (p=0.9922, δ=-0.007 negligible) | **+5.3pp** (p=0.7695, δ=-0.132 negligible) | **57.0%** |

## Per-Framework Breakdown (Quantum Group, PO-Mut / PO-QMut)

| Baseline | Qiskit (3) | QuTiP (3) | PennyLane (3) | Cirq (3) |
| :--- | :---: | :---: | :---: | :---: |
| `B1_vanilla_llm` | 65.0% / 42.2% | 61.7% / 44.7% | 26.7% / 6.7% | 58.3% / 40.3% |
| `B2_coverup` | 78.3% / 61.1% | 58.3% / 39.8% | 56.7% / 50.0% | 65.0% / 41.4% |
| `B3_testweaver_filtered` | 73.3% / 52.2% | 63.3% / 33.1% | 41.7% / 25.8% | 56.7% / 38.4% |
| `B3_testweaver_raw` | 73.3% / 52.2% | 63.3% / 33.1% | 41.7% / 25.8% | 56.7% / 38.4% |
| `B4_agentless` | 78.3% / 61.1% | 63.3% / 31.7% | 38.3% / 20.0% | 61.7% / 40.6% |
| `B5_swe_agent` | 55.0% / 50.0% | 65.0% / 38.0% | 65.0% / 63.3% | 50.0% / 44.3% |
| `B6_deepseek_harness` | 58.3% / 44.4% | 51.7% / 42.3% | 65.0% / 63.3% | 85.0% / 76.0% |
| `B7_claude_code` | 56.7% / 44.4% | 26.7% / 23.3% | 18.3% / 8.3% | 63.3% / 39.5% |
| `B8_codex_cli` | 91.7% / 85.6% | 66.7% / 44.7% | 68.3% / 63.3% | 50.0% / 34.4% |

## Engineering Integrity Audit

- Completed records: `216` | `EMPTY_OUTPUT`: `13` | Timeouts (salvaged): `32` | Infra retries: `0` | Leakage flags: `5`
