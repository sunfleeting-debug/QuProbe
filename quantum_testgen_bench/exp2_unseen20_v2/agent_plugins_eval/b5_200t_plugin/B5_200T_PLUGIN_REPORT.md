# Experiment 2 Cross-Agent Plug-in: `B5_200t_plus_QSemCov` (`Unseen-20`, Completing 4/4 Frontier Coding Agents)

- **Generated**: `2026-12-23T02:45:07` | **Complete**: `True` (`20/20`) | **Non-Empty Base Subset**: `13/20`

## Table 1: Overall & Strict Non-Empty Subset Results

| Arm | n (VP) | LC / BC | **PO-Mut** | **PO-QMut** *(Micro / Macro)* | `CLS−QTM` | All-EqFP | **P3-EqFP** *(Mod / Tr)* | Avg Tok (P3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B5_swe_agent_200t` | 20 (11) | 63.86% / 61.16% | **57.0%** (228/400) | **47.37%** / 54.42% (54/114) | +13.5pp | 33/124 (26.61%) | 0/0 (`0/0` / `0/0`) | 3027.5k (`+0.0k`) |
| `B5_200t_plus_QSemCov` | 20 (20) | 91.44% / 84.65% | **77.5%** (310/400) | **83.33%** / 83.11% (95/114) | -8.2pp | 33/273 (12.09%) | 0/149 (`0/93` / `0/56`) | 3081.1k (`+53.6k`) |
| `B5_swe_agent_200t (non-empty 13)` | 13 (11) | 98.24% / 94.08% | **87.69%** (228/260) | **84.38%** / 83.72% (54/64) | +4.4pp | 33/124 (26.61%) | 0/0 (`0/0` / `0/0`) | 3471.2k (`+0.0k`) |
| `B5_200t_plus_QSemCov (non-empty 13)` | 13 (13) | 98.43% / 94.58% | **90.0%** (234/260) | **92.19%** / 93.46% (59/64) | -2.9pp | 33/158 (20.89%) | 0/34 (`0/34` / `0/0`) | 3527.8k (`+56.6k`) |

## Table 2: Paired Tests

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilc `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B5_200t_plus_QSemCov vs B5_swe_agent_200t (all 20)` | 20 | `+28.69pp` `[13.36, 45.57]` | `0.007812` | `8W/12T/0L` | `82:0` (`p=4.136e-25`) | `41:0` (`p=9.095e-13`) |
| `B5_200t_plus_QSemCov vs B5_swe_agent_200t (strict non-empty 13)` | 13 | `+9.74pp` `[0.0, 24.1]` | `0.5` | `2W/11T/0L` | `6:0` (`p=0.03125`) | `5:0` (`p=0.0625`) |
