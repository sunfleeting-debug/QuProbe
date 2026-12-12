# Experiment 2 Follow-up: Budget-Matched `B6` & Orthogonal `B6 + Q-SemCov` Plug-in

- **Generated**: `2026-12-12T16:27:11` | **Status**: `COMPLETE`

## Table 1: Overall Comparison (Unseen-20 Holdout)

| Method | n | VP / Empty | LC / BC | **PO-Mut** | **PO-QMut** | `CLS−QTM` | All-EqFP | P3-EqFP | Avg Calls / Tok | QTM / 100k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `QSemCov_Full` | 20 | 20 / 0 | 91.9% / 84.4% | **73.5%** (294/400) | **79.8%** (91/114) | -8.8pp | 147/475 (30.95%) | 1/223 (0.45%) | 10.9 / 113.6k | **4.00** |
| `B6_BudgetMatched` | 20 | 10 / 0 | 92.6% / 86.0% | **74.5%** (298/400) | **63.2%** (72/114) | +15.9pp | 32/170 (18.82%) | N/A | 9.6 / 271.7k | **1.32** |
| `B6_deepseek_harness` | 20 | 19 / 0 | 98.1% / 94.2% | **88.2%** (353/400) | **86.8%** (99/114) | +2.0pp | 61/245 (24.9%) | N/A | 45.7 / 1935.0k | **0.26** |
| `B6_plus_QSemCov` | 20 | 20 / 0 | 98.3% / 94.5% | **90.5%** (362/400) | **92.1%** (105/114) | -2.2pp | 73/454 (16.08%) | 12/209 (5.74%) | 49.7 / 1991.2k | **0.26** |

## Table 2: Key Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total (`only_A:only_B`, `p`) | McNemar QTM (`only_A:only_B`, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `QSemCov_Full vs B6_BudgetMatched` | 20 | `+16.02pp` `[-0.26, 32.58]` | `0.104` | `9W/6T/5L` | `42:46` (`p=0.7493`) | `28:9` (`p=0.002563`) |
| `B6_plus_QSemCov vs B6_deepseek_harness` | 20 | `+7.33pp` `[0.0, 18.67]` | `0.5` | `2W/18T/0L` | `9:0` (`p=0.003906`) | `6:0` (`p=0.03125`) |
| `B6_plus_QSemCov vs QSemCov_Full` | 20 | `+13.68pp` `[2.61, 27.25]` | `0.02734` | `7W/11T/2L` | `70:2` (`p=1.113e-18`) | `16:2` (`p=0.001312`) |
