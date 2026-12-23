# Experiment 2 RQ5 — 4 Top-Venue SOTA Baselines vs `QSemCov_Full` on `Qwen` (`Unseen-20`)

- **Generated**: `2026-12-23T20:25:44` | **Model**: `Qwen` | **Status**: `COMPLETE` (`79/80` strict + `1/80` fair-control read-only audit on `B9_advertest/cirq.experiments.xeb_fitting`, 0 bytes modified in `runs_qwen/`)

## Table 1: Overall Results (`Qwen`, 400 Mutants / 114 `QTM_*`)

| Method (`Qwen`) | n (VP) | LC / BC | **PO-Mut (400)** | **PO-QMut (114)** *(Micro / Macro)* | `CLS−QTM` | All-EqFP | Avg Tok | QTM / 100k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | 20 (20) | 83.41% / 75.04% | **51.75%** (207/400) | **41.23%** / 39.17% (47/114) | +14.7pp | 32/100 (32.0%) | 343.1k | **0.68** |
| `B3_testweaver` | 20 (20) | 86.03% / 78.19% | **50.5%** (202/400) | **29.82%** / 27.28% (34/114) | +28.9pp | 19/157 (12.1%) | 159.0k | **1.07** |
| `B9_advertest` | 20 (18) | 75.37% / 66.52% | **57.0%** (228/400) | **44.74%** / 41.5% (51/114) | +17.1pp | 90/281 (32.03%) | 360.2k | **0.71** |
| `B9_advertest (strict 19/20)` | 19 (17) | 75.1% / 66.4% | **55.53%** (211/380) | **43.75%** / 38.42% (49/112) | +16.7pp | 88/279 (31.54%) | 362.3k | **0.71** |
| `B10_ach` | 20 (20) | 88.95% / 79.38% | **55.75%** (223/400) | **38.6%** / 35.95% (44/114) | +24.0pp | 80/200 (40.0%) | 144.8k | **1.52** |
| `QSemCov_Full` | 20 (20) | 85.08% / 76.45% | **66.5%** (266/400) | **66.67%** / 67.32% (76/114) | -0.2pp | 59/313 (18.85%) | 136.3k | **2.79** |

## Table 2: Paired Statistical Tests (`Qwen QSemCov_Full` vs 4 SOTA Baselines)

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilc `p` (`Holm-4`) | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `QSemCov_Full vs B2_coverup (Qwen, fair 20/20)` | 20 | `+28.16pp` `[5.33, 49.89]` | `0.03528` (`0.06836`) | `12W/6T/2L` | `89:30` (`p=5.688e-08`) | `41:12` (`p=8.171e-05`) |
| `QSemCov_Full vs B3_testweaver (Qwen, fair 20/20)` | 20 | `+40.04pp` `[27.56, 52.81]` | `3.052e-05` (`0.0001221`) | `16W/4T/0L` | `77:13` (`p=3.175e-12`) | `42:0` (`p=4.547e-13`) |
| `QSemCov_Full vs B9_advertest (Qwen, fair 20/20)` | 20 | `+25.82pp` `[6.0, 46.5]` | `0.03418` (`0.06836`) | `10W/8T/2L` | `74:36` (`p=0.0003713`) | `35:10` (`p=0.0002471`) |
| `QSemCov_Full vs B9_advertest (Qwen, strict 19/20)` | 19 | `+27.18pp` `[6.73, 48.42]` | `0.03418` (`—`) | `10W/7T/2L` | `73:31` (`p=4.657e-05`) | `35:10` (`p=0.0002471`) |
| `QSemCov_Full vs B10_ach (Qwen, fair 20/20)` | 20 | `+31.37pp` `[18.21, 45.19]` | `0.0002441` (`0.0007324`) | `13W/6T/1L` | `63:20` (`p=2.431e-06`) | `34:2` (`p=1.941e-08`) |
