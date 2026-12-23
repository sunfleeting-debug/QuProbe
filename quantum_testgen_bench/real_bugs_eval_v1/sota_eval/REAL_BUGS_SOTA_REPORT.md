# Experiment 3 (Battlefield 2A) — External Top-Venue SOTA Baselines on `Real-Bugs-46` (`DeepSeek`)

- **Generated**: `2026-12-23T09:37:42` | **Complete**: `True` (`0` missing)

## Table 1: External SOTA (`B2_coverup`, `B10_ach`) vs Sealed Internal Ladder (`Real-Bugs-46`, Protocol A `90s` Replay)

| Arm | n (`Clean`) | `Fix 3/3` | **All-46 `PO 3/3 P→F`** | **Clean-Denom `P→F`** | `quantum-core` | `framework-eng` | `All-EqFP` *(inc)* | Avg Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B2_coverup` | 46 (`39`) | 42/46 | **13/46 (28.26%)** | 13/39 (33.33%) | 9/31 | 4/15 | 24/147 (16.33%, inc=4) | 492.5k |
| `B10_ach` | 46 (`44`) | 46/46 | **20/46 (43.48%)** | 20/44 (45.45%) | 13/31 | 7/15 | 98/276 (35.51%, inc=1) | 131.0k |
| `BASE` | 46 (`44`) | 46/46 | **15/46 (32.61%)** | 15/44 (34.09%) | 10/31 | 5/15 | 40/229 (17.47%, inc=0) | 58.5k |
| `FixedContract_EqGate` | 46 (`44`) | 46/46 | **16/46 (34.78%)** | 16/44 (36.36%) | 11/31 | 5/15 | 34/240 (14.17%, inc=1) | 88.8k |
| `QSemCov_no_EqGate` | 46 (`41`) | 46/46 | **15/46 (32.61%)** | 15/41 (36.59%) | 9/31 | 6/15 | 315/826 (38.14%, inc=0) | 122.3k |
| `QSemCov_Full` | 46 (`43`) | 46/46 | **18/46 (39.13%)** | 18/43 (41.86%) | 11/31 | 7/15 | 42/449 (9.35%, inc=0) | 117.4k |

## Table 2: Paired Exact McNemar (`QSemCov_Full` vs External SOTA, All-46 Protocol A)

| Comparison | n | `only_Full : only_SOTA` | `both / neither` | Exact McNemar `p` |
| :--- | :---: | :---: | :---: | :---: |
| `QSemCov_Full_vs_B2_coverup` | 46 | **`10 : 5`** | `8 / 23` | **`0.3018`** |
| `QSemCov_Full_vs_B10_ach` | 46 | **`3 : 5`** | `15 / 23` | **`0.7266`** |
