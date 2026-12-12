# 47 Real Quantum Bugs De-Mining & 3/3 P→F Gate Audit Report (0-API)

- **Generated**: `2026-12-09T10:43:34` | **Total Wall**: `1536.7s` | **LLM Calls**: `0`
- **Audited**: `47` → **Clean Admitted**: **`46`** | **Excluded**: **`1`**
- **Admitted by Framework**: `{'pennylane': 8, 'cirq': 5, 'qiskit': 20, 'qutip': 13}`
- **Admitted by Pre-Run Stratum**: **`quantum-core = 31`**, **`framework-engineering = 15`**
- **Admitted by Replay Tier**: `{'T1_TRUE_DUAL_COMMIT': 13, 'T2A_QISKIT_REV_PATCH': 6, 'T2B_LOCAL_SINGLE_FILE': 27}`
- **Overlap Transparency (Admitted)**: `overlap_exp1 = 1`, `overlap_pilot = 1`

## Summary by Tier & Framework

| Tier | Audited | Clean Admitted | Excluded |
| :--- | :---: | :---: | :---: |
| `T1_TRUE_DUAL_COMMIT` | 13 | **13** | 0 |
| `T2A_QISKIT_REV_PATCH` | 6 | **6** | 0 |
| `T2B_LOCAL_SINGLE_FILE` | 28 | **27** | 1 |

## Admitted Matrix (Framework × Stratum)

| Framework | `quantum-core` | `framework-engineering` | Total |
| :--- | :---: | :---: | :---: |
| `qiskit` | **12** | 8 | **20** |
| `qutip` | **13** | 0 | **13** |
| `pennylane` | **5** | 3 | **8** |
| `cirq` | **1** | 4 | **5** |

## Excluded Bugs (Mined Out!)

| Bug ID | Tier | Framework | Focal Module | Mines / Exclusion Reasons | Detail |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `qutip_rand_dm_eigs` | `T2B_LOCAL_SINGLE_FILE` | `qutip` | `qutip.random_objects` | `PYTEST_HARNESS_MISMATCH(fix_rc=0,bug_rc=-9)` |  |

## All 47 Bugs Full Audit Table

| # | Bug ID | Tier | FW | Stratum | Verdict | Imp (F/B) | 3× P→F | Overlaps (E1/Pil) | Mines / Warnings |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `qswe_pennylane_4` | `T1_` | `pennylane` | `quantum-core` | **CLEAN_MULTI_FILE** | 1/1 | PASS | 0/0 | MULTI_FILE_FIX(2) |
| 2 | `qswe_pennylane_5` | `T1_` | `pennylane` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 3 | `qswe_cirq_8` | `T1_` | `cirq` | `framework-engineering` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 4 | `qswe_pennylane_17` | `T1_` | `pennylane` | `framework-engineering` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 5 | `qswe_cirq_18` | `T1_` | `cirq` | `framework-engineering` | **CLEAN_MULTI_FILE** | 1/1 | PASS | 0/0 | MULTI_FILE_FIX(2) |
| 6 | `qswe_cirq_19` | `T1_` | `cirq` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 7 | `qswe_pennylane_20` | `T1_` | `pennylane` | `framework-engineering` | **CLEAN_MULTI_FILE** | 1/1 | PASS | 0/0 | MULTI_FILE_FIX(2) |
| 8 | `qswe_pennylane_24` | `T1_` | `pennylane` | `framework-engineering` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 9 | `qswe_cirq_27` | `T1_` | `cirq` | `framework-engineering` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 10 | `qswe_pennylane_44` | `T1_` | `pennylane` | `quantum-core` | **CLEAN_MULTI_FILE** | 1/1 | PASS | 0/0 | MULTI_FILE_FIX(2) |
| 11 | `qswe_cirq_51` | `T1_` | `cirq` | `framework-engineering` | **CLEAN_MULTI_FILE** | 1/1 | PASS | 0/0 | MULTI_FILE_FIX(3) |
| 12 | `qswe_pennylane_60` | `T1_` | `pennylane` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 13 | `qswe_pennylane_62` | `T1_` | `pennylane` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 14 | `qswe_qiskit_31` | `T2A` | `qiskit` | `framework-engineering` | **CLEAN_BEHAVIOR_DIFF** | 1/1 | PASS | 0/0 | WITNESS_OUTPUT_DIFF_ONLY(rc=0_on_both) |
| 15 | `qswe_qiskit_75` | `T2A` | `qiskit` | `quantum-core` | **CLEAN_BEHAVIOR_DIFF** | 1/1 | PASS | 0/0 | WITNESS_OUTPUT_DIFF_ONLY(rc=0_on_both) |
| 16 | `qswe_qiskit_77` | `T2A` | `qiskit` | `quantum-core` | **CLEAN_BEHAVIOR_DIFF** | 1/1 | PASS | 0/0 | WITNESS_OUTPUT_DIFF_ONLY(rc=0_on_both) |
| 17 | `qswe_qiskit_92` | `T2A` | `qiskit` | `framework-engineering` | **CLEAN_BEHAVIOR_DIFF** | 1/1 | PASS | 0/0 | WITNESS_OUTPUT_DIFF_ONLY(rc=0_on_both) |
| 18 | `qswe_qiskit_114` | `T2A` | `qiskit` | `framework-engineering` | **CLEAN_BEHAVIOR_DIFF** | 1/1 | PASS | 0/0 | WITNESS_OUTPUT_DIFF_ONLY(rc=0_on_both) |
| 19 | `qswe_qiskit_137` | `T2A` | `qiskit` | `framework-engineering` | **CLEAN_BEHAVIOR_DIFF** | 1/1 | PASS | 0/0 | WITNESS_OUTPUT_DIFF_ONLY(rc=0_on_both) |
| 20 | `qutip_bures_nan` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/1 | - |
| 21 | `qutip_nonsquare_isherm` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 22 | `qutip_qdiags_isunitary` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 23 | `qutip_clebsch_large_j` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 24 | `qutip_rand_dm_eigs` | `T2B` | `qutip` | `quantum-core` | **EXCLUDED** | 1/1 | PASS | 0/0 | PYTEST_HARNESS_MISMATCH(fix_rc=0,bug_rc=-9) |
| 25 | `qutip_propagator_negtime` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 26 | `qutip_superop_typeerr` | `T2B` | `qutip` | `quantum-core` | **CLEAN_SOFT_WARN** | 1/1 | PASS | 0/0 | MSG_STRING_ONLY_DIFF |
| 27 | `qutip_mcsolve_unnorm` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 28 | `qutip_heom_ado_state` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 29 | `qiskit_16492_initializer_uncompute` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 30 | `qiskit_16530_boolean_oracle` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 31 | `qiskit_16394_multiplier_trunc` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 32 | `qiskit_17117_qdrift_zero` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 33 | `qiskit_16920_opt_swap_measure` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 34 | `qiskit_16428_opt_annotated` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 35 | `qiskit_16201_unroll_forloops_phase` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 36 | `qiskit_16215_commuting_2q_phase` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 37 | `qiskit_16309_bit_array_padding` | `T2B` | `qiskit` | `framework-engineering` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 38 | `qiskit_16323_dagdep_phase` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 39 | `qiskit_16538_blueprint_compose` | `T2B` | `qiskit` | `framework-engineering` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 40 | `qiskit_13945_elide_perm` | `T2B` | `qiskit` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 41 | `qiskit_16336_env_seed` | `T2B` | `qiskit` | `framework-engineering` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 42 | `qiskit_16388_twirling_err` | `T2B` | `qiskit` | `framework-engineering` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 43 | `qutip_statefeedback_open` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 44 | `qutip_heom_final_ado` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 45 | `qutip_coeff_2646` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
| 46 | `qutip_steadystate_perm` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 1/0 | - |
| 47 | `qutip_ohmic_integral` | `T2B` | `qutip` | `quantum-core` | **CLEAN_PASS** | 1/1 | PASS | 0/0 | - |
