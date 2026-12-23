# Real-Bugs-46 Same-Protocol Blind Manual Audit (`QSemCov_Full` vs `B10_ach` Meta ACH vs `B2_coverup`)

- **Generated**: `2026-12-23T23:23:11` (0-API read-only source-diff & test-code audit; zero modifications to sealed `runs_deepseek/`)
- **Protocol Symmetry**: Applies the exact same `BORDERLINE_*` audit standard previously applied to `QSemCov_Full` (`qswe_pennylane_44`) to ALL 20 `B10_ach` catches and ALL 13 `B2_coverup` catches.

## 1. Key Discovery: Representation Lock-In Disguised as a Bug Catch (`qiskit_16492_initializer_uncompute`)

- On `qiskit_16492_initializer_uncompute`, Qiskit PR #16492 replaced `Isometry(self.params, 0, 0)._gates_to_uncompute()` with `self._stateprep.definition.inverse()` to fix non-vector inputs such as `Initialize('01')` (where buggy code returned a 1-qubit circuit instead of 2-qubit — genuinely caught by `B2_coverup`).
- However, **`B10_ach`'s sole failing test** (`test_initialize_gates_to_uncompute_is_inverse_of_stateprep_s0_10`) only passed 1-qubit statevector `Initialize([1/sqrt(2), 1/sqrt(2)])` and asserted syntactic circuit equality against a private attribute: `assert uncompute == init._stateprep.definition.inverse()`.
- Direct verification in Qiskit 2.5.2 proves `c_before` (`multiplexer`) and `c_after` (`isometry_to_uncompute`) are **100% physically equivalent** (`Operator(c_before).equiv(Operator(c_after)) == True`, `|<0|c_before|+>|^2 == 1.0 == |<0|c_after|+>|^2`). Thus `B10_ach`'s catch is a **`BORDERLINE_CIRCUIT_EQUIV_LOCKIN`** false positive!
- Meanwhile, **`B2_coverup` caught `qswe_pennylane_44` using the exact same `match='probabilities greater than 1'` regex** as `QSemCov_Full` (`BORDERLINE_ERROR_MSG_MATCH`).

## 2. Symmetric Protocol A / B / C Summary Table (`n = 46`)

| Arm | Prot. A (Raw 90s) | Prot. B (+240s idle) | **Prot. C (Symmetric Audited)** | Deducted Borderline Catch | **All-EqFP** | `EQ_CIRCUIT_GLOBAL_PHASE` | **`EQ_CIRCUIT_TRANSPILE_REWRITE` (Held-Out)** |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `B2_coverup` (FSE'25) | 13/46 (28.3%) | 13/46 (28.3%) | **12/46 (26.1%)** | `qswe_pennylane_44` (regex) | 24/147 (16.3%, inc=4) | 13/128 (10.2%) | **11/19 (57.9%)** |
| `B10_ach` (FSE'25 Meta ACH) | 20/46 (43.5%) | 20/46 (43.5%) | **19/46 (41.3%)** | `qiskit_16492` (equiv lock-in!) | **98/276 (35.5%)** | 66/212 (31.1%) | **32/64 (50.0%)** |
| **`QSemCov_Full` (Ours)** | 18/46 (39.1%) | 19/46 (41.3%) | **18/46 (39.1%)** | `qswe_pennylane_44` (regex) | **42/449 (9.4%)** | 34/323 (10.5%; P3 `0/147`) | **8/126 (6.3%; P3 `2/73 = 2.7%`)** |

- **Symmetric Protocol C McNemar**: `Full (18)` vs `Meta ACH (19)` = `2:3` (**`p = 1.0000`**, statistical tie; Full uniquely catches `qiskit_16215_commuting_2q_phase, qswe_qiskit_114`, ACH uniquely catches `qiskit_16309_bit_array_padding, qutip_heom_ado_state, qutip_heom_final_ado`). `Full (18)` vs `CoverUp (12)` = `10:4` (`p = 0.1796`).
- **Why Meta ACH suffers `3.8×` higher `All-EqFP` and `18×` higher held-out compiler-rewrite FP (`50.0%` vs `2.7%` P3)**: On circuit bugs such as `qiskit_16530_boolean_oracle` (`37/81` FP) and `qiskit_16492`, ACH asserts syntactic `len(qc.data) == 1`, `qc.data[0].operation.name == 'x'`, and `uncompute == expected`, whereas `QSemCov_Full` asserts physical `Operator(qc)` equivalence.
