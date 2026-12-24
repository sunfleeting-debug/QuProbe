# Cross-Model Complete 12-Module Report — Profile `glm` (`glm-5.3`)

- **Generated**: `2026-12-24T16:42:05` | **Complete**: `True` (`0` missing)
- **Channel**: `https://api.tokenhub.market/v1/chat/completions` (`chat_completions`) | **Requested**: `glm-5.3` | **Returned**: `['glm-5.3']`
- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `3,172,066` (`BASE=1,011,385`, `3×P3=2,160,681`)
- **Transparency Note**: 11/12 modules graded via standard pipeline; qiskit.synthesis.unitary.qsd graded via GLM_QSD_CLEAN_GRADE.json (all 20 mutants, 3/3 sandbox, 4 modeled EqFP transforms, and P3-only EQ_CIRCUIT_TRANSPILE_REWRITE cleanly scored; BASE test_get_ucrz_*_s2_2 triggers KeyError: 'rz' under transpile).

## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)

| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `CLS−QTM` | `Q-SemCov` | All-EqFP *(4-mod on qsd)* | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 12 (12) | 81.8% / 70.9% | **51.7%** (124/240) | **43.7%** / 41.9% (31/71) | +11.4pp | — | 21/47 (44.68%) | N/A | 0 | 84.3k (0.0k) | 410k / 129k |
| `QSemCov_NoObs_SameBudget` | 12 (12) | 87.5% / 78.6% | **70.4%** (169/240) | **60.6%** / 59.4% (43/71) | +14.0pp | — | 21/66 (31.82%) | 1/27 (0/19 / 1/8 · 4m) | 7 | 144.9k (60.6k) | 722k / 182k |
| `QSemCov_no_EqGate` | 12 (12) | 88.5% / 78.7% | **65.8%** (158/240) | **67.6%** / 73.8% (48/71) | -2.5pp | 71.2% | 29/70 (41.43%) | 9/32 (8/23 / 1/9 · 4m) | 0 | 145.9k (61.6k) | 729k / 210k |
| `QSemCov_Full` | 12 (12) | 90.4% / 80.8% | **64.2%** (154/240) | **66.2%** / 69.2% (47/71) | -2.9pp | 70.2% | 21/58 (36.21%) | 1/16 (0/11 / 1/5 · 4m) | 18 | 142.1k (57.8k) | 709k / 231k |

## Table 2: Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_vs_NoObs` | 12 | `+9.72pp` `[-10.83, 33.06]` | `0.5625` | `4W/6T/2L` | `11:26` (`p=0.02007`) | `8:4` (`p=0.3877`) |
| `Full_vs_BASE` | 12 | `+27.22pp` `[11.67, 45.83]` | `0.007812` | `8W/4T/0L` | `30:0` (`p=1.863e-09`) | `16:0` (`p=3.052e-05`) |
| `Full_vs_NoGate` | 12 | `-4.58pp` `[-14.58, 3.33]` | `0.5` | `1W/9T/2L` | `5:9` (`p=0.424`) | `2:3` (`p=1`) |
| `Full_vs_NoObs_no_qsd` | 11 | `+10.61pp` `[-11.82, 35.46]` | `0.5625` | `4W/5T/2L` | `11:26` (`p=0.02007`) | `8:4` (`p=0.3877`) |
| `Full_vs_BASE_no_qsd` | 11 | `+26.06pp` `[9.09, 46.06]` | `0.01562` | `7W/4T/0L` | `25:0` (`p=5.96e-08`) | `12:0` (`p=0.0004883`) |

## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)

| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | 8/20 · 6/10 | 13/20 · 10/10 | 13/20 · 10/10 | **13/20 · 10/10** | 1/11 |
| `qiskit.quantum_info.operators.channel.kraus` | `qiskit` | 5 | 16/20 · 4/5 | 17/20 · 5/5 | 17/20 · 5/5 | **17/20 · 5/5** | 0/3 |
| `qiskit.circuit.library.arithmetic.quadratic_form` | `qiskit` | 5 | 6/20 · 1/5 | 15/20 · 3/5 | 6/20 · 1/5 | **6/20 · 1/5** | N/A |
| `qutip.wigner` | `qutip` | 10 | 10/20 · 3/10 | 14/20 · 4/10 | 11/20 · 4/10 | **11/20 · 4/10** | N/A |
| `qutip.measurement` | `qutip` | 3 | 11/20 · 1/3 | 12/20 · 1/3 | 14/20 · 3/3 | **13/20 · 3/3** | N/A |
| `qutip.solver.sode.rouchon` | `qutip` | 4 | 1/20 · 0/4 | 12/20 · 4/4 | 12/20 · 4/4 | **7/20 · 2/4** | N/A |
| `pennylane.ops.qubit.parametric_ops_single_qubit` | `pennylane` | 10 | 4/20 · 1/10 | 8/20 · 1/10 | 4/20 · 1/10 | **7/20 · 3/10** | N/A |
| `pennylane.pauli.conversion` | `pennylane` | 5 | 16/20 · 4/5 | 16/20 · 4/5 | 17/20 · 5/5 | **17/20 · 5/5** | N/A |
| `pennylane.qchem.tapering` | `pennylane` | 4 | 9/20 · 0/4 | 11/20 · 0/4 | 10/20 · 1/4 | **9/20 · 0/4** | N/A |
| `cirq.experiments.xeb_fitting` | `cirq` | 2 | 13/20 · 2/2 | 19/20 · 2/2 | 19/20 · 2/2 | **19/20 · 2/2** | 0/1 |
| `cirq.transformers.routing.route_circuit_cqc` | `cirq` | 3 | 11/20 · 0/3 | 13/20 · 0/3 | 16/20 · 3/3 | **16/20 · 3/3** | 0/1 |
| `cirq.ops.phased_x_z_gate` | `cirq` | 10 | 19/20 · 9/10 | 19/20 · 9/10 | 19/20 · 9/10 | **19/20 · 9/10** | N/A |
