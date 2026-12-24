# Cross-Model Experiment Report — Profile `glm` (`glm-5.3`)

- **Generated**: `2026-12-24T16:01:05` | **Complete**: `False` (`4` missing)
- **Channel**: `https://api.tokenhub.market/v1/chat/completions` (`chat_completions`) | **Requested**: `glm-5.3` | **Returned**: `['glm-5.3']`
- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `2,902,962` (`BASE=914,275`, `3×P3=1,988,687`)

## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)

| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `Q-SemCov` | All-EqFP | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 11 (11) | 82.5% / 71.4% | **52.7%** (116/220) | **41.0%** / 40.3% (25/61) | — | 8/15 (53.33%) | N/A | 0 | 83.1k (0.0k) | 360k / 117k |
| `QSemCov_NoObs_SameBudget` | 11 (11) | 87.9% / 78.2% | **70.9%** (156/220) | **54.1%** / 55.8% (33/61) | — | 8/26 (30.77%) | 0/11 (0/11 / N/A · 3m) | 4 | 143.4k (60.3k) | 650k / 161k |
| `QSemCov_no_EqGate` | 11 (11) | 88.4% / 77.9% | **65.9%** (145/220) | **62.3%** / 71.4% (38/61) | 68.3% | 12/27 (44.44%) | 4/12 (4/12 / N/A · 3m) | 0 | 146.0k (62.9k) | 663k / 189k |
| `QSemCov_Full` | 11 (11) | 90.5% / 80.0% | **64.1%** (141/220) | **60.7%** / 66.4% (37/61) | 67.2% | 8/20 (40.0%) | 0/5 (0/5 / N/A · 3m) | 5 | 140.7k (57.6k) | 635k / 219k |

## Table 2: Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_vs_NoObs` | 11 | `+10.61pp` `[-11.82, 35.46]` | `0.5625` | `4W/5T/2L` | `11:26` (`p=0.02007`) | `8:4` (`p=0.3877`) |
| `Full_vs_BASE` | 11 | `+26.06pp` `[9.09, 46.06]` | `0.01562` | `7W/4T/0L` | `25:0` (`p=5.96e-08`) | `12:0` (`p=0.0004883`) |
| `Full_vs_NoGate` | 11 | `-5.00pp` `[-15.91, 3.64]` | `0.5` | `1W/8T/2L` | `5:9` (`p=0.424`) | `2:3` (`p=1`) |
| `Full_vs_NoObs_no_qsd` | 11 | `+10.61pp` `[-11.82, 35.46]` | `0.5625` | `4W/5T/2L` | `11:26` (`p=0.02007`) | `8:4` (`p=0.3877`) |

## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)

| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | — | — | — | **—** | N/A |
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
