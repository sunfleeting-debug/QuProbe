# Cross-Model Experiment Report — Profile `gpt_luna` (`gpt-6-luna`)

- **Generated**: `2026-12-24T05:33:01` | **Complete**: `True` (`0` missing)
- **Channel**: `https://drc.totokens.cc/v1/responses` (`responses`) | **Requested**: `gpt-6-luna` | **Returned**: `['gpt-6-sol']`
- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `1,684,581` (`BASE=393,557`, `3×P3=1,291,024`)

## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)

| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `Q-SemCov` | All-EqFP | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 12 (12) | 95.2% / 88.4% | **73.3%** (176/240) | **70.4%** / 74.9% (50/71) | — | 27/93 (29.03%) | N/A | 0 | 32.8k (0.0k) | 43k / 7k |
| `QSemCov_NoObs_SameBudget` | 12 (12) | 96.3% / 91.5% | **77.9%** (187/240) | **78.9%** / 85.0% (56/71) | — | 28/126 (22.22%) | 1/33 (0/22 / 1/11 · 3m) | 4 | 68.2k (35.5k) | 89k / 13k |
| `QSemCov_no_EqGate` | 12 (12) | 96.3% / 91.3% | **82.9%** (199/240) | **84.5%** / 89.2% (60/71) | 75.6% | 34/121 (28.1%) | 7/28 (7/22 / 0/6 · 3m) | 0 | 69.0k (36.2k) | 120k / 31k |
| `QSemCov_Full` | 12 (12) | 96.4% / 91.5% | **80.0%** (192/240) | **83.1%** / 88.3% (59/71) | 73.7% | 27/118 (22.88%) | 0/25 (0/16 / 0/9 · 3m) | 7 | 68.7k (35.9k) | 145k / 105k |

## Table 2: Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_vs_NoObs` | 12 | `+3.33pp` `[0.0, 7.5]` | `0.25` | `3W/9T/0L` | `8:3` (`p=0.2266`) | `3:0` (`p=0.25`) |
| `Full_vs_BASE` | 12 | `+13.47pp` `[3.33, 25.83]` | `0.0625` | `5W/7T/0L` | `16:0` (`p=3.052e-05`) | `9:0` (`p=0.003906`) |
| `Full_vs_NoGate` | 12 | `-0.83pp` `[-2.5, 0.0]` | `1` | `0W/11T/1L` | `5:12` (`p=0.1435`) | `0:1` (`p=1`) |
| `Full_vs_NoObs_no_qsd` | 11 | `+3.64pp` `[0.0, 8.18]` | `0.25` | `3W/8T/0L` | `8:2` (`p=0.1094`) | `3:0` (`p=0.25`) |

## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)

| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | 8/20 · 7/10 | 9/20 · 7/10 | 11/20 · 8/10 | **8/20 · 7/10** | 0/19 |
| `qiskit.quantum_info.operators.channel.kraus` | `qiskit` | 5 | 18/20 · 5/5 | 18/20 · 5/5 | 18/20 · 5/5 | **18/20 · 5/5** | 0/5 |
| `qiskit.circuit.library.arithmetic.quadratic_form` | `qiskit` | 5 | 14/20 · 3/5 | 14/20 · 3/5 | 16/20 · 3/5 | **14/20 · 3/5** | N/A |
| `qutip.wigner` | `qutip` | 10 | 13/20 · 3/10 | 16/20 · 6/10 | 17/20 · 7/10 | **17/20 · 7/10** | N/A |
| `qutip.measurement` | `qutip` | 3 | 12/20 · 1/3 | 14/20 · 3/3 | 16/20 · 3/3 | **15/20 · 3/3** | N/A |
| `qutip.solver.sode.rouchon` | `qutip` | 4 | 17/20 · 4/4 | 17/20 · 4/4 | 20/20 · 4/4 | **17/20 · 4/4** | N/A |
| `pennylane.ops.qubit.parametric_ops_single_qubit` | `pennylane` | 10 | 14/20 · 6/10 | 14/20 · 6/10 | 15/20 · 7/10 | **15/20 · 7/10** | N/A |
| `pennylane.pauli.conversion` | `pennylane` | 5 | 16/20 · 4/5 | 16/20 · 4/5 | 17/20 · 5/5 | **19/20 · 5/5** | N/A |
| `pennylane.qchem.tapering` | `pennylane` | 4 | 11/20 · 3/4 | 15/20 · 4/4 | 15/20 · 4/4 | **16/20 · 4/4** | N/A |
| `cirq.experiments.xeb_fitting` | `cirq` | 2 | 19/20 · 2/2 | 19/20 · 2/2 | 19/20 · 2/2 | **19/20 · 2/2** | N/A |
| `cirq.transformers.routing.route_circuit_cqc` | `cirq` | 3 | 15/20 · 3/3 | 16/20 · 3/3 | 16/20 · 3/3 | **15/20 · 3/3** | 0/1 |
| `cirq.ops.phased_x_z_gate` | `cirq` | 10 | 19/20 · 9/10 | 19/20 · 9/10 | 19/20 · 9/10 | **19/20 · 9/10** | N/A |
