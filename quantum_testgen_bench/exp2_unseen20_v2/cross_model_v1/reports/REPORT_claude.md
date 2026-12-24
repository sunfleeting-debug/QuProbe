# Cross-Model Experiment Report — Profile `claude` (`claude-sonnet-5`)

- **Generated**: `2026-12-24T06:34:50` | **Complete**: `True` (`0` missing)
- **Channel**: `https://drc.totokens.cc/v1/messages` (`messages`) | **Requested**: `claude-sonnet-5` | **Returned**: `['claude-sonnet-5']`
- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `4,837,988` (`BASE=880,084`, `3×P3=3,957,904`)

## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)

| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `Q-SemCov` | All-EqFP | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 12 (12) | 82.2% / 73.2% | **61.2%** (147/240) | **56.3%** / 55.3% (40/71) | — | 21/92 (22.83%) | N/A | 0 | 73.3k (0.0k) | 0k / 131k |
| `QSemCov_NoObs_SameBudget` | 12 (12) | 93.4% / 87.4% | **75.8%** (182/240) | **70.4%** / 75.3% (50/71) | — | 24/159 (15.09%) | 3/67 (0/40 / 3/27 · 3m) | 17 | 171.9k (98.5k) | 0k / 140k |
| `QSemCov_no_EqGate` | 12 (12) | 93.5% / 87.1% | **77.5%** (186/240) | **74.7%** / 83.3% (53/71) | 71.5% | 46/175 (26.29%) | 25/83 (23/57 / 2/26 · 4m) | 0 | 182.3k (109.0k) | 0k / 281k |
| `QSemCov_Full` | 12 (12) | 95.4% / 91.3% | **83.8%** (201/240) | **90.1%** / 93.3% (64/71) | 77.0% | 24/176 (13.64%) | 3/84 (0/47 / 3/37 · 3m) | 13 | 195.7k (122.3k) | 0k / 218k |

## Table 2: Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_vs_NoObs` | 12 | `+18.06pp` `[5.83, 33.06]` | `0.03125` | `6W/6T/0L` | `22:3` (`p=0.0001565`) | `14:0` (`p=0.0001221`) |
| `Full_vs_BASE` | 12 | `+38.06pp` `[17.78, 59.72]` | `0.007812` | `8W/4T/0L` | `54:0` (`p=1.11e-16`) | `24:0` (`p=1.192e-07`) |
| `Full_vs_NoGate` | 12 | `+10.00pp` `[0.0, 21.67]` | `0.25` | `3W/9T/0L` | `18:3` (`p=0.00149`) | `13:2` (`p=0.007385`) |
| `Full_vs_NoObs_no_qsd` | 11 | `+19.70pp` `[7.27, 34.85]` | `0.03125` | `6W/5T/0L` | `22:3` (`p=0.0001565`) | `14:0` (`p=0.0001221`) |

## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)

| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | 16/20 · 10/10 | 17/20 · 10/10 | 17/20 · 10/10 | **17/20 · 10/10** | 3/78 |
| `qiskit.quantum_info.operators.channel.kraus` | `qiskit` | 5 | 14/20 · 4/5 | 14/20 · 4/5 | 15/20 · 5/5 | **16/20 · 5/5** | 0/5 |
| `qiskit.circuit.library.arithmetic.quadratic_form` | `qiskit` | 5 | 18/20 · 3/5 | 18/20 · 3/5 | 18/20 · 3/5 | **19/20 · 4/5** | N/A |
| `qutip.wigner` | `qutip` | 10 | 7/20 · 2/10 | 13/20 · 6/10 | 11/20 · 4/10 | **15/20 · 8/10** | N/A |
| `qutip.measurement` | `qutip` | 3 | 12/20 · 1/3 | 12/20 · 1/3 | 14/20 · 3/3 | **14/20 · 3/3** | N/A |
| `qutip.solver.sode.rouchon` | `qutip` | 4 | 2/20 · 0/4 | 17/20 · 4/4 | 19/20 · 4/4 | **19/20 · 4/4** | N/A |
| `pennylane.ops.qubit.parametric_ops_single_qubit` | `pennylane` | 10 | 3/20 · 0/10 | 3/20 · 0/10 | 5/20 · 1/10 | **14/20 · 7/10** | N/A |
| `pennylane.pauli.conversion` | `pennylane` | 5 | 15/20 · 4/5 | 18/20 · 4/5 | 17/20 · 5/5 | **16/20 · 5/5** | N/A |
| `pennylane.qchem.tapering` | `pennylane` | 4 | 15/20 · 4/4 | 15/20 · 4/4 | 15/20 · 4/4 | **16/20 · 4/4** | N/A |
| `cirq.experiments.xeb_fitting` | `cirq` | 2 | 10/20 · 0/2 | 20/20 · 2/2 | 20/20 · 2/2 | **20/20 · 2/2** | N/A |
| `cirq.transformers.routing.route_circuit_cqc` | `cirq` | 3 | 16/20 · 3/3 | 16/20 · 3/3 | 16/20 · 3/3 | **16/20 · 3/3** | 0/1 |
| `cirq.ops.phased_x_z_gate` | `cirq` | 10 | 19/20 · 9/10 | 19/20 · 9/10 | 19/20 · 9/10 | **19/20 · 9/10** | N/A |
