# Cross-Model Experiment Report — Profile `gpt_astra` (`gpt-6-astra`)

- **Generated**: `2026-12-25T01:33:45` | **Complete**: `True` (`0` missing)
- **Channel**: `https://drc.totokens.cc/responses` (`responses`) | **Requested**: `gpt-6-astra` | **Returned**: `['gpt-6-astra']`
- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `3,169,529` (`BASE=686,561`, `3×P3=2,482,968`)

## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)

| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `Q-SemCov` | All-EqFP | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 12 (12) | 99.2% / 95.6% | **94.6%** (227/240) | **93.0%** / 94.2% (66/71) | — | 157/246 (63.82%) | N/A | 0 | 57.2k (0.0k) | 283k / 26k |
| `QSemCov_NoObs_SameBudget` | 12 (12) | 99.4% / 96.2% | **95.8%** (230/240) | **95.8%** / 95.8% (68/71) | — | 173/336 (51.49%) | 16/90 (12/86 / 4/4 · 4m) | 5 | 134.3k (77.1k) | 672k / 54k |
| `QSemCov_no_EqGate` | 12 (12) | 99.3% / 96.0% | **95.4%** (229/240) | **95.8%** / 95.8% (68/71) | 77.3% | 164/414 (39.61%) | 7/168 (7/160 / 0/8 · 4m) | 0 | 117.6k (60.4k) | 571k / 75k |
| `QSemCov_Full` | 12 (12) | 99.3% / 96.0% | **95.8%** (230/240) | **95.8%** / 95.8% (68/71) | 77.3% | 157/387 (40.57%) | 0/141 (0/135 / 0/6 · 2m) | 6 | 126.7k (69.5k) | 621k / 94k |

## Table 2: Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_vs_NoObs` | 12 | `+0.00pp` `[0.0, 0.0]` | `1` | `0W/12T/0L` | `0:0` (`p=1`) | `0:0` (`p=1`) |
| `Full_vs_BASE` | 12 | `+1.67pp` `[0.0, 5.0]` | `1` | `1W/11T/0L` | `3:0` (`p=0.25`) | `2:0` (`p=0.5`) |
| `Full_vs_NoGate` | 12 | `+0.00pp` `[0.0, 0.0]` | `1` | `0W/12T/0L` | `1:0` (`p=1`) | `0:0` (`p=1`) |
| `Full_vs_NoObs_no_qsd` | 11 | `+0.00pp` `[0.0, 0.0]` | `1` | `0W/11T/0L` | `0:0` (`p=1`) | `0:0` (`p=1`) |

## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)

| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | 17/20 · 10/10 | 17/20 · 10/10 | 17/20 · 10/10 | **17/20 · 10/10** | 0/12 |
| `qiskit.quantum_info.operators.channel.kraus` | `qiskit` | 5 | 20/20 · 5/5 | 20/20 · 5/5 | 20/20 · 5/5 | **20/20 · 5/5** | 0/129 |
| `qiskit.circuit.library.arithmetic.quadratic_form` | `qiskit` | 5 | 17/20 · 3/5 | 17/20 · 3/5 | 17/20 · 3/5 | **17/20 · 3/5** | N/A |
| `qutip.wigner` | `qutip` | 10 | 18/20 · 8/10 | 20/20 · 10/10 | 20/20 · 10/10 | **20/20 · 10/10** | N/A |
| `qutip.measurement` | `qutip` | 3 | 20/20 · 3/3 | 20/20 · 3/3 | 20/20 · 3/3 | **20/20 · 3/3** | N/A |
| `qutip.solver.sode.rouchon` | `qutip` | 4 | 20/20 · 4/4 | 20/20 · 4/4 | 20/20 · 4/4 | **20/20 · 4/4** | N/A |
| `pennylane.ops.qubit.parametric_ops_single_qubit` | `pennylane` | 10 | 20/20 · 10/10 | 20/20 · 10/10 | 20/20 · 10/10 | **20/20 · 10/10** | N/A |
| `pennylane.pauli.conversion` | `pennylane` | 5 | 19/20 · 5/5 | 19/20 · 5/5 | 19/20 · 5/5 | **19/20 · 5/5** | N/A |
| `pennylane.qchem.tapering` | `pennylane` | 4 | 18/20 · 4/4 | 19/20 · 4/4 | 18/20 · 4/4 | **19/20 · 4/4** | N/A |
| `cirq.experiments.xeb_fitting` | `cirq` | 2 | 20/20 · 2/2 | 20/20 · 2/2 | 20/20 · 2/2 | **20/20 · 2/2** | N/A |
| `cirq.transformers.routing.route_circuit_cqc` | `cirq` | 3 | 19/20 · 3/3 | 19/20 · 3/3 | 19/20 · 3/3 | **19/20 · 3/3** | N/A |
| `cirq.ops.phased_x_z_gate` | `cirq` | 10 | 19/20 · 9/10 | 19/20 · 9/10 | 19/20 · 9/10 | **19/20 · 9/10** | N/A |
