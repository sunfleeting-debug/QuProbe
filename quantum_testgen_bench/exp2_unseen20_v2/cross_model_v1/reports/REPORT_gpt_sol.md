# Cross-Model Experiment Report — Profile `gpt_sol` (`gpt-6.1-sol`)

- **Generated**: `2026-12-24T21:10:47` | **Complete**: `True` (`0` missing)
- **Channel**: `https://ai.xxcy.shop/v1/responses` (`responses`) | **Requested**: `gpt-6.1-sol` | **Returned**: `['gpt-6.1-sol']`
- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `2,376,959` (`BASE=463,034`, `3×P3=1,913,925`)

## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)

| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `Q-SemCov` | All-EqFP | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 12 (12) | 92.5% / 87.7% | **76.7%** (184/240) | **74.7%** / 80.4% (53/71) | — | 150/241 (62.24%) | N/A | 0 | 38.6k (0.0k) | 200k / 8k |
| `QSemCov_NoObs_SameBudget` | 12 (12) | 96.0% / 92.2% | **85.0%** (204/240) | **81.7%** / 86.2% (58/71) | — | 155/376 (41.22%) | 5/135 (2/118 / 3/17 · 3m) | 1 | 90.8k (52.3k) | 488k / 34k |
| `QSemCov_no_EqGate` | 12 (12) | 96.6% / 92.5% | **87.9%** (211/240) | **87.3%** / 90.8% (62/71) | 76.1% | 158/347 (45.53%) | 8/106 (8/81 / 0/25 · 4m) | 0 | 88.8k (50.2k) | 499k / 10k |
| `QSemCov_Full` | 12 (12) | 96.4% / 92.6% | **87.9%** (211/240) | **87.3%** / 90.8% (62/71) | 74.8% | 156/333 (46.85%) | 6/92 (6/74 / 0/18 · 3m) | 0 | 95.6k (57.1k) | 532k / 48k |

## Table 2: Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_vs_NoObs` | 12 | `+4.58pp` `[0.0, 10.0]` | `0.25` | `3W/9T/0L` | `9:2` (`p=0.06543`) | `4:0` (`p=0.125`) |
| `Full_vs_BASE` | 12 | `+10.42pp` `[2.5, 19.17]` | `0.125` | `4W/8T/0L` | `27:0` (`p=1.49e-08`) | `9:0` (`p=0.003906`) |
| `Full_vs_NoGate` | 12 | `+0.00pp` `[0.0, 0.0]` | `1` | `0W/12T/0L` | `2:2` (`p=1`) | `0:0` (`p=1`) |
| `Full_vs_NoObs_no_qsd` | 11 | `+5.00pp` `[0.0, 10.45]` | `0.25` | `3W/8T/0L` | `9:2` (`p=0.06543`) | `4:0` (`p=0.125`) |

## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)

| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | 17/20 · 10/10 | 17/20 · 10/10 | 17/20 · 10/10 | **17/20 · 10/10** | 0/39 |
| `qiskit.quantum_info.operators.channel.kraus` | `qiskit` | 5 | 20/20 · 5/5 | 20/20 · 5/5 | 20/20 · 5/5 | **20/20 · 5/5** | 0/43 |
| `qiskit.circuit.library.arithmetic.quadratic_form` | `qiskit` | 5 | 2/20 · 1/5 | 17/20 · 3/5 | 17/20 · 3/5 | **17/20 · 3/5** | N/A |
| `qutip.wigner` | `qutip` | 10 | 17/20 · 7/10 | 19/20 · 9/10 | 20/20 · 10/10 | **20/20 · 10/10** | N/A |
| `qutip.measurement` | `qutip` | 3 | 16/20 · 3/3 | 16/20 · 3/3 | 16/20 · 3/3 | **18/20 · 3/3** | N/A |
| `qutip.solver.sode.rouchon` | `qutip` | 4 | 19/20 · 4/4 | 19/20 · 4/4 | 19/20 · 4/4 | **19/20 · 4/4** | N/A |
| `pennylane.ops.qubit.parametric_ops_single_qubit` | `pennylane` | 10 | 3/20 · 1/10 | 4/20 · 2/10 | 9/20 · 4/10 | **9/20 · 4/10** | N/A |
| `pennylane.pauli.conversion` | `pennylane` | 5 | 19/20 · 5/5 | 19/20 · 5/5 | 19/20 · 5/5 | **19/20 · 5/5** | N/A |
| `pennylane.qchem.tapering` | `pennylane` | 4 | 15/20 · 3/4 | 17/20 · 3/4 | 18/20 · 4/4 | **16/20 · 4/4** | N/A |
| `cirq.experiments.xeb_fitting` | `cirq` | 2 | 20/20 · 2/2 | 20/20 · 2/2 | 20/20 · 2/2 | **20/20 · 2/2** | N/A |
| `cirq.transformers.routing.route_circuit_cqc` | `cirq` | 3 | 17/20 · 3/3 | 17/20 · 3/3 | 17/20 · 3/3 | **17/20 · 3/3** | 6/10 |
| `cirq.ops.phased_x_z_gate` | `cirq` | 10 | 19/20 · 9/10 | 19/20 · 9/10 | 19/20 · 9/10 | **19/20 · 9/10** | N/A |
