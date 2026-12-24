# Cross-Model Experiment Report — Profile `qwen` (`Qwen`)

- **Generated**: `2026-12-24T23:46:21` | **Complete**: `True` (`0` missing)
- **Channel**: `https://api.chat.csu.edu.cn/v1/chat/completions` (`chat_completions`) | **Requested**: `Qwen` | **Returned**: `['Qwen']`
- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `3,098,859` (`BASE=920,453`, `3×P3=2,178,406`)

## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)

| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `Q-SemCov` | All-EqFP | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 12 (12) | 76.5% / 64.7% | **48.3%** (116/240) | **33.8%** / 29.4% (24/71) | — | 47/126 (37.3%) | N/A | 0 | 76.7k (0.0k) | 0k / 0k |
| `QSemCov_NoObs_SameBudget` | 12 (12) | 81.2% / 69.7% | **56.7%** (136/240) | **47.9%** / 48.5% (34/71) | — | 52/304 (17.11%) | 5/178 (0/112 / 5/66 · 4m) | 30 | 139.4k (62.7k) | 0k / 0k |
| `QSemCov_no_EqGate` | 12 (12) | 80.1% / 70.2% | **60.0%** (144/240) | **56.3%** / 57.9% (40/71) | 56.5% | 118/409 (28.85%) | 71/283 (65/180 / 6/103 · 4m) | 0 | 132.5k (55.8k) | 0k / 0k |
| `QSemCov_Full` | 12 (12) | 80.0% / 69.8% | **58.8%** (141/240) | **54.9%** / 57.1% (39/71) | 57.4% | 51/299 (17.06%) | 4/173 (0/112 / 4/61 · 4m) | 39 | 139.8k (63.1k) | 0k / 0k |

## Table 2: Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_vs_NoObs` | 12 | `+8.61pp` `[1.67, 17.22]` | `0.125` | `4W/8T/0L` | `8:3` (`p=0.2266`) | `5:0` (`p=0.0625`) |
| `Full_vs_BASE` | 12 | `+27.64pp` `[13.33, 45.0]` | `0.003906` | `9W/3T/0L` | `25:0` (`p=5.96e-08`) | `15:0` (`p=6.104e-05`) |
| `Full_vs_NoGate` | 12 | `-0.83pp` `[-5.0, 2.5]` | `1` | `1W/10T/1L` | `6:9` (`p=0.6072`) | `1:2` (`p=1`) |
| `Full_vs_NoObs_no_qsd` | 11 | `+9.39pp` `[1.82, 18.48]` | `0.125` | `4W/7T/0L` | `8:3` (`p=0.2266`) | `5:0` (`p=0.0625`) |

## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)

| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | 3/20 · 2/10 | 5/20 · 4/10 | 5/20 · 4/10 | **5/20 · 4/10** | 4/130 |
| `qiskit.quantum_info.operators.channel.kraus` | `qiskit` | 5 | 14/20 · 3/5 | 14/20 · 3/5 | 18/20 · 5/5 | **16/20 · 5/5** | 0/39 |
| `qiskit.circuit.library.arithmetic.quadratic_form` | `qiskit` | 5 | 16/20 · 2/5 | 17/20 · 3/5 | 18/20 · 3/5 | **17/20 · 3/5** | N/A |
| `qutip.wigner` | `qutip` | 10 | 7/20 · 1/10 | 11/20 · 4/10 | 13/20 · 6/10 | **11/20 · 4/10** | N/A |
| `qutip.measurement` | `qutip` | 3 | 12/20 · 1/3 | 13/20 · 2/3 | 14/20 · 3/3 | **15/20 · 3/3** | N/A |
| `qutip.solver.sode.rouchon` | `qutip` | 4 | 0/20 · 0/4 | 1/20 · 0/4 | 0/20 · 0/4 | **0/20 · 0/4** | N/A |
| `pennylane.ops.qubit.parametric_ops_single_qubit` | `pennylane` | 10 | 9/20 · 2/10 | 9/20 · 2/10 | 9/20 · 2/10 | **10/20 · 3/10** | N/A |
| `pennylane.pauli.conversion` | `pennylane` | 5 | 14/20 · 4/5 | 17/20 · 4/5 | 16/20 · 5/5 | **19/20 · 5/5** | N/A |
| `pennylane.qchem.tapering` | `pennylane` | 4 | 8/20 · 0/4 | 10/20 · 1/4 | 13/20 · 1/4 | **9/20 · 1/4** | N/A |
| `cirq.experiments.xeb_fitting` | `cirq` | 2 | 8/20 · 0/2 | 14/20 · 2/2 | 13/20 · 2/2 | **13/20 · 2/2** | 0/2 |
| `cirq.transformers.routing.route_circuit_cqc` | `cirq` | 3 | 6/20 · 0/3 | 6/20 · 0/3 | 6/20 · 0/3 | **7/20 · 0/3** | 0/2 |
| `cirq.ops.phased_x_z_gate` | `cirq` | 10 | 19/20 · 9/10 | 19/20 · 9/10 | 19/20 · 9/10 | **19/20 · 9/10** | N/A |
