# Cross-Model Experiment Report — Profile `deepseek` (`DeepSeek`)

- **Generated**: `2026-12-25T00:15:58` | **Complete**: `True` (`0` missing)
- **Channel**: `https://api.chat.csu.edu.cn/v1/chat/completions` (`chat_completions`) | **Requested**: `DeepSeek` | **Returned**: `['DeepSeek']`
- **Actual Billed Tokens (BASE counted once + 3 P3 branches)**: `2,436,502` (`BASE=636,103`, `3×P3=1,800,399`)

## Table 1: Overall Results (12 Modules, 240 Mutants / 71 `QTM_*`)

| Arm | n (`3/3`) | LC / BC | **PO-Mut (`/240`)** | **PO-QMut (`/71`)** *(Mic / Mac)* | `Q-SemCov` | All-EqFP | **P3-EqFP** *(Mod / Tr · TrigMods)* | Gate Rej | Full-Method Tok *(P3)* | Reas / Cached Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 12 (12) | 80.7% / 70.5% | **57.9%** (139/240) | **50.7%** / 47.8% (36/71) | — | 60/147 (40.82%) | N/A | 0 | 53.0k (0.0k) | 0k / 0k |
| `QSemCov_NoObs_SameBudget` | 12 (12) | 84.2% / 75.8% | **65.0%** (156/240) | **62.0%** / 58.3% (44/71) | — | 60/283 (21.2%) | 0/136 (0/74 / 0/62 · 4m) | 31 | 101.2k (48.2k) | 0k / 0k |
| `QSemCov_no_EqGate` | 12 (12) | 82.9% / 73.1% | **61.7%** (148/240) | **60.6%** / 60.4% (43/71) | 56.4% | 91/365 (24.93%) | 31/218 (31/127 / 0/91 · 4m) | 0 | 100.4k (47.4k) | 0k / 0k |
| `QSemCov_Full` | 12 (12) | 83.1% / 73.5% | **62.9%** (151/240) | **57.8%** / 54.0% (41/71) | 47.5% | 61/292 (20.89%) | 1/145 (0/76 / 1/69 · 3m) | 23 | 107.5k (54.5k) | 0k / 0k |

## Table 2: Paired Comparisons

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_vs_NoObs` | 12 | `-4.31pp` `[-18.33, 7.08]` | `0.8438` | `3W/6T/3L` | `8:13` (`p=0.3833`) | `5:8` (`p=0.5811`) |
| `Full_vs_BASE` | 12 | `+6.25pp` `[1.67, 12.08]` | `0.125` | `4W/8T/0L` | `12:0` (`p=0.0004883`) | `5:0` (`p=0.0625`) |
| `Full_vs_NoGate` | 12 | `-6.39pp` `[-19.17, 3.33]` | `0.625` | `1W/8T/3L` | `7:4` (`p=0.5488`) | `2:4` (`p=0.6875`) |
| `Full_vs_NoObs_no_qsd` | 11 | `-1.97pp` `[-16.82, 9.09]` | `1` | `3W/6T/2L` | `8:6` (`p=0.7905`) | `5:5` (`p=1`) |

## Table 3: Per-Module Breakdown (`PO-Mut / PO-QMut`)

| Module | FW | QTM | `BASE` | `NoObs` | `NoGate` | **`Full`** | `Full` P3-EqFP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | 8/20 · 7/10 | 16/20 · 10/10 | 8/20 · 7/10 | **9/20 · 7/10** | 1/140 |
| `qiskit.quantum_info.operators.channel.kraus` | `qiskit` | 5 | 15/20 · 4/5 | 15/20 · 4/5 | 16/20 · 5/5 | **15/20 · 4/5** | 0/3 |
| `qiskit.circuit.library.arithmetic.quadratic_form` | `qiskit` | 5 | 18/20 · 3/5 | 18/20 · 3/5 | 18/20 · 3/5 | **18/20 · 3/5** | N/A |
| `qutip.wigner` | `qutip` | 10 | 12/20 · 5/10 | 15/20 · 8/10 | 12/20 · 5/10 | **14/20 · 7/10** | N/A |
| `qutip.measurement` | `qutip` | 3 | 12/20 · 1/3 | 14/20 · 3/3 | 14/20 · 3/3 | **12/20 · 1/3** | N/A |
| `qutip.solver.sode.rouchon` | `qutip` | 4 | 0/20 · 0/4 | 0/20 · 0/4 | 0/20 · 0/4 | **0/20 · 0/4** | N/A |
| `pennylane.ops.qubit.parametric_ops_single_qubit` | `pennylane` | 10 | 8/20 · 1/10 | 8/20 · 1/10 | 10/20 · 3/10 | **9/20 · 2/10** | N/A |
| `pennylane.pauli.conversion` | `pennylane` | 5 | 15/20 · 4/5 | 15/20 · 4/5 | 16/20 · 5/5 | **18/20 · 5/5** | N/A |
| `pennylane.qchem.tapering` | `pennylane` | 4 | 12/20 · 0/4 | 12/20 · 0/4 | 14/20 · 1/4 | **14/20 · 1/4** | N/A |
| `cirq.experiments.xeb_fitting` | `cirq` | 2 | 12/20 · 2/2 | 12/20 · 2/2 | 12/20 · 2/2 | **12/20 · 2/2** | 0/2 |
| `cirq.transformers.routing.route_circuit_cqc` | `cirq` | 3 | 10/20 · 0/3 | 12/20 · 0/3 | 11/20 · 0/3 | **11/20 · 0/3** | N/A |
| `cirq.ops.phased_x_z_gate` | `cirq` | 10 | 17/20 · 9/10 | 19/20 · 9/10 | 17/20 · 9/10 | **19/20 · 9/10** | N/A |
