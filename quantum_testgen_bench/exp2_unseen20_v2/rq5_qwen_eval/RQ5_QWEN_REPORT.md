# Experiment 2 RQ5: Cross-Model Generalization on `Unseen-20` (`Qwen`)

- **Generated**: `2026-12-23T00:19:20` | **Model**: `Qwen` | **Status**: `COMPLETE`

## Table 1: Overall 4-Arm Results (`Unseen-20`, 400 Mutants / 114 `QTM_*`)

| Method | n | VP / Empty | LC / BC | **PO-Mut (400)** | **PO-QMut (114)** *(Micro / Macro)* | `CLS−QTM` | `Q-SemCov%` | All-EqFP | **P3-EqFP** *(Modeled / Transpile)* | Avg Calls / Tok | QTM / 100k Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BASE` | 20 | 20 / 0 | 83.3% / 73.5% | **59.2%** (237/400) | **51.8%** / 47.7% (59/114) | +10.5pp | — | 55/210 (26.19%) | N/A | 7.0 / 69.9k | **4.22** |
| `FixedContract_EqGate` | 20 | 20 / 0 | 84.0% / 74.4% | **61.8%** (247/400) | **56.1%** / 53.0% (64/114) | +7.8pp | — | 57/231 (24.68%) | 2/21 (0/14 / 2/7) | 10.9 / 103.5k | **3.09** |
| `QSemCov_no_EqGate` | 20 | 20 / 0 | 86.4% / 77.7% | **70.5%** (282/400) | **76.3%** / 73.2% (87/114) | -8.1pp | 67.9% | 98/431 (22.74%) | 43/221 (39/140 / 4/81) | 11.0 / 132.8k | **3.27** |
| `QSemCov_Full` | 20 | 20 / 0 | 85.1% / 76.5% | **66.5%** (266/400) | **66.7%** / 67.3% (76/114) | -0.2pp | 65.0% | 59/313 (18.85%) | 4/103 (0/78 / 4/25) | 11.0 / 136.3k | **2.79** |

## Table 2: Paired Comparisons (`QSemCov_Full` vs Controls on `Qwen`)

| Comparison | n | ΔQMut Macro `[95% CI]` | Wilcoxon `p` (`Holm-3`) | W/T/L | McNemar Total (`+:-`, `p`) | McNemar QTM (`+:-`, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `QSemCov_Full vs BASE` | 20 | `+19.63pp` `[9.5, 31.55]` | `0.0009766` (`0.00293`) | `11W/9T/0L` | `29:0` (`p=3.725e-09`) | `17:0` (`p=1.526e-05`) |
| `QSemCov_Full vs FixedContract_EqGate` | 20 | `+14.30pp` `[6.05, 24.26]` | `0.003906` (`0.007812`) | `9W/11T/0L` | `22:3` (`p=0.0001565`) | `14:2` (`p=0.004181`) |
| `QSemCov_Full vs QSemCov_no_EqGate` | 20 | `-5.93pp` `[-13.43, 0.0]` | `0.25` (`0.25`) | `0W/17T/3L` | `3:19` (`p=0.0008554`) | `0:11` (`p=0.0009766`) |

## Table 3: Per-Module `PO-QMut` & `PO-Mut` Breakdown (`Qwen` on `Unseen-20`)

| Module | FW | QTM Tot | `BASE` (Mut / QTM) | `FixedContract_EqGate` | `QSemCov_no_EqGate` | **`QSemCov_Full`** | `Q-SemCov%` (`BASE→Full`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qiskit.quantum_info.states.stabilizerstate` | `qiskit` | 2 | 14/20 · 0/2 | 14/20 · 0/2 | 15/20 · 1/2 | **15/20 · 1/2** | 0.0% → 50.0% |
| `qiskit.circuit.library.arithmetic.quadratic_form` | `qiskit` | 5 | 5/20 · 1/5 | 5/20 · 1/5 | 5/20 · 1/5 | **5/20 · 1/5** | 0.0% → 0.0% |
| `qiskit.quantum_info.operators.channel.kraus` | `qiskit` | 5 | 14/20 · 4/5 | 15/20 · 5/5 | 18/20 · 5/5 | **18/20 · 5/5** | 75.0% → 83.33% |
| `qiskit.synthesis.unitary.qsd` | `qiskit` | 10 | 5/20 · 4/10 | 5/20 · 4/10 | 17/20 · 10/10 | **5/20 · 4/10** | 100.0% → 100.0% |
| `qiskit.circuit.library.pauli_evolution` | `qiskit` | 2 | 16/20 · 2/2 | 16/20 · 2/2 | 19/20 · 2/2 | **19/20 · 2/2** | 100.0% → 100.0% |
| `qutip.wigner` | `qutip` | 10 | 10/20 · 3/10 | 12/20 · 5/10 | 15/20 · 8/10 | **12/20 · 5/10** | 73.33% → 73.33% |
| `qutip.distributions` | `qutip` | 5 | 9/20 · 0/5 | 11/20 · 0/5 | 17/20 · 4/5 | **17/20 · 4/5** | 80.0% → 80.0% |
| `qutip.measurement` | `qutip` | 3 | 12/20 · 1/3 | 13/20 · 2/3 | 14/20 · 3/3 | **14/20 · 3/3** | 33.33% → 100.0% |
| `qutip.solver.correlation` | `qutip` | 7 | 17/20 · 4/7 | 17/20 · 4/7 | 20/20 · 7/7 | **18/20 · 5/7** | 100.0% → 100.0% |
| `qutip.solver.sode.rouchon` | `qutip` | 4 | 0/20 · 0/4 | 0/20 · 0/4 | 0/20 · 0/4 | **0/20 · 0/4** | 0.0% → 0.0% |
| `pennylane.pauli.conversion` | `pennylane` | 5 | 18/20 · 4/5 | 18/20 · 4/5 | 19/20 · 5/5 | **19/20 · 5/5** | 71.43% → 71.43% |
| `pennylane.ops.qubit.parametric_ops_single_qubit` | `pennylane` | 10 | 8/20 · 2/10 | 9/20 · 2/10 | 8/20 · 2/10 | **9/20 · 2/10** | 56.25% → 56.25% |
| `pennylane.ops.op_math.decompositions.controlled_decompositions` | `pennylane` | 9 | 13/20 · 9/9 | 14/20 · 9/9 | 13/20 · 9/9 | **14/20 · 9/9** | 58.82% → 58.82% |
| `pennylane.qchem.tapering` | `pennylane` | 4 | 9/20 · 0/4 | 10/20 · 0/4 | 10/20 · 1/4 | **10/20 · 1/4** | 54.55% → 63.64% |
| `pennylane.ops.channel` | `pennylane` | 5 | 14/20 · 4/5 | 14/20 · 4/5 | 16/20 · 5/5 | **15/20 · 5/5** | 71.43% → 85.71% |
| `cirq.qis.measures` | `cirq` | 3 | 17/20 · 1/3 | 18/20 · 2/3 | 19/20 · 3/3 | **19/20 · 3/3** | 50.0% → 100.0% |
| `cirq.ops.phased_x_z_gate` | `cirq` | 10 | 19/20 · 9/10 | 19/20 · 9/10 | 19/20 · 9/10 | **19/20 · 9/10** | 53.33% → 73.33% |
| `cirq.transformers.analytical_decompositions.quantum_shannon_decomposition` | `cirq` | 10 | 18/20 · 9/10 | 18/20 · 9/10 | 19/20 · 10/10 | **19/20 · 10/10** | 87.5% → 100.0% |
| `cirq.experiments.xeb_fitting` | `cirq` | 2 | 13/20 · 2/2 | 13/20 · 2/2 | 13/20 · 2/2 | **13/20 · 2/2** | 4.0% → 4.0% |
| `cirq.transformers.routing.route_circuit_cqc` | `cirq` | 3 | 6/20 · 0/3 | 6/20 · 0/3 | 6/20 · 0/3 | **6/20 · 0/3** | 0.0% → 0.0% |
