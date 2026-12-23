# Multi-Seed (`seed=42/101/202`) Root-Cause Forensics: `correlation` Flakiness & `quadratic_form` Symbolic AIC

- **Generated**: `2026-12-23T23:23:11` (0-API forensics; raw 3-seed numbers strictly preserved without dropping any seed)

## 1. Exact Root Cause of `s101` / `s202` (and `B7_200t+Q`) Suite Zeroing

- Across ALL THREE failures (`Full_s101`, `Full_s202`, `B7_200t+Q`), **99.15%–99.35% of tests pass** (`116/117`, `121/122`, `154/155`), and the **sole failing test** calls `correlation_2op_2t(..., map='parallel')`.
- Independent 3-shot reproduction confirmed non-deterministic `PASS / PASS / FAIL` crashing at `qutip/solver/correlation.py:617 -> qutip/solver/parallel.py:257` with **`concurrent.futures.process.BrokenProcessPool`** under Windows `spawn` multiprocessing. Because single-shot harvest accepted the test during generation while strict 3× grading rejects the entire suite as `STATISTICAL_FLAKY`, `Full_s101` and `Full_s202` each lost an entire passing suite (`-17` to `-18` Mut, `-5` to `-6` QTM per seed).

## 2. Secondary Root Cause of Total-Mutation Drag: `quadratic_form` Symbolic `UNKNOWN` AIC

- On `qiskit.circuit.library.arithmetic.quadratic_form`, both static AIC sites (`QFT(...).inverse()` L170, `qft.inverse()` L367) operate on lazy symbolic `QuantumCircuit` objects rather than numeric arrays, leaving `qsemcov.py` pinned at `UNKNOWN (0/2 = 0.0%)` across all 3 seeds (`Full 7/20` vs `NoObs 18/20, 18/20, 17/20`). Extending the AIC comparator to materialize small-qubit circuit unitaries (`Operator(x)` for `n<=4`) directly resolves this limitation.

## 3. Transparent Multi-Scope 3-Seed Sensitivity Table (`Full` vs `NoObs_SameBudget`)

| Scope | 3-Seed `PO-Mut` (`NoObs` vs `Full`) | Pooled McNemar Total (`Full:NoObs`, `p`) | 3-Seed `PO-QMut` (`NoObs` vs `Full`) | **Pooled McNemar QTM (`Full:NoObs`, `p`)** |
| :--- | :---: | :---: | :---: | :---: |
| **All 20 (Strict Raw)** | `72.2%` vs `68.6%` | `41:84` (`p=0.00015`) | `71.05±0.88%` vs `72.81±6.08%` | `29:23` (`p=0.4885`) |
| **Excl. `correlation` (`n=19`)** | `71.3%` vs `70.8%` | `41:47` (`p=0.5943`) | `70.72±1.08%` vs **`76.01±3.78%` (3/3 wins)** | **`29:12` (`p=0.01151`)** |
| *Diagnostic: Excl. `correlation` & `quadratic_form` (`n=18`)* | *`70.4%` vs **`72.8%`*** | *`41:15` (`p=0.000686`)* | *`71.2%` vs **`78.8%` (3/3 wins)*** | ***`29:6` (`p=0.000117`)*** |
