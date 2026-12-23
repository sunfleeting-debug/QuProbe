# Internal Mechanism Breakdown: Three Probes (`AIC`/`TDS`/`PCV`), `EqGate` Transforms & Wall-Clock Overhead

- **Generated**: `2026-12-23T23:23:11` (0-API extraction from sealed JSON telemetry across `Unseen-20` DeepSeek, 4/4 Agent Plug-ins, `Qwen`, and `Real-Bugs-46`)

## 1. Are All Three Probes Contributing? (`AIC` / `TDS` / `PCV` Breakdown)

| Context | `AIC` (Algebraic Collapse) | `TDS` (Dispatch Tables) | `PCV` (Phase / Complex) | Avg 1× `Q-SemCov` Probe Latency |
| :--- | :---: | :---: | :---: | :---: |
| `Unseen-20` DeepSeek (`BASE → Full`, `n=19`) | `56/93 (60.2%) → 72/91 (79.1%)` (`+18.9pp`) | `6/36 → 8/36` (active `6/8 → 8/8 = 100%`) | `49/67 (73.1%) → 55/67 (82.1%)` (`+9.0pp`) | **`2.90 s`** |
| `Unseen-20` DeepSeek (`NoObs` control, `n=19`) | `62/93 (66.7%)` | `7/36` | `52/67 (77.6%)` | `—` |
| `Unseen-20` `B6+Q` / `B7+Q` / `B8+Q` / `B5+Q` | `70→74`, `54→59`, `61→68`, `27→31` (**4/4 lift**) | `7→8`, `7→7`, `6→6`, `7→8` | `54→57`, `43→47`, `48→51`, `38→38` | `2.87–11.19 s` |
| `Unseen-20` `Qwen` (`BASE → Full`, `n=20`) | `60/98 → 66/98` (`NoEq 71/98`) | `7/36 → 7/36` (`NoEq 8/36`) | `47/67 → 53/67` (`+9.0pp`) | **`4.82 s`** |
| **`Real-Bugs-46` (`BASE → Full`, `n=27`)** | **`75/164 (45.7%) → 116/156 (74.4%, +28.7pp)`** | **`23/272 → 30/272` (+7 keys; catches `qiskit_16215`!)** | **`38/103 (36.9%) → 82/103 (79.6%, +42.7pp!)`** | **`2.54 s`** |

- **Key Takeaway**: None of the three probes is redundant. `AIC` (`17/20` modules) and `PCV` (`13/20` modules) are the primary broad drivers (`+18.9–28.7pp` and `+9.0–42.7pp`), while `TDS` is intentionally sparser (`4/20` on `Unseen-20`, where `24/36` raw keys sit in `xeb_fitting`) yet reaches `8/8` on active dispatch maps and uniquely catches the real-world quantum phase-doubling bug `qiskit_16215_commuting_2q_phase`.

## 2. `EqGate` Per-Transform Interceptions, Overhead & Honest Safety–Detection Trade-off

| Context | Total Rejected | `EQ_CIRCUIT_GLOBAL_PHASE` | `EQ_KRAUS_UNITARY_MIX` | `Pure-State` / `Eigenspace` | Modeled `P3-EqFP` (NoEq → Full) | Avg Diag / Total P3 Wall |
| :--- | :-: | :-: | :-: | :-: | :---: | :---: |
| `Unseen-20` DeepSeek `Full` | **33** | 15 | 18 | 0 / 0 *(7/30 uncertain)* | `27/165 (16.4%) →` **`0/132 (0.0%)`** | `30.5 s` / `605.9 s` (`5.0%`) |
| `Unseen-20` 4/4 Agent Plug-ins | **150** | 54 | 96 | 0 / 0 | **`0/419 (0.0%)`** | `27–99 s` / `519–1220 s` |
| `Unseen-20` `Qwen` `Full` | **73** | 57 *(54 on `qsd`)* | 16 | 0 / 0 | `39/140 (27.9%) →` **`0/78 (0.0%)`** | `44.2 s` / `269.8 s` (`16.4%`) |
| `Real-Bugs-46` DeepSeek `Full` | **120** | 120 | 0 | 0 / 0 | `268/436 (61.5%) →` **`0/147 (0.0%)`** | `27.3 s` / `458.8 s` (`6.0%`) |

- **Explicit Safety–Detection Trade-off**: Across all benchmarks, `EqGate` eliminates 100% of modeled equivalence false positives (`0/132`, `0/419`, `0/78`, `0/147`) at `5%–16%` wall-clock diagnostic share. On `DeepSeek`, repair compliance is strong (`QTM 90 → 91`, `Mut 295 → 294`). On `Qwen`, weaker repair compliance on `qsd` (`54` interceptions) yields an explicit **Safety–Detection Trade-off** (`QTM 87 → 76`, modeled `P3-EqFP 27.9% → 0.0%`), motivating deterministic contract-assertion template rewriters for weaker backbones.
