# Experiment 2 — 3-Seed Stability & Single-Variable Causal Ablation (`Unseen-20`, `DeepSeek`)

- **Generated**: `2026-12-23T11:54:00` | **Seeds**: `[42, 101, 202]` (`seed=42 temp=0.0` sealed + `seeds=[101, 202] temp=0.2`) | **Complete**: `True` (`0` missing)

## Table 1: Per-Seed Results (`QSemCov_Full` vs `QSemCov_NoObs_SameBudget`)

| Seed (`temp`) | `NoObs` PO-Mut | `NoObs` **PO-QMut** *(Mic / Mac)* | `Full` PO-Mut | `Full` **PO-QMut** *(Mic / Mac)* | `ΔQMut` Mac (`W/T/L`, Wilc `p`) | McNemar QTM (`Full:NoObs`, `p`) | `Full` P3-EqFP *(Mod)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seed=42` (`t=0.0`) | 71.5% (286) | 70.18% / 69.99% (80) | **73.5%** (294) | **79.82%** / 78.32% (**91**) | **`+8.33pp`** (`7W/12T/1L`, `p=0.1094`) | **`14:3`** (`p=0.01273`) | `1/223` (`0/132`) |
| `seed=101` (`t=0.2`) | 73.0% (292) | 71.93% / 70.49% (82) | **66.0%** (264) | **69.3%** / 69.75% (**79**) | **`-0.74pp`** (`3W/14T/3L`, `p=1`) | **`6:9`** (`p=0.6072`) | `0/97` (`0/60`) |
| `seed=202` (`t=0.2`) | 72.0% (288) | 71.05% / 68.7% (81) | **66.25%** (265) | **69.3%** / 71.25% (**79**) | **`+2.55pp`** (`5W/12T/3L`, `p=0.6406`) | **`9:11`** (`p=0.8238`) | `1/94` (`0/65`) |

## Table 2: 3-Seed Mean ± SD & 20-Module Averaged Paired Test

- **`QSemCov_NoObs_SameBudget` (3 seeds)**: `PO-Mut = 72.17 ± 0.76%`, **`PO-QMut Micro = 71.05 ± 0.88%`** (`81.0 ± 1.0` / 114), Macro = `69.73 ± 0.92%`
- **`QSemCov_Full` (3 seeds)**: `PO-Mut = 68.58 ± 4.26%`, **`PO-QMut Micro = 72.81 ± 6.07%`** (`83.0 ± 6.9` / 114), Macro = `73.11 ± 4.58%`
- **3-Seed Module-Averaged Paired Test (`n=20` modules)**: **`ΔPO-QMut = +3.38pp`** `95% CI [-6.4, 13.17]`, **`7W/10T/3L`**, **Exact Wilcoxon `p = 0.375`**
- **3-Seed Pooled Mutant McNemar (`60` module-runs)**: Total **`41:84`** (`p = 0.0001501`), **QTM `29:23` (`p = 0.4885`)**
