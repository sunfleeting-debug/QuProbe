# Experiment 2 RQ5 — Single-Variable Pure-Feedback Ablation on `Qwen` (`QSemCov_NoObs_SameBudget`)

- **Generated**: `2026-12-23T01:52:45` | **Model**: `Qwen` | **Complete**: `True` (`20/20`)
- **Arm Summary**: VP=`20/20` | LC/BC=`85.65% / 76.19%` | **PO-Mut=`69.0%` (276/400)** | **PO-QMut=`63.16%` / macro `58.74%` (72/114)** | All-EqFP=`60/328` | P3-EqFP=`5/118` (mod `0/81` / tr `5/37`) | Q-SemCov=`59.49%` (`n=19: 62.62%`) | Avg Tok=`127.6k` (P3 `57.7k`)

## Paired Comparisons (`Qwen`, `n=20`)

| Pair | ΔQMut Macro `[95% CI]` | Wilc `p` | W/T/L | McNemar Total | McNemar QTM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `QSemCov_Full vs QSemCov_NoObs_SameBudget (Qwen)` | `+8.58pp` `[-2.5, 21.42]` | `0.25` | `5W/12T/3L` | `12:22` (`p=0.1214`) | `9:5` (`p=0.424`) |
| `QSemCov_NoObs_SameBudget vs BASE (Qwen)` | `+11.05pp` `[4.21, 19.43]` | `0.007812` | `8W/12T/0L` | `39:0` (`p=3.638e-12`) | `13:0` (`p=0.0002441`) |
| `QSemCov_NoObs_SameBudget vs FixedContract_EqGate (Qwen)` | `+5.71pp` `[-0.57, 12.31]` | `0.1484` | `7W/12T/1L` | `33:4` (`p=1.084e-06`) | `11:3` (`p=0.05737`) |
