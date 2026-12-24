# Results

`assets15/` is the main analysis. `assets10/` repeats it on the eight U.S. equity series and two cryptocurrencies. Each
folder is the output of one run of `run_experiments.py`.

| File | Content |
|---|---|
| `results.json` | every statistic |
| `pairs_main.csv.gz` | one row per pair of consecutive test days, main split |
| `pairs_walkforward.csv.gz` | the same for the annual walk-forward |

## `results.json`

| Block | Content |
|---|---|
| `env`, `snapshot`, `data`, `split_dates` | library versions, data hash, sample sizes, split dates |
| `main.forecast`, `main.baselines` | AUC, Brier score, log loss and calibration error of XGBoost, persistence and HAR-type baselines |
| `main.drift` | drift ratio for each divergence, with block and asset-cluster intervals |
| `main.dependence` | autocorrelation, correlation across assets, number of bootstrap blocks |
| `main.matched_margin` | ratio on the 20% of pairs with the smallest forecast change |
| `main.input_change` | ratio within input-change quintiles, and the pooled stratified ratio |
| `main.input_adjusted` | ratio of input-adjusted drift |
| `main.calendar_month_ci` | intervals when whole calendar months are resampled for all assets together |
| `main.regression` | fixed-effects regressions of log drift, with clustered and wild-bootstrap p-values |
| `main.alerts`, `main.drift_vs_error` | alert rates by regime; forecast error on high-drift days |
| `main.stabilizer` | validation grid, chosen smoothing levels, test results |
| `main.per_asset` | raw and stratified ratio for each asset |
| `no_purge`, `seeds`, `label_shuffle`, `windows` | robustness: no purge, five seeds, permuted labels, look-back length |
| `train_window_sweep`, `oot_strict`, `walk_forward` | temporal robustness |
| `lstm` | the same drift measures for an LSTM with gradient×input and integrated gradients |
| `bh_fdr` | Benjamini-Hochberg q-values over the 27 reported tests |

"Quiet" and "stressed" in the key names mean low volatility (`vp` ≤ 0.2) and high volatility (`vp` ≥ 0.8).

## Columns of the pair files

| Column | Meaning |
|---|---|
| `ticker`, `date` | asset and the later day of the pair |
| `skl`, `js`, `tv`, `hellinger`, `cosine` | drift between the two days, on 25 feature-level attributions |
| `skl_cell` | drift on all 750 feature-by-lag attributions |
| `vp` | volatility percentile $v_t$ |
| `dx`, `dx_window` | change in the latest input row; change in the whole 30-day window |
| `dmargin`, `dprob_cal` | absolute change in the model margin; in the calibrated probability |
| `iad`, `iad_exp` | input-adjusted drift in logs, and its exponential |
| `month` | asset-month block used in the bootstrap |
| `test_year` | walk-forward file only |
