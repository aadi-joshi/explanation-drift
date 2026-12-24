# Regime-Aware Explanation Drift

[![checks](https://github.com/aadi-joshi/explanation-drift/actions/workflows/checks.yml/badge.svg)](https://github.com/aadi-joshi/explanation-drift/actions/workflows/checks.yml)
[![license: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

Code, data and results for the paper

> **Regime-Aware Explanation Drift: Measuring and Stabilizing Temporal Attribution Instability in Financial Forecasting**<br>
> Aadi Joshi, Manav S. Sharma, Tanvesh Deshmukh, Yash Suryawanshi<br>
> Accepted at the International Conference on Intelligent and Innovative Technologies in Computing, Electrical and Electronics (ICIITCEE 2027)

A model that is explained every day gives a new set of feature attributions every day. This project measures how
far those attributions move from one day to the next, asks why they move more in volatile markets, and tests a
simple way to make routine reports less noisy.

![Pipeline: prices, features, models, attributions, drift, input adjustment, alerts](figures/fig1_pipeline.png)

## Main results

The forecaster is an XGBoost classifier for next-week volatility, trained on fifteen instruments (U.S. equities and
ETFs, international ETFs, gold, Treasuries, Bitcoin and Ether; 2015 to 2026) and explained with TreeSHAP. Drift is
the symmetric KL divergence between the normalized attributions of consecutive days. The *drift ratio* is median
drift on high-volatility days divided by median drift on low-volatility days, so 1.0 means no difference.

| Drift ratio on the test period | 15 assets | 10 assets (U.S. equity and crypto) |
|---|---|---|
| Raw | 1.29 [1.20, 1.38] | 1.61 [1.43, 1.80] |
| Days with nearly unchanged forecasts | 1.43 [1.20, 1.61] | 1.58 [1.34, 1.81] |
| Days with similar input change (stratified) | **1.05 [0.97, 1.10]** | 1.25 [1.15, 1.36] |
| Input-adjusted drift | **1.00 [0.93, 1.07]** | 1.26 [1.14, 1.37] |

<sub>Brackets: 95% asset-by-month block-bootstrap intervals.</sub>

**1. Explanations move more in volatile markets, mostly because the inputs move more.** The raw ratio is 1.29. Among
days with a similar input change it is close to one. The ten-asset panel keeps a smaller residual effect.

![Drift ratio before and after controls, and drift against input change](figures/fig2_volatility_ratio.png)

**2. The raw effect is not stable over time.** It is 0.99 [0.95, 1.04] on a strict out-of-time split (training before
2020, testing from 2022), and it ranges from 1.07 to 1.46 when only the training window changes.

![Drift ratio by training window and by test year](figures/fig3_temporal_robustness.png)

**3. It also differs between assets.** The raw ratio is above one for 13 of the 15 assets. After stratifying by input
change, only BTC-USD stays clearly above one.

<p align="center"><img src="figures/fig4_per_asset.png" width="560" alt="Raw and input-stratified drift ratio for each asset"></p>

**4. Smoothing helps reports, not monitoring.** A moving average that smooths more in calm markets removes 89% of
low-volatility drift and changes high-volatility drift by only −1.1%. The smoothed attributions are partly out of date
(cosine similarity 0.83 with the raw ones on calm days), so they should not be used to measure drift or raise alerts.

<p align="center"><img src="figures/fig5_smoothing.png" width="560" alt="Effect of smoothing on drift and faithfulness"></p>

**In practice:** raise alerts on input-adjusted drift rather than raw drift, and use smoothed attributions only for
routine reports.

## Repository

```
run_experiments.py       all experiments; writes one results.json per asset panel
make_figures.py          Figs. 2-5 from the results
check_paper_numbers.py   compares every result quoted in the paper with the results files
download_prices.py       optional: fetch fresh prices from Yahoo Finance
data/                    frozen price snapshot used in the paper
results/assets15/        results behind the paper (15 assets)
results/assets10/        the same analysis for the 10-asset panel
figures/                 figures as PDF and PNG
```

[`data/README.md`](data/README.md) describes the prices and [`results/README.md`](results/README.md) explains each
block of `results.json`.

## Reproducing the paper

You need Python 3.12.

```bash
git clone https://github.com/aadi-joshi/explanation-drift.git
cd explanation-drift
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper. On Linux, add
`--extra-index-url https://download.pytorch.org/whl/cpu` to avoid downloading the GPU build of PyTorch. No GPU is needed.

**Check the published numbers (seconds).** This compares all 105 quoted results and 6 further statements with the stored results.

```bash
python check_paper_numbers.py
python make_figures.py
```

**Run everything again (about an hour in total on a 4-core Linux machine).**

```bash
python run_experiments.py --out rerun/assets15
python run_experiments.py --out rerun/assets10 --assets core10
python check_paper_numbers.py --results rerun
python make_figures.py --results rerun/assets15 --figures rerun/figures
```

**Test the pipeline first (about two minutes).** `python run_experiments.py --out rerun/smoke --smoke` uses tiny models. Its
numbers are not meaningful.

**Use Linux for an exact rerun.** With the pinned versions, reruns on two different Linux machines (AWS and Kaggle) gave
the same value for every number printed in the paper. On Windows, XGBoost trains slightly different trees for the same seed,
so a rerun behaves like a different random seed: the raw ten-asset ratio came out at 1.48 instead of 1.61, inside the
published interval. On Windows, use WSL or Docker if you need identical numbers. macOS has not been tested.
`check_paper_numbers.py` and `make_figures.py` work from the stored results.

### Where each result comes from

The experiments are labelled E1 to E7 in the comments of `run_experiments.py`.

| Paper | Experiment | Block in `results.json` |
|---|---|---|
| Table I, forecast quality | E1, E7 | `main.forecast`, `main.baselines`, `lstm` |
| Table II, drift ratios and controls | E1, E3, E7 | `main.drift`, `main.matched_margin`, `main.input_change`, `main.input_adjusted`, `main.regression`, `label_shuffle`, `lstm` |
| Table III and Fig. 5, smoothing | E1 | `main.stabilizer` |
| Fig. 2, controls | E1 | `main.*`, `pairs_main.csv.gz` |
| Fig. 3, training windows and walk-forward | E5, E6 | `train_window_sweep`, `walk_forward` |
| Fig. 4, per asset | E1 | `main.per_asset` |
| Section IV-E, out-of-time split | E5 | `oot_strict` |
| Section V, alerts | E1 | `main.alerts`, `main.drift_vs_error` |

## Method in brief

- **Input.** A 30-day window of 25 price and volume features, ending the day before the forecast. The label is whether realized
  volatility over the following week is above the 60th percentile of its training values.
- **Splits.** 60/20/20 in time for each asset. The last five training and validation samples are dropped so that no label
  uses prices from a later split.
- **Drift.** Absolute attributions are summed over the 30 lags to give one value per feature, $a_t(j)$, and normalized to
  $q_t(j) = (a_t(j)+\varepsilon) / \sum_k (a_t(k)+\varepsilon)$. Then
  $D_t = \tfrac12\left[\mathrm{KL}(q_t \Vert q_{t-1}) + \mathrm{KL}(q_{t-1} \Vert q_t)\right]$.
- **Volatility regimes.** $v_t$ is the percentile of 20-day realized volatility within the past year. Low is $v_t \le 0.2$ and high is
  $v_t \ge 0.8$.
- **Input-adjusted drift.** The residual of $\log(D_t)$ after an asset intercept and a slope on $\log(\Delta x_t)$, where $\Delta x_t$ is the size of the
  day-to-day input change. The fit uses validation data only.
- **Smoothing.** $s_t = (1-\gamma_t) e_t + \gamma_t s_{t-1}$ with $\gamma_t = \gamma_{\max}(1-v_t)^2$, where $\gamma_{\max}$ is chosen on validation data.
- **Inference.** Block bootstrap over asset-months, regressions clustered by asset and month, and a wild cluster bootstrap for
  the main p-values.

## Limitations

One target, fifteen liquid instruments, one tree model and one recurrent model. The input adjustment is linear and uses
only the latest input row. Drift is a signal for monitoring; it does not show that an explanation is wrong. Nothing here is
investment advice.

## Citation

```bibtex
@inproceedings{joshi2027explanationdrift,
  title     = {Regime-Aware Explanation Drift: Measuring and Stabilizing Temporal Attribution Instability in Financial Forecasting},
  author    = {Joshi, Aadi and Sharma, Manav S. and Deshmukh, Tanvesh and Suryawanshi, Yash},
  booktitle = {International Conference on Intelligent and Innovative Technologies in Computing, Electrical and Electronics (ICIITCEE)},
  year      = {2027},
  note      = {Accepted}
}
```

## License

The code is released under the [MIT License](LICENSE). The price data come from Yahoo Finance and are not covered by it; see
[`data/README.md`](data/README.md).
