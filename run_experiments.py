#!/usr/bin/env python3
"""Run every experiment in the paper and write one results file.

The script reads the frozen price snapshot, trains the models, computes daily
attributions and their drift, and writes to the output directory:

  results.json                every statistic reported in the paper
  pairs_main.csv.gz           one row per pair of consecutive test days (main split)
  pairs_walkforward.csv.gz    the same for the annual walk-forward

Examples
  python run_experiments.py --out results/assets15
  python run_experiments.py --out results/assets10 --assets core10
  python run_experiments.py --out /tmp/smoke --smoke      # quick check, not the paper's numbers
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import torch.nn as nn
import xgboost as xgb
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------
CORE10 = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "GOOGL", "JPM", "XLF", "BTC-USD", "ETH-USD"]
ALL15 = CORE10 + ["EWJ", "EWG", "EEM", "GLD", "TLT"]
SNAPSHOT = Path(__file__).resolve().parent / "data" / "frozen_snapshot_2026.pkl"
SNAPSHOT_SHA256 = "a50f6a8de2f9435f5ac265fe485064c714a75b0f382f2245840e315754b73e90"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--assets", choices=["all15", "core10"], default="all15",
                   help="all fifteen assets (default) or the ten U.S. equity and crypto series")
    p.add_argument("--threads", type=int, default=-1, help="XGBoost threads (default: all cores)")
    p.add_argument("--smoke", action="store_true", help="tiny models and few bootstrap draws, for testing only")
    return p.parse_args()


ARGS = parse_args()
ASSETS = ALL15 if ARGS.assets == "all15" else CORE10
WINDOW = 30
HORIZON = 5
EMBARGO = 5
TRAIN_FRAC, VAL_FRAC = 0.60, 0.20
EPS = 1e-6
LOW_Q, HIGH_Q = 0.20, 0.80
N_BOOT = 2000         # main ratios
N_BOOT_OTHER = 1000   # all other ratios
N_BOOT_ASSET = 500    # per-asset input-stratified ratios (Fig. 4)
N_WILD = 9999
PRIMARY_SEED = 47
SEEDS = [47, 42, 7, 99, 123]
XGB_PARAMS = dict(n_estimators=450, max_depth=3, learning_rate=0.025, subsample=0.85,
                  colsample_bytree=0.75, reg_lambda=2.0, reg_alpha=0.05,
                  objective="binary:logistic", eval_metric="logloss", tree_method="hist")
FEATURES = [
    "log_ret", "range_pct", "open_close_pct",
    "momentum_5", "momentum_10", "momentum_20", "momentum_60",
    "vol_5", "vol_10", "vol_20", "vol_60",
    "sma_gap_5", "sma_gap_10", "sma_gap_20", "sma_gap_60",
    "macd", "macd_signal", "rsi_14", "volume_z20", "drawdown_252",
    "rolling_return_20", "rolling_return_60", "realized_vol_20", "realized_vol_60",
    "vol_percentile_252",
]
FI = {f: i for i, f in enumerate(FEATURES)}
LSTM_EPOCHS, LSTM_SEEDS = 30, (47, 42, 7)
N_SHUFFLES = 3
WINDOWS = [15, 30, 45, 60]
SWEEP_YEARS = [2019, 2020, 2021, 2022, 2023]  # training ends on 1 January of these years
WF_YEARS = list(range(2018, 2027))
if ARGS.smoke:
    N_BOOT, N_BOOT_OTHER, N_BOOT_ASSET, N_WILD, SEEDS = 40, 20, 20, 49, [47, 42]
    XGB_PARAMS["n_estimators"] = 40
    LSTM_EPOCHS, LSTM_SEEDS, N_SHUFFLES = 1, (47,), 1
    WINDOWS, SWEEP_YEARS, WF_YEARS = [15, 30], [2020], [2025]
OUT = ARGS.out
OUT.mkdir(parents=True, exist_ok=True)
R: dict = {}


def save():
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """The 25 input features, the volatility percentile, and next-week realized volatility."""
    df = df.copy()
    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float).replace(0, np.nan)
    df["log_ret"] = np.log(close / close.shift(1))
    df["range_pct"] = (df["High"] - df["Low"]) / close
    df["open_close_pct"] = (df["Close"] - df["Open"]) / df["Open"]
    for w in [5, 10, 20, 60]:
        df[f"momentum_{w}"] = close.pct_change(w)
        df[f"vol_{w}"] = df["log_ret"].rolling(w).std() * np.sqrt(252)
        df[f"sma_gap_{w}"] = close / close.rolling(w).mean() - 1
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi_14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    df["volume_z20"] = (volume - volume.rolling(20).mean()) / volume.rolling(20).std()
    df["drawdown_252"] = close / close.rolling(252, min_periods=60).max() - 1
    df["rolling_return_20"] = close.pct_change(20)
    df["rolling_return_60"] = close.pct_change(60)
    df["realized_vol_20"] = df["log_ret"].rolling(20).std() * np.sqrt(252)
    df["realized_vol_60"] = df["log_ret"].rolling(60).std() * np.sqrt(252)
    df["vol_percentile_252"] = df["realized_vol_20"].rolling(252, min_periods=80).rank(pct=True)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    lr = df["log_ret"]
    fut = pd.concat([lr.shift(-k) for k in range(1, HORIZON + 1)], axis=1)
    df["future_vol"] = fut.std(axis=1) * np.sqrt(252)
    df.loc[fut.isna().any(axis=1), "future_vol"] = np.nan
    return df


def load_frames() -> dict[str, pd.DataFrame]:
    raw = SNAPSHOT.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != SNAPSHOT_SHA256:
        sys.exit(f"{SNAPSHOT} is not the snapshot used in the paper (sha256 {sha})")
    R["snapshot"] = {"file": SNAPSHOT.name, "sha256": sha}
    snap = pickle.loads(raw)
    return {t: add_features(snap["raw_data"][t]) for t in ASSETS}


def split_labels(fr: pd.DataFrame, mode: str, cfg: dict) -> np.ndarray:
    n = len(fr)
    lab = np.full(n, "", dtype=object)
    if mode == "frac":
        tc, vc = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
        lab[:tc], lab[tc:vc], lab[vc:] = "train", "val", "test"
    else:
        d = fr.index
        lab[d < cfg["train_end"]] = "train"
        lab[(d >= cfg["train_end"]) & (d < cfg["val_end"])] = "val"
        te = (d >= cfg["test_start"]) & (d < cfg.get("test_end", pd.Timestamp("2100-01-01")))
        lab[te] = "test"
    return lab


def asset_samples(fr: pd.DataFrame, ticker: str, mode: str, cfg: dict, window: int, embargo: int):
    lab = split_labels(fr, mode, cfg)
    n = len(fr)
    keep = np.ones(n, bool)
    if embargo:
        # purge the last `embargo` rows of train and of validation: their 5-day
        # forward labels would use prices from the following split
        for s in ("train", "val"):
            rows = np.where(lab == s)[0]
            if len(rows):
                keep[rows[rows > rows.max() - embargo]] = False
    fv = fr["future_vol"].values
    tr_rows = np.where((lab == "train") & keep & np.isfinite(fv))[0]
    tr_rows = tr_rows[tr_rows >= window]
    if len(tr_rows) < 250:
        return None
    thr = np.quantile(fv[tr_rows], 0.60)
    F = fr[FEATURES].values.astype(np.float64)
    mu, sd = F[: tr_rows.max() + 1].mean(0), F[: tr_rows.max() + 1].std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    ends = np.arange(window, n)
    ok = keep[ends] & np.isfinite(fv[ends]) & (lab[ends] != "")
    ends = ends[ok]
    if len(ends) == 0:
        return None
    win = sliding_window_view(Z, (window, Z.shape[1]))[:, 0]  # win[i] = Z[i:i+window]
    X = win[ends - window]
    y = (fv[ends] > thr).astype(np.int64)
    meta = pd.DataFrame({
        "ticker": ticker, "date": fr.index[ends], "split": lab[ends],
        "vp": fr["vol_percentile_252"].values[ends],
        "rv20": fr["realized_vol_20"].values[ends],
    })
    return X, y, meta


def build_panel(frames, mode="frac", cfg=None, window=WINDOW, embargo=EMBARGO, assets=None):
    Xs, ys, ms = [], [], []
    for t in (assets or ASSETS):
        out = asset_samples(frames[t], t, mode, cfg or {}, window, embargo)
        if out is None:
            continue
        Xs.append(out[0]); ys.append(out[1]); ms.append(out[2])
    X = np.concatenate(Xs); y = np.concatenate(ys)
    meta = pd.concat(ms).reset_index(drop=True)
    idx = {s: np.where(meta["split"].values == s)[0] for s in ("train", "val", "test")}
    return X, y, meta, idx


# ----------------------------------------------------------------------------
# model, attributions
# ----------------------------------------------------------------------------
class XGBModel:
    def __init__(self, seed: int):
        self.clf = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed, n_jobs=ARGS.threads)

    def fit(self, Xtr, ytr, Xva, yva):
        self.clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        self.booster = self.clf.get_booster()
        return self

    def margin(self, X):
        return self.booster.predict(xgb.DMatrix(X), output_margin=True)

    def prob(self, X):
        return 1 / (1 + np.exp(-self.margin(X)))

    def shap(self, X):
        c = self.booster.predict(xgb.DMatrix(X), pred_contribs=True)
        return c[:, :-1].astype(np.float32)


def fit_xgb(X, y, idx, seed, label_override=None):
    Xf = X.reshape(len(X), -1)
    ytr = y[idx["train"]] if label_override is None else label_override
    m = XGBModel(seed).fit(Xf[idx["train"]], ytr, Xf[idx["val"]], y[idx["val"]])
    return m, Xf


def ece(y, p, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        mk = (p >= a) & ((p <= b) if b == 1 else (p < b))
        if mk.any():
            e += mk.mean() * abs(p[mk].mean() - y[mk].mean())
    return float(e)


def forecast_metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p)), "ece": ece(y, p)}


# ----------------------------------------------------------------------------
# drift
# ----------------------------------------------------------------------------
def consecutive_pairs(meta_sub: pd.DataFrame) -> np.ndarray:
    m = meta_sub.reset_index(drop=True)
    out = []
    for _, g in m.groupby("ticker", sort=False):
        pos = g.sort_values("date").index.values
        out.append(np.column_stack([pos[:-1], pos[1:]]))
    return np.concatenate(out)


def _q(E, eps=EPS):
    W = np.abs(E).astype(np.float64) + eps
    return W / W.sum(1, keepdims=True)


def agg(E):
    """Per-feature attribution magnitude: |e| summed over the look-back lags."""
    E = np.asarray(E)
    nf = len(FEATURES)
    return np.abs(E.reshape(len(E), E.shape[1] // nf, nf)).sum(1)


def divergences(E, pairs, eps=EPS):
    Q = _q(E, eps)
    P0, P1 = Q[pairs[:, 0]], Q[pairs[:, 1]]
    L0, L1 = np.log(P0), np.log(P1)
    skl = 0.5 * ((P1 - P0) * (L1 - L0)).sum(1)
    M = 0.5 * (P0 + P1)
    LM = np.log(M)
    js = 0.5 * ((P0 * (L0 - LM)).sum(1) + (P1 * (L1 - LM)).sum(1))
    tv = 0.5 * np.abs(P1 - P0).sum(1)
    hel = np.sqrt(np.clip(0.5 * ((np.sqrt(P1) - np.sqrt(P0)) ** 2).sum(1), 0, None))
    a, b = E[pairs[:, 0]].astype(np.float64), E[pairs[:, 1]].astype(np.float64)
    cos = 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return {"skl": skl, "js": js, "tv": tv, "hellinger": hel, "cosine": cos}


def drift_frame(E, X, meta_sub, margin=None, prob_cal=None):
    m = meta_sub.reset_index(drop=True)
    pairs = consecutive_pairs(m)
    d = divergences(agg(E), pairs)
    d["skl_cell"] = divergences(E, pairs)["skl"]
    last = X[:, -1, :].astype(np.float64)
    df = pd.DataFrame(d)
    df["ticker"] = m["ticker"].values[pairs[:, 1]]
    df["date"] = pd.to_datetime(m["date"].values[pairs[:, 1]])
    df["vp"] = m["vp"].values[pairs[:, 1]]
    df["dx"] = np.linalg.norm(last[pairs[:, 1]] - last[pairs[:, 0]], axis=1)
    Xf = X.reshape(len(X), -1).astype(np.float64)
    df["dx_window"] = np.linalg.norm(Xf[pairs[:, 1]] - Xf[pairs[:, 0]], axis=1)
    if margin is not None:
        df["dmargin"] = np.abs(margin[pairs[:, 1]] - margin[pairs[:, 0]])
    if prob_cal is not None:
        df["dprob_cal"] = np.abs(prob_cal[pairs[:, 1]] - prob_cal[pairs[:, 0]])
    df["left"], df["right"] = pairs[:, 0], pairs[:, 1]
    df["month"] = df["ticker"] + "_" + df["date"].dt.strftime("%Y-%m")
    return df


def ratio(df, col="skl"):
    lo = df.loc[df.vp <= LOW_Q, col].values
    hi = df.loc[df.vp >= HIGH_Q, col].values
    if len(lo) < 5 or len(hi) < 5:
        return float("nan")
    return float(np.median(hi) / np.median(lo))


def _block_index(df, block_col):
    codes, uniq = pd.factorize(df[block_col])
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]


def boot_ratio(df, col="skl", block_col="month", n=N_BOOT, seed=0, fn=None):
    fn = fn or (lambda s: ratio(s, col))
    blocks = _block_index(df, block_col)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(blocks), len(blocks))
        ii = np.concatenate([blocks[k] for k in pick])
        vals.append(fn(df.iloc[ii]))
    vals = np.array(vals, float)
    vals = vals[np.isfinite(vals)]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def ratio_summary(df, col="skl", with_cluster=False, seed=0):
    lo = df.loc[df.vp <= LOW_Q, col].values
    hi = df.loc[df.vp >= HIGH_Q, col].values
    out = {"ratio": ratio(df, col), "n_low": int(len(lo)), "n_top": int(len(hi)),
           "median_low": float(np.median(lo)) if len(lo) else None,
           "median_top": float(np.median(hi)) if len(hi) else None}
    if len(lo) >= 5 and len(hi) >= 5:
        out["mw_p"] = float(stats.mannwhitneyu(hi, lo, alternative="two-sided").pvalue)
        # Cliff's delta via the U statistic
        u = stats.mannwhitneyu(hi, lo).statistic
        out["cliffs_delta"] = float(2 * u / (len(hi) * len(lo)) - 1)
        out["ci_block"] = boot_ratio(df, col, "month", seed=seed)
        if with_cluster:
            out["ci_asset_cluster"] = boot_ratio(df, col, "ticker", seed=seed + 1)
    return out


# ----------------------------------------------------------------------------
# regressions with asset fixed effects, clustered inference
# ----------------------------------------------------------------------------
def _demean(df, cols, g="ticker"):
    return df[cols] - df.groupby(g)[cols].transform("mean")


def _cluster_meat(Xd, e, groups):
    k = Xd.shape[1]
    codes, _ = pd.factorize(groups)
    S = np.zeros((codes.max() + 1, k))
    np.add.at(S, codes, Xd * e[:, None])
    return S.T @ S, codes.max() + 1


def fe_regression(df, ycol, xcols, wild=True, seed=0):
    d = df.dropna(subset=[ycol] + xcols).copy()
    d = d[np.isfinite(d[[ycol] + xcols]).all(1)]
    Y = _demean(d, [ycol])[ycol].values
    Xd = _demean(d, xcols).values
    n, k = Xd.shape
    G = d["ticker"].nunique()
    k_tot = k + G
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    b = XtX_inv @ Xd.T @ Y
    e = Y - Xd @ b
    adj = lambda g: (g / (g - 1)) * ((n - 1) / (n - k_tot))
    meat_a, Ga = _cluster_meat(Xd, e, d["ticker"].values)
    V_a = XtX_inv @ meat_a @ XtX_inv * adj(Ga)
    meat_m, Gm = _cluster_meat(Xd, e, d["month"].values)
    month_only = d["date"].dt.strftime("%Y-%m").values
    meat_t, Gt = _cluster_meat(Xd, e, month_only)
    # two-way (asset, calendar month); intersection = asset-month
    V_2 = XtX_inv @ (meat_a * adj(Ga) + meat_t * adj(Gt) - meat_m * adj(Gm)) @ XtX_inv
    out = {"n": int(n), "n_assets": int(G), "n_months": int(Gt)}
    for j, c in enumerate(xcols):
        se_a = float(np.sqrt(V_a[j, j]))
        se_2 = float(np.sqrt(max(V_2[j, j], 1e-30)))
        t_a, t_2 = b[j] / se_a, b[j] / se_2
        out[c] = {"coef": float(b[j]), "se_asset": se_a, "p_asset_tG1": float(2 * stats.t.sf(abs(t_a), Ga - 1)),
                  "se_twoway": se_2, "p_twoway": float(2 * stats.t.sf(abs(t_2), min(Ga, Gt) - 1))}
    if wild:
        out[xcols[0]]["p_wild_cluster"] = wild_cluster_p(Xd, Y, d["ticker"].values, 0, seed)
    return out


def wild_cluster_p(Xd, Y, groups, j, seed=0, B=N_WILD):
    """Restricted wild cluster bootstrap-t (Webb six-point weights), H0: b_j = 0."""
    codes, _ = pd.factorize(groups)
    G = codes.max() + 1
    n, k = Xd.shape
    XtX_inv = np.linalg.inv(Xd.T @ Xd)

    def tstat(yv):
        b = XtX_inv @ Xd.T @ yv
        e = yv - Xd @ b
        S = np.zeros((G, k)); np.add.at(S, codes, Xd * e[:, None])
        V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1))
        return b[j] / np.sqrt(V[j, j])

    t0 = tstat(Y)
    Xr = np.delete(Xd, j, axis=1)
    if Xr.shape[1]:
        br = np.linalg.lstsq(Xr, Y, rcond=None)[0]
        fit_r = Xr @ br
    else:
        fit_r = np.zeros_like(Y)
    u = Y - fit_r
    rng = np.random.default_rng(seed)
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    cnt = 0
    for _ in range(B):
        w = webb[rng.integers(0, 6, G)]
        cnt += abs(tstat(fit_r + u * w[codes])) >= abs(t0)
    return float((cnt + 1) / (B + 1))


def add_logs(df):
    df = df.copy()
    df["log_skl"] = np.log(df["skl"] + 1e-12)
    df["log_dx"] = np.log(df["dx"] + 1e-6)
    df["log_dx_window"] = np.log(df["dx_window"] + 1e-6)
    if "dmargin" in df:
        df["log_dmargin"] = np.log(df["dmargin"] + 1e-6)
    return df


def fe_suite(df, wild=True):
    df = add_logs(df)
    out = {"vol_only": fe_regression(df, "log_skl", ["vp"], wild=wild),
           "vol_plus_dx": fe_regression(df, "log_skl", ["vp", "log_dx"], wild=wild)}
    if "log_dmargin" in df:
        out["vol_plus_dx_dmargin"] = fe_regression(df, "log_skl", ["vp", "log_dx", "log_dmargin"], wild=wild)
    out["vol_plus_dx_window"] = fe_regression(df, "log_skl", ["vp", "log_dx_window"], wild=False)
    return out


def dx_stratified(df, col="skl", nq=5):
    """Top/low ratio within quintiles of input change; geometric mean across strata."""
    d = df.copy()
    d["dxq"] = pd.qcut(d["dx"], nq, labels=False)
    rows, logs, ws = [], [], []
    for q, g in d.groupby("dxq"):
        r = ratio(g, col)
        nl, nt = int((g.vp <= LOW_Q).sum()), int((g.vp >= HIGH_Q).sum())
        rows.append({"dx_quintile": int(q), "ratio": r, "n_low": nl, "n_top": nt})
        if np.isfinite(r):
            logs.append(np.log(r)); ws.append(min(nl, nt))
    pooled = float(np.exp(np.average(logs, weights=ws))) if logs else float("nan")
    return rows, pooled


# ----------------------------------------------------------------------------
# faithfulness, stabilizer
# ----------------------------------------------------------------------------
def faithfulness(model, Xf, E, mask, n=1000, seed=0, frac=0.05):
    pool = np.where(mask)[0]
    if len(pool) < 20:
        return float("nan")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
    base = Xf[idx].copy()
    k = max(1, int(base.shape[1] * frac))
    p0 = model.prob(base)
    rnd = np.vstack([rng.choice(base.shape[1], size=k, replace=False) for _ in range(len(idx))])
    top = np.argsort(np.abs(E[idx]), axis=1)[:, -k:]
    def ablate(ix):
        z = base.copy(); np.put_along_axis(z, ix, 0.0, axis=1); return z
    d_r = np.abs(p0 - model.prob(ablate(rnd))).mean()
    d_t = np.abs(p0 - model.prob(ablate(top))).mean()
    return float(d_t / (d_r + EPS))


def stabilize(E, meta_sub, gamma_fn):
    m = meta_sub.reset_index(drop=True)
    S = np.empty_like(E)
    vp = m["vp"].values
    for _, g in m.groupby("ticker", sort=False):
        pos = g.sort_values("date").index.values
        prev = E[pos[0]].astype(np.float64)
        S[pos[0]] = prev
        for i in pos[1:]:
            gm = gamma_fn(vp[i])
            prev = (1 - gm) * E[i] + gm * prev
            S[i] = prev
    return S


def stab_eval(model, Xf, X, E, S, meta_sub, base_df, seed=0):
    d = divergences(agg(S), base_df[["left", "right"]].values)["skl"]
    lo, hi = base_df.vp.values <= LOW_Q, base_df.vp.values >= HIGH_Q
    mid = ~lo & ~hi
    vp = meta_sub["vp"].values
    k = int(E.shape[1] * 0.05)
    cosv = (E * S).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(S, axis=1) + 1e-12)
    tE, tS = np.argsort(np.abs(E), 1)[:, -k:], np.argsort(np.abs(S), 1)[:, -k:]
    ov = np.array([len(np.intersect1d(a, b)) / k for a, b in zip(tE, tS)])
    q, s = vp <= LOW_Q, vp >= HIGH_Q
    return {
        "quiet_reduction_pct": float((1 - np.median(d[lo]) / np.median(base_df.skl.values[lo])) * 100),
        "mid_change_pct": float((np.median(d[mid]) / np.median(base_df.skl.values[mid]) - 1) * 100),
        "stressed_change_pct": float((np.median(d[hi]) / np.median(base_df.skl.values[hi]) - 1) * 100),
        "ratio_after": float(np.median(d[hi]) / np.median(d[lo])),
        "faith_all": faithfulness(model, Xf, S, np.ones(len(Xf), bool), seed=seed),
        "faith_quiet": faithfulness(model, Xf, S, q, seed=seed),
        "faith_stressed": faithfulness(model, Xf, S, s, seed=seed),
        "cos_to_raw_quiet": float(np.median(cosv[q])), "cos_to_raw_stressed": float(np.median(cosv[s])),
        "top5_overlap_quiet": float(np.median(ov[q])), "top5_overlap_stressed": float(np.median(ov[s])),
    }


# ----------------------------------------------------------------------------
# experiment helpers
# ----------------------------------------------------------------------------
def run_xgb_split(X, y, meta, idx, seed, with_val=False, label_override=None):
    model, Xf = fit_xgb(X, y, idx, seed, label_override)
    te = idx["test"]
    mt = meta.iloc[te].reset_index(drop=True)
    mar_va = model.margin(Xf[idx["val"]])
    mar_te = model.margin(Xf[te])
    iso = IsotonicRegression(out_of_bounds="clip").fit(1 / (1 + np.exp(-mar_va)), y[idx["val"]])
    p_cal = iso.predict(1 / (1 + np.exp(-mar_te)))
    E = model.shap(Xf[te])
    df = drift_frame(E, X[te], mt, margin=mar_te, prob_cal=p_cal)
    out = {"model": model, "Xf": Xf, "E": E, "df": df, "mt": mt, "p_cal": p_cal, "margin": mar_te,
           "metrics": forecast_metrics(y[te], p_cal),
           "auc_raw": float(roc_auc_score(y[te], mar_te))}
    if with_val:
        va = idx["val"]
        mv = meta.iloc[va].reset_index(drop=True)
        Ev = model.shap(Xf[va])
        out.update({"E_val": Ev, "mv": mv, "df_val": drift_frame(Ev, X[va], mv, margin=mar_va)})
    return out


def fit_input_adjustment(df_val):
    """log SKL = asset intercept + b * log dx, fitted on validation pairs only."""
    d = add_logs(df_val)
    Y = _demean(d, ["log_skl"])["log_skl"].values
    x = _demean(d, ["log_dx"])["log_dx"].values
    b = float((x * Y).sum() / (x * x).sum())
    a = (d["log_skl"] - b * d["log_dx"]).groupby(d["ticker"]).mean().to_dict()
    return {"slope": b, "intercepts": a}


def input_adjusted(df, adj):
    d = add_logs(df)
    a = d["ticker"].map(adj["intercepts"]).fillna(np.mean(list(adj["intercepts"].values())))
    return d["log_skl"].values - (a.values + adj["slope"] * d["log_dx"].values)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    R["assets"] = ASSETS
    R["env"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgb.__version__,
                "torch": torch.__version__, "platform": platform.system()}
    frames = load_frames()
    log(f"loaded {len(frames)} assets")

    # ---------------- E1: main split (60/20/20, purged) ----------------
    X, y, meta, idx = build_panel(frames)
    R["data"] = {"n_train": int(len(idx["train"])), "n_val": int(len(idx["val"])), "n_test": int(len(idx["test"])),
                 "test_base_rate": float(y[idx["test"]].mean()), "train_base_rate": float(y[idx["train"]].mean())}
    R["split_dates"] = {t: {s: [str(g.loc[g.split == s, "date"].min().date()), str(g.loc[g.split == s, "date"].max().date())]
                            for s in ("train", "val", "test")} for t, g in meta.groupby("ticker")}
    main = run_xgb_split(X, y, meta, idx, PRIMARY_SEED, with_val=True)
    df, model, Xf, E, mt = main["df"], main["model"], main["Xf"], main["E"], main["mt"]
    te = idx["test"]
    M = {"forecast": main["metrics"], "auc_raw_margin": main["auc_raw"]}
    log(f"main fit AUC={M['forecast']['auc']:.4f}")

    # forecast baselines
    last = X[:, -1, :]
    base_rate = y[idx["train"]].mean()
    BL = {"base_rate": {"brier": float(brier_score_loss(y[te], np.full(len(te), base_rate)))}}
    for f in ["realized_vol_20", "vol_5", "range_pct"]:
        BL[f"persistence_{f}"] = {"auc": float(roc_auc_score(y[te], last[te, FI[f]]))}
    har_cols = [FI["vol_5"], FI["realized_vol_20"], FI["realized_vol_60"], FI["range_pct"]]
    Zh = np.column_stack([last[:, har_cols], np.abs(last[:, FI["log_ret"]])])
    har = LogisticRegression(max_iter=5000).fit(Zh[idx["train"]], y[idx["train"]])
    ph = har.predict_proba(Zh[te])[:, 1]
    BL["har_logit"] = forecast_metrics(y[te], ph)
    BL["xgb_brier_skill_vs_base_rate"] = float(1 - M["forecast"]["brier"] / BL["base_rate"]["brier"])
    BL["har_brier_skill_vs_base_rate"] = float(1 - BL["har_logit"]["brier"] / BL["base_rate"]["brier"])
    # paired block bootstrap of AUC difference (asset x month blocks on test samples)
    mts = mt.copy(); mts["month"] = mts["ticker"] + "_" + pd.to_datetime(mts["date"]).dt.strftime("%Y-%m")
    blocks = _block_index(mts, "month"); rng = np.random.default_rng(5); diffs = []
    yt, px = y[te], main["p_cal"]
    for _ in range(N_BOOT):
        ii = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))])
        if yt[ii].min() == yt[ii].max():
            continue
        diffs.append(roc_auc_score(yt[ii], px[ii]) - roc_auc_score(yt[ii], ph[ii]))
    BL["auc_diff_xgb_minus_har_ci"] = [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]
    M["baselines"] = BL

    # drift: primary and alternative metrics
    M["drift"] = {c: ratio_summary(df, c, with_cluster=(c == "skl")) for c in
                  ["skl", "js", "tv", "hellinger", "cosine", "skl_cell"]}
    M["drift"]["skl_eps_sensitivity"] = {f"{e:g}": ratio(df.assign(skl=divergences(agg(E), df[["left", "right"]].values, e)["skl"]))
                                         for e in [1e-9, 1e-4, 1e-3]}
    log(f"main SKL ratio={M['drift']['skl']['ratio']:.4f} CI={M['drift']['skl']['ci_block']}")

    # dependence diagnostics
    ac_skl = [pd.Series(g.sort_values("date")["skl"].values).autocorr(1) for _, g in df.groupby("ticker")]
    ac_vp = [pd.Series(g.sort_values("date")["vp"].values).autocorr(1) for _, g in df.groupby("ticker")]
    M["dependence"] = {"skl_lag1_autocorr_mean": float(np.nanmean(ac_skl)), "vp_lag1_autocorr_mean": float(np.nanmean(ac_vp)),
                       "n_month_blocks": int(df["month"].nunique())}
    # cross-sectional dependence: mean pairwise correlation of daily log SKL across assets
    piv = add_logs(df).pivot_table(index="date", columns="ticker", values="log_skl")
    cc = piv.corr(min_periods=100).values
    M["dependence"]["mean_cross_asset_corr_log_skl"] = float(np.nanmean(cc[np.triu_indices_from(cc, 1)]))

    # matched controls
    cut = df["dmargin"].quantile(0.20)
    mdf = df[df["dmargin"] <= cut]
    M["matched_margin"] = {"cutoff": float(cut), **ratio_summary(mdf, "skl")}
    M["matched_calibrated"] = {"frac_exact_zero": float((df["dprob_cal"] == 0).mean()),
                                   "cutoff": float(df["dprob_cal"].quantile(0.2)),
                                   "ratio": ratio(df[df["dprob_cal"] <= df["dprob_cal"].quantile(0.2)])}

    # input change
    rows, pooled = dx_stratified(df)
    M["input_change"] = {
        "dx_ratio_top_low": ratio(df, "dx"),
        "spearman_skl_dx": float(stats.spearmanr(df["skl"], df["dx"]).correlation),
        "within_dx_quintiles": rows, "dx_stratified_ratio": pooled,
        "dx_stratified_ci": boot_ratio(df, block_col="month", fn=lambda s: dx_stratified(s)[1], n=N_BOOT_OTHER),
    }
    # input + output matched: bottom 20% margin change AND dx below its median
    both = mdf[mdf["dx"] <= df["dx"].median()]
    M["matched_margin_and_dx"] = ratio_summary(both, "skl")
    M["regression"] = fe_suite(df)
    log("regressions done")

    # input-adjusted drift (adjustment fitted on validation pairs)
    adj = fit_input_adjustment(main["df_val"])
    df["iad"] = input_adjusted(df, adj)
    df["iad_exp"] = np.exp(df["iad"])
    M["input_adjusted"] = {"slope_val": adj["slope"], **ratio_summary(df, "iad_exp")}
    dfa = add_logs(df)
    # calendar-month blocks: all assets of a month are resampled together
    cal = df.assign(cal_month=df["date"].dt.strftime("%Y-%m"))
    M["calendar_month_ci"] = {
        "n_blocks": int(cal["cal_month"].nunique()),
        "skl": boot_ratio(cal, "skl", "cal_month"),
        "dx_stratified": boot_ratio(cal, block_col="cal_month", fn=lambda s: dx_stratified(s)[1], n=N_BOOT_OTHER),
        "input_adjusted": boot_ratio(cal, "iad_exp", "cal_month")}
    M["input_adjusted"]["fe_vol"] = fe_regression(dfa.assign(y_iad=df["iad"].values), "y_iad", ["vp"], wild=True)

    # alerting: thresholds from validation, rates on test by regime
    dv = main["df_val"].copy(); dv["iad"] = input_adjusted(dv, adj)
    th_raw, th_iad = np.quantile(dv["skl"], 0.95), np.quantile(dv["iad"], 0.95)
    reg = np.where(df.vp <= LOW_Q, "quiet", np.where(df.vp >= HIGH_Q, "stressed", "mid"))
    al = {}
    for name, flag in [("raw_skl", df["skl"].values > th_raw), ("input_adjusted", df["iad"].values > th_iad)]:
        al[name] = {r: float(flag[reg == r].mean()) for r in ("quiet", "mid", "stressed")}
        al[name]["overall"] = float(flag.mean())
        al[name]["share_of_alerts_quiet"] = float((flag & (reg == "quiet")).sum() / max(flag.sum(), 1))
    M["alerts"] = al
    # does drift on day t coincide with worse forecasts on day t?
    br = (main["p_cal"][df["right"].values] - y[te][df["right"].values]) ** 2
    dq = []
    for name, col in [("raw_skl", "skl"), ("input_adjusted", "iad")]:
        hiD = df[col].values >= np.quantile(df[col].values, 0.9)
        res = {"brier_top_decile": float(br[hiD].mean()), "brier_rest": float(br[~hiD].mean())}
        for r in ("quiet", "stressed"):
            mk = reg == r
            res[f"{r}_brier_top_decile"] = float(br[mk & hiD].mean()) if (mk & hiD).sum() > 10 else None
            res[f"{r}_brier_rest"] = float(br[mk & ~hiD].mean())
        dq.append((name, res))
    M["drift_vs_error"] = dict(dq)

    # faithfulness of raw attributions
    vp_t = mt["vp"].values
    M["faithfulness_raw"] = {"all": faithfulness(model, Xf[te], E, np.ones(len(te), bool)),
                             "quiet": faithfulness(model, Xf[te], E, vp_t <= LOW_Q),
                             "stressed": faithfulness(model, Xf[te], E, vp_t >= HIGH_Q)}
    prev = np.zeros_like(E); prev[df["right"].values] = E[df["left"].values]
    has = np.zeros(len(E), bool); has[df["right"].values] = True
    M["faithfulness_yesterday_attr_quiet"] = faithfulness(model, Xf[te], prev, has & (vp_t <= LOW_Q))
    log("faithfulness done")

    # stabilizer: choose gamma on validation
    Ev, mv, dfv = main["E_val"], main["mv"], main["df_val"]
    Xfv = Xf[idx["val"]]
    fq_val_raw = faithfulness(model, Xfv, Ev, mv["vp"].values <= LOW_Q)
    grid = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]
    sel = {"ra": [], "fixed": []}
    lo_v = dfv.vp.values <= LOW_Q
    for gmax in grid:
        for kind in ("ra", "fixed"):
            fn = (lambda v, g=gmax: g * (1 - min(max(v, 0), 1)) ** 2) if kind == "ra" else (lambda v, g=gmax: g)
            Sv = stabilize(Ev, mv, fn)
            dv_s = divergences(agg(Sv), dfv[["left", "right"]].values)["skl"]
            red = float((1 - np.median(dv_s[lo_v]) / np.median(dfv.skl.values[lo_v])) * 100)
            fq = faithfulness(model, Xfv, Sv, mv["vp"].values <= LOW_Q)
            sel[kind].append({"gamma": gmax, "val_quiet_reduction_pct": red, "val_faith_quiet": fq,
                              "feasible": bool(fq >= 0.95 * fq_val_raw)})
    choose = lambda lst: max([r for r in lst if r["feasible"]] or lst[:1], key=lambda r: r["val_quiet_reduction_pct"])["gamma"]
    g_ra, g_fx = choose(sel["ra"]), choose(sel["fixed"])
    ST = {"val_faith_quiet_raw": fq_val_raw, "validation_grid": sel, "gamma_ra_selected": g_ra, "gamma_fixed_selected": g_fx}
    ST["raw"] = {"faith_all": M["faithfulness_raw"]["all"], "faith_quiet": M["faithfulness_raw"]["quiet"],
                 "faith_stressed": M["faithfulness_raw"]["stressed"]}
    for name, fn in [("fixed_selected", lambda v: g_fx),
                     ("regime_aware_selected", lambda v: g_ra * (1 - min(max(v, 0), 1)) ** 2)]:
        ST[name] = stab_eval(model, Xf[te], X[te], E, stabilize(E, mt, fn), mt, df)
    ST["test_grid_regime_aware"] = {}
    for gmax in grid:
        S = stabilize(E, mt, lambda v, g=gmax: g * (1 - min(max(v, 0), 1)) ** 2)
        d_s = divergences(agg(S), df[["left", "right"]].values)["skl"]
        lo, hi = df.vp.values <= LOW_Q, df.vp.values >= HIGH_Q
        ST["test_grid_regime_aware"][str(gmax)] = {
            "quiet_reduction_pct": float((1 - np.median(d_s[lo]) / np.median(df.skl.values[lo])) * 100),
            "stressed_change_pct": float((np.median(d_s[hi]) / np.median(df.skl.values[hi]) - 1) * 100),
            "faith_quiet": faithfulness(model, Xf[te], S, vp_t <= LOW_Q)}
    M["stabilizer"] = ST
    log(f"stabilizer done: gamma_ra={g_ra}, gamma_fixed={g_fx}")

    # per-asset (same pooled model)
    PA = {}
    for t, g in df.groupby("ticker"):
        PA[t] = ratio_summary(g, "skl", seed=11)
        PA[t]["auc"] = float(roc_auc_score(y[te][mt.ticker.values == t], main["p_cal"][mt.ticker.values == t])) \
            if len(np.unique(y[te][mt.ticker.values == t])) > 1 else None
        PA[t]["iad_ratio"] = ratio(g, "iad_exp")
        PA[t]["dx_stratified_ratio"] = dx_stratified(g)[1]
        PA[t]["dx_stratified_ci"] = boot_ratio(g, fn=lambda s: dx_stratified(s)[1], n=N_BOOT_ASSET, seed=7)
    M["per_asset"] = PA
    R["main"] = M
    df.drop(columns=["left", "right"]).to_csv(OUT / "pairs_main.csv.gz", index=False)
    save(); log("main saved")

    # leakage check: same split without the purge
    Xn, yn, mn, idn = build_panel(frames, embargo=0)
    nm = run_xgb_split(Xn, yn, mn, idn, PRIMARY_SEED)
    R["no_purge"] = {"auc": nm["metrics"]["auc"], "skl_ratio": ratio(nm["df"])}
    save()

    # ---------------- E2: seeds ----------------
    seeds = []
    for s in SEEDS:
        o = main if s == PRIMARY_SEED else run_xgb_split(X, y, meta, idx, s)
        d = o["df"]
        c = d["dmargin"].quantile(0.2)
        fe = fe_suite(d, wild=False)
        seeds.append({"seed": s, "auc": o["metrics"]["auc"], "brier": o["metrics"]["brier"], "skl_ratio": ratio(d),
                      "matched_margin_ratio": ratio(d[d.dmargin <= c]), "dx_stratified_ratio": dx_stratified(d)[1],
                      "fe_vol_only": fe["vol_only"]["vp"]["coef"], "fe_vol_with_dx": fe["vol_plus_dx"]["vp"]["coef"],
                      "fe_vol_with_dx_p": fe["vol_plus_dx"]["vp"]["p_asset_tG1"]})
        log(f"seed {s}: ratio={seeds[-1]['skl_ratio']:.4f}")
    R["seeds"] = seeds; save()

    # ---------------- E3: label shuffle ----------------
    sh = []
    for k in range(N_SHUFFLES):
        perm = np.random.default_rng(100 + k).permutation(y[idx["train"]])
        o = run_xgb_split(X, y, meta, idx, PRIMARY_SEED, label_override=perm)
        fe = fe_suite(o["df"], wild=False)
        sh.append({"perm": k, "auc": o["metrics"]["auc"], "skl_ratio": ratio(o["df"]),
                   "ci_block": boot_ratio(o["df"], n=N_BOOT_OTHER),
                   "dx_stratified_ratio": dx_stratified(o["df"])[1],
                   "fe_vol_only": fe["vol_only"]["vp"], "fe_vol_with_dx": fe["vol_plus_dx"]["vp"]})
        log(f"shuffle {k}: auc={sh[-1]['auc']:.3f} ratio={sh[-1]['skl_ratio']:.3f}")
    R["label_shuffle"] = sh; save()

    # ---------------- E4: window length ----------------
    win = {}
    for w in WINDOWS:
        if w == WINDOW:
            o = main
        else:
            Xw, yw, mw, iw = build_panel(frames, window=w)
            o = run_xgb_split(Xw, yw, mw, iw, PRIMARY_SEED)
        win[str(w)] = {"auc": o["metrics"]["auc"], "skl_ratio": ratio(o["df"]),
                       "ci_block": boot_ratio(o["df"], n=N_BOOT_OTHER), "dx_stratified_ratio": dx_stratified(o["df"])[1]}
        log(f"window {w}: {win[str(w)]}")
    R["windows"] = win; save()

    # ---------------- E5: training-window sweep on a common test window ----------------
    TEST_START = pd.Timestamp("2024-01-01")
    sweep = []
    for ye in SWEEP_YEARS:
        cfg = {"train_end": pd.Timestamp(f"{ye}-01-01"), "val_end": pd.Timestamp(f"{ye + 1}-01-01"), "test_start": TEST_START}
        Xs_, ys_, ms_, is_ = build_panel(frames, mode="date", cfg=cfg)
        o = run_xgb_split(Xs_, ys_, ms_, is_, PRIMARY_SEED)
        fe = fe_suite(o["df"], wild=False)
        sweep.append({"train_end": f"{ye}-01-01", "n_train": int(len(is_["train"])), "auc": o["metrics"]["auc"],
                      **{k: v for k, v in ratio_summary(o["df"], "skl").items() if k in ("ratio", "ci_block", "n_low", "n_top", "mw_p")},
                      "dx_stratified_ratio": dx_stratified(o["df"])[1],
                      "fe_vol_only": fe["vol_only"]["vp"], "fe_vol_with_dx": fe["vol_plus_dx"]["vp"]})
        log(f"sweep {ye}: auc={sweep[-1]['auc']:.3f} ratio={sweep[-1]['ratio']:.3f}")
    R["train_window_sweep"] = {"test_start": str(TEST_START.date()), "rows": sweep}; save()

    # strict out-of-time split with a per-year breakdown
    cfg = {"train_end": pd.Timestamp("2020-01-01"), "val_end": pd.Timestamp("2022-01-01"), "test_start": pd.Timestamp("2022-01-01")}
    Xo, yo, mo, io = build_panel(frames, mode="date", cfg=cfg)
    o = run_xgb_split(Xo, yo, mo, io, PRIMARY_SEED)
    do = o["df"]
    oot = {"auc": o["metrics"]["auc"], **ratio_summary(do, "skl"), "by_year": {}}
    for yr, g in do.groupby(do.date.dt.year):
        oot["by_year"][str(yr)] = {k: v for k, v in ratio_summary(g, "skl").items() if k in ("ratio", "ci_block", "n_low", "n_top")}
        oot["by_year"][str(yr)]["share_top"] = float((g.vp >= HIGH_Q).mean())
    fe = fe_suite(do, wild=False)
    oot["fe_vol_only"], oot["fe_vol_with_dx"] = fe["vol_only"]["vp"], fe["vol_plus_dx"]["vp"]
    R["oot_strict"] = oot; save()
    log(f"strict OOT ratio={oot['ratio']:.3f}")

    # ---------------- E6: annual walk-forward ----------------
    wf_rows, wf_all = [], []
    for Y in WF_YEARS:
        cfg = {"train_end": pd.Timestamp(f"{Y - 1}-01-01"), "val_end": pd.Timestamp(f"{Y}-01-01"),
               "test_start": pd.Timestamp(f"{Y}-01-01"), "test_end": pd.Timestamp(f"{Y + 1}-01-01")}
        Xw, yw, mw, iw = build_panel(frames, mode="date", cfg=cfg)
        if len(iw["test"]) < 100:
            continue
        o = run_xgb_split(Xw, yw, mw, iw, PRIMARY_SEED)
        d = o["df"]; d["test_year"] = Y
        wf_all.append(d.drop(columns=["left", "right"]))
        wf_rows.append({"year": Y, "auc": o["metrics"]["auc"], "n_assets": int(mw.iloc[iw["test"]].ticker.nunique()),
                        **{k: v for k, v in ratio_summary(d, "skl").items() if k in ("ratio", "ci_block", "n_low", "n_top")},
                        "dx_stratified_ratio": dx_stratified(d)[1]})
        log(f"walk-forward {Y}: {wf_rows[-1]['ratio']:.3f}")
    wf = pd.concat(wf_all)
    wf.to_csv(OUT / "pairs_walkforward.csv.gz", index=False)
    q = wf.assign(qtr=wf.date.dt.to_period("Q").astype(str))
    qr = [{"quarter": k, "ratio": ratio(g), "n_low": int((g.vp <= LOW_Q).sum()), "n_top": int((g.vp >= HIGH_Q).sum())}
          for k, g in q.groupby("qtr")]
    qr = [r for r in qr if np.isfinite(r["ratio"])]
    R["walk_forward"] = {"years": wf_rows, "pooled": ratio_summary(wf, "skl"), "pooled_dx_stratified": dx_stratified(wf)[1],
                         "quarters": qr, "n_quarters": len(qr), "n_quarters_above_1": int(sum(r["ratio"] > 1 for r in qr)),
                         "fe": {k: v["vp"] for k, v in fe_suite(wf, wild=False).items() if k in ("vol_only", "vol_plus_dx")}}
    save(); log("walk-forward done")

    # ---------------- E7: LSTM ----------------
    R["lstm"] = run_lstm(X, y, meta, idx)
    save()

    # ---------------- BH-FDR over the reported family ----------------
    fam = {"main_skl": M["drift"]["skl"]["mw_p"], "main_js": M["drift"]["js"]["mw_p"], "main_tv": M["drift"]["tv"]["mw_p"],
           "main_hellinger": M["drift"]["hellinger"]["mw_p"], "main_cosine": M["drift"]["cosine"]["mw_p"],
           "main_skl_cell": M["drift"]["skl_cell"]["mw_p"], "matched_margin": M["matched_margin"]["mw_p"],
           "input_adjusted": M["input_adjusted"]["mw_p"],
           "fe_vol_only_wild": M["regression"]["vol_only"]["vp"]["p_wild_cluster"],
           "fe_vol_plus_dx_wild": M["regression"]["vol_plus_dx"]["vp"]["p_wild_cluster"],
           "oot_strict": R["oot_strict"]["mw_p"], "walk_forward_pooled": R["walk_forward"]["pooled"]["mw_p"]}
    for t, v in M["per_asset"].items():
        fam[f"asset_{t}"] = v.get("mw_p", 1.0)
    keys = list(fam); p = np.array([fam[k] for k in keys])
    o_ = np.argsort(p); m_ = len(p)
    qv = np.empty(m_); run = 1.0
    for rank, i in reversed(list(enumerate(o_, 1))):
        run = min(run, p[i] * m_ / rank); qv[i] = run
    R["bh_fdr"] = {k: {"p": float(fam[k]), "q": float(qv[i])} for i, k in enumerate(keys)}
    R["runtime_sec"] = time.time() - T0
    save(); log("ALL DONE")


# ----------------------------------------------------------------------------
# LSTM cross-check
# ----------------------------------------------------------------------------
def run_lstm(X, y, meta, idx, seeds=LSTM_SEEDS):
    class Net(nn.Module):
        def __init__(self, f):
            super().__init__()
            self.lstm = nn.LSTM(f, 48, batch_first=True)
            self.head = nn.Linear(48, 1)

        def forward(self, x):
            h, _ = self.lstm(x)
            return self.head(h[:, -1]).squeeze(-1)

    tr, va, te = idx["train"], idx["val"], idx["test"]
    mt = meta.iloc[te].reset_index(drop=True)
    out = []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        net = Net(X.shape[2])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        Xt = torch.tensor(X[tr]); yt = torch.tensor(y[tr], dtype=torch.float32)
        Xv = torch.tensor(X[va]); yv = torch.tensor(y[va], dtype=torch.float32)
        best, best_state, bad = 1e9, None, 0
        g = torch.Generator().manual_seed(s)
        for ep in range(LSTM_EPOCHS):
            net.train()
            perm = torch.randperm(len(tr), generator=g)
            for i in range(0, len(tr), 256):
                b = perm[i:i + 256]
                opt.zero_grad(); l = lossf(net(Xt[b]), yt[b]); l.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(lossf(net(Xv), yv))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 4:
                    break
        net.load_state_dict(best_state); net.eval()
        Xte = torch.tensor(X[te])
        with torch.no_grad():
            logit = net(Xte).numpy()
        auc = float(roc_auc_score(y[te], logit))

        def grads(xb):
            xb = xb.clone().requires_grad_(True)
            net(xb).sum().backward()
            return xb.grad.detach()

        gi, ig = [], []
        for i in range(0, len(te), 512):
            xb = Xte[i:i + 512]
            gi.append((grads(xb) * xb).numpy())
            acc = torch.zeros_like(xb)
            for a in (np.arange(32) + 0.5) / 32:  # midpoint rule, zero (train-mean) baseline
                acc += grads(xb * float(a))
            ig.append((xb * acc / 32).numpy())
        res = {"seed": s, "auc": auc, "epochs": ep + 1}
        for name, A in [("grad_x_input", np.concatenate(gi)), ("integrated_gradients", np.concatenate(ig))]:
            A = A.reshape(len(A), -1)
            d = drift_frame(A, X[te], mt, margin=logit)
            fe = fe_suite(d, wild=False)
            res[name] = {"skl_ratio": ratio(d), "ci_block": boot_ratio(d, n=N_BOOT_OTHER),
                         "dx_stratified_ratio": dx_stratified(d)[1],
                         "fe_vol_only": fe["vol_only"]["vp"], "fe_vol_with_dx": fe["vol_plus_dx"]["vp"]}
        out.append(res)
        log(f"lstm seed {s}: auc={auc:.3f} gxi={res['grad_x_input']['skl_ratio']:.3f} ig={res['integrated_gradients']['skl_ratio']:.3f}")
    return out


if __name__ == "__main__":
    main()
