#!/usr/bin/env python3
"""Draw Figs. 2-5 of the paper from the outputs of run_experiments.py.

  python make_figures.py                                  results/assets15 -> figures/
  python make_figures.py --results DIR --figures DIR
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results", type=Path, default=ROOT / "results" / "assets15")
ap.add_argument("--figures", type=Path, default=ROOT / "figures")
args = ap.parse_args()
FIG = args.figures
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((args.results / "results.json").read_text(encoding="utf-8"))
M = R["main"]
pairs = pd.read_csv(args.results / "pairs_main.csv.gz", parse_dates=["date"])

BLUE, ORANGE, AQUA, YELLOW, GREEN, VIOLET = ("#257de0", "#f47230", "#00b894", "#f2a600", "#008a17", "#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})
COL1, COL2 = 3.5, 7.16
LOW, HIGH = 0.2, 0.8


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{name}.png", dpi=300, pad_inches=0.1)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 2
rows = [
    ("SKL (primary)", M["drift"]["skl"]["ratio"], M["drift"]["skl"]["ci_block"], BLUE),
    ("Jensen-Shannon", M["drift"]["js"]["ratio"], M["drift"]["js"]["ci_block"], BLUE),
    ("Hellinger", M["drift"]["hellinger"]["ratio"], M["drift"]["hellinger"]["ci_block"], BLUE),
    ("Total variation", M["drift"]["tv"]["ratio"], M["drift"]["tv"]["ci_block"], BLUE),
    ("SKL, 750 cells", M["drift"]["skl_cell"]["ratio"], M["drift"]["skl_cell"]["ci_block"], INK2),
    ("Forecast-matched", M["matched_margin"]["ratio"], M["matched_margin"]["ci_block"], VIOLET),
    ("Input-stratified", M["input_change"]["dx_stratified_ratio"], M["input_change"]["dx_stratified_ci"], ORANGE),
    ("Input-adjusted", M["input_adjusted"]["ratio"], M["input_adjusted"]["ci_block"], ORANGE),
]
fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.35), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.5})
ax = axes[0]
for i, (lab, r, ci, c) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot(ci, [y, y], color=c, lw=1.6, solid_capstyle="round")
    ax.plot(r, y, "o", ms=5, color=c, mec="white", mew=0.8, zorder=3)
    ax.text(ci[1] + 0.015, y, f"{r:.2f}", va="center", fontsize=7, color=INK)
ax.axvline(1, color=INK2, lw=0.7, ls="--")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlabel("High-/low-volatility drift ratio (95% block CI)")
ax.set_xlim(0.85, 1.78); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_title("(a) Volatility ratio before and after controls", loc="left")

ax = axes[1]
pairs["dxbin"] = pd.qcut(pairs["dx"], 10, labels=False)
centers = pairs.groupby("dxbin")["dx"].median()
for lab, mask, c in [("Low volatility ($v_t\\leq0.2$)", pairs.vp <= LOW, AQUA),
                     ("High volatility ($v_t\\geq0.8$)", pairs.vp >= HIGH, ORANGE)]:
    g = pairs[mask].groupby("dxbin")
    med = g["skl"].median(); cnt = g.size()
    keep = cnt >= 30
    x = centers.loc[med.index].values
    ax.plot(x[keep.values], med[keep].values, "-o", color=c, ms=3.5, lw=1.6, label=lab, mec="white", mew=0.5)
ax.set_xscale("log"); ax.set_yscale("log")
fmt = FuncFormatter(lambda v, _: f"{v:g}")
ax.xaxis.set_major_formatter(fmt); ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_formatter(fmt); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(0.01206, 0.0866)
ax.set_yticks([0.015, 0.02, 0.03, 0.04, 0.06]); ax.set_xticks([1, 2, 3, 4])
ax.set_xlabel("Day-to-day input change $\\|\\Delta x_t\\|$ (decile medians)")
ax.set_ylabel("Median SKL drift")
ax.grid(color=GRID, lw=0.5, which="major"); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left")
share = pairs.assign(hi=pairs.vp >= HIGH).groupby("dxbin")["hi"].mean()
ax.text(0.98, 0.04, f"High-vol share: {share.iloc[0]*100:.0f}% of lowest decile,\n{share.iloc[-1]*100:.0f}% of highest decile",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK2)
ax.set_title("(b) Drift against input change", loc="left")
save(fig, "fig2_volatility_ratio")

# ---------------------------------------------------------------- Fig. 3
fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2), gridspec_kw={"wspace": 0.28})
ax = axes[0]
sw = R["train_window_sweep"]["rows"]
xs = np.array([int(r["train_end"][:4]) - 1 for r in sw])  # last training year
ax.errorbar(xs - 0.08, [r["ratio"] for r in sw],
            yerr=np.abs(np.array([r["ci_block"] for r in sw]).T - np.array([r["ratio"] for r in sw])),
            fmt="o", color=BLUE, ms=4.5, lw=1.4, capsize=0, label="Raw ratio", mec="white", mew=0.6)
ax.plot(xs + 0.08, [r["dx_stratified_ratio"] for r in sw], "s", color=ORANGE, ms=4.2, label="Input-stratified", mec="white", mew=0.6)
ax.axhline(1, color=INK2, lw=0.7, ls="--")
ax.set_xticks(xs); ax.set_xticklabels([f"$\\leq${x}" for x in xs])
ax.set_xlabel("Last training year (test: Jan 2024 to May 2026)")
ax.set_ylabel("High-/low-volatility drift ratio")
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
LEG = ax.get_legend_handles_labels()
ax.set_title("(a) Same test window, different training windows", loc="left")
ax = axes[1]
wf = R["walk_forward"]["years"]
yy = np.array([r["year"] for r in wf]); rr = np.array([r["ratio"] for r in wf])
ci = np.array([r["ci_block"] for r in wf]).T
ax.errorbar(yy - 0.08, rr, yerr=np.abs(ci - rr), fmt="o", color=BLUE, ms=4.5, lw=1.4, capsize=0, label="Raw ratio", mec="white", mew=0.6)
ax.plot(yy + 0.08, [r["dx_stratified_ratio"] for r in wf], "s", color=ORANGE, ms=4.2, label="Input-stratified", mec="white", mew=0.6)
ax.axhline(1, color=INK2, lw=0.7, ls="--")
ax.set_xticks(yy); ax.set_xticklabels([str(y)[2:] if y != 2026 else "26*" for y in yy])
ax.set_xlabel("Test year (model retrained each year; *Jan to May)")
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) Annual walk-forward", loc="left")
ax.legend(LEG[0][::-1], LEG[1][::-1], frameon=False, loc="upper right", ncol=2)
save(fig, "fig3_temporal_robustness")

# ---------------------------------------------------------------- Fig. 4
cls = {"SPY": "US equity", "QQQ": "US equity", "IWM": "US equity", "AAPL": "US equity", "MSFT": "US equity",
       "GOOGL": "US equity", "JPM": "US equity", "XLF": "US equity", "BTC-USD": "Crypto", "ETH-USD": "Crypto",
       "EWJ": "International", "EWG": "International", "EEM": "International", "GLD": "Gold", "TLT": "Bonds"}
ccol = {"US equity": BLUE, "Crypto": ORANGE, "International": AQUA, "Gold": YELLOW, "Bonds": VIOLET}
PA = M["per_asset"]
order = sorted(PA, key=lambda t: PA[t]["ratio"])
fig, ax = plt.subplots(figsize=(COL1, 3.0))
for i, t in enumerate(order):
    c = ccol[cls[t]]
    ax.plot(PA[t]["ci_block"], [i + 0.17] * 2, color=c, lw=1.6, solid_capstyle="round")
    ax.plot(PA[t]["ratio"], i + 0.17, "o", color=c, ms=4.8, mec="white", mew=0.6, zorder=3)
    s, sc = PA[t]["dx_stratified_ratio"], PA[t]["dx_stratified_ci"]
    ax.plot(sc, [i - 0.17] * 2, color=c, lw=1.0, alpha=0.6, solid_capstyle="round")
    ax.plot(s, i - 0.17, "D", color="white", mec=c, ms=3.6, mew=1.1, zorder=3)
ax.axvline(1, color=INK2, lw=0.7, ls="--")
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.set_xlabel("High-/low-volatility drift ratio (95% block CI)")
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
h = [Line2D([], [], color=ccol[k], marker="o", lw=1.6, ms=4.5, label=k) for k in ccol]
h += [Line2D([], [], color=INK2, marker="o", lw=0, ms=4.5, label="Raw"),
      Line2D([], [], color=INK2, marker="D", mfc="white", lw=0, ms=3.8, label="Input-stratified")]
ax.legend(handles=h, frameon=False, fontsize=6.3, loc="lower right", ncol=1)
save(fig, "fig4_per_asset")

# ---------------------------------------------------------------- Fig. 5
ST = M["stabilizer"]
methods = [("Fixed EMA", ST["fixed_selected"], INK2), ("Regime-aware EMA", ST["regime_aware_selected"], GREEN)]
fig, axes = plt.subplots(1, 2, figsize=(COL1, 1.95), gridspec_kw={"wspace": 0.55, "width_ratios": [1.15, 1]})
ax = axes[0]
groups = [("Low", "quiet_reduction_pct", -1), ("Middle", "mid_change_pct", 1), ("High", "stressed_change_pct", 1)]
w = 0.36
for j, (lab, st, c) in enumerate(methods):
    vals = [(-st[k] if s < 0 else st[k]) for _, k, s in groups]
    xs = np.arange(3) + (j - 0.5) * w
    ax.bar(xs, vals, width=w - 0.04, color=c, label=lab, zorder=2)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups])
ax.set_xlabel("Volatility band"); ax.set_ylabel("Change in median drift (%)")
ax.set_ylim(-100, 8); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", fontsize=6.3, bbox_to_anchor=(0, 1.0), ncol=1)
ax = axes[1]
cats = [("All", "faith_all"), ("Low", "faith_quiet"), ("High", "faith_stressed")]
allm = [("Raw", ST["raw"], BLUE)] + methods
w = 0.26
for j, (lab, st, c) in enumerate(allm):
    xs = np.arange(3) + (j - 1) * w
    ax.bar(xs, [st[k] for _, k in cats], width=w - 0.03, color=c, label=lab, zorder=2)
ax.set_xticks(range(3)); ax.set_xticklabels([c[0] for c in cats])
ax.set_ylabel("Faithfulness ratio"); ax.set_xlabel("Days")
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.3, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
save(fig, "fig5_smoothing")

print("figures written to", FIG)
