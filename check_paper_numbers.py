#!/usr/bin/env python3
"""Check every result quoted in the paper against the results files.

Each entry gives the place in the paper, the words around the number(s), the
number(s) as printed, and the same number(s) recomputed from results.json. The
script prints one line per entry and exits with status 1 if anything differs.

  python check_paper_numbers.py                    compare printed and computed numbers
  python check_paper_numbers.py --pdf paper.pdf    also confirm the wording is in the PDF
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results", type=Path, default=ROOT / "results", help="folder with assets15/ and assets10/")
ap.add_argument("--pdf", type=Path, help="the paper; needs PyMuPDF")
args = ap.parse_args()

A15 = json.loads((args.results / "assets15" / "results.json").read_text(encoding="utf-8"))
A10 = json.loads((args.results / "assets10" / "results.json").read_text(encoding="utf-8"))
pairs = pd.read_csv(args.results / "assets15" / "pairs_main.csv.gz")
M, M10 = A15["main"], A10["main"]


# ---------------------------------------------------------------- formatting
def f(x, d=2):
    return f"{x:.{d}f}"


def pc(x, d=0):
    return f"{100 * x:.{d}f}%"


def ci(c, d=2):
    return f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def rc(ratio, interval):
    return f"{ratio:.2f} {ci(interval)}"


def span(values, d=2):
    return f"{min(values):.{d}f}-{max(values):.{d}f}"


def p_(p):
    return f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def names(tickers):
    return " and ".join(sorted(tickers))


# ---------------------------------------------------------------- shortcuts
BL, DR, IC, RG, ST = M["baselines"], M["drift"], M["input_change"], M["regression"], M["stabilizer"]
RA, FX, RAW = ST["regime_aware_selected"], ST["fixed_selected"], ST["raw"]
AL, ERR, DEP, PA = M["alerts"], M["drift_vs_error"]["raw_skl"], M["dependence"], M["per_asset"]
OOT, WF, SW = A15["oot_strict"], A15["walk_forward"], A15["train_window_sweep"]["rows"]
SHUF, LSTM, SEEDS = A15["label_shuffle"], A15["lstm"], A15["seeds"]
QN = [q["ratio"] for q in IC["within_dx_quintiles"]]
hi_share = (pairs.vp >= 0.8).groupby(pd.qcut(pairs.dx, 10, labels=False)).mean()
quarters = {q["quarter"] for q in WF["quarters"]}
all_quarters = {f"{y}Q{q}" for y in range(2018, 2027) for q in range(1, 5)} - {"2026Q3", "2026Q4"}


def lstm(res, method, key):
    return span([r[method][key] for r in res["lstm"]])


def shuffled(res, key):
    return span([r[key] for r in res["label_shuffle"]])


def two(fn):
    """One Table II row: fifteen assets, then ten assets."""
    return f"{fn(A15)} {fn(A10)}"


def fe(res, model):
    v = res["main"]["regression"][model]["vp"]
    return f"{v['coef']:.2f} ({p_(v['p_wild_cluster'])})"


# ---------------------------------------------------------------- the checks
# (place, wording with {} where the number goes, printed, computed)
CHECKS = [
    ("Abstract", "median drift is {} times higher", "1.29", f(DR["skl"]["ratio"])),
    ("Abstract", "block-bootstrap CI {})", "[1.20, 1.38]", ci(DR["skl"]["ci_block"])),
    ("Abstract", "inputs also move {} more", "63%", pc(IC["dx_ratio_top_low"] - 1)),
    ("Abstract", "the ratio falls to {}", "1.05 [0.97, 1.10]", rc(IC["dx_stratified_ratio"], IC["dx_stratified_ci"])),
    ("Abstract", "(wild cluster bootstrap {})", "p = 0.61", p_(RG["vol_plus_dx"]["vp"]["p_wild_cluster"])),
    ("Abstract", "raw ratio varies from {} with the training window", "1.07 to 1.46",
     span([r["ratio"] for r in SW]).replace("-", " to ")),
    ("Abstract", "removes {} of low-volatility drift", "89%", f"{RA['quiet_reduction_pct']:.0f}%"),
    ("Abstract", "high-volatility drift by only {}", "1.1%", f"{-RA['stressed_change_pct']:.1f}%"),

    ("III-D", "isotonic calibration maps {} of pairs", "24%", pc(M["matched_calibrated"]["frac_exact_zero"])),
    ("III-E", "({} mean lag-one autocorrelation", "0.19", f(DEP["skl_lag1_autocorr_mean"])),
    ("III-E", "autocorrelation; {} for", "0.96", f(DEP["vp_lag1_autocorr_mean"])),
    ("III-E", "mean correlation of {} across assets", "0.13", f(DEP["mean_cross_asset_corr_log_skl"])),
    ("III-E", "asset-by-month blocks ({} blocks", "400", str(DEP["n_month_blocks"])),
    ("III-E", "for all assets together ({} blocks)", "28", str(M["calendar_month_ci"]["n_blocks"])),
    ("III-E", "are computed over {} tests", "27", str(len(A15["bh_fdr"]))),

    ("IV-A", "XGBoost has an AUC of {}", "0.689", f(M["forecast"]["auc"], 3)),
    ("IV-A", "a Brier score of {}", "0.219", f(M["forecast"]["brier"], 3)),
    ("IV-A", "which is {} better", "10.2%", pc(BL["xgb_brier_skill_vs_base_rate"], 1)),
    ("IV-A", "does as well (AUC {};", "0.691", f(BL["har_logit"]["auc"], 3)),
    ("IV-A", "for the AUC difference {})", "[-0.015, 0.010]", ci(BL["auc_diff_xgb_minus_har_ci"], 3)),
    ("IV-A", "realized volatility alone gives AUC {}", "0.668", f(BL["persistence_realized_vol_20"]["auc"], 3)),
    ("Table I", "15 assets, {} test days", "8,514", f"{A15['data']['n_test']:,}"),
    ("Table I", "Training base rate 0.500 {}", "0.244", f(BL["base_rate"]["brier"], 3)),
    ("Table I", "Persistence (20-day volatility) {}", "0.668", f(BL["persistence_realized_vol_20"]["auc"], 3)),
    ("Table I", "HAR-type logistic regression {}", "0.691 0.218 10.6%",
     f"{BL['har_logit']['auc']:.3f} {BL['har_logit']['brier']:.3f} {pc(BL['har_brier_skill_vs_base_rate'], 1)}"),
    ("Table I", "XGBoost, calibrated (primary) {}", "0.689 0.219 10.2%",
     f"{M['forecast']['auc']:.3f} {M['forecast']['brier']:.3f} {pc(BL['xgb_brier_skill_vs_base_rate'], 1)}"),
    ("Table I", "LSTM (mean of 3 seeds) {}", "0.676", f(sum(r["auc"] for r in LSTM) / len(LSTM), 3)),

    ("Table II", "SKL, feature level {}", "1.29 [1.20, 1.38] 1.61 [1.43, 1.80]",
     two(lambda r: rc(r["main"]["drift"]["skl"]["ratio"], r["main"]["drift"]["skl"]["ci_block"]))),
    ("Table II", "SKL, 750 cells {}", "1.03 [1.00, 1.08] 1.19 [1.13, 1.27]",
     two(lambda r: rc(r["main"]["drift"]["skl_cell"]["ratio"], r["main"]["drift"]["skl_cell"]["ci_block"]))),
    ("Table II", "Forecast-matched {}", "1.43 [1.20, 1.61] 1.58 [1.34, 1.81]",
     two(lambda r: rc(r["main"]["matched_margin"]["ratio"], r["main"]["matched_margin"]["ci_block"]))),
    ("Table II", "Input-stratified {}", "1.05 [0.97, 1.10] 1.25 [1.15, 1.36]",
     two(lambda r: rc(r["main"]["input_change"]["dx_stratified_ratio"], r["main"]["input_change"]["dx_stratified_ci"]))),
    ("Table II", "Input-adjusted {}", "1.00 [0.93, 1.07] 1.26 [1.14, 1.37]",
     two(lambda r: rc(r["main"]["input_adjusted"]["ratio"], r["main"]["input_adjusted"]["ci_block"]))),
    ("Table II", "coefficient {}", "0.31 (p = 0.001) 0.52 (p = 0.001)", two(lambda r: fe(r, "vol_only"))),
    ("Table II", "coef., + log \u2206xt {}", "-0.03 (p = 0.61) 0.19 (p = 0.02)", two(lambda r: fe(r, "vol_plus_dx"))),
    ("Table II", "Label-shuffled, raw {}", "1.11-1.29 1.23-1.33", two(lambda r: shuffled(r, "skl_ratio"))),
    ("Table II", "Label-shuffled, input-strat. {}", "1.07-1.27 1.20-1.30", two(lambda r: shuffled(r, "dx_stratified_ratio"))),
    ("Table II", "LSTM grad\u00d7input, raw {}", "1.17-1.94 1.22-1.69", two(lambda r: lstm(r, "grad_x_input", "skl_ratio"))),
    ("Table II", "LSTM grad\u00d7input, input-strat. {}", "0.65-1.29 0.72-1.11",
     two(lambda r: lstm(r, "grad_x_input", "dx_stratified_ratio"))),

    ("IV-B", "Median drift is {} on high-volatility days", "0.0281", f(DR["skl"]["median_top"], 4)),
    ("IV-B", "and {} on low-volatility days", "0.0218", f(DR["skl"]["median_low"], 4)),
    ("IV-B", "a ratio of {}", "1.29 (95% block CI [1.20, 1.38]; asset-cluster CI [1.13, 1.44])",
     f"{DR['skl']['ratio']:.2f} (95% block CI {ci(DR['skl']['ci_block'])}; asset-cluster CI {ci(DR['skl']['ci_asset_cluster'])})"),
    ("IV-B", "{}", "JS gives 1.28, Hellinger 1.13 and TV 1.10",
     f"JS gives {DR['js']['ratio']:.2f}, Hellinger {DR['hellinger']['ratio']:.2f} and TV {DR['tv']['ratio']:.2f}"),
    ("IV-B", "forecast change, the ratio is {}", "1.43 [1.20, 1.61]",
     rc(M["matched_margin"]["ratio"], M["matched_margin"]["ci_block"])),
    ("IV-B", "Across five training seeds the ratio ranges from {}", "1.24 to 1.43",
     span([s["skl_ratio"] for s in SEEDS]).replace("-", " to ")),
    ("IV-B", "750-cell representation the ratio is only {}", "1.03 [1.00, 1.08]",
     rc(DR["skl_cell"]["ratio"], DR["skl_cell"]["ci_block"])),

    ("IV-C", "the latest input row moves {} more", "63%", pc(IC["dx_ratio_top_low"] - 1)),
    ("IV-C", "(Spearman \u03c1 = {})", "0.48", f(IC["spearman_skl_dx"])),
    ("IV-C", "High-volatility days are {} of the lowest decile", "12%", pc(hi_share.iloc[0])),
    ("IV-C", "of the lowest decile and {} of the highest", "56%", pc(hi_share.iloc[-1])),
    ("IV-C", "quintiles the volatility ratio is {}", "1.17, 1.13, 1.09, 0.97 and 0.77",
     ", ".join(f(x) for x in QN[:4]) + " and " + f(QN[4])),
    ("IV-C", "the input-stratified ratio is {}", "1.05 [0.97, 1.10]", rc(IC["dx_stratified_ratio"], IC["dx_stratified_ci"])),
    ("IV-C", "coefficient on vt is {}", "0.31 (wild bootstrap p = 0.001)",
     f"{RG['vol_only']['vp']['coef']:.2f} (wild bootstrap {p_(RG['vol_only']['vp']['p_wild_cluster'])})"),
    ("IV-C", "without the input control and {} with it", "-0.03 (p = 0.61)", fe(A15, "vol_plus_dx")),
    ("IV-C", "with respect to \u2206xt is {}", "0.58", f(RG["vol_plus_dx"]["log_dx"]["coef"])),
    ("IV-C", "forecast change leaves this unchanged ({})", "-0.05, p = 0.39",
     f"{RG['vol_plus_dx_dmargin']['vp']['coef']:.2f}, {p_(RG['vol_plus_dx_dmargin']['vp']['p_asset_tG1'])}"),
    ("IV-C", "input-adjusted drift has a volatility ratio of {}", "1.00 [0.93, 1.07]",
     rc(M["input_adjusted"]["ratio"], M["input_adjusted"]["ci_block"])),
    ("IV-C", "input-stratified and input-adjusted ratios: {}", "[1.20, 1.38], [0.97, 1.10] and [0.92, 1.08]",
     "{}, {} and {}".format(*(ci(M["calendar_month_ci"][k]) for k in ("skl", "dx_stratified", "input_adjusted")))),
    ("IV-C", "Across seeds the input-stratified ratio stays between {}", "1.00 and 1.10",
     span([s["dx_stratified_ratio"] for s in SEEDS]).replace("-", " and ")),

    ("IV-D", "permuted labels has AUC {}", "0.50-0.51", span([s["auc"] for s in SHUF])),
    ("IV-D", "a raw ratio of {}", "1.11-1.29", shuffled(A15, "skl_ratio")),
    ("IV-D", "does not remove the ratio ({})", "1.07-1.27", shuffled(A15, "dx_stratified_ratio")),
    ("IV-D", "For the LSTM (test AUC {}", "0.673-0.681", span([r["auc"] for r in LSTM], 3)),
    ("IV-D", "({} for gradient\u00d7input", "1.17-1.94", lstm(A15, "grad_x_input", "skl_ratio")),
    ("IV-D", "and {} for integrated gradients)", "1.05-1.57", lstm(A15, "integrated_gradients", "skl_ratio")),
    ("IV-D", "varies widely across seeds ({})", "0.65-1.29 and 0.71-1.08",
     lstm(A15, "grad_x_input", "dx_stratified_ratio") + " and " + lstm(A15, "integrated_gradients", "dx_stratified_ratio")),

    ("IV-E", "On that split the ratio is {}", "0.99 [0.95, 1.04]", rc(OOT["ratio"], OOT["ci_block"])),
    ("IV-E", "By test year it is {}", "2022 0.98, 2023 0.85, 2024 1.11, 2025 1.08 and 2026 0.95",
     ", ".join(f"{y} {OOT['by_year'][y]['ratio']:.2f}" for y in ("2022", "2023", "2024", "2025"))
     + f" and 2026 {OOT['by_year']['2026']['ratio']:.2f}"),
    ("IV-E", "In 2023 only {} of test days", "7%", pc(OOT["by_year"]["2023"]["share_top"])),
    ("IV-E", "stays above one but varies from {}", "1.07 to 1.46", span([r["ratio"] for r in SW]).replace("-", " to ")),
    ("IV-E", "the input-stratified ratio stays between {}", "0.95 and 1.19",
     span([r["dx_stratified_ratio"] for r in SW]).replace("-", " and ")),
    ("IV-E", "Pooled across years the raw ratio is {}", "1.16 [1.12, 1.21]", rc(WF["pooled"]["ratio"], WF["pooled"]["ci_block"])),
    ("IV-E", "and the input-stratified ratio {}, and", "0.95", f(WF["pooled_dx_stratified"])),
    ("IV-E", "{} test quarters are above one", "27 of 32", f"{WF['n_quarters_above_1']} of {WF['n_quarters']}"),
    ("IV-E", "({}, with fewer than five high-volatility days", "2023Q3 and 2025Q3", names(all_quarters - quarters)),
    ("IV-E", "single test years still range from {}", "0.77 to 1.27",
     span([y["dx_stratified_ratio"] for y in WF["years"]]).replace("-", " to ")),

    ("IV-F", "raw ratio is above one for {} assets", "13 of the 15",
     f"{sum(v['ratio'] > 1 for v in PA.values())} of the {len(PA)}"),
    ("IV-F", "a CI that excludes one for {} of them", "8", str(sum(v["ci_block"][0] > 1 for v in PA.values()))),
    ("IV-F", "and below one for {}", "EWJ and GLD", names(t for t, v in PA.items() if v["ratio"] < 1)),
    ("IV-F", "After input stratification only {} has an interval entirely above one", "BTC-USD",
     names(t for t, v in PA.items() if v["dx_stratified_ci"][0] > 1)),
    ("IV-F", "and {} have intervals entirely below it", "EWJ and GLD",
     names(t for t, v in PA.items() if v["dx_stratified_ci"][1] < 1)),
    ("IV-F", "gives a larger raw ratio ({})", "1.61 [1.43, 1.80]",
     rc(M10["drift"]["skl"]["ratio"], M10["drift"]["skl"]["ci_block"])),
    ("IV-F", "a residual after input stratification ({};", "1.25 [1.15, 1.36]",
     rc(M10["input_change"]["dx_stratified_ratio"], M10["input_change"]["dx_stratified_ci"])),
    ("IV-F", "coefficient with input control {})", "0.19, p = 0.02",
     f"{M10['regression']['vol_plus_dx']['vp']['coef']:.2f}, {p_(M10['regression']['vol_plus_dx']['vp']['p_wild_cluster'])}"),

    ("IV-G", "\u03b3max = {}. For the fixed EMA", "0.99", f(ST["gamma_ra_selected"])),
    ("IV-G", "failed the constraint and {} was picked", "0.90", f(ST["gamma_fixed_selected"])),
    ("IV-G", "candidates (validation {}", "9.00-9.43", span([g["val_faith_quiet"] for g in ST["validation_grid"]["ra"]])),
    ("IV-G", "against {} for raw attributions)", "9.37", f(ST["val_faith_quiet_raw"])),
    ("IV-G", "regime-aware EMA reduces low-volatility drift by {}", "89%", f"{RA['quiet_reduction_pct']:.0f}%"),
    ("IV-G", "changes high-volatility drift by {}", "-1.1%", f"{RA['stressed_change_pct']:.1f}%"),
    ("IV-G", "at 0.5 the reduction is {}", "46%", f"{ST['test_grid_regime_aware']['0.5']['quiet_reduction_pct']:.0f}%"),
    ("IV-G", "The fixed EMA reduces drift by {}", "92% and 91%",
     f"{FX['quiet_reduction_pct']:.0f}% and {-FX['stressed_change_pct']:.0f}%"),
    ("IV-G", "similarity to the raw attributions is {}", "0.83", f(RA["cos_to_raw_quiet"])),
    ("IV-G", "overlap {}. Faithfulness is a weak check", "0.78", f(RA["top5_overlap_quiet"])),
    ("IV-G", "still scores {} on low-volatility days", "9.8", f(M["faithfulness_yesterday_attr_quiet"], 1)),
    ("IV-G", "on low-volatility days, {} below the current one", "4%",
     pc(1 - M["faithfulness_yesterday_attr_quiet"] / RAW["faith_quiet"])),
    ("IV-G", "raises the high/low drift ratio to {}", "11.2", f(RA["ratio_after"], 1)),
    ("Table III", "Raw - 0% 0% {} 1.00", "11.20 10.22", f"{RAW['faith_all']:.2f} {RAW['faith_quiet']:.2f}"),
    ("Table III", "Fixed EMA {}", "0.90 -91.8% -90.5% 10.51 10.07 0.79",
     f"{ST['gamma_fixed_selected']:.2f} {-FX['quiet_reduction_pct']:.1f}% {FX['stressed_change_pct']:.1f}% "
     f"{FX['faith_all']:.2f} {FX['faith_quiet']:.2f} {FX['cos_to_raw_quiet']:.2f}"),
    ("Table III", "Regime-aware {}", "0.99 -88.6% -1.1% 11.14 10.10 0.83",
     f"{ST['gamma_ra_selected']:.2f} {-RA['quiet_reduction_pct']:.1f}% {RA['stressed_change_pct']:.1f}% "
     f"{RA['faith_all']:.2f} {RA['faith_quiet']:.2f} {RA['cos_to_raw_quiet']:.2f}"),

    ("V", "raw SKL alerts fire on {} of low-volatility", "2.8%", pc(AL["raw_skl"]["quiet"], 1)),
    ("V", "of low-volatility and {} of high-volatility test days", "7.2%", pc(AL["raw_skl"]["stressed"], 1)),
    ("V", "input-adjusted drift the rates are {}", "5.3% and 5.8%",
     f"{pc(AL['input_adjusted']['quiet'], 1)} and {pc(AL['input_adjusted']['stressed'], 1)}"),
    ("V", "had a Brier score of {}", "0.243, against 0.187",
     f"{ERR['quiet_brier_top_decile']:.3f}, against {ERR['quiet_brier_rest']:.3f}"),
    ("V", "the gap is small ({})", "0.222 against 0.219",
     f"{ERR['stressed_brier_top_decile']:.3f} against {ERR['stressed_brier_rest']:.3f}"),
    ("VI", "moved about {} more in volatile", "29%", pc(DR["skl"]["ratio"] - 1)),
]

# statements in words that the results must support
STATEMENTS = [
    ("III-A", "without the purge the test AUC changes by less than 0.001",
     abs(A15["no_purge"]["auc"] - M["forecast"]["auc"]) < 0.001),
    ("IV-B", "q-values of the pooled SKL, JS, Hellinger and TV tests are below 1e-13",
     max(A15["bh_fdr"][k]["q"] for k in ("main_skl", "main_js", "main_hellinger", "main_tv")) < 1e-13),
    ("IV-E", "the raw ratio stays above one for every training window", all(r["ratio"] > 1 for r in SW)),
    ("IV-G", "every regime-aware candidate met the faithfulness constraint",
     all(g["feasible"] for g in ST["validation_grid"]["ra"])),
    ("IV-G", "for the fixed EMA, 0.95 and 0.99 failed the constraint",
     [g["gamma"] for g in ST["validation_grid"]["fixed"] if not g["feasible"]] == [0.95, 0.99]),
    ("IV-G", "the high-volatility change stays near -1% for every value",
     all(-1.2 < g["stressed_change_pct"] < -0.7 for g in ST["test_grid_regime_aware"].values())),
]


# ---------------------------------------------------------------- run
def squash(s):
    """Compare text without regard to case, spacing, line breaks or dash style."""
    s = unicodedata.normalize("NFKC", s).replace("\u2206", "\u0394")
    return re.sub(r"\s+", "", re.sub("[\u2010-\u2015\u2212]", "-", s)).casefold()


paper = None
if args.pdf:
    import pymupdf
    raw = "\n".join(page.get_text() for page in pymupdf.open(args.pdf))
    paper = squash(re.sub(r"(\w)-\n(\w)", r"\1\2", raw)), squash(raw)

failures = 0
for where, wording, printed, computed in CHECKS:
    problem = "" if printed == computed else f"   results give {computed}"
    if paper and not any(squash(wording.format(printed)) in text for text in paper):
        problem += "   wording not found in the PDF"
    failures += bool(problem)
    print(f"{'FAIL' if problem else 'ok':5s}{where:10s}{wording.format(printed)}{problem}")
for where, text, ok in STATEMENTS:
    failures += not ok
    print(f"{'ok' if ok else 'FAIL':5s}{where:10s}{text}")
print(f"\n{len(CHECKS)} quoted results and {len(STATEMENTS)} statements checked, {failures} failed")
sys.exit(bool(failures))
