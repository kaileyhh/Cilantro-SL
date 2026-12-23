"""
Fig. 4 and Fig. S4 (and the high-confidence pairs for Fig. S5) with the final Stage 2, following the Methods:
per fold, a random 10% of test pairs is the calibration set; nonconformity A(x, y) = 1 - P(y | x); conformal p-value
p_y(x) = (#{calib A >= A(x, y)} + 1) / (n + 1); label y is in the prediction set when p_y(x) > alpha; the confidence
score of a test pair is max_y p_y(x). Split (marginal) conformal, as in the paper; label-conditional is also reported.
Single-model reporting: everything is computed per seed and averaged over the 5 seeds.

  Fig. 4B  empirical coverage vs target 1 - alpha            Fig. 4C  mean prediction-set size vs target
  Fig. 4D  % of pairs from each SynLethDB source with confidence above each threshold (SL pairs by source;
           sampled negatives as their own group)
  Fig. S4  % of pairs per source in each confidence bucket [k, k + 0.2)
  Fig. S5  high-confidence (>= 0.9) SL pairs predicted SL, CRISPR-anchored vs computational-only, seed 0 (global; superseded)
           and, as revised (2026-10-11), annotated SL pairs whose label-conditional set at alpha = 0.01 is {SL} for >= 3 of
           the 5 models: <OUT>_high_confidence_SL_LC.csv (all test pairs with their call counts: _confident_SL_calls_LC.csv)

    python r2_conformal_final.py --setting pair   (Fig. 4 is pair holdout; --setting gene for gene holdout)

--model film (default; the final Stage 2 since 2026-10-07: FiLM-only per-seed scores merged from the run folders) writes
r2_results/conformal_final_film_<setting>_*; --model viab (viability-only, now an ablation) writes the untagged
conformal_final_<setting>_* files from the saved benchmark score tables.
"""
import argparse
import os

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
ap = argparse.ArgumentParser()
ap.add_argument("--setting", choices=["pair", "gene"], default="pair")
ap.add_argument("--model", choices=["film", "viab"], default="film")
ap.add_argument("--pairs", default=None,
                help="CSV of the pairs to calibrate and evaluate on (fold, gene 1, gene 2, SL); default: the "
                     "concatenated Stage 2 fold scores of --run-subdir, i.e. every held-out pair")
ap.add_argument("--run-subdir", default=None, help="Stage 2 run directory under paths.STAGE2_RUNS")
args = ap.parse_args()
OUT = f"{paths.ensure(paths.CONFORMAL)}/conformal_{args.setting}"
KEY = ["fold", "gene 1", "gene 2"]
ALPHAS = np.round(np.arange(0.01, 0.51, 0.01), 2)
THRESH = [0.2, 0.4, 0.6, 0.8, 0.9]

FILM_CFG = "mil_attention_k32_film_lr0.0001_sym"
SUBDIR = args.run_subdir or {"pair": "stage2_pair_holdout", "gene": "stage2_gene_holdout"}[args.setting]
if args.pairs:
    d = pd.read_csv(args.pairs)
else:  # every held-out pair of this run, from seed 0's fold score files
    d = pd.concat([pd.read_csv(f"{paths.STAGE2_RUNS}/{SUBDIR}/fold_{k}_{FILM_CFG}.csv") for k in range(5)])
    d = d[KEY + ["SL"]].reset_index(drop=True)
if args.model == "film":
    SEEDS = [f"CILANTRO-SL FiLM seed {s}" for s in range(5)]
    for s, col in enumerate(SEEDS):
        f = pd.concat([pd.read_csv(f"{paths.STAGE2_RUNS}/{SUBDIR}/fold_{k}_{FILM_CFG}{'' if s == 0 else f'_seed{s}'}.csv")
                       for k in range(5)])
        d = d.merge(f[KEY + ["score"]].rename(columns={"score": col}), on=KEY, how="left")
    assert not d[SEEDS].isna().any().any(), "pairs without a Stage 2 score in every seed"
else:
    SEEDS = [c for c in d.columns if c.startswith("CILANTRO-SL (pooled, final) seed")]

# SynLethDB evidence per SL pair; groups as in the Fig. S4 caption
sl = pd.read_csv(paths.SYNLETHDB_SL)
sl["pair"] = [frozenset(p) for p in zip(sl["n1.name"], sl["n2.name"])]
src = sl.groupby("pair")["r.source"].apply(lambda x: set(";".join(x).split(";")))
OTHER_EXP = {"GenomeRNAi", "RNAi Screen", "Drug Screen", "High Throughput", "Low Throughput", "Decipher", "Synlethality"}
d["pair"] = [frozenset(p) for p in zip(d["gene 1"], d["gene 2"])]
d["sources"] = d["pair"].map(src)


def group(row):
    if row["SL"] == 0:
        return "sampled negative"
    s = row["sources"] if isinstance(row["sources"], set) else set()
    if "CRISPR/CRISPRi" in s:
        return "CRISPR"
    if s & OTHER_EXP:
        return "other experimental"
    return "indirect/weak (text mining, computational)"


d["group"] = d.apply(group, axis=1)


def conformal(p, y, calib, label_conditional=False):
    """p-values for both labels on the non-calibration pairs."""
    A_cal = np.where(y[calib] == 1, 1 - p[calib], p[calib])
    out = {}
    for lab in (0, 1):
        a = 1 - p[~calib] if lab == 1 else p[~calib]
        ref = A_cal[y[calib] == lab] if label_conditional else A_cal
        ref = np.sort(ref)
        out[lab] = (len(ref) - np.searchsorted(ref, a, side="left") + 1) / (len(ref) + 1)
    return out


ALPHA_CALLS = [0.10, 0.05, 0.01]
ALPHA_CALL = 0.01  # high-confidence SL pairs: {SL} at alpha = 0.01 (non-SL pairs called SL <= 1%)
cov_rows, src_rows, hc, calls = [], [], None, []
for s_i, col in enumerate(SEEDS):
    parts = []
    for k, g in d.groupby("fold"):
        rng = np.random.default_rng(1000 + int(k))  # same calibration split for every seed
        calib = rng.random(len(g)) < 0.10
        p, y = g[col].to_numpy(), g["SL"].to_numpy().astype(int)
        for lc in (False, True):
            pv = conformal(p, y, calib, lc)
            for a in ALPHAS:
                in1, in0 = pv[1] > a, pv[0] > a
                covered = np.where(y[~calib] == 1, in1, in0)
                size = in1.astype(int) + in0.astype(int)
                cov_rows.append({"seed": s_i, "fold": k, "label_conditional": lc, "target": 1 - a,
                                 "coverage": covered.mean(), "SL coverage": covered[y[~calib] == 1].mean(),
                                 "mean set size": size.mean(), "singleton": (size == 1).mean(), "empty": (size == 0).mean()})
            if not lc:
                t = g.loc[~calib, KEY + ["SL", "group", "sources"]].copy()
                t["confidence"] = np.maximum(pv[0], pv[1])
                t["predicted SL"] = pv[1] > pv[0]
            else:  # label-conditional (Mondrian) confidence
                t["confidence LC"] = np.maximum(pv[0], pv[1])
                t["predicted SL LC"] = pv[1] > pv[0]
                t["p SL LC"], t["p non-SL LC"] = pv[1], pv[0]
                parts.append(t)
    conf = pd.concat(parts)
    for grp, t in conf.groupby("group"):
        r = {"seed": s_i, "group": grp, "n": len(t)}
        for th in THRESH:
            r[f">= {th}"] = (t["confidence"] >= th).mean()
        for th in [0.8, 0.9]:  # confident SL calls: predicted SL with confidence >= th
            r[f"SL call >= {th}"] = (t["predicted SL"] & (t["confidence"] >= th)).mean()
        r["predicted SL"] = t["predicted SL"].mean()
        for th in [0.8, 0.9]:
            r[f"LC: >= {th}"] = (t["confidence LC"] >= th).mean()
            r[f"LC: SL call >= {th}"] = (t["predicted SL LC"] & (t["confidence LC"] >= th)).mean()
        for lo in [0.0, 0.2, 0.4, 0.6, 0.8]:
            hi = lo + 0.2
            r[f"[{lo:.1f}, {hi:.1f})"] = ((t["confidence"] >= lo) & ((t["confidence"] < hi) if hi < 1 else True)).mean()
        src_rows.append(r)
    if s_i == 0:
        hc = conf[(conf["SL"] == 1) & conf["predicted SL"] & (conf["confidence"] >= 0.9)].copy()
    # confident SL calls (Methods): label-conditional prediction set {SL} at ALPHA_CALL, i.e. p_nonSL <= alpha < p_SL
    c = conf[KEY + ["SL", "group", "sources", "p SL LC", "p non-SL LC"]].copy()
    for a in ALPHA_CALLS:
        c[f"called a{a:g}"] = (c["p non-SL LC"] <= a) & (c["p SL LC"] > a)
    calls.append(c.assign(seed=s_i))

cov = pd.DataFrame(cov_rows).groupby(["label_conditional", "target"], as_index=False).mean(numeric_only=True)
cov.drop(columns=["seed", "fold"]).to_csv(f"{OUT}_coverage.csv", index=False)
srcs = pd.DataFrame(src_rows).groupby("group").mean(numeric_only=True).drop(columns="seed")
srcs.to_csv(f"{OUT}_by_source.csv")
hc["CRISPR-anchored"] = hc["sources"].map(lambda s: isinstance(s, set) and "CRISPR/CRISPRi" in s)
hc["computational-only"] = hc["sources"].map(lambda s: isinstance(s, set) and "Computational Prediction" in s
                                              and "CRISPR/CRISPRi" not in s)
hc.drop(columns=["sources"]).to_csv(f"{OUT}_high_confidence_SL_seed0.csv", index=False)

# per test pair: how many of the 5 models call it {SL}; high-confidence SL pairs = annotated SL pairs called by >= 3
calls = pd.concat(calls)
cs = calls.groupby(KEY, as_index=False).agg(SL=("SL", "first"), group=("group", "first"), sources=("sources", "first"),
                                            **{f"n_models_called a{a:g}": (f"called a{a:g}", "sum") for a in ALPHA_CALLS},
                                            mean_p_SL=("p SL LC", "mean"),
                                            mean_p_nonSL=("p non-SL LC", "mean"))
cs["CRISPR-anchored"] = cs["sources"].map(lambda s: isinstance(s, set) and "CRISPR/CRISPRi" in s)
cs["computational-only"] = cs["sources"].map(lambda s: isinstance(s, set) and "Computational Prediction" in s
                                              and "CRISPR/CRISPRi" not in s)
cs = cs.drop(columns=["sources"])
cs.to_csv(f"{OUT}_confident_SL_calls_LC.csv", index=False)
NC = f"n_models_called a{ALPHA_CALL:g}"
for a in ALPHA_CALLS:
    m = cs[f"n_models_called a{a:g}"] >= 3
    print(f"  alpha {a:g}: called {int(m.sum())}, precision {cs['SL'][m].mean():.3f}, non-SL called "
          f"{m[cs['SL'] == 0].mean():.3f}, SL called {m[cs['SL'] == 1].mean():.3f}")
hcl = cs[(cs["SL"] == 1) & (cs[NC] >= 3)]
hcl.to_csv(f"{OUT}_high_confidence_SL_LC.csv", index=False)
print(f"label-conditional {{SL}} calls at alpha = {ALPHA_CALL} (>= 3 of {len(SEEDS)} models): "
      f"{len(hcl)} annotated SL pairs, {int(((cs['SL'] == 0) & (cs[NC] >= 3)).sum())} non-SL pairs; "
      f"of the SL pairs, CRISPR-anchored {int(hcl['CRISPR-anchored'].sum())}, computational-only "
      f"{int(hcl['computational-only'].sum())}")

pd.set_option("display.width", 220)
show = cov[(~cov["label_conditional"]) & cov["target"].isin([0.8, 0.9, 0.95, 0.98, 0.99])]
print(f"{args.setting} holdout, split conformal (mean of {len(SEEDS)} single models):")
print(show.drop(columns=["label_conditional", "seed", "fold"]).round(3).to_string(index=False))
print("\nconfidence by SynLethDB source (fraction of pairs):")
print(srcs.round(3).to_string())
print(f"\nhigh-confidence SL pairs (seed 0, confidence >= 0.9, predicted SL): {len(hc)}; "
      f"CRISPR-anchored {int(hc['CRISPR-anchored'].sum())}, computational-only {int(hc['computational-only'].sum())}")
