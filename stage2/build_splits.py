"""
Stage 2 split files for the corrected Geneformer table (Option B, build_stage1_b95.py), keeping the CURRENT benchmark:
the same pairs, labels and fold assignment (test / train role per fold) as the existing split, with rows rebuilt from
the new coverage, i.e. one (cell line, pair) row for every line in which BOTH genes have an Option B Stage 1 row.
Pairs with no such line are dropped and counted. Only the columns perpair_mil.py --stage1-table reads are written
(patient, gene 1, gene 2, gene 1 ensembl, gene 2 ensembl, SL); features come from the Stage 1 table.

    python build_b95_splits.py --src r2_5x_cv3          -> splits/r2_b95_5x_cv3/fold{i}.pkl        (gene holdout)
    (--fold k builds one fold, for one job per fold)
    python build_b95_splits.py --src r2_5x_cv1_pairs    -> splits/r2_b95_5x_cv1_pairs/fold{i}.pkl  (pair holdout)
    python build_b95_splits.py --src r2_slkball_joint_cv3 --keep-rows   SLKB per-line labels: keep each existing
        (pair, line) row (its own line's label), drop it if either gene lacks an Option B row in that line
"""
import argparse
import gc
import json
import os
import pickle

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
SP = paths.SPLITS
COLS = ["gene 1", "gene 2", "gene 1 ensembl", "gene 2 ensembl", "SL"]
parser = argparse.ArgumentParser()
parser.add_argument("--src", required=True, help="existing fold directory under paths.SPLITS (build_folds.py)")
parser.add_argument("--out-dir", default=None, help="where to write the rebuilt folds (default: <src>_stage1_coverage)")
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--keep-rows", action="store_true")
parser.add_argument("--fold", type=int, default=None, help="build only this fold (parallel jobs); info -> build_info_f<k>.json")
args = parser.parse_args()
out_dir = args.out_dir or f"{SP}/{os.path.basename(args.src.rstrip('/'))}_stage1_coverage"
os.makedirs(out_dir, exist_ok=True)

keys = pd.read_csv(f"{paths.STAGE1_DATA}/keys.csv")
lines_of = keys.groupby("gene").patient.apply(lambda s: np.array(sorted(s))).to_dict()
KEYSET = set(keys.patient + "|" + keys.gene)


def expand(pairs):
    """pairs: one row per pair (COLS) -> one row per (line where both genes have a Stage 1 row, pair)."""
    out, lost = [], 0
    for r in pairs.itertuples(index=False):
        a, b = lines_of.get(r[2]), lines_of.get(r[3])
        common = np.intersect1d(a, b, assume_unique=True) if a is not None and b is not None else []
        if len(common) == 0:
            lost += 1
            continue
        out.append(pd.DataFrame({"patient": common, "gene 1": r[0], "gene 2": r[1], "gene 1 ensembl": r[2],
                                 "gene 2 ensembl": r[3], "SL": r[4]}))
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["patient"] + COLS)), lost


info = {}
for k in (range(args.folds) if args.fold is None else [args.fold]):
    with open(f"{SP}/{args.src}/fold{k}.pkl", "rb") as f:
        test, train = pickle.load(f)
    rec = {}
    parts = []
    for name, df in [("test", test), ("train", train)]:
        p = df[COLS].drop_duplicates(["gene 1", "gene 2"]).reset_index(drop=True)
        old_rows = len(df)
        if args.keep_rows:
            ok = (df["patient"].astype(str) + "|" + df["gene 1 ensembl"]).isin(KEYSET) & \
                 (df["patient"].astype(str) + "|" + df["gene 2 ensembl"]).isin(KEYSET)
            new = df.loc[ok, ["patient"] + COLS].reset_index(drop=True)
            lost = int(len(p) - new.drop_duplicates(["gene 1", "gene 2"]).shape[0])
        else:
            new, lost = expand(p)
        rec[name] = {"pairs": len(p), "pairs_lost": lost, "rows_old": old_rows, "rows_new": len(new),
                     "median_lines_old": float(df.groupby(["gene 1", "gene 2"]).size().median()),
                     "median_lines_new": float(new.groupby(["gene 1", "gene 2"]).size().median()) if len(new) else 0}
        parts.append(new)
    del test, train
    gc.collect()
    with open(f"{out_dir}/fold{k}.pkl", "wb") as f:
        pickle.dump(tuple(parts), f)
    info[k] = rec
    print(k, json.dumps(rec), flush=True)
json.dump(info, open(f"{out_dir}/build_info{'' if args.fold is None else f'_f{args.fold}'}.json", "w"), indent=1)
