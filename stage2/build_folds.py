"""
Build CILANTRO-SL Stage 2 data and gene-holdout folds for a new pair list (e.g. the
degree-matched random-negative benchmark from build_random_negatives.py), with the same
protocol as the NSM_Exp benchmark:

  rows   one (cell line, pair) row wherever both genes have a Stage 1 viability embedding in
         that cell line (both in its top-2048 Geneformer tokens); features are the two genes'
         32-d embeddings concatenated (gene 1 then gene 2), as in via_film.create_SL_embs
  folds  nn_helpers.split.test_train_split: genes assigned greedily to 5 folds by row-level
         degree; test = both genes in the fold, train = both genes outside, spanning pairs dropped

Stage 1 is not retrained: embeddings come from the same file as the 5x NSM_Exp models.
Writes DIR/fold{i}.pkl = (test, train) DataFrames in the format r2_train_cv.py and
r2_export_predictions.py read.

    python stage2/build_folds.py --pairs <pair list>.pkl --out-dir $CILANTRO_SL_RESULTS/splits/gene_holdout_5x
"""
import argparse
import ast
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from nn_helpers.split import compute_degree, get_min_fold

parser = argparse.ArgumentParser()
parser.add_argument("--pairs", required=True,
                    help="{(gene1, gene2): bool} pair list, or {(gene1, gene2, patient): bool} for labels "
                         "measured in one cell line (e.g. SLKB screens), which give only that cell line's row")
parser.add_argument("--out-dir", required=True)
parser.add_argument("--layers", default=None,
                    help="per-(line, gene) viability embeddings, as an HDF table keyed by (line, gene). Their "
                         "coverage sets which rows a fold has, and the 64 embedded columns they add to each split "
                         "are read only by perpair_mil.py --features viability. Omit to take the coverage from "
                         "--stage1-keys instead and write splits without those columns, which is what "
                         "--features film and film+viability use.")
parser.add_argument("--stage1-keys", default=f"{paths.STAGE1_DATA}/keys.csv",
                    help="(patient, gene) keys of this run's Stage 1 table; the coverage source when --layers is omitted")
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--pair-split", default=None,
                    help="pair-holdout split pickle ({'fold_test_pairs': [[(g1, g2), ...], ...]}); if given, "
                         "fold k tests its listed pairs and trains on all other pairs instead of a gene partition")
parser.add_argument("--random-pair-folds", type=int, default=None, metavar="SEED",
                    help="pair holdout from a seeded shuffle of the unordered pairs (all cell lines of a pair "
                         "share a fold) instead of a gene partition")
parser.add_argument("--gene-folds-from", default=None, metavar="PAIRS",
                    help="gene holdout with the gene-to-fold assignment computed from another pair list (e.g. the 5x "
                         "list when building 1x folds), so both benchmarks hold out the same genes; genes absent "
                         "from that list fall back to the degree partition of this list")
parser.add_argument("--gene-folds-layers", default=None, metavar="LAYERS",
                    help="with --gene-folds-from: Stage 1 table whose coverage defines the reference rows (default: --layers). "
                         "Use the main model's table so Stage 1 variants hold out exactly the main benchmark's genes")
parser.add_argument("--loclo", action="store_true",
                    help="leave one cell line out: one fold per cell line (sorted by id); fold k tests that "
                         "line's rows and trains on all rows of the other lines (a test pair may also be a "
                         "training pair in another line)")
args = parser.parse_args()
start = time.time()

if args.layers:
    lay = pd.read_hdf(args.layers, "table")
    E = lay.to_numpy(np.float32)
    keys = [ast.literal_eval(i) if isinstance(i, str) else i for i in lay.index]
    del lay
else:
    E = None
    _k = pd.read_csv(args.stage1_keys)
    keys = list(zip(_k["patient"].astype(str), _k["gene"].astype(str)))
    del _k
by_gene = {}
for r, (patient, gene) in enumerate(keys):
    by_gene.setdefault(gene, {})[patient] = r
print(f"{len(keys)} Stage 1 rows for {len(by_gene)} genes ({time.time() - start:.0f}s)", flush=True)

sym2ens = pickle.load(open(paths.ENSEMBL_MAPPING, "rb"))
pairs = pickle.load(open(args.pairs, "rb"))



def scorable_rows(pairs):
    """(cell line, pair) rows wherever both genes have a Stage 1 embedding in that line."""
    cols = {"patient": [], "gene 1": [], "gene 2": [], "gene 1 ensembl": [], "gene 2 ensembl": [], "SL": []}
    r1, r2 = [], []
    n_unscorable = 0
    for key, label in pairs.items():
        g1, g2 = key[:2]
        k1 = f"gene_{sym2ens[g1]}" if g1 in sym2ens else None
        k2 = f"gene_{sym2ens[g2]}" if g2 in sym2ens else None
        c1, c2 = by_gene.get(k1, {}), by_gene.get(k2, {})
        shared = c1.keys() & c2.keys()
        if len(key) == 3:
            shared &= {key[2]}
        if not shared:
            n_unscorable += 1
            continue
        for p in sorted(shared):
            cols["patient"].append(p)
            cols["gene 1"].append(g1)
            cols["gene 2"].append(g2)
            cols["gene 1 ensembl"].append(k1)
            cols["gene 2 ensembl"].append(k2)
            cols["SL"].append(bool(label))
            r1.append(c1[p])
            r2.append(c2[p])
    return cols, r1, r2, n_unscorable


def degree_folds(genes1, genes2):
    """Gene -> fold, as in nn_helpers.split.test_train_split (greedy by row-level degree)."""
    deg = dict(sorted(compute_degree(list(genes1), list(genes2)).items(), key=lambda kv: kv[1], reverse=True))
    fold_of, sizes = {}, [0] * args.folds
    for g, d in deg.items():
        f = get_min_fold(sizes)
        fold_of[g] = f
        sizes[f] += d
    return fold_of


cols, r1, r2, n_unscorable = scorable_rows(pairs)
df = pd.DataFrame(cols)
_base = df[["patient", "gene 1", "gene 2", "gene 1 ensembl", "gene 2 ensembl"]]
if E is None:
    df = pd.concat([_base, df[["SL"]]], axis=1)
else:
    feats = pd.DataFrame(np.hstack([E[r1], E[r2]]), columns=list(range(64)))
    df = pd.concat([_base, feats, df[["SL"]]], axis=1)
del E, r1, r2
df.index = "(" + df["patient"] + ", " + df["gene 1 ensembl"] + ", " + df["gene 2 ensembl"] + ")"
print(f"rows: {len(df)}, SL fraction {df['SL'].mean():.3f}", flush=True)

if args.pair_split:
    # pair holdout: folds come from the split file; every row of a pair goes with the pair
    split = pickle.load(open(args.pair_split, "rb"))
    pair_fold = {tuple(p): k for k, pairs in enumerate(split["fold_test_pairs"]) for p in pairs}
    row_fold = np.array([pair_fold.get(p, -1) for p in zip(df["gene 1"], df["gene 2"])])
    print(f"rows whose pair is not in the split: {(row_fold < 0).sum()}", flush=True)
    masks = [((row_fold == k), (row_fold != k) & (row_fold >= 0)) for k in range(args.folds)]
elif args.loclo:
    lines = sorted(df["patient"].unique())
    print(f"leave one cell line out: folds {dict(enumerate(lines))}", flush=True)
    patient = df["patient"].to_numpy()
    masks = [((patient == p), (patient != p)) for p in lines]
elif args.random_pair_folds is not None:
    unordered = [tuple(sorted(p)) for p in zip(df["gene 1"], df["gene 2"])]
    uniq = sorted(set(unordered))
    order = np.random.default_rng(args.random_pair_folds).permutation(len(uniq))
    pair_fold = {uniq[j]: n % args.folds for n, j in enumerate(order)}
    row_fold = np.array([pair_fold[p] for p in unordered])
    masks = [((row_fold == k), (row_fold != k)) for k in range(args.folds)]
else:
    # same gene assignment as nn_helpers.split.test_train_split
    fold_of = degree_folds(df["gene 1"], df["gene 2"])
    if args.gene_folds_from:
        if args.gene_folds_layers:  # coverage of another Stage 1 table: swap in its (cell line, gene) index
            ref_lay = pd.read_hdf(args.gene_folds_layers, "table")
            by_gene_main = by_gene
            by_gene = {}
            for r_, (patient, gene) in enumerate(ast.literal_eval(i) if isinstance(i, str) else i for i in ref_lay.index):
                by_gene.setdefault(gene, {})[patient] = r_
            del ref_lay
            ref_cols = scorable_rows(pickle.load(open(args.gene_folds_from, "rb")))[0]
            by_gene = by_gene_main
        else:
            ref_cols = scorable_rows(pickle.load(open(args.gene_folds_from, "rb")))[0]
        ref = degree_folds(ref_cols["gene 1"], ref_cols["gene 2"])
        genes = set(fold_of)
        print(f"gene folds from {args.gene_folds_from}: {len(genes & set(ref))}/{len(genes)} genes assigned "
              f"there, {len(genes - set(ref))} fall back to this list's partition", flush=True)
        fold_of = {g: ref.get(g, f) for g, f in fold_of.items()}
    f1, f2 = df["gene 1"].map(fold_of).to_numpy(), df["gene 2"].map(fold_of).to_numpy()
    masks = [((f1 == k) & (f2 == k), (f1 != k) & (f2 != k)) for k in range(args.folds)]

# one fold at a time to limit memory
os.makedirs(args.out_dir, exist_ok=True)
for k, (test_mask, train_mask) in enumerate(masks):
    test = df[test_mask]
    train = df[train_mask]
    te_pairs = set(map(frozenset, zip(test["gene 1"], test["gene 2"])))
    tr_pairs = set(map(frozenset, zip(train["gene 1"], train["gene 2"])))
    te_genes = set(test["gene 1"]) | set(test["gene 2"])
    tr_genes = set(train["gene 1"]) | set(train["gene 2"])
    print(f"fold {k}: test {len(test)} rows / {len(te_pairs)} pairs (SL {test['SL'].mean():.3f}), "
          f"train {len(train)} rows, test pairs in train: {len(te_pairs & tr_pairs)}, "
          f"test genes in train: {len(te_genes & tr_genes)}", flush=True)
    with open(f"{args.out_dir}/fold{k}.pkl", "wb") as f:
        pickle.dump((test, train), f, protocol=4)
    del test, train
print(f"done in {time.time() - start:.0f}s")
