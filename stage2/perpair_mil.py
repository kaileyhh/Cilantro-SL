"""
CILANTRO-SL Stage 2 as multiple-instance learning: pooling over cell lines inside the model.

A gene pair is a bag; its instances are the (cell line, pair) rows where both genes have a Stage 1
viability embedding (the same 64 features the row-trained Stage 2 uses, gene 1 then gene 2). An
encoder maps every row to a per-line representation, a permutation-invariant pooling over the pair's
lines gives one pair representation, and a small head gives the pair logit. The loss is on the pair
label, so aggregation over cell lines is trained end to end instead of being applied after row-level
training (r2_train_cv.py) or done by hand before training (perpair_model.py's mean / sd / min / max).
Both genes are always seen in the same cell line, and per-line scores remain available: the head
applied to a single line's representation.

  encoder  d -> 64 -> 32 (ReLU; d -> 128 -> 32 for FiLM inputs)   per (cell line, pair) row
  pooling  mean, or attention (Ilse et al. 2018) over the pair's lines
  head     32 -> 16 -> 1                               pair logit
  (--hidden / --bottleneck change the encoder width and the 32; defaults as above, and the config name gains
   _h<H> / _b<B> only when they are set, so existing outputs keep their names)

Training samples --k-train lines per pair per step (with replacement, so pairs with few lines need no
padding and the number of lines is not an input); evaluation uses up to --k-eval lines (all of them
when the pair has fewer). Inputs are standardized with training-row statistics; the positive class is
weighted by n_neg / n_pos over pairs. Validation is the gene-disjoint split of perpair_model.py, and
the epoch is chosen on validation AUPR + AUC; the test fold is scored once.

--features chooses the per-line input for each gene:
  viability       the 32-d viability embedding (the fold file's 64 features; the default)
  film            the 256-d FiLM output (512 features per row)
  film+viability  both (576 features per row)
The FiLM variants read stage1_rows.npy (extract_stage1_rows.py) and look rows up by (cell line, gene).

--additive is the no-interaction control (as AdditiveSLNet for the row-trained model): one shared per-gene
encoder, attention and head score each gene from its own half of the inputs, pooled over the pair's lines, and
the pair logit is the SUM of the two genes' logits, so the model cannot represent gene-gene interactions.
--load <.pt> skips training and rescores a saved model (e.g. to add --row-scores to an existing run).

--film-train scratch|pretrained (2026-10-19, pretraining test): the Stage 1 FiLM network (FiLMNet(128): delta 512-d ->
256 -> FiLM with Gene2vec) is part of the model and trained on SL labels together with the MIL head, from random weights
(scratch) or from the viability-trained Stage 1 (pretrained, --film-init); inputs are the raw delta and Gene2vec rows
(stage1_controls_b95/data). FiLM outputs are standardized with fixed statistics of the initial network on training rows,
so at epoch 0 'pretrained' equals --features film on that Stage 1. Runs on GPU when available; config suffix _e2e-<mode>.

Data with cell-line-specific labels (SLKB K562 / Jurkat screens), where a pair can be SL in one line and not another:
  --bag-unit line      one bag per (cell line, pair), supervised with that line's own label (the per-line score is
                       the model on a bag of one line, so this trains the per-line output directly)
  --bag-label any      one bag per pair labelled SL if SL in any of its lines (the standard multiple-instance
                       assumption; the default refuses pairs whose labels differ)
  --drop-discordant    drop training pairs whose labels differ between lines (test pairs are kept)

Outputs: r2_results/swap/<out-subdir>/fold_<k>_<config>.csv (fold, gene 1, gene 2, SL, score, n_lines)
and .json (validation / test metrics, chosen epoch).

    python perpair_mil.py --fold 0 --pool mean --k-train 32
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
F = list(range(64))

parser = argparse.ArgumentParser()
parser.add_argument("--fold", type=int, required=True)
parser.add_argument("--pool", choices=["mean", "attention"], required=True)
parser.add_argument("--k-train", type=int, default=32)
parser.add_argument("--k-eval", type=int, default=256)
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--batch-pairs", type=int, default=128)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--features", choices=["viability", "film", "film+viability"], default="viability")
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument("--row-scores", action="store_true",
                    help="also write a score for every test (cell line, pair) row: the model applied to a bag "
                         "holding only that line (fold_<k>_<config>_rows.csv)")
parser.add_argument("--sym", action="store_true",
                    help="gene order: randomly swapped per pair during training, and every score is the mean "
                         "over (gene 1, gene 2) and (gene 2, gene 1)")
parser.add_argument("--split", default=f"{paths.SPLITS}/gene_holdout_5x/fold{{i}}.pkl")
parser.add_argument("--out-subdir", default="stage2")
parser.add_argument("--val-parts", type=int, default=5)
parser.add_argument("--val-mode", choices=["genes", "pairs"], default="genes",
                    help="validation split of the training pairs: gene-disjoint (for gene-holdout test folds) or "
                         "a random 1/val-parts of the pairs (for pair-holdout test folds)")
parser.add_argument("--additive", action="store_true",
                    help="no-interaction control: pair logit = per-gene logit(gene 1) + per-gene logit(gene 2)")
parser.add_argument("--bag-unit", choices=["pair", "line"], default="pair")
parser.add_argument("--bag-label", choices=["single", "any"], default="single",
                    help="single: a pair must have one label in all its lines; any: SL if SL in any line")
parser.add_argument("--drop-discordant", action="store_true", help="drop training pairs whose labels differ by line")
parser.add_argument("--load", default=None, help="saved .pt of this configuration: skip training and rescore it")
parser.add_argument("--patience", type=int, default=None,
                    help="stop after this many epochs without a validation improvement (default: run all --epochs); "
                         "the chosen epoch is still the best on validation")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--train-frac", type=float, default=1.0,
                    help="label-efficiency runs: keep this fraction of the training pairs (stratified by label; the same "
                         "subset for every input and Stage 2 seed of a fold; validation pairs unchanged)")
parser.add_argument("--train-gene-frac", type=float, default=1.0,
                    help="gene-level label scarcity: keep only training pairs whose BOTH genes are in a random subset of this "
                         "fraction of the training genes (same subset for every input and seed of a fold; validation unchanged)")
parser.add_argument("--gene-subset-seed", type=int, default=None,
                    help="with --train-gene-frac: NESTED subsets -- one random order of the training genes per (fold, seed), "
                         "keep the first fraction, so 25%% is inside 50%% (suffix _gs<seed>); default: the pilot's per-fraction draw")
parser.add_argument("--combine", choices=["concat", "hadamard", "absdiff"], default="concat",
                    help="per-line pair input from the two genes' Stage 1 vectors (FiLM inputs only): concatenation "
                         "(default), or the order-free elementwise product / absolute difference (preprint Table S4)")
parser.add_argument("--stage1-table", default="stage1_rows",
                    help="Stage 1 table in r2_results/swap/ for FiLM inputs (<name>.npy + <name>_keys.csv); "
                         "e.g. stage1_rows_pseudocell (build_pseudocell_stage1.py)")
parser.add_argument("--hidden", type=int, default=None,
                    help="encoder hidden width (default: 64 for viability inputs, 128 for FiLM inputs)")
parser.add_argument("--film-train", choices=["none", "scratch", "pretrained"], default="none",
                    help="train the Stage 1 FiLM network on SL inside the model (see docstring)")
parser.add_argument("--film-init", default=f"{paths.MODELS}/stage1_full_delta_g2v_s0.pth",
                    help="--film-train pretrained: Stage 1 weights to start from")
parser.add_argument("--film-data", default=paths.STAGE1_DATA,
                    help="--film-train: delta.npy, g2v.npy, keys.csv (same row order as the b95 Stage 1 tables)")
parser.add_argument("--film-prior", default="g2v",
                    help="--film-train: gene prior conditioning the FiLM network: g2v, or a 128-d <film-data>/priors/<name>.npz "
                         "(e.g. esm2_128; genes without the prior get the mean vector, as stage1_controls.py --prior)")
parser.add_argument("--bottleneck", type=int, default=32,
                    help="per-line representation size: encoder output and attention / head input (default 32)")
args = parser.parse_args()
torch.set_num_threads(args.threads)
k = args.fold
config = (f"mil_{args.pool}_k{args.k_train}"
          + ("" if args.features == "viability" else "_" + args.features.replace("+", "-"))
          + ("" if args.lr == 3e-4 else f"_lr{args.lr:g}") + (f"_wd{args.weight_decay:g}" if args.weight_decay else "")
          + ("_sym" if args.sym else "") + ("_additive" if args.additive else "")
          + (f"_frac{args.train_frac:g}" if args.train_frac < 1 else "")
          + (f"_genefrac{args.train_gene_frac:g}" if args.train_gene_frac < 1 else "")
          + (f"_gs{args.gene_subset_seed}" if args.train_gene_frac < 1 and args.gene_subset_seed is not None else "")
          + ("" if args.combine == "concat" else f"_{args.combine}")
          + ("_perline" if args.bag_unit == "line" else "") + ("_anyline" if args.bag_label == "any" else "")
          + ("_concordant" if args.drop_discordant else "")
          + (f"_h{args.hidden}" if args.hidden else "") + (f"_b{args.bottleneck}" if args.bottleneck != 32 else "")
          + ("" if args.film_train == "none" else f"_e2e-{args.film_train}")
          + ("" if args.film_prior == "g2v" else f"-{args.film_prior}")
          + (f"_seed{args.seed}" if args.seed else ""))
FILM_TRAIN = args.film_train != "none"
DEV = torch.device("cuda:0" if FILM_TRAIN and torch.cuda.is_available() else "cpu")
COLS = {"viability": None, "film": slice(0, 256), "film+viability": slice(0, 288)}[args.features]
if FILM_TRAIN:
    if args.features != "film" or args.additive or args.combine != "concat" or args.row_scores or args.load:
        raise ValueError("--film-train needs --features film and no --additive / --combine / --row-scores / --load")
    RAW_D = np.load(f"{args.film_data}/delta.npy")  # [rows, 512], in memory (random row access)
    tk = pd.read_csv(f"{args.film_data}/keys.csv")
    if args.film_prior == "g2v":
        RAW_G = np.load(f"{args.film_data}/g2v.npy")  # [rows, 128]
    else:
        pz = np.load(f"{args.film_data}/priors/{args.film_prior}.npz")
        pv = pd.DataFrame(pz["X"].astype(np.float32), index=pz["genes"])
        rg = tk["gene"].str.replace("gene_", "", regex=False)
        has = rg.isin(pv.index).to_numpy()
        RAW_G = np.tile(pv.mean().to_numpy(np.float32), (len(rg), 1))
        RAW_G[has] = pv.loc[rg[has]].to_numpy(np.float32)
        assert RAW_G.shape[1] == 128, "FiLMNet(128) needs a 128-d prior"
        print(f"film prior {args.film_prior}: {has.mean():.4f} of rows covered", flush=True)
    TABLE_INDEX = pd.Index(tk["patient"] + "|" + tk["gene"])
    del tk
elif COLS is not None:
    TABLE = np.load(f"{paths.STAGE1_TABLES}/{args.stage1_table}.npy", mmap_mode="r")[:, COLS]
    TABLE = np.ascontiguousarray(TABLE)
    tk = pd.read_csv(f"{paths.STAGE1_TABLES}/{args.stage1_table}_keys.csv")
    TABLE_INDEX = pd.Index(tk["patient"] + "|" + tk["gene"])
    del tk
if args.combine != "concat" and (COLS is None or args.additive):
    raise ValueError("--combine needs FiLM inputs and no --additive")
D_IN = 512 if FILM_TRAIN else 64 if COLS is None else (2 if args.combine == "concat" else 1) * TABLE.shape[1]
HIDDEN = args.hidden or (64 if D_IN == 64 else 128)
B = args.bottleneck
start = time.time()


class Bags:
    """Rows grouped by pair: X sorted by pair, start/count per pair, one label per pair."""

    def __init__(self, df):
        key = df["gene 1"].astype(str) + "|" + df["gene 2"].astype(str)
        if args.bag_unit == "line":
            key = key + "|" + df["patient"].astype(str)
        codes, uniq = pd.factorize(key, sort=False)
        order = np.argsort(codes, kind="stable")
        if COLS is None:
            self.X = df[F].to_numpy(np.float32)[order]
        else:  # rows of the Stage 1 table for gene 1 and gene 2 in this cell line
            i1 = TABLE_INDEX.get_indexer(df["patient"].astype(str) + "|" + df["gene 1 ensembl"].astype(str))
            i2 = TABLE_INDEX.get_indexer(df["patient"].astype(str) + "|" + df["gene 2 ensembl"].astype(str))
            if (i1 < 0).any() or (i2 < 0).any():
                raise ValueError(f"{((i1 < 0) | (i2 < 0)).sum()} rows have no Stage 1 table entry")
            self.I1, self.I2 = i1[order], i2[order]
        codes = codes[order]
        self.count = np.bincount(codes, minlength=len(uniq))
        self.start = np.concatenate([[0], np.cumsum(self.count)[:-1]])
        first = order[self.start]
        self.pairs = df[["gene 1", "gene 2"] + (["patient"] if args.bag_unit == "line" else [])].iloc[first].reset_index(drop=True)
        self.patient = df["patient"].to_numpy()[order]
        self.row_y = df["SL"].to_numpy().astype(np.float32)[order]  # each row's own label (differs from y with --bag-label any)
        labels = pd.Series(df["SL"].to_numpy()[order].astype(np.float32)).groupby(codes)
        if args.bag_label == "any":
            self.y = labels.max().to_numpy().astype(np.float32)
        else:
            self.y = df["SL"].to_numpy().astype(np.float32)[first]
            if (labels.nunique() > 1).any():
                raise ValueError("a pair has different labels in different cell lines (see --bag-unit / --bag-label)")

    def subset(self, mask):
        out = object.__new__(Bags)
        for name in ("X", "I1", "I2", "patient", "row_y"):
            if hasattr(self, name):
                setattr(out, name, getattr(self, name))
        out.count, out.start = self.count[mask], self.start[mask]
        out.pairs, out.y = self.pairs[mask].reset_index(drop=True), self.y[mask]
        return out

    def features(self, rows):
        """Raw per-line inputs for an array of row indices (any shape) -> [..., D_IN]."""
        if COLS is None:
            return self.X[rows]
        if FILM_TRAIN:  # raw-table row indices of gene 1 and gene 2: [..., 2]; the model looks up and encodes them
            return np.stack([self.I1[rows], self.I2[rows]], axis=-1)
        a, b = TABLE[self.I1[rows]], TABLE[self.I2[rows]]
        if args.combine == "hadamard":
            return a * b
        if args.combine == "absdiff":
            return np.abs(a - b)
        return np.concatenate([a, b], axis=-1)

    def sample(self, idx, n, rng):
        """n lines per pair, with replacement: [len(idx), n] row indices."""
        return self.start[idx, None] + (rng.random((len(idx), n)) * self.count[idx, None]).astype(np.int64)

    def eval_index(self, idx, n, rng):
        """Up to n distinct lines per pair, padded with -1."""
        out = np.full((len(idx), n), -1, np.int64)
        for r, p in enumerate(idx):
            c = self.count[p]
            take = np.arange(c) if c <= n else rng.choice(c, size=n, replace=False)
            out[r, :len(take)] = self.start[p] + take
        return out


class MIL(nn.Module):
    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        self.encoder = nn.Sequential(nn.Linear(D_IN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, B), nn.ReLU())
        self.attention = nn.Sequential(nn.Linear(B, 16), nn.Tanh(), nn.Linear(16, 1)) if pool == "attention" else None
        self.head = nn.Sequential(nn.Linear(B, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, mask):
        h = self.encoder(x)                                   # [pairs, lines, 32]
        if self.pool == "mean":
            w = mask / mask.sum(1, keepdim=True)
        else:
            a = self.attention(h).squeeze(-1).masked_fill(mask == 0, -1e9)
            w = torch.softmax(a, 1)
        return self.head((h * w.unsqueeze(-1)).sum(1)).squeeze(-1)

    def line_scores(self, x):
        """Cell-line-specific logits: the head applied to each line on its own."""
        return self.head(self.encoder(x)).squeeze(-1)


class MILAdditive(nn.Module):
    """No-interaction control: each gene is pooled and scored on its own; the pair logit is the sum."""

    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        d_gene = D_IN // 2
        self.encoder = nn.Sequential(nn.Linear(d_gene, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, B), nn.ReLU())
        self.attention = nn.Sequential(nn.Linear(B, 16), nn.Tanh(), nn.Linear(16, 1)) if pool == "attention" else None
        self.head = nn.Sequential(nn.Linear(B, 16), nn.ReLU(), nn.Linear(16, 1))

    def gene_logit(self, xg, mask):
        h = self.encoder(xg)
        if self.pool == "mean":
            w = mask / mask.sum(1, keepdim=True)
        else:
            w = torch.softmax(self.attention(h).squeeze(-1).masked_fill(mask == 0, -1e9), 1)
        return self.head((h * w.unsqueeze(-1)).sum(1)).squeeze(-1)

    def forward(self, x, mask):
        half = x.shape[-1] // 2
        return self.gene_logit(x[..., :half], mask) + self.gene_logit(x[..., half:], mask)

    def line_scores(self, x):
        half = x.shape[-1] // 2
        return (self.head(self.encoder(x[..., :half])) + self.head(self.encoder(x[..., half:]))).squeeze(-1)


class MILFiLM(nn.Module):
    """--film-train: trainable Stage 1 FiLM network on each gene's (delta, Gene2vec) row, then the MIL model."""

    def __init__(self, pool):
        super().__init__()
        from nn_helpers.net_layers import FiLMNet
        self.film = FiLMNet(protein_size=128)
        if args.film_train == "pretrained":
            self.film.load_state_dict(torch.load(args.film_init, map_location="cpu", weights_only=True))
        self.mil = MIL(pool)
        self.register_buffer("mu_f", torch.zeros(256))
        self.register_buffer("sd_f", torch.ones(256))

    def film_features(self, d, g):
        return self.film.film_layer(torch.relu(self.film.l1(d)), g)

    def forward(self, x, mask):
        d, g = x                                              # [pairs, lines, 2, 512], [pairs, lines, 2, 128]
        h = (self.film_features(d, g) - self.mu_f) / self.sd_f
        return self.mil(h.flatten(-2), mask)                  # gene 1 then gene 2, as --features film


def prep(raw):
    """Model input for per-line inputs from Bags.features: standardized features, or (delta, Gene2vec) lookups."""
    if FILM_TRAIN:
        return (torch.from_numpy(RAW_D[raw]).to(DEV), torch.from_numpy(RAW_G[raw]).to(DEV))
    return torch.from_numpy((raw - mu) / sd).to(DEV)


def gene_disjoint_parts(pairs, n_parts):
    deg = pd.concat([pairs["gene 1"], pairs["gene 2"]]).value_counts()
    sizes, assign = [0] * n_parts, {}
    for g, d in deg.items():
        p = int(np.argmin(sizes))
        assign[g] = p
        sizes[p] += d
    a, b = pairs["gene 1"].map(assign).to_numpy(), pairs["gene 2"].map(assign).to_numpy()
    return (a != 0) & (b != 0), (a == 0) & (b == 0)


def swap_genes(x):
    """Swap the two genes' halves of per-line inputs [..., D_IN] (no-op for the order-free --combine inputs)."""
    if args.combine != "concat":
        return x
    h = x.shape[-1] // 2
    return np.concatenate([x[..., h:], x[..., :h]], axis=-1)


def predict(model, bags, mu, sd, rng):
    model.eval()
    out = []
    with torch.no_grad():
        step = 512 if D_IN == 64 else 96
        for s in range(0, len(bags.y), step):
            idx = np.arange(s, min(s + step, len(bags.y)))
            rows = bags.eval_index(idx, args.k_eval, rng)
            mask = torch.from_numpy((rows >= 0).astype(np.float32)).to(DEV)
            raw = bags.features(np.maximum(rows, 0))
            p = torch.sigmoid(model(prep(raw), mask)).cpu().numpy()
            if args.sym:
                p = 0.5 * (p + torch.sigmoid(model(prep(swap_genes(raw)), mask)).cpu().numpy())
            out.append(p)
    return np.concatenate(out)


with open(args.split.format(i=k), "rb") as f:
    test_df, train_df = pickle.load(f)
if args.drop_discordant:
    unordered = pd.Series([frozenset(p) for p in zip(train_df["gene 1"], train_df["gene 2"])], index=train_df.index)
    n_lab = train_df["SL"].groupby(unordered).transform("nunique")
    print(f"dropping {int((n_lab > 1).sum())} training rows of pairs whose labels differ by cell line", flush=True)
    train_df = train_df[(n_lab == 1).to_numpy()]
all_train = Bags(train_df)
test = Bags(test_df)
del train_df, test_df
if args.val_mode == "genes":
    tr_mask, va_mask = gene_disjoint_parts(all_train.pairs, args.val_parts)
else:  # pairs: validation pairs may share genes with training pairs, as pair-holdout test pairs do
    if args.bag_unit == "line":  # by unordered pair, so a pair's cell lines stay on one side
        unordered = [tuple(sorted(p)) for p in zip(all_train.pairs["gene 1"], all_train.pairs["gene 2"])]
        uniq = {p: i for i, p in enumerate(sorted(set(unordered)))}
        draw = np.random.default_rng(1000 * k).random(len(uniq))
        va_mask = np.array([draw[uniq[p]] < 1 / args.val_parts for p in unordered])
    else:  # unchanged from the pair-level runs
        va_mask = np.random.default_rng(1000 * k).random(len(all_train.y)) < 1 / args.val_parts
    tr_mask = ~va_mask
if args.train_frac < 1:  # depends on fold and fraction only, so subsets are paired across inputs and seeds
    rng = np.random.default_rng(10_000 * k + round(1000 * args.train_frac))
    keep = np.zeros(len(tr_mask), bool)
    for lab in (0, 1):
        idx = np.flatnonzero(tr_mask & (all_train.y == lab))
        keep[rng.choice(idx, size=max(1, round(args.train_frac * len(idx))), replace=False)] = True
    tr_mask = keep
if args.train_gene_frac < 1:  # SL labels for a subset of genes only (viability pretraining still covers all genes)
    g1, g2 = all_train.pairs["gene 1"].to_numpy(), all_train.pairs["gene 2"].to_numpy()
    genes = np.unique(np.concatenate([g1[tr_mask], g2[tr_mask]]))
    if args.gene_subset_seed is None:  # pilot (2026-10-19): independent draw per fraction
        rng = np.random.default_rng(20_000 * k + round(1000 * args.train_gene_frac))
        keep_g = set(rng.choice(genes, size=round(args.train_gene_frac * len(genes)), replace=False))
    else:  # nested: same gene order for every fraction of a (fold, subset seed)
        order = np.random.default_rng(30_000 * k + args.gene_subset_seed).permutation(genes)
        keep_g = set(order[:round(args.train_gene_frac * len(genes))])
    tr_mask = tr_mask & np.array([a in keep_g and b in keep_g for a, b in zip(g1, g2)])
    print(f"train-gene-frac {args.train_gene_frac}: {len(keep_g)} of {len(genes)} genes, {int(tr_mask.sum())} training pairs "
          f"(SL {all_train.y[tr_mask].mean():.3f})", flush=True)
train, val = all_train.subset(tr_mask), all_train.subset(va_mask)
# standardize with the training pairs' rows only
tr_rows = np.concatenate([np.arange(s, s + c) for s, c in zip(train.start, train.count)])
sub = np.random.default_rng(0).choice(tr_rows, size=min(len(tr_rows), 2_000_000), replace=False)
sub = sub if COLS is None else sub[:300_000]
if FILM_TRAIN:  # standardization lives in the model (fixed statistics of the initial FiLM network, set below)
    mu, sd = np.float32(0), np.float32(1)
else:
    feats = train.features(sub)
    if args.sym:  # standardize over both gene orders
        feats = np.concatenate([feats, swap_genes(feats)])
    mu, sd = feats.mean(0), feats.std(0) + 1e-6
    del feats
print(f"fold {k} {config}: train {len(train.y)} pairs / {len(tr_rows)} rows, val {len(val.y)} pairs "
      f"(SL {val.y.mean():.3f}), test {len(test.y)} pairs (SL {test.y.mean():.3f}) ({time.time() - start:.0f}s)", flush=True)

torch.manual_seed(1000 * k + args.seed)
rng = np.random.default_rng(1000 * k + args.seed)
model = (MILFiLM if FILM_TRAIN else MILAdditive if args.additive else MIL)(args.pool).to(DEV)
if FILM_TRAIN:  # both genes' rows of the standardization sample, through the initial network
    with torch.no_grad():
        ix = train.features(sub).reshape(-1)
        h = torch.cat([model.film_features(*[t.to(DEV) for t in (torch.from_numpy(RAW_D[ix[s:s + 50_000]]),
                                                                  torch.from_numpy(RAW_G[ix[s:s + 50_000]]))])
                       for s in range(0, len(ix), 50_000)])
        model.mu_f.copy_(h.mean(0))
        model.sd_f.copy_(h.std(0) + 1e-6)
        del h
    print(f"film-train {args.film_train}: device {DEV}, {sum(p.numel() for p in model.film.parameters())} FiLM "
          f"parameters trained with the MIL model", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((train.y == 0).sum() / max((train.y == 1).sum(), 1)), device=DEV))
ones = torch.ones(args.batch_pairs, args.k_train, device=DEV)
best, best_state, best_epoch = -np.inf, None, -1
if args.load:  # rescore a saved model: same weights and standardization, no training
    ckpt = torch.load(args.load, map_location="cpu", weights_only=False)
    best_state, mu, sd = ckpt["state"], ckpt["mu"], ckpt["sd"]
    best_epoch = -1
    print(f"loaded {args.load}; skipping training", flush=True)
for epoch in range(0 if args.load else args.epochs):
    model.train()
    perm = rng.permutation(len(train.y))
    for s in range(0, len(perm), args.batch_pairs):
        idx = perm[s:s + args.batch_pairs]
        raw = train.features(train.sample(idx, args.k_train, rng))
        if args.sym:  # one random order per pair, shared by all its cell lines
            flip = rng.random(len(idx)) > 0.5
            raw[flip] = swap_genes(raw[flip])
        opt.zero_grad()
        loss_fn(model(prep(raw), ones[:len(idx)]), torch.from_numpy(train.y[idx]).to(DEV)).backward()
        opt.step()
    pv = predict(model, val, mu, sd, np.random.default_rng(1))
    m = average_precision_score(val.y, pv) + roc_auc_score(val.y, pv)
    if m > best:
        best, best_epoch = m, epoch
        best_state = {n: t.clone() for n, t in model.state_dict().items()}
    if epoch % 10 == 9:
        print(f"  epoch {epoch + 1}: val AUPR+AUC {m:.4f} (best {best:.4f} at {best_epoch + 1}) ({time.time() - start:.0f}s)", flush=True)
    if args.patience is not None and epoch - best_epoch >= args.patience:
        print(f"  early stop at epoch {epoch + 1}: no validation improvement for {args.patience} epochs "
              f"(best {best:.4f} at {best_epoch + 1})", flush=True)
        break
model.load_state_dict(best_state)
pv = predict(model, val, mu, sd, np.random.default_rng(1))
pt = predict(model, test, mu, sd, np.random.default_rng(2))

out_dir = f"{paths.STAGE2_RUNS}/{args.out_subdir}"
os.makedirs(out_dir, exist_ok=True)
res = test.pairs.copy()
res.insert(0, "fold", k)
res["SL"], res["score"], res["n_lines"] = test.y.astype(int), pt, test.count
res.to_csv(f"{out_dir}/fold_{k}_{config}.csv", index=False)
if args.row_scores:
    # per-line scores: a bag of one line, so the pooled representation is that line's representation
    model.eval()
    line_p = np.zeros(len(test.patient), np.float32)
    with torch.no_grad():
        for s in range(0, len(line_p), 200000):
            raw = test.features(np.arange(s, min(s + 200000, len(line_p))))
            p = torch.sigmoid(model.line_scores(torch.from_numpy((raw - mu) / sd))).numpy()
            if args.sym:
                p = 0.5 * (p + torch.sigmoid(model.line_scores(torch.from_numpy((swap_genes(raw) - mu) / sd))).numpy())
            line_p[s:s + len(p)] = p
    pair_of_row = np.repeat(np.arange(len(test.y)), test.count)
    # test rows are stored pair by pair (start = cumulative counts), so row r belongs to pair_of_row[r]
    rows_out = pd.DataFrame({"fold": k,
                             "patient": test.patient,
                             "gene 1": test.pairs["gene 1"].to_numpy()[pair_of_row],
                             "gene 2": test.pairs["gene 2"].to_numpy()[pair_of_row],
                             "SL": test.row_y.astype(int),
                             "score_line": line_p,
                             "score_pair": pt[pair_of_row]})
    rows_out.to_csv(f"{out_dir}/fold_{k}_{config}_rows.csv", index=False)
    print(f"wrote {len(rows_out)} per-line test scores", flush=True)
if not args.load:
    torch.save({"state": best_state, "mu": mu, "sd": sd, "args": vars(args)}, f"{out_dir}/fold_{k}_{config}.pt")
summary = {"config": config, "fold": k, "best_epoch": best_epoch + 1,
           "val_aupr": average_precision_score(val.y, pv), "val_auc": roc_auc_score(val.y, pv),
           "test_aupr": average_precision_score(test.y, pt), "test_auc": roc_auc_score(test.y, pt),
           "test_f1_at_0.5": f1_score(test.y, pt >= 0.5), "test_bacc_at_0.5": balanced_accuracy_score(test.y, pt >= 0.5)}
json.dump(summary, open(f"{out_dir}/fold_{k}_{config}.json", "w"), indent=1)
print(json.dumps(summary), f"({time.time() - start:.0f}s)", flush=True)
