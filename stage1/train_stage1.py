"""
Reviewer 1, point 2 (Stage 1 viability regression validation) and the Fig. 2A/B input comparison with Stage 1 seeds.

Inputs (same 1,951,670 (cell line, gene) rows, same DepMap gene-effect target):
  delta_g2v   512-d delta embedding, FiLM-conditioned on 128-d Gene2vec   (main model; FiLMNet(128))
  pert_g2v    512-d perturbed embedding, FiLM-conditioned on Gene2vec       (FiLMNet(128))
  delta_only  512-d delta embedding, no gene prior                          (ViaNetVarLength(512))
  early_g2v   [delta, Gene2vec] concatenated (640-d), no FiLM = early fusion (ViaNetVarLength(640); as gene2vec_no_film.pth)
  expr_g2v    DepMap expression (top-512 PCs of standardized log-TPM, the line's profile for every gene) FiLM-conditioned on
              Gene2vec (FiLMNet(128)); PCA fit on TRAINING lines only under --scheme line, else on all lines (2026-10-15)
  expr_early  [expression PCs, Gene2vec] concatenated, no FiLM (ViaNetVarLength(640))
  --target centered: train on viability minus each gene's training-row mean (only gene x cell-line structure left);
              the gene's training mean (global mean for unseen genes) is added back before saving, tag suffix _ctr
Recipe as the production Stage 1 (via_film.train_nn): Adam lr 1e-3, MSE, batch 512, shuffled, 100 epochs.

Modes
  --prep                         align the two input tables -> r2_results/stage1_controls/data/*.npy, folds.npz
  --cv --input I --scheme S --fold k [--shuffle none|global|within_gene]
                                 5-fold CV; S = row (random gene-cell-line observations, as the preprint's
                                 via_film.setup_cv), gene (all rows of a gene held out), line (all rows of a cell line
                                 held out). Shuffle permutes the TRAINING targets: globally, or within each gene (keeps
                                 gene means, removes any cell-line-specific signal). -> cv/<tag>.npy (test predictions)
  --full --input I --seed s      train on all rows (as production; I = delta_g2v, pert_g2v, orig_g2v, early_g2v, delta_only;
                                 --prior swaps Gene2vec for another gene prior, Fig. 2C) -> swap/stage1_rows_s1s_<I>_s<s>.npy + _keys.csv,
                                 the Stage 1 table for the Stage 2 seed comparison (run_stage1_controls_mil.sh)
  --full --untrained             same network at its random initialisation, no viability training (no-pretraining
                                 control, 2026-10-18) -> swap/stage1_rows_s1s_<tag>_<I>_untrained_s<s>.npy
  --full --shuffle global|within_gene  shuffled-label control (2026-10-19): identical recipe and rows, viability targets
                                 permuted over all rows (rng 1000 + seed) or within each gene (keeps gene means, removes
                                 cell-line-specific signal) -> swap/stage1_rows_s1s_<tag>_<I>_shuf<mode>_s<s>.npy
  --early-stop [--weight-decay w]  (--cv or --full; 2026-10-19) hold out 15% of the training GENES as validation, keep the
                                 epoch with the lowest validation MSE (patience 10, max 100 epochs); the production recipe has
                                 no validation and overfits to training genes (gene-holdout R2 < 0). Tag suffix _es[_wd<w>]
Scoring and reference predictors (global / gene / line / additive gene + line means): score_stage1_controls.py.
"""
import argparse
import ast
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from nn_helpers.net_layers import FiLMNet, ViaNetVarLength

# --prep only: the earlier pipeline's combined [delta | Gene2vec] tables (see paths.PRIOR_STAGE1_TABLES)
SRC = {"delta": f"{paths.PRIOR_STAGE1_TABLES}/gene2vec_emb_mat.h5",
       "pert": f"{paths.PRIOR_STAGE1_TABLES}/gene2vec_PERTURBED_128_emb_mat.h5"}
OUT = f"{paths.RESULTS}/stage1"
D = paths.STAGE1_DATA
SWAP = paths.STAGE1_TABLES
EMB_COLS = [str(i) for i in range(512)]
G2V_COLS = [f"gene {i}" for i in range(128)]  # by name: the perturbed table stores "viability score" before them
EPOCHS, BATCH, LR, NF, FOLD_SEED = 100, 512, 1e-3, 5, 0

parser = argparse.ArgumentParser()
parser.add_argument("--prep", action="store_true")
parser.add_argument("--cv", action="store_true")
parser.add_argument("--full", action="store_true")
parser.add_argument("--input", choices=["g2v_only", "delta_g2v", "pert_g2v", "orig_g2v", "delta_only", "early_g2v", "expr_g2v", "expr_early"])
parser.add_argument("--data-tag", default="", help="b95 = corrected Geneformer table (build_stage1_b95.py) -> r2_results/stage1_controls_b95/, Stage 1 tables swap/stage1_rows_s1s_b95_<input>_s<seed>")
parser.add_argument("--target", choices=["raw", "centered"], default="raw")
parser.add_argument("--scheme", choices=["row", "gene", "line"])
parser.add_argument("--fold", type=int, default=0)
parser.add_argument("--shuffle", choices=["none", "global", "within_gene"], default="none")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--untrained", action="store_true", help="--full only: skip training (random-init features)")
parser.add_argument("--save-net", action="store_true",
                    help="--cv only (2026-10-19, essentiality probe): also save the fold's trained network; tag suffix _net, "
                         "so existing CV predictions are not overwritten")
parser.add_argument("--early-stop", action="store_true", help="gene-disjoint validation (15%% of training genes), best epoch")
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument("--lr", type=float, default=LR, help="Adam learning rate (production 1e-3); tag suffix _lr<x> if changed")
parser.add_argument("--prior", default="g2v", choices=["g2v", "esm2_128", "geneformer", "geneformer95", "genept_protein", "genept_ada", "pair", "pair_seq"],
                    help="gene prior for FiLM inputs (Fig. 2C, b95): data/priors/<name>.npz (build_prior_vectors.py); genes "
                         "without the prior get the mean prior vector")
args = parser.parse_args()
ES_TAG = (("_es" if args.early_stop else "") + (f"_wd{args.weight_decay:g}" if args.weight_decay else "")
          + ("" if args.lr == LR else f"_lr{args.lr:g}"))
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
for d in (OUT, D, f"{OUT}/cv"):
    os.makedirs(d, exist_ok=True)
start = time.time()


def log(msg):
    print(f"[{time.time() - start:6.0f}s] {msg}", flush=True)


if args.prep:
    info = {}
    ref = None
    for name, path in SRC.items():
        df = pd.read_hdf(path, "table")
        keys = pd.Index([str(ast.literal_eval(i) if isinstance(i, str) else tuple(i)) for i in df.index])
        assert keys.is_unique
        if ref is None:
            ref = keys
            kt = [ast.literal_eval(k) for k in keys]
            pd.DataFrame(kt, columns=["patient", "gene"]).to_csv(f"{D}/keys.csv", index=False)
            y = df["viability score"].to_numpy(np.float32)
            g = df[G2V_COLS].to_numpy(np.float32)
            np.save(f"{D}/y.npy", y)
            np.save(f"{D}/g2v.npy", g)
        else:
            pos = keys.get_indexer(ref)
            assert (pos >= 0).all() and len(keys) == len(ref), "perturbed table rows differ from the delta table"
            df = df.iloc[pos]
            info[f"{name}_viability_max_diff"] = float(np.abs(df["viability score"].to_numpy(np.float32) - y).max())
            info[f"{name}_g2v_max_diff"] = float(np.abs(df[G2V_COLS].to_numpy(np.float32) - g).max())
        np.save(f"{D}/{name}.npy", df[EMB_COLS].to_numpy(np.float32))
        log(f"{name}: {df.shape}")
        del df
    assert info["pert_viability_max_diff"] < 1e-5 and info["pert_g2v_max_diff"] < 1e-5, info
    k = pd.read_csv(f"{D}/keys.csv")
    rng = np.random.default_rng(FOLD_SEED)
    fold = {"row": np.arange(len(k)) % NF}
    rng.shuffle(fold["row"])
    for scheme, col in [("gene", "gene"), ("line", "patient")]:
        u = np.unique(k[col])
        fu = dict(zip(rng.permutation(u), np.arange(len(u)) % NF))
        fold[scheme] = k[col].map(fu).to_numpy()
    np.savez(f"{D}/folds.npz", **fold)
    info.update(rows=len(k), genes=int(k.gene.nunique()), lines=int(k.patient.nunique()),
                fold_sizes={s: np.bincount(f).tolist() for s, f in fold.items()})
    json.dump(info, open(f"{D}/prep.json", "w"), indent=1)
    log(f"prep done {info}")
    sys.exit()

DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
EXPR_FILE = paths.DEPMAP_EXPRESSION


class LineRows:
    """Row view of a per-cell-line matrix: rows[idx] = M[line of row idx] (expression inputs)."""
    def __init__(self, M, code):
        self.M, self.code = M, code

    def __getitem__(self, idx):
        return self.M[self.code[idx]]


if args.input.startswith("expr"):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    patients = pd.read_csv(f"{D}/keys.csv", usecols=["patient"])["patient"].to_numpy()
    lines_u, code = np.unique(patients, return_inverse=True)
    ex = pd.read_csv(EXPR_FILE, index_col=0)
    ex = ex.loc[:, ex.var() > 0]
    assert set(lines_u) <= set(ex.index), "cell lines without expression"
    fit_lines = set(ex.index)
    if args.cv and args.scheme == "line":  # held-out lines must not inform the PCA
        test_lines = set(patients[np.load(f"{D}/folds.npz")["line"] == args.fold])
        fit_lines -= test_lines
    fit = ex.loc[sorted(fit_lines)]
    sc = StandardScaler().fit(fit)
    pca = PCA(512, random_state=0).fit(sc.transform(fit))
    emb = LineRows(pca.transform(sc.transform(ex.loc[lines_u])).astype(np.float32), code)
elif args.input == "g2v_only":
    emb = None  # FiLM primary input is fixed at zero throughout training and inference
else:
    src = {"pert_g2v": "pert", "orig_g2v": "orig"}.get(args.input, "delta")  # orig_g2v: unperturbed cell embedding (no deletion)
    emb = np.load(f"{D}/{src}.npy", mmap_mode="r")
y_all = np.load(f"{D}/y.npy")
prior = args.input != "delta_only"
g_all = np.load(f"{D}/g2v.npy", mmap_mode="r") if prior else None
if prior and args.prior != "g2v":
    pz = np.load(f"{D}/priors/{args.prior}.npz")
    pv = pd.DataFrame(pz["X"].astype(np.float32), index=pz["genes"])
    rg = pd.read_csv(f"{D}/keys.csv", usecols=["gene"])["gene"].str.replace("gene_", "", regex=False)
    has = rg.isin(pv.index).to_numpy()
    g_all = np.tile(pv.mean().to_numpy(np.float32), (len(rg), 1))
    g_all[has] = pv.loc[rg[has]].to_numpy(np.float32)
    log(f"prior {args.prior}: {pv.shape[1]}-d, {has.mean():.4f} of rows covered (others: mean prior)")
GDIM = g_all.shape[1] if prior else 0


EARLY = args.input in ("early_g2v", "expr_early")


def make_net():
    if EARLY:
        return ViaNetVarLength(640)
    return FiLMNet(protein_size=GDIM) if prior else ViaNetVarLength(512)


def run(net, x, gp):
    if EARLY:
        return net(torch.cat([x, gp], 1))[0]
    if prior:
        return net(x, gp)[0]
    return net(x)[0]  # ViaNetVarLength also returns (output, 32-d layer)


def tensors(idx):
    x = (torch.zeros(1, 512, device=DEV).expand(len(idx), -1) if emb is None
         else torch.from_numpy(np.ascontiguousarray(emb[idx])).to(DEV))
    gp = torch.from_numpy(np.ascontiguousarray(g_all[idx])).to(DEV) if prior else None
    return x, gp


ES_PATIENCE, ES_VAL_FRAC = 10, 0.15
GENES_ALL = pd.read_csv(f"{D}/keys.csv", usecols=["gene"])["gene"].to_numpy()
STOP = {}


def train(idx, y, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make_net().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.MSELoss()
    x, gp = tensors(idx)
    yt = torch.from_numpy(y).unsqueeze(1).to(DEV)
    va = None
    if args.early_stop and epochs > 0:  # gene-disjoint validation inside the training rows
        g = GENES_ALL[idx]
        ug = np.unique(g)
        vg = set(np.random.default_rng(7 + seed).choice(ug, size=round(ES_VAL_FRAC * len(ug)), replace=False))
        is_va = np.array([gi in vg for gi in g])
        va, trn = torch.from_numpy(np.flatnonzero(is_va)).to(DEV), torch.from_numpy(np.flatnonzero(~is_va)).to(DEV)
        best, best_ep, best_state = float("inf"), 0, None
        log(f"early stopping: {len(vg)} validation genes, {len(va)} validation rows")
    n = len(yt) if va is None else len(trn)
    tot, nb = float("nan"), 1
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        if va is not None:
            perm = trn[perm]
        tot, nb = 0.0, 0
        for s in range(0, n, BATCH):
            b = perm[s:s + BATCH]
            opt.zero_grad()
            loss = crit(run(net, x[b], gp[b] if prior else None), yt[b])
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        if va is not None:
            net.eval()
            with torch.no_grad():
                vm = float(np.mean([crit(run(net, x[va[s:s + 100000]], gp[va[s:s + 100000]] if prior else None),
                                         yt[va[s:s + 100000]]).item() for s in range(0, len(va), 100000)]))
            net.train()
            if vm < best:
                best, best_ep = vm, ep + 1
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            if ep % 5 == 0 or ep + 1 - best_ep >= ES_PATIENCE:
                log(f"epoch {ep + 1}: train MSE {tot / nb:.5f} val MSE {vm:.5f} (best {best:.5f} at {best_ep})")
            if ep + 1 - best_ep >= ES_PATIENCE:
                break
        elif ep % 10 == 0 or ep == epochs - 1:
            log(f"epoch {ep + 1}/{epochs} train MSE {tot / nb:.5f}")
    if va is not None:
        net.load_state_dict(best_state)
        STOP.update(best_epoch=best_ep, val_mse=best)
    net.eval()
    return net, tot / nb, x, gp


if args.cv:
    fold = np.load(f"{D}/folds.npz")[args.scheme]
    tr, te = np.flatnonzero(fold != args.fold), np.flatnonzero(fold == args.fold)
    ytr = y_all[tr].copy()
    rng = np.random.default_rng(1000 + args.fold)
    if args.shuffle == "global":
        ytr = rng.permutation(ytr)
    elif args.shuffle == "within_gene":
        genes = pd.read_csv(f"{D}/keys.csv", usecols=["gene"])["gene"].to_numpy()[tr]
        for ix in pd.Series(np.arange(len(tr))).groupby(genes).indices.values():
            ytr[ix] = ytr[rng.permutation(ix)]
    if args.target == "centered":
        genes_all = pd.read_csv(f"{D}/keys.csv", usecols=["gene"])["gene"].to_numpy()
        gmean = pd.Series(ytr).groupby(genes_all[tr]).mean()
        ytr = (ytr - pd.Series(genes_all[tr]).map(gmean).to_numpy()).astype(np.float32)
    tag = (f"{args.input}_{args.scheme}_f{args.fold}" + ("" if args.shuffle == "none" else f"_shuf{args.shuffle}")
           + ("" if args.target == "raw" else "_ctr")
           + ("" if args.seed == 0 else f"_s{args.seed}") + ES_TAG)  # --seed > 0: Stage 1 seed replicate of the same fold
    tag += "_net" if args.save_net else ""
    log(f"{tag}: train {len(tr)}, test {len(te)}, device {DEV}")
    net, mse, x, gp = train(tr, ytr, seed=args.fold + 1000 * args.seed)
    del x, gp
    xt, gt = tensors(te)
    with torch.no_grad():
        pred = np.concatenate([run(net, xt[s:s + 100000], gt[s:s + 100000] if prior else None).cpu().numpy().ravel()
                               for s in range(0, len(te), 100000)])
    if args.target == "centered":  # back on the viability scale (unseen genes: training global mean)
        pred = pred + pd.Series(genes_all[te]).map(gmean).fillna(float(y_all[tr].mean())).to_numpy()
    np.save(f"{OUT}/cv/{tag}.npy", pred.astype(np.float32))
    if args.save_net:
        torch.save(net.state_dict(), f"{OUT}/cv/{tag}.pth")
    yt = y_all[te]
    r2 = 1 - ((yt - pred) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
    json.dump({"tag": tag, "train_mse": mse, "test_r2": float(r2), "n_train": int(len(tr)), "n_test": int(len(te)), **STOP},
              open(f"{OUT}/cv/{tag}.json", "w"), indent=1)
    log(f"{tag}: test R2 {r2:.4f}")

if args.full:
    assert args.input in ("g2v_only", "delta_g2v", "pert_g2v", "orig_g2v", "early_g2v", "delta_only")
    idx = np.arange(len(y_all))
    assert not (args.untrained and args.shuffle != "none")
    y_fit = y_all
    if args.shuffle != "none":  # shuffled-label control: same rows and label distribution, permuted targets
        rng = np.random.default_rng(1000 + args.seed)
        y_fit = np.array(y_all, copy=True)
        if args.shuffle == "global":
            y_fit = rng.permutation(y_fit)
        else:
            for ix in pd.Series(idx).groupby(GENES_ALL).indices.values():
                y_fit[ix] = y_fit[rng.permutation(ix)]
        log(f"shuffle {args.shuffle}: r(real, shuffled targets) {np.corrcoef(y_all, y_fit)[0, 1]:.4f}")
    net, mse, x, gp = train(idx, y_fit, seed=args.seed, epochs=0 if args.untrained else EPOCHS)
    feat = np.zeros((len(idx), 288), np.float32)
    with torch.no_grad():
        for s in range(0, len(idx), 100000):
            if not prior:  # delta only: 256-d slot = ReLU(l1(delta)) (as extract_variant_film.py)
                film = F.relu(net.l1(x[s:s + 100000]))
            elif EARLY:  # 256-d slot = ReLU(l1([delta, g2v])), the input to l2 (as extract_variant_film.py for no-FiLM nets)
                film = F.relu(net.l1(torch.cat([x[s:s + 100000], gp[s:s + 100000]], 1)))
            else:
                film = net.film_layer(F.relu(net.l1(x[s:s + 100000])), gp[s:s + 100000])
            feat[s:s + 100000, :256] = film.cpu().numpy()
            feat[s:s + 100000, 256:] = net.l3(F.relu(net.l2(film))).cpu().numpy()
    assert np.isfinite(feat).all()
    inp = args.input if args.prior == "g2v" else args.input.replace("g2v", args.prior)
    tag = (f"{args.data_tag}_" if args.data_tag else "") + f"{inp}{'_untrained' if args.untrained else ''}" \
        + ("" if args.shuffle == "none" else f"_shuf{args.shuffle}") + f"{ES_TAG}_s{args.seed}"
    torch.save(net.state_dict(), f"{OUT}/stage1_full_{tag}.pth")
    np.save(f"{SWAP}/stage1_rows_s1s_{tag}.npy", feat)
    pd.read_csv(f"{D}/keys.csv").to_csv(f"{SWAP}/stage1_rows_s1s_{tag}_keys.csv", index=False)
    # fit to the REAL targets (all rows; training rows here): ~0 for the global shuffle by construction of the control
    own = feat[:, 256:]  # 32-d l3 output; the head l4 maps it to the prediction
    with torch.no_grad():
        pred = net.l4(F.relu(torch.from_numpy(own).to(DEV))).cpu().numpy().ravel() if not EARLY and prior else None
    r2_real = None if pred is None else float(1 - ((y_all - pred) ** 2).sum() / ((y_all - y_all.mean()) ** 2).sum())
    json.dump({"tag": tag, "train_mse": mse, "shuffle": args.shuffle, "r2_vs_real_labels": r2_real, **STOP},
              open(f"{OUT}/stage1_full_{tag}.json", "w"), indent=1)
    if r2_real is not None:
        log(f"R2 of the network's own prediction vs REAL labels (all rows): {r2_real:.4f}")
    log(f"saved stage1_rows_s1s_{tag}.npy")
