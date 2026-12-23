"""
Stage 1 input table from the CORRECTED Geneformer deletion embeddings (Option B: gf-12L-95M-i4096 on 95M-dictionary
tokens, top 4,096 genes; regen_deltas.py --model 95M -> r2_results/regen/b95). Same layout as the current table
(stage1_controls.py --prep -> r2_results/stage1_controls/data), so stage1_controls.py / perpair_mil.py run unchanged:
  keys.csv   patient, gene (gene_<Ensembl>)
  delta.npy  original - perturbed cell embedding (512)        pert.npy  perturbed embedding (512)
  orig.npy   unperturbed cell embedding of the line (512; for the no-deletion control)
  g2v.npy    Gene2vec (128; per gene, copied from the current table, where it is constant within a gene)
  y.npy      DepMap gene effect (CRISPRGeneEffectProcessed, gene symbol -> Ensembl via the gc95M mapping, as
             kaileyhu isp/viability_perturber.py); checked against the current table on shared rows
  folds.npz  row (new random 5-fold, seed 0) / gene / line (the CURRENT gene and line fold assignments, reused)
Rows: Stage 1 genes (4,938) x viability lines (1,021) whose input contains the gene; rows with missing effect dropped.
-> r2_results/stage1_controls_b95/data/

    python build_stage1_b95.py
"""
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths

B = paths.DELTAS
D = paths.ensure(paths.STAGE1_DATA)
NF, FOLD_SEED = 5, 0

_g2v = np.load(paths.GENE2VEC_128)  # ships with the repository; see paths.GENE2VEC_128
G2V = dict(zip(_g2v["genes"], _g2v["X"].astype(np.float32)))

old = pd.read_csv(paths.PRIOR_STAGE1_KEYS)
s1_genes = set(old.gene)
fo = np.load(f"{paths.PRIOR_STAGE1_DATA}/folds.npz")
gene_fold = pd.Series(fo["gene"]).groupby(old.gene.values).first().to_dict()
line_fold = pd.Series(fo["line"]).groupby(old.patient.values).first().to_dict()

ens = pickle.load(open(paths.ENSEMBL_MAPPING, "rb"))
eff = pd.read_csv(paths.DEPMAP_GENE_EFFECT, index_col=0)
eff = eff.rename(columns={c: f"gene_{ens[c.split(' ')[0]]}" for c in eff.columns if c.split(" ")[0] in ens})
eff = eff.loc[:, ~eff.columns.duplicated()]

lines_b = pd.read_csv(f"{B}/original_embeddings_lines.csv").patient_id.to_numpy()
ORIG = np.load(f"{B}/original_embeddings.npy")
opos = {l: i for i, l in enumerate(lines_b)}

files = sorted(glob.glob(f"{B}/shards/*.npz"))
plan, n = [], 0
for f in files:
    g = "gene_" + os.path.basename(f)[:-4]
    if g not in s1_genes:  # e.g. the benchmark-copied pilot gene
        continue
    z = np.load(f)
    ls = z["lines"]
    yv = eff.reindex(index=ls)[g].to_numpy(np.float32) if g in eff.columns else np.full(len(ls), np.nan, np.float32)
    keep = ~np.isnan(yv)
    plan.append((f, g, keep))
    n += int(keep.sum())
print(f"{len(plan)} genes, {n} rows", flush=True)

mm = {k: np.lib.format.open_memmap(f"{D}/{k}.npy", mode="w+", dtype=np.float32, shape=(n, 512))
      for k in ["delta", "pert", "orig"]}
g2v = np.lib.format.open_memmap(f"{D}/g2v.npy", mode="w+", dtype=np.float32, shape=(n, 128))
y = np.empty(n, np.float32)
keys_p, keys_g = [], []
s = 0
dropped = 0
for f, g, keep in plan:
    z = np.load(f)
    ls = z["lines"][keep]
    m = len(ls)
    dropped += int((~keep).sum())
    if m == 0:
        continue
    mm["delta"][s:s + m] = z["delta"][keep]
    mm["pert"][s:s + m] = z["perturbed"][keep]
    mm["orig"][s:s + m] = ORIG[[opos[l] for l in ls]]
    g2v[s:s + m] = G2V[g]
    y[s:s + m] = eff.loc[ls, g].to_numpy(np.float32)
    keys_p += list(ls)
    keys_g += [g] * m
    s += m
assert s == n
for a in list(mm.values()) + [g2v]:
    a.flush()
np.save(f"{D}/y.npy", y)
k = pd.DataFrame({"patient": keys_p, "gene": keys_g})
k.to_csv(f"{D}/keys.csv", index=False)

# viability consistency with the current table on shared (line, gene) rows
cur = old.assign(y=np.load(f"{paths.PRIOR_STAGE1_DATA}/y.npy")).merge(k.assign(y_new=y), on=["patient", "gene"])
vdiff = float(np.abs(cur.y - cur.y_new).max()) if len(cur) else None

rng = np.random.default_rng(FOLD_SEED)
fold = {"row": np.arange(n) % NF}
rng.shuffle(fold["row"])
fold["gene"] = k.gene.map(gene_fold).to_numpy()
fold["line"] = k.patient.map(line_fold).to_numpy()
assert not np.isnan(fold["gene"].astype(float)).any() and not np.isnan(fold["line"].astype(float)).any()
fold = {a: b.astype(np.int64) for a, b in fold.items()}
np.savez(f"{D}/folds.npz", **fold)
info = {"rows": n, "genes": int(k.gene.nunique()), "lines": int(k.patient.nunique()), "rows_dropped_missing_effect": dropped,
        "rows_shared_with_current": int(len(cur)), "viability_max_abs_diff_vs_current": vdiff,
        "fold_sizes": {a: np.bincount(b).tolist() for a, b in fold.items()},
        "g2v_constant_within_gene_check": "copied per gene from the current table"}
json.dump(info, open(f"{D}/prep.json", "w"), indent=1)
print(json.dumps(info, indent=1))
