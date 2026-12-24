"""
Regenerate Geneformer in silico deletion embeddings with a CORRECTED pipeline (2026-10-15; see delta_tokenizer_check.py).
The stored deltas (kaileyhu/res/perturbed/gf_12L_30M_i2048_SL) fed 95M-dictionary tokens to the 30M model, dropped
the first and last gene from the mean pool, and mix two input versions (Dec 2024 files match no dataset on disk).

Corrected pipeline (one input version for every gene):
  tokenize   omics_expr_hvg_w_SL.h5ad (source of the current dataset) with the 30M dictionaries (gc30M medians, token
             dictionary, Ensembl mapping), no special tokens, 2,048 genes  -> r2_results/regen/tokenized_30M.dataset
  model      gf-12L-30M-i2048, hidden_states[n_layers - 1] (EmbExtractor emb_layer=-1), mean over ALL gene tokens
  deletion   remove the gene's token from the rank list (InSilicoPerturber perturb_type="delete")
  outputs    per cell line the original embedding (once), per (line, gene) the perturbed embedding and the delta
             (original - perturbed), for lines whose input contains the gene (as the ISP filter).
Genes = the 6,237 genes of the stored deltas (= current Stage 1 coverage) present in the 30M dictionary.

    python regen_deltas.py --tokenize                         tokenize all lines (once)
    python regen_deltas.py --shard K --n-shards N [--limit G] embed genes K, K+N, ... -> r2_results/regen/shards/
    python regen_deltas.py --shard 0 --limit 200 --only <pilot genes> --validate   timing run
    python regen_deltas.py --validate                         timing + agreement with delta_tokenizer_check.py (fixed30)
"""
import argparse
import glob
import importlib.util
import json
import os
import shutil
import sys
import time
import types

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

GF = paths.GENEFORMER
_pkg = types.ModuleType("gf_kailey")  # load only Kailey's tokenizer module (her package imports peft/optuna; unused)
_pkg.__path__ = [f"{GF}/geneformer"]
_pkg.ENSEMBL_MAPPING_FILE = f"{GF}/geneformer/ensembl_mapping_dict_gc95M.pkl"
_pkg.GENE_MEDIAN_FILE = f"{GF}/geneformer/gene_median_dictionary_gc95M.pkl"
_pkg.TOKEN_DICTIONARY_FILE = f"{GF}/geneformer/token_dictionary_gc95M.pkl"
sys.modules["gf_kailey"] = _pkg
_spec = importlib.util.spec_from_file_location("gf_kailey.tokenizer", f"{GF}/geneformer/tokenizer.py")
_tk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tk)
from transformers import BertForMaskedLM  # noqa: E402

OUT = paths.DELTAS
H5AD = paths.EXPRESSION_H5AD
D30 = f"{GF}/geneformer/gene_dictionaries_30m"
MODEL = f"{GF}/gf-12L-30M-i2048"
TOKDS = f"{paths.TOKENIZED}/tokenized_30M.dataset"

parser = argparse.ArgumentParser()
parser.add_argument("--tokenize", action="store_true")
parser.add_argument("--shard", type=int)
parser.add_argument("--n-shards", type=int, default=1)
parser.add_argument("--limit", type=int, default=None, help="only the first G genes of this shard (timing)")
parser.add_argument("--batch", type=int, default=16)
parser.add_argument("--genes-file", default=None, help="text file of Ensembl IDs; shard over this list instead of all genes")
parser.add_argument("--only", default=None, help="comma-separated Ensembl IDs to embed first (e.g. the pilot genes)")
parser.add_argument("--validate", action="store_true")
parser.add_argument("--helper", action="store_true", help="process ALL not-yet-done genes in reverse order (helps other shards; collision-safe: atomic writes, done genes skipped)")
parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
parser.add_argument("--model", choices=["30M", "95M"], default="30M",
                    help="30M = option A (30M dictionaries, top 2,048); 95M = option B (gf-12L-95M-i4096 on the 95M tokens, top 4,096, <cls>/<eos> excluded from the pool; Stage 1 genes x viability lines only; coverage_check.py)")
parser.add_argument("--out-sub", default="", help="write to r2_results/regen/<out-sub>/ (benchmarks); default = the main run")
args = parser.parse_args()
RUN = f"{OUT}/{args.out_sub}" if args.out_sub else OUT
os.makedirs(f"{RUN}/shards", exist_ok=True)
start = time.time()


def log(msg):
    print(f"[{time.time() - start:7.0f}s] {msg}", flush=True)


if args.tokenize:
    work = f"{paths.TOKENIZED}/tok_in"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    os.symlink(H5AD, f"{work}/{os.path.basename(H5AD)}")
    tk = _tk.TranscriptomeTokenizer({"patient_id": "patient_id"}, nproc=8, special_token=False, model_input_size=2048,
                                    gene_median_file=f"{D30}/gene_median_dictionary_gc30M.pkl",
                                    token_dictionary_file=f"{D30}/token_dictionary_gc30M.pkl",
                                    gene_mapping_file=f"{D30}/ensembl_mapping_dict_gc30M.pkl")
    tk.tokenize_data(work, paths.TOKENIZED, "tokenized_30M", file_format="h5ad")
    ds = load_from_disk(TOKDS)
    log(f"tokenized {len(ds)} lines, median length {int(np.median(ds['length']))}")
    sys.exit()

SPECIAL = args.model == "95M"
if args.model == "95M":
    TOKDS = f"{paths.TOKENIZED}/tokenized_95M_4096.dataset"  # 95M dictionaries, special tokens, 4,096
    MODEL = f"{GF}/gf-12L-95M-i4096"
    tok = pd.read_pickle(f"{GF}/geneformer/token_dictionary_gc95M.pkl")
    PILOT = f"{paths.RESULTS}/delta_check/deltas_fixed95.npz"
else:
    tok = pd.read_pickle(f"{D30}/token_dictionary_gc30M.pkl")
    PILOT = f"{paths.RESULTS}/delta_check/deltas_fixed30.npz"
# Stage 1 gene set of the reported models; ships with the repository (paths.STAGE1_GENE_FOLDS),
# so the perturbation set no longer comes from a listing of the earlier run's output directory.
_s1 = np.load(paths.STAGE1_GENE_FOLDS)
genes = sorted(g.replace("gene_", "") for g in _s1["genes"])
genes = [g for g in genes if g in tok]
ds = load_from_disk(TOKDS)
if args.model == "95M":  # only what Stage 1 can use: its genes (Gene2vec) and lines (DepMap viability)
    s1_lines = set(_s1["lines"].tolist())
    ds = ds.filter(lambda e: e["patient_id"] in s1_lines)
pids = list(ds["patient_id"])
ids_all = [list(x) for x in ds["input_ids"]]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
model = BertForMaskedLM.from_pretrained(MODEL, output_hidden_states=True).to(dev, dtype=DT).eval()
LAYER = model.config.num_hidden_layers - 1
if dev.type == "cuda":  # larger batches on large GPUs (padding is masked, so results do not depend on the batch size)
    gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    per = 4 if args.model == "95M" else 16  # validated on an 11 GB 2080 Ti
    args.batch = max(args.batch, per * 8 if gb >= 70 else per * 4 if gb >= 40 else args.batch)
    print(f"GPU {torch.cuda.get_device_name(0)} ({gb:.0f} GB): batch {args.batch}", flush=True)


@torch.no_grad()
def embed(seqs):
    """Mean over all (non-padding) gene tokens of hidden_states[LAYER]; batched with an attention mask."""
    out = np.zeros((len(seqs), model.config.hidden_size), np.float32)
    order = np.argsort([-len(s) for s in seqs])  # length-sorted batches: little padding
    for b in range(0, len(seqs), args.batch):
        ix = order[b:b + args.batch]
        L = max(len(seqs[i]) for i in ix)
        x = torch.zeros((len(ix), L), dtype=torch.long)
        m = torch.zeros((len(ix), L), dtype=torch.long)
        for r, i in enumerate(ix):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
            m[r, :len(seqs[i])] = 1
        x, m = x.to(dev), m.to(dev)
        h = model(input_ids=x, attention_mask=m).hidden_states[LAYER]
        h = h.float()  # pool in fp32 whatever the model precision
        pm = m.clone()
        if SPECIAL:  # 95M inputs start with <cls> and end with <eos>: pool over gene tokens only (as EmbExtractor)
            pm[:, 0] = 0
            pm[torch.arange(len(ix), device=dev), m.sum(1) - 1] = 0
        h = (h * pm.unsqueeze(-1)).sum(1) / pm.sum(1, keepdim=True)
        out[ix] = h.float().cpu().numpy()
    return out


orig_path = f"{RUN}/original_embeddings.npy"  # same precision as the deletions
if os.path.exists(orig_path):
    ORIG = np.load(orig_path)
else:
    ORIG = embed(ids_all)
    np.save(orig_path, ORIG)
    pd.Series(pids, name="patient_id").to_csv(f"{RUN}/original_embeddings_lines.csv", index=False)
    log(f"original embeddings {ORIG.shape}")

if args.shard is not None:
    pool = [g.strip() for g in open(args.genes_file)] if args.genes_file else genes
    pool = [g for g in pool if g in tok]
    mine = pool[::-1] if args.helper else pool[args.shard::args.n_shards][: args.limit]
    if args.only:
        first = [g for g in args.only.split(",") if g in tok]
        mine = first + [g for g in mine if g not in first]
    log(f"shard {args.shard}/{args.n_shards}: {len(mine)} genes, device {dev}")
    t0 = time.time()
    for n, g in enumerate(mine):
        f = f"{RUN}/shards/{g}.npz"
        if os.path.exists(f):
            continue
        t = tok[g]
        rows = [i for i, s in enumerate(ids_all) if t in s]
        pert = embed([[x for x in ids_all[i] if x != t] for i in rows])
        if os.path.exists(f):  # another job finished it meanwhile
            continue
        tmp = f"{f[:-4]}.tmp{os.getpid()}.npz"  # write then rename: concurrent jobs never leave a partial file
        np.savez(tmp, lines=np.array([pids[i] for i in rows]), perturbed=pert.astype(np.float32),
                 delta=(ORIG[rows] - pert).astype(np.float32), rank_frac=np.array(
                     [ids_all[i].index(t) / len(ids_all[i]) for i in rows], np.float32))
        os.replace(tmp, f)
        if n % 10 == 0:
            log(f"  {n + 1}/{len(mine)} genes, {len(rows)} lines for {g}, {(time.time() - t0) / (n + 1):.1f} s/gene")
    log(f"shard done: {(time.time() - t0) / max(len(mine), 1):.1f} s/gene")

if args.validate:
    done = sorted(glob.glob(f"{RUN}/shards/*.npz"))
    lines_per_gene = [len(np.load(f)["lines"]) for f in done]
    z = np.load(PILOT, allow_pickle=True)
    idx = {(l, g): i for i, (l, g) in enumerate(zip(z["line"], z["gene"]))}
    cs = []
    for f in done:
        g = os.path.basename(f)[:-4]
        d = np.load(f)
        for l, v in zip(d["lines"], d["delta"]):
            if (l, g) in idx:
                w = z["delta"][idx[(l, g)]]
                cs.append(float(v @ w / np.linalg.norm(v) / np.linalg.norm(w)))
    info = {"genes_done": len(done), "genes_total": len(genes), "median_lines_per_gene": float(np.median(lines_per_gene)),
            "pilot_overlap": len(cs), "pilot_delta_cosine_median": float(np.median(cs)) if cs else None,
            "pilot_delta_cosine_min": float(np.min(cs)) if cs else None}
    json.dump(info, open(f"{RUN}/validate.json", "w"), indent=1)
    log(json.dumps(info))
