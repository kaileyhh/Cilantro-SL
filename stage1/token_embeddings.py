"""
Contextual token embedding of each deleted gene in the UNPERTURBED Geneformer pass (b95: gf-12L-95M-i4096, fp32,
hidden_states[n_layers - 1], as regen_deltas.py --model 95M). One forward pass per cell line (1,021 passes).

Why: with mean pooling over the n gene tokens, the stored delta (original - perturbed) splits exactly into
    delta = (h_g - orig) / (n - 1)  +  (1 / (n - 1)) * sum_{j != g} (h_j - h'_j)
            removal term T              context term K (how deleting g changes the other genes' embeddings)
where h_g is the deleted gene's own token embedding in the unperturbed pass. T is fixed by the removed token; only K
reflects the rest of the cell's response. deletion_token_test.py decodes gene identity from each.

    python token_embeddings_b95.py  -> r2_results/regen/b95/token_h.npy (rows of stage1_controls_b95/data/keys.csv),
                                       token_n.csv (gene tokens per line), token_check.json (orig recomputed vs stored)
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from transformers import BertForMaskedLM

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths

GF = paths.GENEFORMER
RUN = paths.DELTAS
keys = pd.read_csv(f"{paths.STAGE1_DATA}/keys.csv")
keys["ens"] = keys["gene"].str.replace("gene_", "", regex=False)
tok = pd.read_pickle(paths.TOKEN_DICTIONARY)
ds = load_from_disk(f"{paths.TOKENIZED}/tokenized_95M_4096.dataset")
lines = set(keys.patient)
ds = ds.filter(lambda e: e["patient_id"] in lines)
ORIG = np.load(f"{RUN}/original_embeddings.npy")
orig_ids = pd.read_csv(f"{RUN}/original_embeddings_lines.csv").patient_id.tolist()
orig_of = dict(zip(orig_ids, ORIG))

dev = torch.device("cuda")
model = BertForMaskedLM.from_pretrained(f"{GF}/gf-12L-95M-i4096", output_hidden_states=True).to(dev).eval()
LAYER = model.config.num_hidden_layers - 1
H = np.lib.format.open_memmap(f"{RUN}/token_h.npy", mode="w+", dtype=np.float32, shape=(len(keys), model.config.hidden_size))
rows_of = keys.groupby("patient").apply(lambda d: (d.index.to_numpy(), d.ens.map(tok).to_numpy()))
ns, cos = {}, []
with torch.no_grad():
    for n, (pid, ids) in enumerate(zip(ds["patient_id"], ds["input_ids"])):
        h = model(input_ids=torch.tensor([ids], device=dev)).hidden_states[LAYER][0].float().cpu().numpy()
        h = h[1:-1]                                                # gene tokens only (<cls>, <eos> excluded, as the pool)
        g_ids = list(ids[1:-1])
        ns[pid] = len(g_ids)
        o = h.mean(0)
        r = orig_of[pid]
        cos.append(float(o @ r / np.linalg.norm(o) / np.linalg.norm(r)))
        pos = {t: i for i, t in enumerate(g_ids)}
        idx, toks = rows_of[pid]
        H[idx] = h[[pos[t] for t in toks]]
        if n % 100 == 0:
            print(n, pid, len(g_ids), f"cos(orig recomputed, stored) {cos[-1]:.6f}", flush=True)
H.flush()
pd.Series(ns, name="n_gene_tokens").rename_axis("patient").to_csv(f"{RUN}/token_n.csv")
json.dump({"lines": len(ns), "orig_cos_min": min(cos), "orig_cos_median": float(np.median(cos))},
          open(f"{RUN}/token_check.json", "w"), indent=1)
print("done", len(ns), "lines; orig cos min", min(cos))
