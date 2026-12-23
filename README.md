> **This repository has moved.** CILANTRO-SL is now developed at
> **[ma-compbio-lab/CILANTRO-SL](https://github.com/ma-compbio-lab/CILANTRO-SL)**, which is the
> version that accompanies the manuscript. This copy is kept for links in earlier drafts and is
> not updated.

# Overview of Cilantro-SL
![Cilantro-SL overview](cilantro-fig1.png)

Cilantro-SL is a two-stage framework for predicting SL gene pairs that decouples viability-aware single-gene KO representation learning from pairwise SL classification with conformal calibration for rigorous uncertainty quantification. This separation allows the model to first learn transferable perturbation-aware representations and then reuse them flexibly for generalization tasks.
1. **Viability pretraining:** Utilizes a scFM, Geneformer, to generate perturbed and unperturbed embeddings for (cell x gene) combinations to construct a *delta embedding*. The delta embedding is then conditioned on a gene embedding through feature-wise linear modulation (FiLM) to predict gene knockout viability, creating a *viability embedding*.
2. **SL classification:** Takes in a pair of viability embeddings to predict SL/non-SL relationships with calibrated uncertainty measurements through conformal prediction. Classifier scores are converted into calibrated outputs via conformal prediction with corresponding confidence scores, yielding high-confidence SL candidates for experimental testing.

This repository holds the code for the revised manuscript. Stage 2 is attention-based multiple-instance
learning over cell lines, and conformal prediction is label-conditional (Mondrian); both differ from the
earlier version of this repository.

## Repository layout

```
paths.py                      every input and output location, overridable by environment variable
stage1/                       viability pretraining
  tokenize_lines.py             Geneformer rank-value encoding of each cell line
  regen_deltas.py               in silico gene deletion -> delta embeddings
  build_stage1_table.py         align deltas, gene prior and DepMap gene effect into one table
  train_stage1.py               FiLM viability regression; --full writes the Stage 1 table Stage 2 reads
  token_embeddings.py           contextual token embedding of each deleted gene (delta decomposition)
stage2/                       pairwise SL prediction
  build_folds.py                five-fold Pair-holdout / Gene-holdout splits from a pair list
  build_splits.py               rebuild a split's rows against the Stage 1 coverage
  perpair_mil.py                the MIL classifier: encoder, attention pooling, pair head
conformal/
  conformal_prediction.py       label-conditional conformal p-values, coverage, prediction sets
nn_helpers/                   networks and training loops shared by both stages
isp/, input_setup/, utils/    Geneformer perturbation wrapper and input assembly
notebooks/                    the earlier end-to-end walkthrough
```

## Installation

We recommend using **Anaconda** to manage your environment. If you haven't already, refer to the [Anaconda webpage](https://www.anaconda.com/) for installation instructions.

```
conda env create -f environment.yml
conda activate cilantro_sl
```

The solve needs conda's libmamba solver, which is the default from conda 23.10 onward; on an older
conda add `--solver=libmamba`. The environment was built and the code imported under it on Python
3.8.20 with torch 2.0.1 (CUDA 11.7).

Geneformer is needed for the deletion embeddings. The modified Geneformer can be found
[here](https://github.com/kaileyhh/geneformer); clone it and point `GENEFORMER_DIR` at it.

## Input data

`paths.py` lists every file the pipeline reads and writes, and each location can be overridden:

```
export CILANTRO_SL_DATA=/path/to/inputs
export CILANTRO_SL_RESULTS=/path/to/outputs
export GENEFORMER_DIR=/path/to/Geneformer
```

Required inputs:

| File | Source |
| --- | --- |
| `depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv` | DepMap, bulk RNA-seq (log2 TPM + 1) |
| `depmap/CRISPRGeneEffectProcessed.csv` | DepMap, CRISPR gene effect (Chronos) |
| `depmap/omics_expr_hvg_w_SL.h5ad` | the above expression restricted to the feature gene set, `obs["patient_id"]` = cell line |
| `synlethdb/Human_SL.csv` | SynLethDB 2.0, SL pairs |
| `synlethdb/Human_nonSL.csv` | SynLethDB 2.0, experimentally annotated non-SL pairs (negative sampling) |
| `gene2vec/gene2vec_dim_200_iter_9_w2v.txt` | Gene2vec (only needed to derive priors for genes outside `data/gene2vec_128.npz`) |
| `gf-12L-95M-i4096/` and the `gc95M` dictionaries | Geneformer |

## Running the pipeline

### Stage 1: single-gene knockout viability pretraining

Stage 1 uses the `gf-12L-95M-i4096` checkpoint with the Genecorpus-95M dictionaries and a
4,096-token input, giving the 5× negative-sampling benchmark that is the paper's primary
evaluation.

```
python stage1/tokenize_lines.py
python stage1/regen_deltas.py --model 95M --shard K --n-shards N      # one job per shard
python stage1/build_stage1_table.py
python stage1/train_stage1.py --full --input delta_g2v --data-tag b95 --seed S    # S = 0, 1, 2
```

Four small files ship with the repository so that the pipeline reproduces the reported models and
the evaluated benchmark rather than an equivalent pipeline with different draws. The first two are
keyed by `gene_<Ensembl id>`; the pair lists are `{(gene 1 symbol, gene 2 symbol): is_SL}` dicts:

| File | Contents |
| --- | --- |
| `data/gene2vec_128.npz` | the 128-d Gene2vec prior for each of the 4,908 Stage 1 genes, as the reported models were conditioned on |
| `data/stage1_gene_line_folds.npz` | the 4,908 Stage 1 genes and 1,021 cell lines with the cross-validation fold each was assigned to |
| `data/pairs_nsm_exp_5x.pkl` | the evaluated pair list at 5:1 negatives — 152,459 pairs, 22,081 SL (primary benchmark) |
| `data/pairs_nsm_exp_1x.pkl` | the same positives at 1:1 negatives — 44,162 pairs (secondary benchmark) |

The Stage 1 gene set is those genes with a Geneformer deletion embedding, a DepMap viability
measurement and a Gene2vec prior all available; it is distributed as data because it was fixed by the
original run and is not re-derived by the code here. The gene- and cell-line-holdout fold
assignments were likewise drawn once: re-drawing them gives a valid 5-fold split, but not the one
behind the published cross-validation figures. Row-level folds are regenerated from `FOLD_SEED = 0`
and need no stored assignment.

The last command trains on all (cell line, gene) observations and writes
`results/stage1_tables/stage1_rows_s1s_b95_delta_g2v_s<S>.npy`, whose first 256 columns are the
FiLM-conditioned representation that Stage 2 consumes and whose last 32 are the regression head's
penultimate layer. Cross-validated viability prediction (observation-level and cell-line holdout) is
`train_stage1.py --cv --input delta_g2v --scheme row|gene|line --fold k`.

### Stage 2: pairwise SL prediction

```
python stage2/build_folds.py --pairs data/pairs_nsm_exp_5x.pkl --out-dir $CILANTRO_SL_RESULTS/splits/gene_holdout_5x
python stage2/build_splits.py --src gene_holdout_5x --out-dir $CILANTRO_SL_RESULTS/splits/gene_holdout_5x_b95

python stage2/perpair_mil.py --fold K --seed S \
    --pool attention --k-train 32 --features film --sym --lr 1e-4 \
    --stage1-table stage1_rows_s1s_b95_delta_g2v_s0 \
    --split $CILANTRO_SL_RESULTS/splits/gene_holdout_5x_b95/fold{i}.pkl \
    --val-mode genes --out-subdir stage2_gene_holdout
```

`build_folds.py` takes the (cell line, gene) coverage that decides a fold's rows from this run's
Stage 1 keys (`--stage1-keys`, default `results/stage1_data/keys.csv`). Its `--layers` option, which
takes the coverage from a viability-embedding HDF table instead and writes 64 embedded feature
columns into each split, is needed only by `perpair_mil.py --features viability`; the reported runs
use `--features film`, which reads the Stage 1 table directly.

Building the 5x gene-holdout folds takes about 3 minutes and peaks near 8 GB, writing roughly 6 GB
of intermediate splits; `build_splits.py` then reduces these to the columns Stage 2 reads.

The pair lists above are the evaluated benchmark. `notebooks/3_sampler.ipynb` documents how they
were constructed: SynLethDB positives, pairs annotated both SL and non-SL dropped, and negatives
filled from the most anti-correlated DepMap expression pairs until the target ratio is reached,
restricted to genes carrying a Geneformer embedding and an Ensembl mapping.

Run all five folds and five seeds. For Pair-holdout, build the folds with `--pair-split`, pass
`--val-mode pairs`, and use `--out-subdir stage2_pair_holdout`. `--additive` is the no-interaction
control, and `--row-scores` additionally writes a score for every (cell line, pair) row, which is how
the cell-line-specific predictions are obtained.

### Conformal prediction

```
python conformal/conformal_prediction.py --setting pair --run-subdir stage2_pair_holdout
python conformal/conformal_prediction.py --setting gene --run-subdir stage2_gene_holdout
```

Per fold a random 10% of held-out pairs becomes the calibration set, fixed across the five seeds;
p-values and prediction sets are computed per seed and averaged. Outputs land in `results/conformal/`.
By default the script evaluates every held-out pair of the run; `--pairs` restricts it to a given list.

## Correspondence with the manuscript

| Methods | Code |
| --- | --- |
| Delta embedding ΔX = X − X′ from the penultimate layer | `stage1/regen_deltas.py` |
| Projection to 256, FiLM from the 128-d gene prior | `nn_helpers/net_layers.py`, `FiLMNet(protein_size=128)` |
| Regression head 256 → 64 → 32 → 1, MSE, 100 epochs, Adam lr 1e-3, batch 512 | `stage1/train_stage1.py` |
| Viability embedding V ∈ R²⁵⁶ before the regression head | `train_stage1.py --full` (first 256 columns) |
| Shared MLP 512 → 128 → 32, attention 32 → 16 → 1 (tanh), head 32 → 16 → 1 | `stage2/perpair_mil.py`, `MIL` |
| Class-weighted BCE, 60 epochs, Adam lr 1e-4, 128 pairs, 32 instances per pair | `perpair_mil.py` defaults with `--lr 1e-4` |
| Checkpoint on maximum validation AUPR + AUROC | `perpair_mil.py` training loop |
| Label-conditional conformal p-values, prediction sets at α | `conformal/conformal_prediction.py` |
