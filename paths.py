"""
Filesystem locations CILANTRO-SL reads and writes.

Every path below can be overridden with the matching environment variable, so no script
carries an absolute path to one machine. The defaults put inputs under ``data/`` and all
generated files under ``results/`` inside the repository.

    export CILANTRO_SL_DATA=/path/to/inputs          # DepMap, SynLethDB, Gene2vec
    export CILANTRO_SL_RESULTS=/path/to/outputs      # embeddings, Stage 1 tables, Stage 2 runs
    export GENEFORMER_DIR=/path/to/Geneformer        # clone with the pretrained checkpoints

Inputs the pipeline expects (see README for how to obtain each):

  $CILANTRO_SL_DATA/
    depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv   bulk RNA-seq, log2(TPM + 1)
    depmap/CRISPRGeneEffectProcessed.csv                   CRISPR gene effect (Chronos)
    depmap/omics_expr_hvg_w_SL.h5ad                        expression restricted to the feature gene set
    synlethdb/Human_SL.csv                                 SynLethDB 2.0 SL pairs with evidence sources
    synlethdb/Human_nonSL.csv                              SynLethDB 2.0 experimentally annotated non-SL pairs
    gene2vec/gene2vec_dim_200_iter_9_w2v.txt               pretrained Gene2vec embeddings

  $GENEFORMER_DIR/
    gf-12L-95M-i4096/                                      pretrained Geneformer checkpoint
    geneformer/token_dictionary_gc95M.pkl                  token dictionary, median file, Ensembl map
    geneformer/gene_median_dictionary_gc95M.pkl
    geneformer/ensembl_mapping_dict_gc95M.pkl
"""
import os

_env = os.environ.get
ROOT = os.path.dirname(os.path.abspath(__file__))

DATA = _env("CILANTRO_SL_DATA", f"{ROOT}/data")
RESULTS = _env("CILANTRO_SL_RESULTS", f"{ROOT}/results")
GENEFORMER = _env("GENEFORMER_DIR", f"{ROOT}/Geneformer")

# --- inputs -----------------------------------------------------------------
DEPMAP_EXPRESSION = f"{DATA}/depmap/OmicsExpressionProteinCodingGenesTPMLogp1.csv"
DEPMAP_GENE_EFFECT = f"{DATA}/depmap/CRISPRGeneEffectProcessed.csv"
EXPRESSION_H5AD = f"{DATA}/depmap/omics_expr_hvg_w_SL.h5ad"
SYNLETHDB_SL = f"{DATA}/synlethdb/Human_SL.csv"
SYNLETHDB_NONSL = f"{DATA}/synlethdb/Human_nonSL.csv"
GENE2VEC = f"{DATA}/gene2vec/gene2vec_dim_200_iter_9_w2v.txt"
# The 128-d Gene2vec vectors the reported models were conditioned on, one per Stage 1 gene.
# These ship with the repository rather than being refit, so that a PCA refit cannot land on a
# different rotation and silently change the FiLM conditioning. Keyed by gene_<Ensembl id>.
GENE2VEC_128 = f"{ROOT}/data/gene2vec_128.npz"
# Stage 1 gene set and the gene / cell-line fold assignments of the reported models (ships here).
STAGE1_GENE_FOLDS = f"{ROOT}/data/stage1_gene_line_folds.npz"
# The evaluated gene-pair lists: SynLethDB positives with NSM_Exp negatives (the most
# anti-correlated DepMap expression pairs) at the two negative-to-positive ratios reported.
# {(gene 1 symbol, gene 2 symbol): is_SL}. These ship with the repository so that Stage 2
# evaluates the benchmark of the paper rather than an equivalent draw; notebooks/3_sampler.ipynb
# documents how they were constructed.
PAIRS_5X = f"{ROOT}/data/pairs_nsm_exp_5x.pkl"   # 152,459 pairs: 22,081 SL, 130,378 non-SL
PAIRS_1X = f"{ROOT}/data/pairs_nsm_exp_1x.pkl"   #  44,162 pairs: 22,081 SL,  22,081 non-SL

# Geneformer checkpoint and dictionaries (95M corpus, 4,096-token input; see README)
GENEFORMER_MODEL = f"{GENEFORMER}/gf-12L-95M-i4096"
TOKEN_DICTIONARY = f"{GENEFORMER}/geneformer/token_dictionary_gc95M.pkl"
GENE_MEDIAN_FILE = f"{GENEFORMER}/geneformer/gene_median_dictionary_gc95M.pkl"
ENSEMBL_MAPPING = f"{GENEFORMER}/geneformer/ensembl_mapping_dict_gc95M.pkl"

# --- generated --------------------------------------------------------------
TOKENIZED = f"{RESULTS}/tokenized"            # Geneformer rank-value encodings per cell line
DELTAS = f"{RESULTS}/deltas"                  # in silico deletion embeddings (stage1/regen_deltas.py)
STAGE1_DATA = f"{RESULTS}/stage1_data"        # aligned delta / prior / target table (build_stage1_table.py)
STAGE1_TABLES = f"{RESULTS}/stage1_tables"    # per-(line, gene) Stage 1 outputs (extract_stage1_rows.py)
STAGE1_CV = f"{RESULTS}/stage1_cv"            # Stage 1 cross-validation predictions (train_stage1.py --cv)
STAGE2_RUNS = f"{RESULTS}/stage2_runs"        # Stage 2 fold scores and checkpoints (perpair_mil.py)
CONFORMAL = f"{RESULTS}/conformal"            # coverage and prediction-set tables
MODELS = f"{RESULTS}/models"                  # trained Stage 1 networks
SPLITS = f"{RESULTS}/splits"                  # cross-validation fold files (stage2/build_splits.py)


# --- artifacts of the earlier (pre-correction) pipeline run ------------------
# Stage 1 no longer needs these: its gene set, Gene2vec priors and fold assignments ship with the
# repository (GENE2VEC_128, STAGE1_GENE_FOLDS). They remain for two paths that still read the
# earlier run: stage2/build_folds.py --layers, whose per-(line, gene) viability embeddings set each
# fold's rows, and train_stage1.py --prep, the superseded pre-correction table builder.
PRIOR_STAGE1_TABLES = _env("CILANTRO_SL_PRIOR_TABLES", f"{DATA}/prior_run/gene2vec_df")
PRIOR_STAGE1_DATA = _env("CILANTRO_SL_PRIOR_DATA", f"{DATA}/prior_run/stage1_data")
PRIOR_STAGE1_KEYS = f"{PRIOR_STAGE1_DATA}/keys.csv"
PRIOR_DELTAS = _env("CILANTRO_SL_PRIOR_DELTAS", f"{DATA}/prior_run/subtracted_embs")


def ensure(*dirs):
    """Create the given directories if they do not exist; returns the first."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs[0] if dirs else None
