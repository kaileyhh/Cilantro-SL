"""
Step 1 of Stage 1: Geneformer rank-value encoding of every DepMap cell line.

Each cell line's bulk RNA-seq profile is tokenized with the Genecorpus-95M dictionaries, with
<cls>/<eos> special tokens and a 4,096-token input, which is what the gf-12L-95M-i4096 checkpoint
expects. Genes are ranked by expression normalized to the corpus medians and the top-ranked genes
up to the input length are kept; the deletion step (regen_deltas.py) can only act on a gene that
appears in a line's token sequence.

Input   paths.EXPRESSION_H5AD    expression restricted to the feature gene set, with obs["patient_id"]
Output  paths.TOKENIZED/tokenized_95M_4096.dataset

    python stage1/tokenize_lines.py

(Extracted from the revision's coverage_check.py, which compared this encoding with the earlier
2,048-token one; see the README on which encoding the reported results use.)
"""
import importlib.util
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

OUT_NAME = "tokenized_95M_4096"
dest = f"{paths.TOKENIZED}/{OUT_NAME}.dataset"
if os.path.exists(dest):
    print(f"{dest} already exists; nothing to do")
    sys.exit()

# Load only Geneformer's tokenizer module: importing the package pulls in peft/optuna, unused here.
_pkg = types.ModuleType("gf_tokenizer_pkg")
_pkg.__path__ = [f"{paths.GENEFORMER}/geneformer"]
_pkg.ENSEMBL_MAPPING_FILE = paths.ENSEMBL_MAPPING
_pkg.GENE_MEDIAN_FILE = paths.GENE_MEDIAN_FILE
_pkg.TOKEN_DICTIONARY_FILE = paths.TOKEN_DICTIONARY
sys.modules["gf_tokenizer_pkg"] = _pkg
spec = importlib.util.spec_from_file_location("gf_tokenizer_pkg.tokenizer", f"{paths.GENEFORMER}/geneformer/tokenizer.py")
tk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tk)

# The tokenizer reads a directory, so give it one holding just the expression file.
work = paths.ensure(f"{paths.TOKENIZED}/input")
link = f"{work}/{os.path.basename(paths.EXPRESSION_H5AD)}"
if not os.path.exists(link):
    os.symlink(paths.EXPRESSION_H5AD, link)

paths.ensure(paths.TOKENIZED)
tk.TranscriptomeTokenizer({"patient_id": "patient_id"}, nproc=8, special_token=True,
                          model_input_size=4096).tokenize_data(work, paths.TOKENIZED, OUT_NAME, file_format="h5ad")
print(f"wrote {dest}")
