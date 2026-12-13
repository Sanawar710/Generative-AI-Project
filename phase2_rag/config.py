"""Every tunable value of the RAG pipeline lives here, so runs differ only by what is changed here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
CUAD_JSON = ROOT / "data" / "CUADv1.json"
DATA_DIR = HERE / "data"          # eval set + labels (fixed, never used for training)
INDEX_DIR = HERE / "index"        # chunks + FAISS index (rebuilt by `python -m phase2_rag.index`)
OUT_DIR = HERE / "outputs"        # metrics, plots, generations

# ---- corpus selection: 40 shorter CUAD contracts that carry real page-number lines
N_CONTRACTS = 40
MIN_WORDS, MAX_WORDS = 1000, 5000
MIN_PAGE_MARKERS = 2              # page metadata then comes from the document, not an estimate
MIN_EVAL_CATEGORIES = 3           # contract must contain >= 3 of the 8 categories we ask about (45 qualify)
SELECTION_SEED = 7
EVAL_CATEGORIES = ["Anti-Assignment", "Termination For Convenience", "Cap On Liability", "Renewal Term",
                   "Exclusivity", "Audit Rights", "Insurance", "Non-Compete"]

# ---- chunking (words). 180 words ~ 240 bge tokens, well under bge's 512-token limit.
CHUNK_WORDS = 180
CHUNK_OVERLAP = 40
MIN_SECTION_WORDS = 40            # sections shorter than this are merged into the next one

# ---- retrieval
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "   # bge query prefix
TOP_K = 5
RETRIEVAL_MODE = "dense"          # "dense" or "hybrid" (BM25 + dense, reciprocal rank fusion)
RRF_K = 60                        # standard RRF constant (Cormack et al., 2009)
HYBRID_POOL = 20                  # candidates taken from each retriever before fusion

# Top-1 dense cosine below this -> "Insufficient evidence" without calling the LLM.
# Chosen by `python -m phase2_rag.evaluate calibrate` on a separate calibration query set
# (see outputs/threshold_calibration.json); never tuned on the eval set.
SIM_THRESHOLD = 0.656             # midpoint of the gap: max off-topic 0.620, min in-domain 0.692 (30 + 30 queries)

# ---- generation (the same base model is fine-tuned in Phase 3)
LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW_TOKENS = 320
JUDGE_NAME = "Qwen/Qwen2.5-7B-Instruct"   # LLM-as-judge for faithfulness (4-bit on Colab)
