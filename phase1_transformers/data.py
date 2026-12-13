"""Phase 1 data: turn CUAD expert-annotated clause spans into three small datasets.

All splits are made at the CONTRACT level (hash of the contract title), so clauses
from the same contract never appear in both train and validation/test.
"""
import json
import random
import re
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUAD_JSON = ROOT / "data" / "CUADv1.json"
SIMPLIFICATIONS = Path(__file__).resolve().parent / "data" / "simplifications.jsonl"
# Qwen sometimes switches to Chinese mid-sentence (65 of 1,999 teacher outputs). Such targets are dropped.
CJK = re.compile(r"[　-〿㐀-鿿豈-﫿＀-￯]")

# Encoder task: the handout's intents (Refund/Privacy/Warranty/Liability) mapped onto CUAD
# categories that exist in B2B contracts. Governing Law is left out on purpose: the phrase
# "governed by the laws of" makes it trivially separable.
CLASSES = ["Cap On Liability",              # ~ Liability
           "Warranty Duration",             # ~ Warranty
           "Termination For Convenience",   # ~ Refund / cancellation
           "Anti-Assignment",
           "Insurance",
           "Audit Rights"]


def load_cuad(path=CUAD_JSON):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["data"]


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def split_of(title, val_pct=10, test_pct=10):
    bucket = zlib.crc32(title.encode("utf-8")) % 100
    if bucket < test_pct:
        return "test"
    if bucket < test_pct + val_pct:
        return "val"
    return "train"


def iter_spans(data):
    """Yield (contract_title, category, clause_text) for every labelled answer span."""
    for contract in data:
        for qa in contract["paragraphs"][0]["qas"]:
            category = qa["id"].split("__")[-1]
            for ans in qa["answers"]:
                yield contract["title"], category, clean(ans["text"])


def classification_data(data, min_words=8, max_words=150):
    """{'train'|'val'|'test': [(clause_text, class_index), ...]}"""
    out, seen = {"train": [], "val": [], "test": []}, set()
    for title, category, text in iter_spans(data):
        if category in CLASSES and min_words <= len(text.split()) <= max_words and text not in seen:
            seen.add(text)
            out[split_of(title)].append((text, CLASSES.index(category)))
    return out


def lm_data(data, min_words=8):
    """Clause texts of every category for next-token LM training. {'train'|'val': [text, ...]}"""
    out, seen = {"train": [], "val": []}, set()
    for title, _, text in iter_spans(data):
        if len(text.split()) >= min_words and text not in seen:
            seen.add(text)
            out["val" if split_of(title, val_pct=10, test_pct=0) == "val" else "train"].append(text)
    return out


def select_clauses_for_simplification(data, n=2000, min_words=15, max_words=80, seed=0):
    """Short-to-medium clauses that the Colab teacher LLM rewrites into plain English."""
    pool, seen = [], set()
    for title, category, text in iter_spans(data):
        if category in ("Document Name", "Parties", "Agreement Date", "Effective Date"):
            continue                                   # names and dates have nothing to simplify
        if min_words <= len(text.split()) <= max_words and text not in seen:
            seen.add(text)
            pool.append({"title": title, "category": category, "clause": text})
    random.Random(seed).shuffle(pool)
    for i, row in enumerate(pool[:n]):
        row["id"] = i
    return pool[:n]


def seq2seq_data(path=SIMPLIFICATIONS):
    """{'train'|'val': [(clause, plain_english), ...]} from the teacher-generated file."""
    out = {"train": [], "val": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if CJK.search(row["simplified"]):          # teacher drifted into Chinese
                continue
            split = "val" if split_of(row["title"], val_pct=10, test_pct=0) == "val" else "train"
            out[split].append((row["clause"], row["simplified"]))
    return out
