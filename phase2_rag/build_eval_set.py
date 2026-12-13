"""Build the fixed 40-question evaluation benchmark from CUAD's expert answer spans.

  python -m phase2_rag.build_eval_set

34 answerable questions: (contract, category) pairs where CUAD marks a clause. The gold chunk
IDs are the chunks whose character range overlaps a CUAD answer span (exact offsets, see ingest.py).
6 unanswerable questions: 3 off-topic, 3 about topics the contracts do not cover.

Eligibility labels and exception keywords are hand-written in data/eval_labels.json (keyed by
question id) and merged here. This set is never used for training (Phase 3 uses other contracts).
"""
import json
import random
from collections import Counter

from phase2_rag import config as C
from phase2_rag.ingest import build_corpus, load_cuad, select_contracts

# Eligibility-style phrasings: (direct, inverse). Picks alternate between them so that "Yes" is not
# always the right answer (every answerable question is about a clause CUAD marks as PRESENT).
# Phase 3 training uses DIFFERENT phrasings (phase3_peft/build_instructions.py).
EVAL_TEMPLATES = {
    "Anti-Assignment": ("Under the {doc}, can a party assign or transfer the agreement to a third party without the other party's consent?",
                        "Under the {doc}, is a party free to assign the agreement to anyone without restriction?"),
    "Termination For Convenience": ("Under the {doc}, can a party terminate the agreement for convenience, without having to show cause?",
                                    "Under the {doc}, are the parties locked in for the full term, with no right to terminate without cause?"),
    "Cap On Liability": ("Under the {doc}, is a party's liability for damages capped or limited?",
                         "Under the {doc}, can a party be held liable for unlimited damages of every kind?"),
    "Renewal Term": ("Does the {doc} renew automatically after its initial term ends?",
                     "Does the {doc} simply end at the close of its initial term, with no automatic renewal?"),
    "Exclusivity": ("Under the {doc}, is either party bound by an exclusivity obligation?",
                    "Under the {doc}, are both parties free to deal with any other partner without exclusivity limits?"),
    "Audit Rights": ("Under the {doc}, does a party have the right to audit or inspect the other party's books and records?",
                     "Under the {doc}, are a party's books and records closed to inspection by the other party?"),
    "Insurance": ("Under the {doc}, is a party required to maintain insurance coverage?",
                  "Under the {doc}, are the parties free of any obligation to carry insurance?"),
    "Non-Compete": ("Under the {doc}, is a party restricted from competing with the other party?",
                    "Under the {doc}, is each party free to work with competitors of the other party?"),
}
# (category, title prefix) pairs whose CUAD span cannot answer our question; skipped with the reason.
EXCLUDE = {("Renewal Term", "FulucaiProductionsLtd"): "span is a form field ('Perpetual ... Other: 2 years') with no renewal wording",
           ("Audit Rights", "STWRESOURCESHOLDINGCORP"): "span grants access to premises, not to books or records"}
QUOTA = {"Anti-Assignment": 5, "Termination For Convenience": 5, "Cap On Liability": 4, "Renewal Term": 4,
         "Exclusivity": 4, "Audit Rights": 4, "Insurance": 4, "Non-Compete": 4}          # 34 answerable
OFF_TOPIC = ["What is the capital of Australia?",
             "Give me a recipe for chocolate chip cookies.",
             "Who won the 2018 FIFA World Cup?"]
ABSENT_TOPIC = ["Under the {doc}, how many hours does a party have to notify regulators of a personal data breach under GDPR?",
                "Under the {doc}, can a retail consumer return a purchased product for a full refund within 30 days?",
                "Under the {doc}, how many weeks of paid parental leave do employees receive?"]
SEED = 11


def gold_chunk_ids(chunks, doc_id, spans):
    """Chunks of `doc_id` whose [char_start, char_end) overlaps any gold span."""
    return [c["chunk_id"] for c in chunks if c["doc_id"] == doc_id and
            any(c["char_start"] < s["char_end"] and s["char_start"] < c["char_end"] for s in spans)]


def category_spans(contract, category):
    for qa in contract["paragraphs"][0]["qas"]:
        if qa["id"].split("__")[-1] == category:
            return [{"text": a["text"], "char_start": a["answer_start"], "char_end": a["answer_start"] + len(a["text"])}
                    for a in qa["answers"]]
    return []


def main():
    contracts = select_contracts(load_cuad())
    docs, chunks = build_corpus(contracts)
    usage, rows = Counter(), []
    for category, quota in QUOTA.items():
        rng = random.Random(f"{SEED}-{category}")                     # per-category RNG: an exclusion only affects its category
        candidates = [(d, c) for d, c in zip(docs, contracts) if category_spans(c, category)
                      and not any(cat == category and c["title"].startswith(p) for cat, p in EXCLUDE)]
        rng.shuffle(candidates)
        candidates.sort(key=lambda dc: usage[dc[0]["doc_id"]])        # spread questions across contracts
        for j, (doc, contract) in enumerate(candidates[:quota]):
            usage[doc["doc_id"]] += 1
            spans = category_spans(contract, category)
            polarity = "direct" if j % 2 == 0 else "inverse"
            template = EVAL_TEMPLATES[category][j % 2]
            rows.append({"category": category, "polarity": polarity, "doc_id": doc["doc_id"], "doc_name": doc["doc_name"],
                         "question": template.format(doc=doc["doc_name"]), "answerable": True,
                         "gold_spans": spans, "gold_chunk_ids": gold_chunk_ids(chunks, doc["doc_id"], spans)})
    for q in OFF_TOPIC:
        rows.append({"category": "Off-topic", "polarity": None, "doc_id": None, "doc_name": None, "question": q,
                     "answerable": False, "gold_spans": [], "gold_chunk_ids": []})
    for template, doc in zip(ABSENT_TOPIC, random.Random(SEED).sample(docs, len(ABSENT_TOPIC))):
        rows.append({"category": "Absent topic", "polarity": None, "doc_id": doc["doc_id"], "doc_name": doc["doc_name"],
                     "question": template.format(doc=doc["doc_name"]), "answerable": False,
                     "gold_spans": [], "gold_chunk_ids": []})

    labels_path = C.DATA_DIR / "eval_labels.json"
    labels = json.load(open(labels_path, encoding="utf-8")) if labels_path.exists() else {}
    for i, row in enumerate(rows, start=1):
        row["id"] = f"Q{i:02d}"
        if not row["answerable"]:
            row.update(eligibility="Insufficient evidence", exception_keywords=[], label_note="unanswerable by design",
                       label_verified="by design")
        else:
            lab = labels.get(row["id"], {})
            row.update(eligibility=lab.get("eligibility"), exception_keywords=lab.get("exception_keywords", []),
                       label_note=lab.get("note", "UNLABELLED"), label_verified=lab.get("verified"))
    C.DATA_DIR.mkdir(exist_ok=True)
    ordered = [{k: r[k] for k in ["id", "question", "category", "polarity", "doc_id", "doc_name", "answerable", "eligibility",
                                  "exception_keywords", "gold_chunk_ids", "gold_spans", "label_note", "label_verified"]} for r in rows]
    with open(C.DATA_DIR / "eval_set.json", "w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=1, ensure_ascii=False)
    print(f"{len(rows)} questions ({sum(r['answerable'] for r in rows)} answerable), "
          f"{sum(1 for r in rows if r['answerable'] and r['eligibility'] is None)} still unlabelled; "
          f"{len(usage)} contracts used; eligibility counts: {Counter(r['eligibility'] for r in rows)}")


if __name__ == "__main__":
    main()
