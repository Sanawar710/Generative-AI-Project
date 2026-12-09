"""Evaluation for Phase 2 (also reused by the Phase 3 ablation).

  python -m phase2_rag.evaluate calibrate     # choose SIM_THRESHOLD on a separate calibration set
  python -m phase2_rag.evaluate retrieval     # Recall@k / MRR: dense vs hybrid, plus chunk-size ablation
  python -m phase2_rag.evaluate generation --records outputs/generations_base.jsonl

Retrieval metrics use the 34 answerable eval questions. A question counts as a hit at k if ANY of
its gold chunks is in the top k; MRR uses the rank of the first gold chunk (0 if not in the top 10).
"""
import argparse
import json
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2_rag import config as C
from phase2_rag.build_eval_set import gold_chunk_ids
from phase2_rag.ingest import build_corpus, load_cuad, positive_categories, select_contracts
from phase2_rag.prompt import CITATION_RE

KS = [1, 3, 5, 10]


def load_eval_set():
    with open(C.DATA_DIR / "eval_set.json", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================ retrieval
def retrieval_metrics(retriever, questions, mode, gold_key="gold_chunk_ids"):
    hits_at = {k: 0 for k in KS}
    rr, per_question = 0.0, []
    for q in questions:
        hits, _ = retriever.search(q["question"], k=max(KS), mode=mode)
        ranked = [h["chunk_id"] for h in hits]
        gold = set(q[gold_key])
        first = next((r for r, cid in enumerate(ranked, start=1) if cid in gold), None)
        for k in KS:
            hits_at[k] += first is not None and first <= k
        rr += 1.0 / first if first else 0.0
        per_question.append({"id": q["id"], "category": q["category"], "first_gold_rank": first})
    n = len(questions)
    return {**{f"recall@{k}": round(hits_at[k] / n, 4) for k in KS}, "mrr": round(rr / n, 4), "n": n,
            "per_question": per_question}


def run_retrieval():
    from phase2_rag.index import VectorIndex, embed_passages, load_embedder
    from phase2_rag.retrieve import Retriever

    questions = [q for q in load_eval_set() if q["answerable"]]
    contracts = select_contracts(load_cuad())
    embedder = load_embedder()
    results = {"main": {}, "chunking_ablation": []}

    # main comparison with the saved index (config chunk size)
    retriever = Retriever(embedder=embedder)
    for mode in ("dense", "hybrid"):
        results["main"][mode] = retrieval_metrics(retriever, questions, mode)

    # chunk-size ablation: rebuild the corpus, remap gold spans to the new chunks, re-embed
    for words, overlap in [(120, 30), (180, 40), (300, 60)]:
        _, chunks = build_corpus(contracts, chunk_words=words, overlap=overlap)
        remapped = [{**q, "gold_alt": gold_chunk_ids(chunks, q["doc_id"], q["gold_spans"])} for q in questions]
        r = Retriever(chunks=chunks, index=VectorIndex(embed_passages(embedder, chunks)), embedder=embedder)
        for mode in ("dense", "hybrid"):
            m = retrieval_metrics(r, remapped, mode, gold_key="gold_alt")
            m.pop("per_question")
            results["chunking_ablation"].append({"chunk_words": words, "overlap": overlap, "n_chunks": len(chunks),
                                                 "mode": mode, **m})

    C.OUT_DIR.mkdir(exist_ok=True)
    with open(C.OUT_DIR / "retrieval_results.json", "w") as f:
        json.dump(results, f, indent=1)

    lines = ["## Dense vs hybrid (34 answerable questions, config chunking)\n",
             "| Mode | " + " | ".join(f"Recall@{k}" for k in KS) + " | MRR |", "|---|" + "---|" * (len(KS) + 1)]
    for mode, m in results["main"].items():
        lines.append(f"| {mode} | " + " | ".join(f"{m[f'recall@{k}']:.3f}" for k in KS) + f" | {m['mrr']:.3f} |")
    lines += ["\n## Chunk-size ablation\n", "| Chunk words | Overlap | #Chunks | Mode | Recall@1 | Recall@5 | MRR |",
              "|---|---|---|---|---|---|---|"]
    for a in results["chunking_ablation"]:
        lines.append(f"| {a['chunk_words']} | {a['overlap']} | {a['n_chunks']} | {a['mode']} | "
                     f"{a['recall@1']:.3f} | {a['recall@5']:.3f} | {a['mrr']:.3f} |")
    (C.OUT_DIR / "retrieval_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    labels = [f"R@{k}" for k in KS] + ["MRR"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for off, mode in [(-0.2, "dense"), (0.2, "hybrid")]:
        m = results["main"][mode]
        vals = [m[f"recall@{k}"] for k in KS] + [m["mrr"]]
        bars = ax.bar(x + off, vals, 0.4, label=mode)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.08)
    ax.set_title("Retrieval on the 34 answerable eval questions", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / "retrieval_comparison.png", dpi=200)
    plt.close(fig)


# ============================================================================ threshold calibration
CALIB_TEMPLATES = {   # categories NOT used by the eval set, so calibration never sees eval questions
    "Governing Law": "Which jurisdiction's law governs the {doc}?",
    "Expiration Date": "When does the {doc} expire?",
    "License Grant": "Does the {doc} grant a license, and what does it cover?",
    "Notice Period To Terminate Renewal": "How much notice is needed to stop the {doc} from renewing?",
    "Minimum Commitment": "Does the {doc} set a minimum purchase or volume commitment?",
    "Warranty Duration": "How long does the warranty last under the {doc}?",
    "Change Of Control": "What happens under the {doc} if a party undergoes a change of control?",
    "Post-Termination Services": "What obligations continue after the {doc} ends?",
}
CALIB_OFF_TOPIC = [
    "How do I bake sourdough bread at home?", "What is the tallest mountain in Africa?",
    "Recommend a good laptop for gaming under 1000 dollars.", "How many players are on a cricket team?",
    "What are the symptoms of the common cold?", "Translate 'good morning' into French.",
    "Write a Python function that reverses a string.", "What time zone is Tokyo in?",
    "Who painted the Mona Lisa?", "How do I change a flat tyre?", "What is the speed of light?",
    "Suggest a weekend itinerary for Lahore.", "How many calories are in a banana?",
    "Explain how photosynthesis works.", "What is the best way to learn the guitar?",
    "Who is the current captain of the Pakistan cricket team?", "How do vaccines train the immune system?",
    "What is the plot of the movie Inception?", "How do I reset my Wi-Fi router?",
    "What is the boiling point of water at sea level?", "How do I file my personal income tax return?",
    "What is the fine for speeding on the motorway?", "Can my landlord increase rent without notice?",
    "How long is a typical maternity leave in Europe?", "What are the visa requirements for visiting Canada?",
    "Is it legal to record a phone call without consent?", "How do I write a cover letter?",
    "What is compound interest?", "Which planet has the most moons?", "How do I grow tomatoes on a balcony?",
]


def calibration_queries():
    contracts = select_contracts(load_cuad())
    docs, _ = build_corpus(contracts)
    in_domain = [t.format(doc=d["doc_name"]) for d, c in zip(docs, contracts)
                 for cat, t in CALIB_TEMPLATES.items() if cat in positive_categories(c)]
    return random.Random(5).sample(in_domain, 30), CALIB_OFF_TOPIC


def run_calibration():
    from phase2_rag.retrieve import Retriever
    retriever = Retriever()
    in_domain, off_topic = calibration_queries()
    s_in = [retriever.search(q, k=1)[1] for q in in_domain]
    s_off = [retriever.search(q, k=1)[1] for q in off_topic]
    candidates = sorted(set(s_in + s_off))
    def balanced_acc(t):   # in-domain should pass (score >= t), off-topic should be blocked (score < t)
        return (np.mean([s >= t for s in s_in]) + np.mean([s < t for s in s_off])) / 2
    best = max(balanced_acc(t) for t in candidates)
    best_ts = [t for t in candidates if balanced_acc(t) == best]
    # widest margin inside the best interval: midpoint between the lowest best threshold and the score below it
    lo = max([s for s in candidates if s < best_ts[0]], default=best_ts[0])
    threshold = round((lo + best_ts[0]) / 2, 3)
    result = {"threshold": threshold, "balanced_accuracy": round(best, 4),
              "in_domain_pass_rate": round(float(np.mean([s >= threshold for s in s_in])), 4),
              "off_topic_block_rate": round(float(np.mean([s < threshold for s in s_off])), 4),
              "in_domain_scores": {"min": round(min(s_in), 4), "mean": round(float(np.mean(s_in)), 4), "max": round(max(s_in), 4)},
              "off_topic_scores": {"min": round(min(s_off), 4), "mean": round(float(np.mean(s_off)), 4), "max": round(max(s_off), 4)},
              "n_in_domain": len(s_in), "n_off_topic": len(s_off),
              "queries": {"in_domain": list(zip(in_domain, map(lambda s: round(s, 4), s_in))),
                          "off_topic": list(zip(off_topic, map(lambda s: round(s, 4), s_off)))}}
    C.OUT_DIR.mkdir(exist_ok=True)
    with open(C.OUT_DIR / "threshold_calibration.json", "w") as f:
        json.dump(result, f, indent=1)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    bins = np.linspace(min(s_in + s_off) - 0.02, max(s_in + s_off) + 0.02, 30)
    ax.hist(s_in, bins, alpha=0.7, label=f"in-domain contract questions (n={len(s_in)})")
    ax.hist(s_off, bins, alpha=0.7, label=f"off-topic questions (n={len(s_off)})")
    ax.axvline(threshold, color="k", ls="--", label=f"threshold = {threshold}")
    ax.set_xlabel("top-1 dense cosine similarity")
    ax.set_ylabel("queries")
    ax.legend(fontsize=7)
    ax.set_title("Similarity-threshold calibration (separate from eval set)", fontsize=9)
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / "threshold_calibration.png", dpi=200)
    plt.close(fig)
    print(json.dumps({k: v for k, v in result.items() if k != "queries"}, indent=1))


# ============================================================================ generation
def strip_citations(text):
    return re.sub(r"\s*\[Doc\d+_Chunk\d+\]", "", text or "").strip()


def generation_metrics(records, eval_set):
    """records: list of RAGPipeline.answer() outputs aligned with eval_set (same order)."""
    by_id = {q["id"]: q for q in eval_set}
    ans_rows, neg_rows = [], []
    for rec in records:
        q = by_id[rec["id"]]
        (ans_rows if q["answerable"] else neg_rows).append((q, rec))
    def resp(rec):
        return rec["response"] if rec["schema_ok"] else None

    n = len(records)
    m = {"n": n, "n_answerable": len(ans_rows), "n_unanswerable": len(neg_rows),
         "json_strict_rate": sum(r["strict_json"] for r in records) / n,
         "schema_compliance": sum(r["schema_ok"] for r in records) / n}

    correct = [resp(r) is not None and resp(r)["eligibility"] == q["eligibility"] for q, r in ans_rows]
    m["eligibility_accuracy"] = sum(correct) / len(ans_rows)
    m["false_refusal_rate"] = sum(resp(r) is not None and resp(r)["eligibility"] == "Insufficient evidence"
                                  for _, r in ans_rows) / len(ans_rows)
    m["refusal_accuracy_unanswerable"] = sum(resp(r) is not None and resp(r)["eligibility"] == "Insufficient evidence"
                                             for _, r in neg_rows) / max(len(neg_rows), 1)
    m["fallback_gate_triggered"] = sum(r["fallback_triggered"] for r in records)

    cited_total = cited_gold = any_gold = cited_invalid = inline_ok = answered = 0
    for q, r in ans_rows:
        o = resp(r)
        if o is None or o["eligibility"] == "Insufficient evidence":
            continue
        answered += 1
        cits = set(o["citations"])
        cited_total += len(cits)
        cited_gold += len(cits & set(q["gold_chunk_ids"]))
        any_gold += bool(cits & set(q["gold_chunk_ids"]))
        cited_invalid += len(cits - set(r["retrieved"]))
        inline = set(CITATION_RE.findall(o["answer"]))
        inline_ok += bool(inline) and inline <= cits
    m["answered"] = answered
    m["citation_precision"] = cited_gold / cited_total if cited_total else 0.0          # exact gold-chunk precision
    m["citation_accuracy"] = any_gold / len(ans_rows)                                   # >= 1 gold chunk cited
    m["invalid_citation_rate"] = cited_invalid / cited_total if cited_total else 0.0    # cited but not retrieved
    m["inline_citation_consistency"] = inline_ok / answered if answered else 0.0

    cond = [(q, r) for q, r in ans_rows if q["eligibility"] == "Conditional"]
    missed = 0
    for q, r in cond:
        o = resp(r)
        text = (o["answer"].lower() if o else "")
        mentions = any(kw.lower() in text for kw in q["exception_keywords"]) if q["exception_keywords"] else True
        missed += o is None or o["eligibility"] != "Conditional" or not mentions
    m["n_conditional"] = len(cond)
    m["missed_exception_rate"] = missed / len(cond) if cond else 0.0

    preds = [strip_citations(resp(r)["answer"]) if resp(r) else "" for _, r in ans_rows]
    refs = [" ".join(s["text"] for s in q["gold_spans"]) for q, _ in ans_rows]
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        m["rougeL_f1_vs_gold_clause"] = float(np.mean([scorer.score(ref, p)["rougeL"].fmeasure for p, ref in zip(preds, refs)]))
    except ImportError:
        m["rougeL_f1_vs_gold_clause"] = None
    try:
        from bert_score import score as bertscore
        _, _, f1 = bertscore(preds, refs, lang="en", verbose=False)
        m["bertscore_f1_vs_gold_clause"] = float(f1.mean())
    except ImportError:
        m["bertscore_f1_vs_gold_clause"] = None
    judged = [r["faithfulness"] for r in records if r.get("faithfulness") is not None]
    m["llm_judge_faithfulness"] = float(np.mean(judged)) if judged else None
    m["n_judged"] = len(judged)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


JUDGE_PROMPT = """You check whether an answer is supported by contract excerpts.

CONTEXT:
{context}

ANSWER:
{answer}

Is every claim in the ANSWER supported by the CONTEXT? Reply with exactly one word: SUPPORTED, PARTIAL, or UNSUPPORTED."""


def judge_faithfulness(records, judge_name=C.JUDGE_NAME, batch_size=8):
    """LLM-as-judge (Qwen2.5-7B-Instruct, 4-bit). Adds record['faithfulness'] in {1, 0.5, 0} for answered records."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(judge_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        judge_name, device_map="auto", dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    todo = []
    for r in records:
        o = r["response"] if r["schema_ok"] else None
        if o is None or o["eligibility"] == "Insufficient evidence":
            r["faithfulness"] = None
            continue
        cited = [h for h in r["hits"] if h["chunk_id"] in set(o["citations"])] or r["hits"]
        context = "\n\n".join(f"[{h['chunk_id']}] {h['text']}" for h in cited)
        todo.append((r, JUDGE_PROMPT.format(context=context, answer=o["answer"])))
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                   for _, p in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id)
        for (r, _), seq in zip(batch, out[:, enc["input_ids"].shape[1]:]):
            verdict = tok.decode(seq, skip_special_tokens=True).strip().upper()
            r["judge_verdict"] = verdict
            r["faithfulness"] = 0.0 if verdict.startswith("UNSUPPORTED") else 0.5 if verdict.startswith("PARTIAL") else \
                1.0 if verdict.startswith("SUPPORTED") else None
    del model
    torch.cuda.empty_cache()
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["calibrate", "retrieval", "generation"])
    ap.add_argument("--records", help="generations .jsonl for the 'generation' task")
    args = ap.parse_args()
    if args.task == "calibrate":
        run_calibration()
    elif args.task == "retrieval":
        run_retrieval()
    else:
        with open(args.records, encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        print(json.dumps(generation_metrics(records, load_eval_set()), indent=1))


if __name__ == "__main__":
    main()
