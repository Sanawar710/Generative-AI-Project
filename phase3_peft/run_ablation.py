"""Before-vs-after ablation on the fixed 40-question eval set: Base+RAG vs LoRA+RAG (Colab T4).

  python -m phase3_peft.run_ablation            # retrieval mode from phase2_rag/config.py
  python -m phase3_peft.run_ablation --mode hybrid

One PeftModel is loaded. The base run calls the model inside `disable_adapter()`, so retriever,
prompt, threshold, 4-bit quantisation and greedy decoding are identical; only the adapter differs.
Then Qwen2.5-7B-Instruct judges faithfulness of every answered record.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from phase2_rag import config as C
from phase2_rag.evaluate import generation_metrics, judge_faithfulness, load_eval_set
from phase2_rag.generate import RAGPipeline, load_llm
from phase2_rag.retrieve import Retriever

HERE = Path(__file__).resolve().parent
ADAPTER_DIR, OUT_DIR = HERE / "adapter", HERE / "outputs"
ROWS = [("schema_compliance", "JSON-schema compliance"), ("json_strict_rate", "Strict JSON (no extra text)"),
        ("eligibility_accuracy", "Eligibility accuracy (answerable)"),
        ("refusal_accuracy_unanswerable", "Correct refusal (unanswerable)"),
        ("false_refusal_rate", "False refusal rate (answerable)"),
        ("citation_precision", "Exact clause-citation precision"), ("citation_accuracy", "Cites >= 1 gold chunk"),
        ("invalid_citation_rate", "Citations not in retrieved set"),
        ("inline_citation_consistency", "Inline citations match list"),
        ("missed_exception_rate", "Missed policy exceptions (Conditional)"),
        ("rougeL_f1_vs_gold_clause", "ROUGE-L F1 vs gold clause"),
        ("bertscore_f1_vs_gold_clause", "BERTScore F1 vs gold clause"),
        ("llm_judge_faithfulness", "LLM-judge faithfulness")]


def fmt(v):
    return "n/a" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=C.RETRIEVAL_MODE, choices=["dense", "hybrid"])
    args = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    eval_set = load_eval_set()
    assert all(q["eligibility"] for q in eval_set), "eval set has unlabelled questions"
    from phase3_peft.build_instructions import DATA_VERSION
    log = json.loads((OUT_DIR / "training_log.json").read_text(encoding="utf-8"))
    assert log.get("data_version") == DATA_VERSION, \
        "the adapter was trained on older data: finish Step 4 (train_qlora) first"

    tok, model = load_llm(adapter_dir=str(ADAPTER_DIR))
    pipe = RAGPipeline(Retriever(), tok, model)
    runs = {}
    for tag, use_adapter in [("base", False), ("lora", True)]:
        records = []
        for i, q in enumerate(eval_set, start=1):
            rec = pipe.answer(q["question"], mode=args.mode, use_adapter=use_adapter)
            records.append({"id": q["id"], **rec})
            pred = rec["response"]["eligibility"] if rec["schema_ok"] else "INVALID"
            print(f"[{tag}] {i}/{len(eval_set)} {q['id']} -> {pred} (gold {q['eligibility']})")
        runs[tag] = records
    del model, pipe
    torch.cuda.empty_cache()

    judge_faithfulness(runs["base"] + runs["lora"])
    suffix = "" if args.mode == C.RETRIEVAL_MODE else f"_{args.mode}"
    metrics = {}
    for tag, records in runs.items():
        with open(OUT_DIR / f"generations_{tag}{suffix}.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        metrics[tag] = generation_metrics(records, eval_set)
    with open(OUT_DIR / f"ablation_results{suffix}.json", "w") as f:
        json.dump({"retrieval_mode": args.mode, "top_k": C.TOP_K, "threshold": C.SIM_THRESHOLD, **metrics}, f, indent=1)

    lines = [f"## Base+RAG vs LoRA+RAG ({len(eval_set)} questions, {args.mode} retrieval, k={C.TOP_K})\n",
             "| Metric | Base + RAG | LoRA + RAG |", "|---|---|---|"]
    lines += [f"| {label} | {fmt(metrics['base'][key])} | {fmt(metrics['lora'][key])} |" for key, label in ROWS]
    (OUT_DIR / f"ablation_table{suffix}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    keys = [k for k, _ in ROWS if k not in ("false_refusal_rate", "invalid_citation_rate")
            and metrics["base"][k] is not None]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for off, tag, label in [(-0.2, "base", "Base + RAG"), (0.2, "lora", "LoRA + RAG")]:
        bars = ax.bar(x + off, [metrics[tag][k] for k in keys], 0.4, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=6)
    ax.set_xticks(x, [dict(ROWS)[k] for k in keys], rotation=35, ha="right", fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.set_title(f"Base vs QLoRA on the {len(eval_set)}-question benchmark", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"ablation_chart{suffix}.png", dpi=200)

    # candidates for the manual root-cause analysis
    by_id = {q["id"]: q for q in eval_set}
    lines = ["# Failure candidates (for root-cause analysis)\n"]
    for b, l in zip(runs["base"], runs["lora"]):
        q = by_id[b["id"]]
        for tag, r in (("base", b), ("lora", l)):
            o = r["response"] if r["schema_ok"] else None
            problems = []
            if o is None:
                problems.append(f"invalid output: {r['errors']}")
            else:
                if o["eligibility"] != q["eligibility"]:
                    problems.append(f"eligibility {o['eligibility']} != gold {q['eligibility']}")
                if q["answerable"] and o["eligibility"] != "Insufficient evidence" and not set(o["citations"]) & set(q["gold_chunk_ids"]):
                    problems.append("no gold chunk cited")
                if r.get("faithfulness") == 0.0:
                    problems.append("judge: UNSUPPORTED")
            if problems:
                gold_retrieved = bool(set(q["gold_chunk_ids"]) & set(r["retrieved"]))
                lines += [f"## {q['id']} [{tag}] {q['category']}: " + "; ".join(problems),
                          f"- Question: {q['question']}", f"- Gold: {q['eligibility']}, chunks {q['gold_chunk_ids']}, "
                          f"exceptions {q['exception_keywords']}",
                          f"- Retrieved: {r['retrieved']} (gold retrieved: {gold_retrieved}, top-1 cosine {r['top1_cosine']})",
                          f"- Raw output: `{(r['raw'] or 'FALLBACK').strip()[:600]}`", ""]
    (OUT_DIR / f"failure_candidates{suffix}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
