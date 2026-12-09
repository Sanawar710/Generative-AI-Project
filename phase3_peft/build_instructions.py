"""Phase 3 instruction dataset: (question + retrieved context) -> cited JSON answer.

  Stage 1, CPU:   python -m phase3_peft.build_instructions --stage prompts   -> data/instructions_raw.jsonl
  Stage 2, GPU:   python -m phase3_peft.build_instructions --stage teacher   -> data/instructions.jsonl

No leakage: examples come only from CUAD contracts that are NOT in the 40-contract RAG corpus,
so no eval question, eval contract or eval chunk can appear in training (asserted below).
The prompt is phase2_rag.prompt.build_messages: exactly the template used at inference.

Example kinds:
  positive  : CUAD marks a clause of this category in the contract. Target written by the teacher
              LLM (Qwen2.5-7B-Instruct, 4-bit), which also sees the expert span and the gold chunk IDs;
              targets that do not cite a gold chunk are rejected.
  absent    : CUAD marks NO clause of this category in the contract -> "Insufficient evidence".
  off_topic : question unrelated to contracts -> "Insufficient evidence".
"""
import argparse
import json
import random
import zlib
from collections import Counter
from pathlib import Path

from phase2_rag import config as C
from phase2_rag.build_eval_set import category_spans, gold_chunk_ids
from phase2_rag.index import VectorIndex, embed_passages, load_embedder
from phase2_rag.ingest import build_corpus, load_cuad, positive_categories, select_contracts
from phase2_rag.prompt import INSUFFICIENT_ANSWER, SYSTEM_PROMPT, build_messages, parse_response
from phase2_rag.retrieve import Retriever

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW, FINAL = DATA / "instructions_raw.jsonl", DATA / "instructions.jsonl"
TEACHER = "Qwen/Qwen2.5-7B-Instruct"

N_TRAIN_CONTRACTS, N_POSITIVE, N_ABSENT, VAL_PCT, SEED = 170, 560, 50, 12, 3

# Phrasings differ from the eval templates in phase2_rag/build_eval_set.py.
TRAIN_TEMPLATES = {
    "Anti-Assignment": ["Is a party allowed to transfer its rights under the {doc} to someone else without permission?",
                        "Does the {doc} let either side assign the contract freely?"],
    "Termination For Convenience": ["Can either side end the {doc} early even if the other side has not breached it?",
                                    "Is termination without cause permitted under the {doc}?"],
    "Cap On Liability": ["Does the {doc} put a ceiling on the damages a party can be made to pay?",
                         "Is there a limitation of liability in the {doc}?"],
    "Renewal Term": ["Will the {doc} extend itself automatically when the initial term is over?",
                     "Is there an automatic renewal term in the {doc}?"],
    "Exclusivity": ["Does the {doc} grant any exclusive rights?",
                    "Is a party prevented from dealing with others because of an exclusivity clause in the {doc}?"],
    "Audit Rights": ["Can one party inspect the other's accounts under the {doc}?",
                     "Does the {doc} give audit rights over records?"],
    "Insurance": ["Does the {doc} oblige a party to hold insurance?", "Must a party carry insurance under the {doc}?"],
    "Non-Compete": ["Does the {doc} prohibit a party from competing?", "Is there a non-compete restriction in the {doc}?"],
    "Change Of Control": ["Does a merger or change of control of a party have consequences under the {doc}?"],
    "Warranty Duration": ["Does the {doc} give a warranty that only lasts for a limited period?"],
    "Minimum Commitment": ["Is a party obliged to buy or pay a minimum amount under the {doc}?"],
    "Post-Termination Services": ["Do any obligations continue after the {doc} ends?"],
    "Uncapped Liability": ["Is any party's liability left unlimited under the {doc}?"],
    "Revenue/Profit Sharing": ["Does the {doc} require a party to share revenue or profits?"],
    "Ip Ownership Assignment": ["Does the {doc} transfer ownership of intellectual property to a party?"],
    "Rofr/Rofo/Rofn": ["Does the {doc} give a party a right of first refusal, first offer or first negotiation?"],
    "No-Solicit Of Employees": ["Is a party barred from hiring the other party's employees under the {doc}?"],
    "Liquidated Damages": ["Does the {doc} set liquidated damages or a termination fee?"],
    "Notice Period To Terminate Renewal": ["Must a party give advance notice to stop the {doc} from renewing?"],
    "License Grant": ["Does the {doc} grant a license to use intellectual property?"],
    "Governing Law": ["Is the {doc} governed by the law of a specific jurisdiction?"],
}
OFF_TOPIC_TRAIN = [
    "What is the population of Karachi?", "How do I make a cup of green tea?", "Who wrote Pride and Prejudice?",
    "What is the difference between a virus and bacteria?", "How far is the Moon from Earth?",
    "Recommend a good book about space exploration.", "How do I install Python on Windows?",
    "What are the rules of chess castling?", "Which is the largest ocean on Earth?", "How do I improve my sleep?",
    "What is the exchange rate between the dollar and the euro?", "Explain the offside rule in football.",
    "What should I pack for a trip to the mountains?", "How do solar panels generate electricity?",
    "What is the capital of Japan?", "Give me tips for a job interview.", "How do I cook biryani?",
    "Who discovered penicillin?", "What causes rainbows?", "How many bones are in the human body?",
    "What is machine learning in one sentence?", "How do I clean a laptop keyboard?",
    "What year did the Second World War end?", "What is a healthy breakfast?", "How do airplanes stay in the air?",
]
TEACHER_NOTE = ("\n\n[Reference for you only, not visible to the end user] A lawyer marked this text as the clause that "
                "answers the question; it lies in chunk(s) {gold}:\n\"{span}\"\n"
                "Write the JSON answer a careful contract analyst would give from the context. Cite {gold} "
                "(other chunks only if they also support the answer). Choose eligibility from the clause wording: "
                "\"Yes\", \"No\", or \"Conditional\" if it depends on consent, notice, a threshold or an exception.")


def is_val(title):
    return zlib.crc32(title.encode("utf-8")) % 100 < VAL_PCT


def stage_prompts():
    data = load_cuad()
    corpus_titles = {c["title"] for c in select_contracts(data)}
    pool = sorted((c for c in data if c["title"] not in corpus_titles
                   and 800 <= len(c["paragraphs"][0]["context"].split()) <= 8000), key=lambda c: c["title"])
    rng = random.Random(SEED)
    contracts = rng.sample(pool, N_TRAIN_CONTRACTS)
    assert not ({c["title"] for c in contracts} & corpus_titles), "training contract overlaps the RAG corpus"

    docs, chunks = build_corpus(contracts, first_doc_num=101)             # Doc101.. so IDs never clash with eval docs
    print(f"{len(contracts)} training contracts, {len(chunks)} chunks; embedding...")
    embedder = load_embedder()
    retriever = Retriever(chunks=chunks, index=VectorIndex(embed_passages(embedder, chunks)), embedder=embedder)

    candidates, absent = [], []
    for doc, c in zip(docs, contracts):
        pos = positive_categories(c)
        cats = [k for k in TRAIN_TEMPLATES if k in pos]
        rng.shuffle(cats)
        candidates += [(doc, c, k) for k in cats[:4]]
        absent += [(doc, c, k) for k in TRAIN_TEMPLATES if k not in pos]
    rng.shuffle(candidates)
    rows = [("positive", d, c, k) for d, c, k in candidates[:N_POSITIVE]]
    rows += [("absent", d, c, k) for d, c, k in rng.sample(absent, N_ABSENT)]
    rows += [("off_topic", d, c, None) for (d, c), _ in zip(rng.sample(list(zip(docs, contracts)), len(OFF_TOPIC_TRAIN)),
                                                           OFF_TOPIC_TRAIN)]

    out, off_iter = [], iter(OFF_TOPIC_TRAIN)
    for i, (kind, doc, contract, category) in enumerate(rows):
        question = next(off_iter) if kind == "off_topic" else rng.choice(TRAIN_TEMPLATES[category]).format(doc=doc["doc_name"])
        mode = "hybrid" if i % 2 else "dense"                              # robust to both retrieval modes
        hits, top1 = retriever.search(question, k=C.TOP_K, mode=mode)
        spans = category_spans(contract, category) if kind == "positive" else []
        gold = gold_chunk_ids(chunks, doc["doc_id"], spans) if spans else []
        inserted = False
        if kind == "positive" and not set(gold) & {h["chunk_id"] for h in hits}:
            hits[-1] = next(ch for ch in chunks if ch["chunk_id"] == gold[0])   # make sure the evidence is present
            inserted = True
        out.append({"id": f"T{i:04d}", "kind": kind, "category": category, "doc_id": doc["doc_id"],
                    "title": contract["title"], "split": "val" if is_val(contract["title"]) else "train",
                    "question": question, "mode": mode, "top1_cosine": round(top1, 4),
                    "context_chunk_ids": [h["chunk_id"] for h in hits], "gold_chunk_ids": gold,
                    "gold_inserted": inserted, "gold_span": " ".join(s["text"] for s in spans)[:1500],
                    "messages": build_messages(question, hits)})
    DATA.mkdir(exist_ok=True)
    with open(RAW, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} prompts -> {RAW}")
    print("kinds:", Counter(r["kind"] for r in out), "splits:", Counter(r["split"] for r in out),
          "gold inserted:", sum(r["gold_inserted"] for r in out))


def validate_teacher(raw_text, row):
    p = parse_response(raw_text)
    if not p["schema_ok"]:
        return None, "schema: " + "; ".join(p["errors"])
    o = p["parsed"]
    if o["eligibility"] not in ("Yes", "No", "Conditional"):
        return None, f"eligibility {o['eligibility']}"
    if not set(o["citations"]) <= set(row["context_chunk_ids"]):
        return None, "cites a chunk not in the context"
    if not set(o["citations"]) & set(row["gold_chunk_ids"]):
        return None, "does not cite a gold chunk"
    return o, None


def stage_teacher(batch_size):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = [json.loads(l) for l in open(RAW, encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(TEACHER, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER, device_map="auto", dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    positives = [r for r in rows if r["kind"] == "positive"]
    rejected = Counter()
    for i in range(0, len(positives), batch_size):
        batch = positives[i:i + batch_size]
        prompts = []
        for r in batch:
            msgs = [dict(m) for m in r["messages"]]
            msgs[-1]["content"] += TEACHER_NOTE.format(gold=", ".join(r["gold_chunk_ids"]), span=r["gold_span"])
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=C.MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id)
        for r, seq in zip(batch, out[:, enc["input_ids"].shape[1]:]):
            obj, err = validate_teacher(tok.decode(seq, skip_special_tokens=True), r)
            r["target"] = obj
            if err:
                rejected[err.split(":")[0]] += 1
        print(f"teacher {min(i + batch_size, len(positives))}/{len(positives)}  rejected so far: {dict(rejected)}")

    final = []
    for r in rows:
        if r["kind"] == "positive":
            if r.get("target") is None:
                continue
            target = r["target"]
        else:
            target = {"eligibility": "Insufficient evidence", "answer": INSUFFICIENT_ANSWER, "citations": []}
        assert r["messages"][0]["content"] == SYSTEM_PROMPT
        final.append({k: r[k] for k in ["id", "kind", "category", "doc_id", "split", "question", "mode",
                                         "context_chunk_ids", "gold_chunk_ids", "gold_inserted", "gold_span", "messages"]}
                     | {"completion": json.dumps(target, ensure_ascii=False),
                        "needs_manual_check": r["split"] == "val"})
    with open(FINAL, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {"teacher": TEACHER, "n_prompts": len(rows), "n_final": len(final), "rejected": dict(rejected),
             "by_kind": Counter(r["kind"] for r in final), "by_split": Counter(r["split"] for r in final),
             "eligibility": Counter(json.loads(r["completion"])["eligibility"] for r in final),
             "refusal_share": round(sum(r["kind"] != "positive" for r in final) / len(final), 4),
             "manual_check": sum(r["needs_manual_check"] for r in final)}
    with open(DATA / "instructions_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    lines = ["# Manual verification of the validation split\n",
             "Check each row against the gold clause. Verdict: OK / FIX (write the correction) / DROP.\n",
             "| id | Question | Gold clause (CUAD) | Target JSON | Verdict |", "|---|---|---|---|---|"]
    for r in final:
        if r["needs_manual_check"]:
            span = (r["gold_span"][:300] + "...") if len(r["gold_span"]) > 300 else (r["gold_span"] or "(none)")
            lines.append(f"| {r['id']} | {r['question']} | {span.replace('|', '/')} | "
                         f"{r['completion'].replace('|', '/')} |  |")
    (DATA / "manual_check.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prompts", "teacher"], required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    stage_prompts() if args.stage == "prompts" else stage_teacher(args.batch_size)


if __name__ == "__main__":
    main()
