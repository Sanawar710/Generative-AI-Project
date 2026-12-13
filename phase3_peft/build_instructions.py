"""Phase 3 instruction dataset: (question + retrieved context) -> cited JSON answer.

  Stage 1, CPU:   python -m phase3_peft.build_instructions --stage prompts   -> data/instructions_raw.jsonl
  Stage 2, GPU:   python -m phase3_peft.build_instructions --stage teacher   -> data/instructions.jsonl

No leakage: examples come only from CUAD contracts that are NOT in the 40-contract RAG corpus,
so no eval question, eval contract or eval chunk can appear in training (asserted below).
The prompt is phase2_rag.prompt.build_messages: exactly the template used at inference.

Example kinds:
  positive  : CUAD marks a clause of this category in the contract. Target written by the teacher
              LLM (Qwen2.5-7B-Instruct, 4-bit), which also sees the expert span and the gold chunk IDs;
              targets that do not cite a gold chunk or lack inline [DocX_ChunkY] citations are rejected.
  absent    : CUAD marks NO clause of this category in the contract -> "Insufficient evidence".
  off_topic : question unrelated to contracts -> "Insufficient evidence".
"""
import argparse
import json
import random
import re
import zlib
from collections import Counter
from pathlib import Path

from phase2_rag import config as C
from phase2_rag.build_eval_set import category_spans, gold_chunk_ids
from phase2_rag.index import VectorIndex, embed_passages, load_embedder
from phase2_rag.ingest import build_corpus, load_cuad, positive_categories, select_contracts
from phase2_rag.prompt import (CITATION_RE, INSUFFICIENT_ANSWER, SYSTEM_PROMPT, build_messages, parse_response,
                               schema_errors)
from phase2_rag.retrieve import Retriever

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW, FINAL = DATA / "instructions_raw.jsonl", DATA / "instructions.jsonl"
TEACHER_LOG = DATA / "teacher_outputs.jsonl"      # every raw teacher output + verdict (resume cache and audit trail)
DATA_VERSION = 4                                 # checked by train_qlora.py / run_ablation.py; bump when TEACHER_NOTE or validate_teacher changes the data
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
# One example per label. (Up to data version 3 the only example was labelled "Yes" although its answer had an
# exception, "unless Y", which the rule below calls "Conditional"; the teacher then gave 389 Yes and 1 Conditional.)
TEACHER_EXAMPLES = [
    ("Yes", "Either party may terminate the agreement for convenience on 30 days' written notice"),
    ("No", "Neither party may assign the agreement without the other party's prior written consent"),
    ("Conditional", "Liability is capped at the fees paid in the prior 12 months, except for breaches of confidentiality"),
]
# {gold} lists only the gold chunks that are IN the context. (Run 1 listed every gold chunk; the teacher then
# cited gold chunks that were not retrieved and 161 of 560 targets were rejected.) The eligibility rule is the
# one in phase2_rag/data/eval_labels.json "_guidelines", so training and evaluation use the same definition.
TEACHER_NOTE = ("\n\n[Reference for you only, not visible to the end user] A lawyer marked this text as the clause that "
                "answers the question; in the context it lies in chunk(s) {gold}:\n\"{span}\"\n"
                "Write the JSON answer a careful contract analyst would give from the context. Cite {gold} "
                "(other context chunks only if they also support the answer), and end every sentence of \"answer\" "
                "with its chunk ID in square brackets, for example [{first}]. Choose eligibility for the question as "
                "phrased: \"Yes\" or \"No\" if the clause settles it; \"Conditional\" only if the answer depends on a "
                "time window, a carve-out or exception, the law, or one party's option. A notice period or a consent "
                "requirement alone is not a condition (assignment needs consent -> \"No\" to \"can it be assigned "
                "freely?\").\n"
                "Describe only what the marked clause (and any other cited chunk) says; do not add rules from "
                "unrelated clauses.\n"
                "Reply with exactly one line of JSON. The chunk ID goes INSIDE the \"answer\" string, before the full "
                "stop, and the same ID is repeated in \"citations\". Three examples of the shape and of the labels "
                "(do not copy their wording):\n"
                + "\n".join("{{\"eligibility\": \"%s\", \"answer\": \"%s [{first}].\", \"citations\": [\"{first}\"]}}" % e
                            for e in TEACHER_EXAMPLES))
MAX_REFUSAL_SHARE = 0.15   # handout: 10-15% refusal examples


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


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CITES_AFTER_PUNCT = re.compile(r"\s*([.!?])((?:\s*\[Doc\d+_Chunk\d+\])+)(?=\s|$)")   # "...duties. [Doc1_Chunk2]"
REPEATED_CITE = re.compile(r"(\[Doc\d+_Chunk\d+\])(?:\s*\1)+")                       # "[Doc1_Chunk2] [Doc1_Chunk2]"


def cite_before_punct(answer):
    """Moves IDs written after a sentence's full stop to before it ("x. [D]" -> "x [D].") and merges repeated
    IDs, so each ID stays with the sentence it follows. Without this, sentence splitting treats "[D]" as a
    sentence of its own and the answer ends in a dangling duplicate citation."""
    answer = CITES_AFTER_PUNCT.sub(lambda m: f" {m.group(2).strip()}{m.group(1)}", answer)
    return REPEATED_CITE.sub(r"\1", answer)


def cite_every_sentence(answer, chunk_id):
    """Appends [chunk_id] before the final punctuation of every sentence that has no inline citation.
    Only used when the answer cites exactly one chunk, so the added ID is the one that supports each sentence."""
    out = []
    for sentence in SENTENCE_END.split(answer.strip()):
        if not CITATION_RE.search(sentence):
            m = re.search(r"([.!?]+)$", sentence)
            sentence = f"{sentence[:m.start()]} [{chunk_id}]{m.group(1)}" if m else f"{sentence} [{chunk_id}]"
        out.append(sentence)
    return " ".join(out)


def validate_teacher(raw_text, row, repairs=None):
    """Returns (target, None) or (None, reason). Only pure formatting slips are repaired (counted in `repairs`);
    the wording of the answer and the eligibility label are never changed:
      1. bracketed IDs in the citations list ("[Doc5_Chunk3]" -> "Doc5_Chunk3");
      2. "citations" key missing but the answer cites inline -> list = the inline IDs;
      3. answer without inline IDs but exactly one cited chunk (list, or an ID written after the closing brace)
         -> that ID is added to every sentence;
      4. answer cites exactly one chunk inline but some sentences lack it -> the ID is added to those sentences;
      5. inline-cited context chunks missing from the list are added to it.
    Anything ambiguous (several chunks and no inline IDs, unparsable JSON, no gold chunk) is rejected."""
    repairs = repairs if repairs is not None else Counter()
    text = (raw_text or "").strip()
    p = parse_response(text)
    o = p["parsed"]
    end = text.rfind("}")
    trailing = list(dict.fromkeys(CITATION_RE.findall(text[end + 1:]))) if end != -1 else []   # ID written outside the JSON
    if isinstance(o, dict) and set(o) == {"eligibility", "answer"} and isinstance(o["answer"], str):
        inline_ids = list(dict.fromkeys(CITATION_RE.findall(o["answer"])))
        if inline_ids:
            o["citations"] = inline_ids
            repairs["citations list built from inline IDs"] += 1
            p["errors"] = schema_errors(o)
    if not p["schema_ok"] and isinstance(o, dict) and isinstance(o.get("citations"), list):
        found = [CITATION_RE.search(str(c)) for c in o["citations"]]
        if all(found):
            cleaned = list(dict.fromkeys(m.group() for m in found))
            if cleaned != o["citations"]:
                o["citations"] = cleaned
                repairs["bracketed citation IDs"] += 1
            p["errors"] = schema_errors(o)
    if p["errors"]:
        return None, "schema: " + "; ".join(p["errors"])
    if o["eligibility"] not in ("Yes", "No", "Conditional"):
        return None, f"eligibility {o['eligibility']}"
    if any(ex.lower() in o["answer"].lower() for _, ex in TEACHER_EXAMPLES):
        return None, "copied a prompt example"
    context = set(row["context_chunk_ids"])
    moved = cite_before_punct(o["answer"])
    if moved != o["answer"]:
        o["answer"] = moved
        repairs["inline ID moved before the full stop"] += 1
    inline = list(dict.fromkeys(CITATION_RE.findall(o["answer"])))
    if not inline:                                                   # system-prompt rule 1 (inline [DocX_ChunkY])
        cited = list(dict.fromkeys(o["citations"] + trailing))
        if len(cited) != 1:
            return None, "no inline citations"
        o["answer"] = cite_every_sentence(o["answer"], cited[0])
        repairs["inline ID added to every sentence (single cited chunk)"] += 1
        inline = cited
    elif len(inline) == 1 and not all(CITATION_RE.search(s) for s in SENTENCE_END.split(o["answer"].strip())):
        o["answer"] = cite_every_sentence(o["answer"], inline[0])
        repairs["inline ID added to uncited sentences (single chunk)"] += 1
    if not set(o["citations"]) | set(inline) <= context:
        return None, "cites a chunk not in the context"
    missing = [c for c in inline if c not in o["citations"]]
    if missing:
        o["citations"] = o["citations"] + missing
        repairs["inline ID added to citations list"] += 1
    if not set(o["citations"]) & set(row["gold_chunk_ids"]):
        return None, "does not cite a gold chunk"
    return o, None


def stage_teacher(batch_size, retry_rejected=False):
    """Resumable: every raw teacher output is appended to TEACHER_LOG as soon as its batch finishes, so a Colab
    disconnect only loses the current batch. Rerunning skips prompts already in the log. The stored verdicts
    are NOT trusted: every logged raw output is re-validated with the current validate_teacher, so changing the
    validator needs no generation. With retry_rejected, records that still fail are dropped from the log and
    regenerated (with the current TEACHER_NOTE). Delete TEACHER_LOG to regenerate everything."""
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8")]
    positives = [r for r in rows if r["kind"] == "positive"]
    done = {}
    if TEACHER_LOG.exists():
        with open(TEACHER_LOG, encoding="utf-8") as f:
            done = {d["id"]: d for d in map(json.loads, f)}
    rows_by_id = {r["id"]: r for r in rows}
    for d in done.values():                                           # re-validate; never trust the stored verdict
        rep = Counter()
        d["target"], d["error"] = validate_teacher(d["raw"], rows_by_id[d["id"]], rep)
        d["repairs"] = sorted(rep)
    if retry_rejected:
        done = {k: d for k, d in done.items() if not d["error"]}
        with open(TEACHER_LOG, "w", encoding="utf-8") as f:
            for d in done.values():
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    todo = [r for r in positives if r["id"] not in done]
    print(f"teacher: {len(positives)} positive prompts, {len(done)} already in {TEACHER_LOG.name}, {len(todo)} to generate")

    if todo:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(TEACHER, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(
            TEACHER, device_map="auto", dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.float16))
        shown = Counter()
        with open(TEACHER_LOG, "a", encoding="utf-8") as log:
            for i in range(0, len(todo), batch_size):
                batch = todo[i:i + batch_size]
                prompts = []
                for r in batch:
                    msgs = [dict(m) for m in r["messages"]]
                    gold_in_context = [g for g in r["gold_chunk_ids"] if g in r["context_chunk_ids"]]  # never empty
                    msgs[-1]["content"] += TEACHER_NOTE.format(gold=", ".join(gold_in_context), first=gold_in_context[0],
                                                               span=r["gold_span"])
                    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=C.MAX_NEW_TOKENS, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                for r, seq in zip(batch, out[:, enc["input_ids"].shape[1]:]):
                    raw = tok.decode(seq, skip_special_tokens=True)
                    rep = Counter()
                    obj, err = validate_teacher(raw, r, rep)
                    rec = {"id": r["id"], "target": obj, "error": err, "repairs": sorted(rep), "raw": raw}
                    log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[r["id"]] = rec
                    if err:
                        shown[err.split(":")[0]] += 1
                        if shown[err.split(":")[0]] <= 2:                   # show the first two of each kind
                            print(f"  REJECTED {r['id']} ({err}):\n    {raw.strip()[:400]!r}")
                log.flush()
                rejected = Counter(d["error"].split(":")[0] for d in done.values() if d["error"])
                print(f"teacher {len(done)}/{len(positives)}  rejected so far: {dict(rejected)}  "
                      f"repaired: {dict(Counter(x for d in done.values() for x in d['repairs']))}")

    rejected = Counter(d["error"].split(":")[0] for d in done.values() if d["error"])
    repairs = Counter(x for d in done.values() for x in d["repairs"])
    for r in positives:
        r["target"] = done[r["id"]]["target"]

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
    # keep refusals at <= 15% if many teacher targets were rejected (random, seeded subset of the negatives)
    negatives = [r for r in final if r["kind"] != "positive"]
    max_neg = int(MAX_REFUSAL_SHARE * (len(final) - len(negatives)) / (1 - MAX_REFUSAL_SHARE))
    if len(negatives) > max_neg:
        keep = {r["id"] for r in random.Random(SEED).sample(negatives, max_neg)}
        final = [r for r in final if r["kind"] == "positive" or r["id"] in keep]
    with open(FINAL, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {"data_version": DATA_VERSION, "teacher": TEACHER, "n_prompts": len(rows), "n_final": len(final), "rejected": dict(rejected),
             "repaired": dict(repairs),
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
    ap.add_argument("--retry-rejected", action="store_true",
                    help="teacher stage: drop logged outputs that still fail validation and regenerate only those")
    args = ap.parse_args()
    stage_prompts() if args.stage == "prompts" else stage_teacher(args.batch_size, args.retry_rejected)


if __name__ == "__main__":
    main()
