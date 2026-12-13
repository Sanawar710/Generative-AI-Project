"""Create plain-English targets for the encoder-decoder task with a teacher LLM (run on a Colab T4).

CUAD has no plain-English versions of its clauses, so we ask Qwen2.5-7B-Instruct (4-bit NF4)
to rewrite ~2,000 short clauses. The from-scratch seq2seq model is then trained on these pairs.

  python -m phase1_transformers.make_simplifications --n 2000

Writes data/simplifications.jsonl (resumable) and data/simplification_spotcheck.md
(30 random pairs the team checks by hand).
"""
import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from phase1_transformers.data import CJK, SIMPLIFICATIONS, load_cuad, select_clauses_for_simplification

TEACHER = "Qwen/Qwen2.5-7B-Instruct"
SYSTEM = ("You rewrite dense contract clauses into plain English for a reader with no legal training. "
          "Write one or two short sentences, at most 40 words. Keep who must do what, every number, "
          "time limit and exception. Do not add facts that are not in the clause. Output only the rewrite.")
# One hand-written example to fix the style and length.
EXAMPLE_IN = ("Licensee shall not assign or otherwise transfer this Agreement or any of its rights hereunder without "
              "the prior written consent of Licensor, which consent shall not be unreasonably withheld.")
EXAMPLE_OUT = ("The licensee cannot pass this agreement to anyone else unless the licensor agrees in writing, "
               "and the licensor should not refuse without a good reason.")


def messages(clause):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": EXAMPLE_IN}, {"role": "assistant", "content": EXAMPLE_OUT},
            {"role": "user", "content": clause}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    rows = select_clauses_for_simplification(load_cuad(), n=args.n)
    SIMPLIFICATIONS.parent.mkdir(exist_ok=True)
    done = set()
    if SIMPLIFICATIONS.exists():                                    # resume after a Colab disconnect
        done = {json.loads(l)["id"] for l in open(SIMPLIFICATIONS, encoding="utf-8")}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} clauses selected, {len(done)} already done, {len(todo)} to generate")

    tok = AutoTokenizer.from_pretrained(TEACHER, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        TEACHER, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    model.eval()

    with open(SIMPLIFICATIONS, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i:i + args.batch_size]
            prompts = [tok.apply_chat_template(messages(r["clause"]), tokenize=False, add_generation_prompt=True)
                       for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            for r, seq in zip(batch, out[:, enc["input_ids"].shape[1]:]):
                text = re.sub(r"\s+", " ", tok.decode(seq, skip_special_tokens=True)).strip()
                if 3 <= len(text.split()) <= 60 and not CJK.search(text):   # drop empty / run-away / Chinese outputs
                    f.write(json.dumps({**r, "simplified": text, "teacher": TEACHER}) + "\n")
            f.flush()
            print(f"{min(i + args.batch_size, len(todo))}/{len(todo)}")

    pairs = [json.loads(l) for l in open(SIMPLIFICATIONS, encoding="utf-8")]
    sample = random.Random(1).sample(pairs, 30)
    lines = ["# Simplification spot-check (30 random teacher outputs)\n",
             "Mark each row: OK = faithful and plain; MINOR = small loss of detail; BAD = wrong or adds facts.\n",
             "| id | Clause | Teacher rewrite | Verdict |", "|---|---|---|---|"]
    lines += [f"| {p['id']} | {p['clause']} | {p['simplified']} |  |" for p in sample]
    (SIMPLIFICATIONS.parent / "simplification_spotcheck.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"kept {len(pairs)} pairs -> {SIMPLIFICATIONS}")


if __name__ == "__main__":
    main()
