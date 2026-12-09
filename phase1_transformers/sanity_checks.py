"""Qualitative input/output checks and automatic mask tests for the trained Phase 1 models.

  python -m phase1_transformers.sanity_checks

Writes outputs/sanity_checks.md, outputs/encoder_confusion.png, outputs/encoder_attention.png.
Models whose checkpoint does not exist yet are skipped (and reported as skipped).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from phase1_transformers import data as D
from phase1_transformers.layers import make_causal_mask
from phase1_transformers.tokenizer import WordTokenizer
from phase1_transformers.train import CKPT_DIR, OUT_DIR, build_model

CUSTOM_CLAUSES = [  # written by us, not from CUAD, to probe generalisation
    "Neither party may assign this Agreement without the prior written consent of the other party.",
    "The Supplier shall maintain general liability insurance of not less than $2,000,000 per occurrence.",
]
LM_PROMPTS = ["this agreement shall be governed by", "the licensee shall not", "either party may terminate this agreement",
              "in no event shall"]


def load(name):
    path = CKPT_DIR / f"{name}.pt"
    if not path.exists():
        return None, None
    ckpt = torch.load(path, map_location="cpu")    # checks run on CPU even if training used a GPU
    tok = WordTokenizer.load(CKPT_DIR / f"{name}_vocab.json")
    model = build_model(name, ckpt["cfg"], len(tok), tok.pad_id)
    model.load_state_dict(ckpt["model"])
    return model.eval(), tok


def ok(flag):
    return "PASS" if flag else "FAIL"


# ----------------------------------------------------------------------------- mask tests
@torch.no_grad()
def padding_invariance(fn, ids, pad_id):
    """Appending <pad> tokens must not change the outputs at the real positions."""
    x = torch.tensor([ids])                                         # (1, S)
    x_pad = torch.tensor([ids + [pad_id] * 10])                     # (1, S+10)
    a, b = fn(x), fn(x_pad)
    return torch.allclose(a, b[:, : a.size(1)] if a.dim() == 3 else b, atol=1e-5)


@torch.no_grad()
def causal_invariance(fn, ids, t, vocab_size):
    """Changing tokens after position t must not change the logits at positions <= t."""
    x = torch.tensor([ids])                                         # (1, T)
    x2 = x.clone()
    x2[0, t + 1:] = torch.randint(5, vocab_size, (x.size(1) - t - 1,))
    a, b = fn(x), fn(x2)                                            # (1, T, V) each
    past_same = torch.allclose(a[:, : t + 1], b[:, : t + 1], atol=1e-5)
    future_changed = not torch.allclose(a[:, t + 1:], b[:, t + 1:], atol=1e-5)
    return past_same and future_changed


# ----------------------------------------------------------------------------- per-model checks
def encoder_section(lines):
    model, tok = load("encoder")
    if model is None:
        return lines.append("## Encoder-only classifier\n\nSKIPPED: no checkpoint.\n")
    lines.append("## Encoder-only classifier (BERT-style)\n")
    probe = tok.encode(CUSTOM_CLAUSES[0], max_len=128, cls_token=True)
    lines.append(f"- Mask test, padding invariance (logits unchanged after appending 10 `<pad>`): "
                 f"**{ok(padding_invariance(model, probe, tok.pad_id))}**\n")

    splits = D.classification_data(D.load_cuad())
    examples, shown = [], set()
    for text, y in splits["test"]:                                 # one held-out example per class
        if y not in shown:
            shown.add(y)
            examples.append((text, D.CLASSES[y]))
    examples += [(c, "(custom, no label)") for c in CUSTOM_CLAUSES]
    lines.append("| Input clause (held-out test contract) | True | Predicted (prob.) |\n|---|---|---|")
    with torch.no_grad():
        for text, true in examples:
            x = torch.tensor([tok.encode(text, max_len=128, cls_token=True)])   # (1, S)
            probs = model(x).softmax(-1)[0]                                     # (C,)
            p, i = probs.max(0)
            short = text if len(text) < 220 else text[:217] + "..."
            lines.append(f"| {short} | {true} | {D.CLASSES[i]} ({p:.2f}) |")
    lines.append("")

    metrics = json.load(open(OUT_DIR / "encoder_metrics.json"))
    cm = metrics["test"]["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    short_names = ["Liability cap", "Warranty dur.", "Term. conven.", "Anti-assign.", "Insurance", "Audit rights"]
    ax.set_xticks(range(len(cm)), short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cm)), short_names, fontsize=8)
    for r in range(len(cm)):
        for c in range(len(cm)):
            ax.text(c, r, cm[r][c], ha="center", va="center", fontsize=8,
                    color="white" if cm[r][c] > max(map(max, cm)) / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test confusion matrix (acc {metrics['test']['accuracy']:.2f}, "
                 f"macro-F1 {metrics['test']['macro_f1']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "encoder_confusion.png", dpi=200)
    plt.close(fig)

    # attention of the last layer, averaged over heads, for the first custom clause
    with torch.no_grad():
        model(torch.tensor([probe]))
    w = model.encoder.layers[-1].self_attn.last_weights[0].mean(0)              # (S, S)
    labels = ["<cls>"] + tok.tokenize(CUSTOM_CLAUSES[0])
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.imshow(w, cmap="viridis")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title("Encoder last-layer self-attention (mean over heads)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "encoder_attention.png", dpi=200)
    plt.close(fig)
    lines.append("Figures: `encoder_confusion.png`, `encoder_attention.png`.\n")


def decoder_section(lines):
    model, tok = load("decoder")
    if model is None:
        return lines.append("## Decoder-only LM\n\nSKIPPED: no checkpoint.\n")
    lines.append("## Decoder-only causal LM (GPT-style)\n")
    lines.append("Causal mask for T=5 (1 = may attend):\n\n```\n"
                 + "\n".join(" ".join(str(int(v)) for v in row) for row in make_causal_mask(5, "cpu")[0, 0])
                 + "\n```\n")
    probe = tok.encode("the licensee shall not assign this agreement without the prior written consent", bos=True)
    lines.append(f"- Mask test, causal (changing tokens after position 4 leaves logits at positions 0-4 unchanged, "
                 f"and changes later ones): **{ok(causal_invariance(model, probe, 4, len(tok)))}**")
    lines.append(f"- Mask test, padding invariance: **{ok(padding_invariance(model, probe, tok.pad_id))}**\n")
    lines.append("| Prompt | Greedy continuation | Sampled (T=0.8, top-k=40) |\n|---|---|---|")
    torch.manual_seed(0)
    for prompt in LM_PROMPTS:
        ids = torch.tensor([tok.encode(prompt, bos=True)])                       # (1, T0)
        greedy = model.generate(ids, 40, tok.eos_id, temperature=0)
        sampled = model.generate(ids, 40, tok.eos_id, temperature=0.8, top_k=40)
        cont = lambda out: tok.decode(out[0, ids.size(1):].tolist())
        lines.append(f"| {prompt} | ...{cont(greedy)} | ...{cont(sampled)} |")
    lines.append("")


def seq2seq_section(lines):
    model, tok = load("seq2seq")
    if model is None:
        return lines.append("## Encoder-decoder simplifier\n\nSKIPPED: no checkpoint (needs simplifications.jsonl).\n")
    lines.append("## Encoder-decoder simplifier (T5/BART-style)\n")
    src = tok.encode(CUSTOM_CLAUSES[0], max_len=128)
    tgt = tok.encode("you cannot transfer this agreement unless the other side agrees in writing", bos=True)
    fn_tgt = lambda t: model(torch.tensor([src]), t)                             # vary the target only
    fn_src = lambda s: model(s, torch.tensor([tgt]))                             # vary the source only
    lines.append(f"- Mask test, causal target mask: **{ok(causal_invariance(fn_tgt, tgt, 4, len(tok)))}**")
    lines.append(f"- Mask test, source padding invariance (cross-attention ignores source `<pad>`): "
                 f"**{ok(padding_invariance(fn_src, src, tok.pad_id))}**\n")
    pairs = D.seq2seq_data()["val"][:4] + [(CUSTOM_CLAUSES[1], "(custom, no reference)")]
    lines.append("| Dense clause (validation contract) | Teacher reference | Model output (greedy) |\n|---|---|---|")
    for clause, ref in pairs:
        out = model.greedy_generate(torch.tensor([tok.encode(clause, max_len=128)]), tok.bos_id, tok.eos_id)
        short = clause if len(clause) < 220 else clause[:217] + "..."
        lines.append(f"| {short} | {ref} | {tok.decode(out[0].tolist())} |")
    lines.append("")


def main():
    torch.manual_seed(0)
    lines = ["# Phase 1 sanity checks\n", "Generated by `python -m phase1_transformers.sanity_checks`.\n"]
    for section in (encoder_section, decoder_section, seq2seq_section):
        section(lines)
    (OUT_DIR / "sanity_checks.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
