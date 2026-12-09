"""Train one of the three Phase 1 models on CPU (or GPU if present).

  python -m phase1_transformers.train --model encoder
  python -m phase1_transformers.train --model decoder
  python -m phase1_transformers.train --model seq2seq     # needs data/simplifications.jsonl

Writes checkpoints/<model>.pt (+ tokenizer), outputs/<model>_loss.png, outputs/<model>_history.json
and outputs/<model>_metrics.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from phase1_transformers import data as D
from phase1_transformers.models import DecoderLM, EncoderClassifier, Seq2SeqTransformer
from phase1_transformers.tokenizer import WordTokenizer

HERE = Path(__file__).resolve().parent
CKPT_DIR, OUT_DIR = HERE / "checkpoints", HERE / "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# All inside the handout limits: d_model 128-256, layers 2-4, heads 2-4, max_seq_len 128-256.
CONFIGS = {
    "encoder": dict(d_model=128, n_heads=4, n_layers=2, d_ff=512, max_len=128, dropout=0.1,
                    epochs=15, lr=5e-4, batch_size=32),
    "decoder": dict(d_model=128, n_heads=4, n_layers=3, d_ff=512, max_len=128, dropout=0.1,
                    epochs=15, lr=5e-4, batch_size=32),
    "seq2seq": dict(d_model=128, n_heads=4, n_layers=2, d_ff=512, max_len=128, dropout=0.1,
                    epochs=30, lr=5e-4, batch_size=32),
}


# ----------------------------------------------------------------------------- data -> tensors
def build_examples(model_name, cfg):
    """Returns tokenizer, train examples, val examples, extra (test set / class names)."""
    L = cfg["max_len"]
    if model_name == "encoder":
        splits = D.classification_data(D.load_cuad())
        tok = WordTokenizer.build([t for t, _ in splits["train"]])
        enc = lambda rows: [(torch.tensor(tok.encode(t, max_len=L, cls_token=True)), y) for t, y in rows]
        return tok, enc(splits["train"]), enc(splits["val"]), {"test": enc(splits["test"])}
    if model_name == "decoder":
        splits = D.lm_data(D.load_cuad())
        tok = WordTokenizer.build(splits["train"])
        # sequence = <bos> clause <eos>, cut to L+1 so that input and target are both length <= L
        enc = lambda rows: [torch.tensor(tok.encode(t, max_len=L + 1, bos=True, eos=True)) for t in rows]
        return tok, enc(splits["train"]), enc(splits["val"]), {}
    splits = D.seq2seq_data()
    tok = WordTokenizer.build([s for pair in splits["train"] for s in pair])
    enc = lambda rows: [(torch.tensor(tok.encode(src, max_len=L)),
                         torch.tensor(tok.encode(tgt, max_len=L + 1, bos=True, eos=True))) for src, tgt in rows]
    return tok, enc(splits["train"]), enc(splits["val"]), {}


def batches(examples, batch_size, pad_id, shuffle, model_name):
    order = torch.randperm(len(examples)).tolist() if shuffle else range(len(examples))
    order = list(order)
    for i in range(0, len(order), batch_size):
        rows = [examples[j] for j in order[i:i + batch_size]]
        if model_name == "encoder":
            x = pad_sequence([r[0] for r in rows], batch_first=True, padding_value=pad_id)   # (B, S)
            y = torch.tensor([r[1] for r in rows])                                           # (B,)
            yield x, y
        elif model_name == "decoder":
            seq = pad_sequence(rows, batch_first=True, padding_value=pad_id)                 # (B, T+1)
            yield seq[:, :-1], seq[:, 1:]                                                    # input (B, T), target (B, T) shifted by one
        else:
            src = pad_sequence([r[0] for r in rows], batch_first=True, padding_value=pad_id) # (B, S)
            tgt = pad_sequence([r[1] for r in rows], batch_first=True, padding_value=pad_id) # (B, T+1)
            yield (src, tgt[:, :-1]), tgt[:, 1:]                                             # teacher forcing


def build_model(model_name, cfg, vocab_size, pad_id):
    common = dict(d_model=cfg["d_model"], n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], d_ff=cfg["d_ff"],
                  max_len=cfg["max_len"], dropout=cfg["dropout"], pad_id=pad_id)
    if model_name == "encoder":
        return EncoderClassifier(vocab_size, len(D.CLASSES), **common)
    if model_name == "decoder":
        return DecoderLM(vocab_size, **common)
    return Seq2SeqTransformer(vocab_size, **common)


def to_device(x):
    """Moves a batch tensor, or a (src, tgt_in) tuple of tensors, to DEVICE."""
    return tuple(t.to(DEVICE) for t in x) if isinstance(x, tuple) else x.to(DEVICE)


def compute_loss(model, model_name, x, y, pad_id):
    x, y = to_device(x), y.to(DEVICE)
    if model_name == "encoder":
        logits = model(x)                                                    # (B, C)
        return F.cross_entropy(logits, y)
    logits = model(*x) if model_name == "seq2seq" else model(x)              # (B, T, V)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)),              # (B*T, V)
                           y.reshape(-1), ignore_index=pad_id)               # (B*T,) padding positions ignored


@torch.no_grad()
def evaluate_loss(model, model_name, examples, cfg, pad_id):
    model.eval()
    total, n = 0.0, 0
    for x, y in batches(examples, cfg["batch_size"], pad_id, False, model_name):
        bs = y.size(0)
        total += compute_loss(model, model_name, x, y, pad_id).item() * bs
        n += bs
    return total / n


@torch.no_grad()
def classification_report(model, examples, pad_id):
    """Accuracy, macro-F1 and confusion matrix (rows = true class, cols = predicted)."""
    model.eval()
    C = len(D.CLASSES)
    cm = torch.zeros(C, C, dtype=torch.long)
    for x, y in batches(examples, 64, pad_id, False, "encoder"):
        pred = model(x.to(DEVICE)).argmax(dim=-1).cpu()                      # (B,)
        for t, p in zip(y.tolist(), pred.tolist()):
            cm[t, p] += 1
    tp = cm.diag().float()
    precision = tp / cm.sum(0).clamp(min=1)
    recall = tp / cm.sum(1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-9)
    return {"accuracy": round(tp.sum().item() / cm.sum().item(), 4), "macro_f1": round(f1.mean().item(), 4),
            "per_class_f1": {c: round(v, 4) for c, v in zip(D.CLASSES, f1.tolist())},
            "confusion_matrix": cm.tolist(), "n": int(cm.sum())}


def plot_curves(history, model_name):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(5, 3.5))
    plt.plot(epochs, history["train_loss"], marker="o", ms=3, label="train")
    plt.plot(epochs, history["val_loss"], marker="o", ms=3, label="validation")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.title({"encoder": "Encoder-only classifier", "decoder": "Decoder-only LM",
               "seq2seq": "Encoder-decoder simplifier"}[model_name])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"{model_name}_loss.png", dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=CONFIGS, required=True)
    ap.add_argument("--epochs", type=int, default=None, help="override the config")
    args = ap.parse_args()
    name, cfg = args.model, dict(CONFIGS[args.model])
    if args.epochs:
        cfg["epochs"] = args.epochs
    torch.manual_seed(42)
    CKPT_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    tok, train_ex, val_ex, extra = build_examples(name, cfg)
    model = build_model(name, cfg, len(tok), tok.pad_id).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] device={DEVICE} vocab={len(tok)} train={len(train_ex)} val={len(val_ex)} params={n_params:,} cfg={cfg}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    history, best_val = {"train_loss": [], "val_loss": []}, math.inf
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in batches(train_ex, cfg["batch_size"], tok.pad_id, True, name):
            loss = compute_loss(model, name, x, y, tok.pad_id)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * y.size(0)
            n += y.size(0)
        val_loss = evaluate_loss(model, name, val_ex, cfg, tok.pad_id)
        history["train_loss"].append(round(total / n, 4))
        history["val_loss"].append(round(val_loss, 4))
        print(f"epoch {epoch:2d}  train {total / n:.4f}  val {val_loss:.4f}  ({time.time() - start:.0f}s)")
        if val_loss < best_val:                      # keep the checkpoint with the best validation loss
            best_val = val_loss
            state = {k: v.cpu() for k, v in model.state_dict().items()}   # CPU tensors: loadable on any machine
            torch.save({"model": state, "cfg": cfg, "best_epoch": epoch}, CKPT_DIR / f"{name}.pt")
    tok.save(CKPT_DIR / f"{name}_vocab.json")
    plot_curves(history, name)

    # final metrics with the best checkpoint
    model.load_state_dict(torch.load(CKPT_DIR / f"{name}.pt", map_location=DEVICE)["model"])
    metrics = {"best_val_loss": round(best_val, 4), "best_epoch": history["val_loss"].index(min(history["val_loss"])) + 1,
               "params": n_params, "vocab_size": len(tok), "n_train": len(train_ex), "n_val": len(val_ex),
               "train_seconds": round(time.time() - start), "config": cfg}
    if name == "encoder":
        metrics["val"] = classification_report(model, val_ex, tok.pad_id)
        metrics["test"] = classification_report(model, extra["test"], tok.pad_id)
        metrics["classes"] = D.CLASSES
    else:
        metrics["val_perplexity"] = round(math.exp(best_val), 2)
    with open(OUT_DIR / f"{name}_history.json", "w") as f:
        json.dump(history, f, indent=1)
    with open(OUT_DIR / f"{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps({k: v for k, v in metrics.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
