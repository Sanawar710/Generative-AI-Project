"""QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the Phase 3 instruction set (Colab T4).

  python -m phase3_peft.train_qlora

Base weights: 4-bit NF4 (frozen). Trainable: LoRA matrices A (r x d_in) and B (d_out x r) on every
linear projection; the update is W + (alpha / r) * B A. Loss is computed on the answer tokens only.
Writes adapter/ (adapter_model.safetensors + adapter_config.json), outputs/training_log.json and
outputs/qlora_loss.png.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from phase2_rag import config as C

HERE = Path(__file__).resolve().parent
ADAPTER_DIR, OUT_DIR = HERE / "adapter", HERE / "outputs"
DATA = HERE / "data" / "instructions.jsonl"

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
TRAIN = dict(num_train_epochs=2, learning_rate=2e-4, per_device_train_batch_size=2, gradient_accumulation_steps=8,
             lr_scheduler_type="cosine", warmup_ratio=0.05, max_length=2048, seed=42)


def load_split(split):
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    rows = [r for r in rows if r["split"] == split]
    # conversational prompt-completion format: TRL applies the chat template and masks the prompt from the loss
    return Dataset.from_list([{"prompt": r["messages"],
                               "completion": [{"role": "assistant", "content": r["completion"]}]} for r in rows])


def main():
    assert torch.cuda.is_available(), "QLoRA training needs a CUDA GPU (Colab T4)"
    from phase3_peft.build_instructions import DATA_VERSION
    stats = json.loads((DATA.parent / "instructions_stats.json").read_text(encoding="utf-8"))
    assert stats.get("data_version") == DATA_VERSION, \
        "instructions.jsonl is from an older teacher run: finish Step 3 (build_instructions --stage teacher) first"
    OUT_DIR.mkdir(exist_ok=True)
    train_ds, val_ds = load_split("train"), load_split("val")
    tok = AutoTokenizer.from_pretrained(C.LLM_NAME)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)          # fp16: the T4 has no bf16
    model = AutoModelForCausalLM.from_pretrained(C.LLM_NAME, quantization_config=bnb, device_map="auto",
                                                 dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(**LORA))
    for p in model.parameters():                     # LoRA weights in fp32 so fp16 AMP can unscale their gradients
        if p.requires_grad:
            p.data = p.data.float()
    trainable, total = model.get_nb_trainable_parameters()   # counts 4-bit packed weights at full size
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")

    args = SFTConfig(output_dir=str(HERE / "runs"), fp16=True, bf16=False, gradient_checkpointing=True,
                     optim="paged_adamw_8bit", logging_steps=5, eval_strategy="steps", eval_steps=10,
                     per_device_eval_batch_size=2, save_strategy="no", report_to="none",
                     completion_only_loss=True, **TRAIN)
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tok)
    start = time.time()
    trainer.train()
    runtime = time.time() - start
    model.save_pretrained(ADAPTER_DIR)
    tok.save_pretrained(ADAPTER_DIR)

    hist = trainer.state.log_history
    train_pts = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    val_pts = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    log = {"data_version": DATA_VERSION, "base_model": C.LLM_NAME, "quantization": "4-bit NF4, double quant, fp16 compute", "lora": LORA,
           "training": TRAIN, "effective_batch_size": TRAIN["per_device_train_batch_size"] * TRAIN["gradient_accumulation_steps"],
           "trainable_params": trainable, "total_params": total,
           "trainable_percent": round(100 * trainable / total, 4),
           "n_train": len(train_ds), "n_val": len(val_ds), "steps": trainer.state.global_step,
           "runtime_minutes": round(runtime / 60, 1), "gpu": torch.cuda.get_device_name(0),
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "train_loss": train_pts, "val_loss": val_pts}
    with open(OUT_DIR / "training_log.json", "w") as f:
        json.dump(log, f, indent=1)

    plt.figure(figsize=(5, 3.5))
    plt.plot(*zip(*train_pts), label="train")
    plt.plot(*zip(*val_pts), marker="o", ms=3, label="validation")
    plt.xlabel("optimizer step")
    plt.ylabel("loss (answer tokens)")
    plt.title(f"QLoRA r={LORA['r']}, alpha={LORA['lora_alpha']} on {C.LLM_NAME.split('/')[-1]}", fontsize=9)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "qlora_loss.png", dpi=200)
    print(json.dumps({k: v for k, v in log.items() if k not in ("train_loss", "val_loss")}, indent=1))


if __name__ == "__main__":
    main()
