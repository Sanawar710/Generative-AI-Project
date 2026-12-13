"""Grounded generation: retrieve -> similarity gate -> prompt -> LLM -> parse JSON.

  python -m phase2_rag.generate --question "Under the ... Agreement, can a party assign ...?"
  python -m phase2_rag.generate --question "..." --adapter phase3_peft/adapter --mode hybrid

Base vs fine-tuned: the adapter is loaded with PeftModel on top of the SAME 4-bit base model;
`use_adapter=False` runs the base by disabling the adapter, so nothing else differs.
"""
import argparse
import json
from contextlib import nullcontext

import torch

from phase2_rag import config as C
from phase2_rag.prompt import FALLBACK_RESPONSE, build_messages, parse_response
from phase2_rag.retrieve import Retriever


def load_llm(model_name=C.LLM_NAME, adapter_dir=None):
    """4-bit NF4 on GPU (fp16 compute, T4 has no bf16); float32 on CPU. Optional LoRA adapter on top."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_name)
    if torch.cuda.is_available():
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quant, device_map="auto",
                                                     dtype=torch.float16)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return tok, model


class RAGPipeline:
    def __init__(self, retriever, tok, model, threshold=C.SIM_THRESHOLD, top_k=C.TOP_K):
        if threshold is None:
            raise ValueError("SIM_THRESHOLD is not set: run `python -m phase2_rag.evaluate calibrate` first")
        self.retriever, self.tok, self.model = retriever, tok, model
        self.threshold, self.top_k = threshold, top_k

    @torch.no_grad()
    def llm(self, messages, use_adapter=True):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        has_adapter = hasattr(self.model, "disable_adapter")
        ctx = self.model.disable_adapter() if (has_adapter and not use_adapter) else nullcontext()
        with ctx:
            out = self.model.generate(**enc, max_new_tokens=C.MAX_NEW_TOKENS, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def answer(self, question, mode=C.RETRIEVAL_MODE, use_adapter=True):
        hits, top1 = self.retriever.search(question, k=self.top_k, mode=mode)
        record = {"question": question, "mode": mode, "top1_cosine": round(top1, 4),
                  "retrieved": [h["chunk_id"] for h in hits], "hits": hits}
        if top1 < self.threshold:                       # similarity gate: no LLM call at all
            return {**record, "fallback_triggered": True, "raw": None, "response": FALLBACK_RESPONSE,
                    "strict_json": True, "schema_ok": True, "errors": []}
        raw = self.llm(build_messages(question, hits), use_adapter=use_adapter)
        parsed = parse_response(raw)
        return {**record, "fallback_triggered": False, "raw": raw, "response": parsed["parsed"],
                "strict_json": parsed["strict_json"], "schema_ok": parsed["schema_ok"], "errors": parsed["errors"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--mode", default=C.RETRIEVAL_MODE, choices=["dense", "hybrid"])
    ap.add_argument("--adapter", default=None)
    args = ap.parse_args()
    tok, model = load_llm(adapter_dir=args.adapter)
    rec = RAGPipeline(Retriever(), tok, model).answer(args.question, mode=args.mode)
    rec.pop("hits")
    print(json.dumps(rec, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
