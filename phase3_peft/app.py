"""Gradio demo of the final assistant: Phase 2 RAG + Phase 3 QLoRA adapter (run on Colab T4).

  python -m phase3_peft.app --share

Toggles: dense vs hybrid retrieval, base vs fine-tuned model (same loaded model, adapter on/off).
"""
import argparse
import json
from pathlib import Path

import gradio as gr

from phase2_rag import config as C
from phase2_rag.generate import RAGPipeline, load_llm
from phase2_rag.retrieve import Retriever

ADAPTER_DIR = Path(__file__).resolve().parent / "adapter"
MODELS = ["LoRA fine-tuned", "Base"]


def example_questions():
    docs = json.load(open(C.INDEX_DIR / "corpus.json", encoding="utf-8"))["docs"]
    a, b, c = docs[0]["doc_name"], docs[5]["doc_name"], docs[12]["doc_name"]
    return [[f"Under the {a}, can a party assign the agreement without the other party's consent?", "dense", MODELS[0]],
            [f"Under the {b}, is liability for damages limited?", "dense", MODELS[0]],
            [f"Does the {c} renew automatically?", "hybrid", MODELS[0]],
            [f"Under the {a}, how many days of paid vacation do employees get?", "dense", MODELS[0]],   # absent topic
            ["Can I cancel the contract whenever I want?", "hybrid", MODELS[0]],                       # no contract named
            ["What is the capital of Australia?", "dense", MODELS[0]]]                                 # out of scope


def build_ui(pipe):
    def run(question, retrieval, model_choice):
        rec = pipe.answer(question, mode=retrieval, use_adapter=(model_choice == MODELS[0]))
        resp = rec["response"] if rec["schema_ok"] else None
        if rec["fallback_triggered"]:
            gate = (f"**Similarity gate triggered:** top-1 cosine {rec['top1_cosine']:.3f} < threshold "
                    f"{pipe.threshold:.3f}. The LLM was not called.")
        else:
            gate = f"Top-1 cosine {rec['top1_cosine']:.3f} >= threshold {pipe.threshold:.3f}: context passed to the LLM."
        eligibility = resp["eligibility"] if resp else "INVALID OUTPUT (failed JSON schema)"
        answer = resp["answer"] if resp else f"Raw model output:\n\n{rec['raw']}"
        json_view = resp if resp else {"raw": rec["raw"], "errors": rec["errors"]}
        cited = set(resp["citations"]) if resp else set()
        cited_md = "\n\n".join(f"**[{h['chunk_id']}]** {h['doc_name']} | {h['section']} | page {h['page']}\n\n> {h['text']}"
                               for h in rec["hits"] if h["chunk_id"] in cited) or "_No chunks cited._"
        table = [[h["rank"], h["chunk_id"], h["doc_name"], h["section"], h["page"], h["score"], h["cosine"],
                  "yes" if h["chunk_id"] in cited else ""] for h in rec["hits"]]
        return eligibility, answer, json_view, cited_md, table, gate

    with gr.Blocks(title="CUAD Contract Compliance Assistant") as demo:
        gr.Markdown("# Contract Compliance Assistant (CUAD)\nAnswers only from 40 indexed CUAD contracts, "
                    "with chunk citations. Name the contract in your question.")
        with gr.Row():
            question = gr.Textbox(label="Question", lines=2, scale=4)
            with gr.Column(scale=1):
                retrieval = gr.Radio(["dense", "hybrid"], value=C.RETRIEVAL_MODE, label="Retrieval")
                model_choice = gr.Radio(MODELS, value=MODELS[0], label="Model")
                ask = gr.Button("Ask", variant="primary")
        gate = gr.Markdown()
        with gr.Row():
            eligibility = gr.Textbox(label="Eligibility", scale=1)
            answer = gr.Textbox(label="Answer", lines=4, scale=3)
        with gr.Row():
            json_view = gr.JSON(label="Structured JSON output")
            cited_md = gr.Markdown(label="Cited chunks")
        table = gr.Dataframe(headers=["rank", "chunk", "contract", "section", "page", "score", "cosine", "cited"],
                             label="Retrieved top-k")
        outputs = [eligibility, answer, json_view, cited_md, table, gate]
        ask.click(run, [question, retrieval, model_choice], outputs)
        question.submit(run, [question, retrieval, model_choice], outputs)
        gr.Examples(example_questions(), [question, retrieval, model_choice])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="public link (needed on Colab)")
    args = ap.parse_args()
    adapter = str(ADAPTER_DIR) if ADAPTER_DIR.exists() else None
    if adapter is None:
        print("WARNING: no adapter found; both model options run the base model")
    tok, model = load_llm(adapter_dir=adapter)
    build_ui(RAGPipeline(Retriever(), tok, model)).launch(share=args.share)


if __name__ == "__main__":
    main()
