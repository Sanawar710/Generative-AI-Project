# Legal & Policy Compliance Assistant (CUAD): DS-462 Gen AI with LLMs

Track 2 semester project, GIK Institute (FCSE). Group: Muhammad Sanawar, Rayyan Mehmood, Muqeem Ahmed Somroo.

An end-to-end system over the **Contract Understanding Atticus Dataset (CUAD v1)**:

| Phase | What | Where it runs |
|---|---|---|
| 1 | Three Transformers written from scratch in PyTorch: encoder-only clause classifier, decoder-only clause LM, encoder-decoder clause simplifier | local CPU |
| 2 | RAG over 40 CUAD contracts: cleaning, section/page-aware chunking, bge-small embeddings, FAISS, dense + BM25 hybrid retrieval, similarity-threshold fallback, cited JSON answers, evaluation | retrieval: CPU; generation: Colab T4 |
| 3 | QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on ~600 (question + retrieved context) -> cited-JSON examples; adapter plugged into the Phase 2 pipeline; Base vs LoRA ablation; Gradio demo | Colab T4 |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt            # bitsandbytes is only needed on the GPU
```

**Data.** `data/CUADv1.json` is not committed. Get it from the CUAD release (GitHub `TheAtticusProject/cuad`, file `data.zip` -> `CUADv1.json`) and put it at `data/CUADv1.json`. This is text only: 510 contracts in SQuAD format, 41 clause categories, 13,823 expert answer spans with character offsets.

**GPU steps.** Open [phase3_peft/colab_gpu_runs.ipynb](phase3_peft/colab_gpu_runs.ipynb) in Colab on a T4. Its first cell asks for a zip of this repository, including `data/CUADv1.json` and leaving out `.venv/` and `.git/`, and unpacks it to `MyDrive/Generative-AI-Project`, so every output survives a disconnect. After each step a cell prints the results as plain text, and the last cell downloads all the new result files as one zip, to be unpacked into the repository root.

## How to run

All commands run from the repository root.

### Phase 1: Transformers from scratch
```bash
python -m phase1_transformers.train --model encoder           # 6-class clause classifier
python -m phase1_transformers.train --model decoder           # next-token LM on clause text
python -m phase1_transformers.make_simplifications            # (Colab) teacher plain-English targets
python -m phase1_transformers.train --model seq2seq           # clause -> plain English (run on Colab; trains on any GPU if present)
python -m phase1_transformers.sanity_checks                   # qualitative I/O + automatic mask tests
```
Outputs: `phase1_transformers/outputs/*_loss.png`, `*_metrics.json`, `sanity_checks.md`, `encoder_confusion.png`, `encoder_attention.png`.

### Phase 2: RAG pipeline
```bash
python -m phase2_rag.index                    # select 40 contracts, clean, chunk, embed, index
python -m phase2_rag.build_eval_set           # fixed 40-question benchmark (labels in data/eval_labels.json)
python -m phase2_rag.evaluate calibrate       # choose the similarity threshold on a SEPARATE query set
python -m phase2_rag.evaluate retrieval       # Recall@k / MRR, dense vs hybrid, chunk-size ablation
python -m phase2_rag.generate --question "Under the ETELOS,INC Distributor Agreement, can a party terminate for convenience?"
```

### Phase 3: QLoRA
```bash
python -m phase3_peft.build_instructions --stage prompts   # CPU: questions + retrieved contexts (exact Phase 2 prompt)
python -m phase3_peft.build_instructions --stage teacher   # Colab: teacher JSON targets, validated against gold chunks
python -m phase3_peft.train_qlora                           # Colab: 4-bit QLoRA, r=16, alpha=32, dropout 0.05
python -m phase3_peft.run_ablation [--mode hybrid]          # Colab: Base+RAG vs LoRA+RAG on the same 40 questions
python -m phase3_peft.app --share                           # Colab: Gradio demo
```

## File map

Owners will be filled in when the group divides the work. Each phase folder is self-contained; Phase 3 imports the Phase 2 prompt and pipeline so that fine-tuning uses the exact inference template.

| File | Purpose | Owner |
|---|---|---|
| `phase1_transformers/tokenizer.py` | word-level tokenizer built from the training split | |
| `phase1_transformers/layers.py` | embeddings, sinusoidal PE, scaled dot-product + multi-head attention, FFN, Pre-LN blocks, padding/causal masks | |
| `phase1_transformers/models.py` | EncoderClassifier, DecoderLM, Seq2SeqTransformer (+ generation) | |
| `phase1_transformers/data.py` | CUAD spans -> classification / LM / seq2seq data, contract-level splits | |
| `phase1_transformers/train.py` | shared training loop, loss curves, metrics | |
| `phase1_transformers/sanity_checks.py` | qualitative outputs, mask unit tests, confusion matrix, attention map | |
| `phase1_transformers/make_simplifications.py` | Qwen2.5-7B teacher for plain-English targets (Colab) | |
| `phase2_rag/config.py` | every RAG hyper-parameter (k, chunk size, threshold, models) | |
| `phase2_rag/ingest.py` | contract selection, artifact cleaning, page/section detection, overlapping chunks with char offsets | |
| `phase2_rag/index.py` | bge-small embeddings + FAISS index | |
| `phase2_rag/retrieve.py` | dense, BM25 and hybrid (RRF) top-k retrieval | |
| `phase2_rag/prompt.py` | grounded prompt template, JSON schema, parser | |
| `phase2_rag/generate.py` | RAG pipeline with similarity gate; optional LoRA adapter | |
| `phase2_rag/build_eval_set.py` | benchmark from CUAD spans -> gold chunk IDs | |
| `phase2_rag/evaluate.py` | threshold calibration, retrieval metrics, generation metrics, LLM judge | |
| `phase3_peft/build_instructions.py` | instruction dataset (leak-free, teacher-labelled, validated) | |
| `phase3_peft/train_qlora.py` | QLoRA training + logs | |
| `phase3_peft/run_ablation.py` | Base vs LoRA ablation, tables, chart, failure candidates | |
| `phase3_peft/app.py` | Gradio demo (dense/hybrid, base/LoRA toggles) | |
| `phase3_peft/colab_gpu_runs.ipynb` | all GPU steps in order | |

## Results

TBD: filled in from the runs (see `*/outputs/`).

## Honest limitations

- **Text only, no PDFs.** The CUAD copy we have has no PDFs. "Page" metadata comes from page-number lines in the text ("- 3 -"). That is why the 40 corpus contracts were chosen among those that contain such lines. Hyphenation repair is implemented but CUAD's text has no line-break hyphens, so it never fires.
- **Heuristic sections.** Section labels come from regex heading detection (numbered headings, ALL-CAPS lines). Contracts whose headings are inline in long paragraphs get coarse sections.
- **The eval set is small and partly hand-labelled.** It has 40 questions; gold chunks come from CUAD's expert spans, while the Yes/No/Conditional labels were drafted from those spans and need team verification. Two (category, contract) pairs were excluded because their CUAD span cannot answer the question (reasons in `build_eval_set.py`).
- **Teacher-generated data.** The plain-English targets (Phase 1) and the fine-tuning answers (Phase 3) come from Qwen2.5-7B-Instruct, so they inherit its errors. We spot-check 30 simplifications and manually verify the validation split. The same model family also acts as the faithfulness judge, which can bias the judge toward the student.
- **FAISS on Windows.** Windows Smart App Control on the development laptop blocks faiss's unsigned DLL. `phase2_rag/index.py` then falls back to the same exact inner-product search in numpy (identical rankings to `IndexFlatIP`). Colab uses FAISS.
- **The similarity gate only catches off-topic questions.** It blocks questions unrelated to contracts. In-domain questions about topics a contract does not cover must be refused by the LLM itself.
