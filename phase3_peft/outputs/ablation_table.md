## Base+RAG vs LoRA+RAG (40 questions, dense retrieval, k=5)

| Metric | Base + RAG | LoRA + RAG |
|---|---|---|
| JSON-schema compliance | 0.825 | 1.000 |
| Strict JSON (no extra text) | 0.225 | 1.000 |
| Eligibility accuracy (answerable) | 0.441 | 0.706 |
| Correct refusal (unanswerable) | 0.833 | 0.833 |
| False refusal rate (answerable) | 0.029 | 0.029 |
| Exact clause-citation precision | 0.298 | 0.488 |
| Cites >= 1 gold chunk | 0.412 | 0.559 |
| Citations not in retrieved set | 0.000 | 0.000 |
| Inline citations match list | 0.000 | 0.000 |
| Missed policy exceptions (Conditional) | 1.000 | 1.000 |
| ROUGE-L F1 vs gold clause | 0.095 | 0.265 |
| BERTScore F1 vs gold clause | 0.646 | 0.851 |
| LLM-judge faithfulness | 0.130 | 0.250 |