## Dense vs hybrid (34 answerable questions, config chunking)

| Mode | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| dense | 0.500 | 0.647 | 0.735 | 0.824 | 0.590 |
| hybrid | 0.412 | 0.559 | 0.588 | 0.706 | 0.481 |

## Chunk-size ablation

| Chunk words | Overlap | #Chunks | Mode | Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|---|---|
| 120 | 30 | 1617 | dense | 0.441 | 0.706 | 0.558 |
| 120 | 30 | 1617 | hybrid | 0.353 | 0.735 | 0.500 |
| 180 | 40 | 1210 | dense | 0.500 | 0.735 | 0.590 |
| 180 | 40 | 1210 | hybrid | 0.412 | 0.588 | 0.481 |
| 300 | 60 | 959 | dense | 0.559 | 0.765 | 0.648 |
| 300 | 60 | 959 | hybrid | 0.500 | 0.588 | 0.545 |