| Variant | NDCG@10 | Prereq-violation rate | Graduation-compliance | Pathway-feasibility |
|---|---|---|---|---|
| CAMP-full | 0.591 | 0.000 | 0.350 | 1.000 |
| CAMP-no-mask | 0.309 | 0.414 | 0.260 | 0.586 |
| CAMP-no-planning | 0.569 | 0.000 | 0.298 | 1.000 |
| CAMP-no-imitation | 0.383 | 0.000 | 0.329 | 1.000 |
| CAMP-no-GNN | 0.552 | 0.000 | 0.367 | 1.000 |
| CAMP-full (64-d encoder, 100k)† | 0.574 | 0.000 | 0.348 | 1.000 |
| CAMP-strong-encoder (128-d, 100k)† | 0.567 | 0.000 | 0.347 | 1.000 |

† Encoder-capacity test at a **matched 100k-timestep budget** (seed 42), NOT the 200k finalised CAMP-full (NDCG@10 0.591) at the top of the table. A deeper+wider 128-d 3-layer GraphSAGE gives NDCG@10 0.567 vs the standard 64-d 2-layer 0.574 (Δ -0.007); violations stay 0.000. No NDCG gain from a stronger encoder. [src] camp_strong_encoder.json :: arms._
