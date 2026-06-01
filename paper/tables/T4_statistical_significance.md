| Comparison | CAMP mean NDCG@10 | Other mean NDCG@10 | Paired t / F | t / ANOVA p-value | Wilcoxon p-value |
|---|---|---|---|---|---|
| CAMP vs Collaborative filtering | 0.591 | 0.540 | 15.85 | 1.47e-55 | 3.80e-60 |
| CAMP vs Matrix factorisation | 0.591 | 0.521 | 21.323 | 1.27e-97 | 1.83e-103 |
| CAMP vs Random forest | 0.591 | 0.723 | -33.87 | 5.12e-232 | 8.46e-236 |
| CAMP vs Deep NN | 0.591 | 0.775 | -56.461 | 0.00e+00 | 0.00e+00 |
| CAMP vs Pure GNN | 0.591 | 0.143 | 98.703 | 0.00e+00 | 0.00e+00 |
| CAMP 5-seed stability (100k; n_seeds=5) | 0.568 ± 0.008 | — (distinct from 0.591 final) | — | — | — |
| One-way ANOVA (6 models) | — | — | F=4610.4194 | 0.00e+00 | — |
