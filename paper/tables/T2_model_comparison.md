| Model | NDCG@10 | Recall@10 | F1 (micro) | ROC-AUC (micro) | Prereq-violation rate | Graduation-compliance | Pathway-feasibility |
|---|---|---|---|---|---|---|---|
| Collaborative filtering | 0.540 | 0.613 | 0.174 | 0.957 | 0.215 | 0.495 | 0.785 |
| Matrix factorisation | 0.521 | 0.648 | 0.315 | 0.951 | 0.127 | 0.378 | 0.873 |
| Random forest | 0.723 | 0.773 | 0.411 | 0.975 | 0.141 | 0.326 | 0.859 |
| Gradient-boosted (XGBoost) | 0.702 | 0.759 | 0.500 | 0.978 | 0.115 | 0.312 | 0.885 |
| Deep NN | 0.775 | 0.816 | 0.581 | 0.984 | 0.047 | 0.335 | 0.953 |
| Pure GNN | 0.143 | 0.221 | 0.106 | 0.882 | 0.434 | 0.246 | 0.566 |
| CAMP (ours) | 0.591 | 0.655 | 0.334 | 0.836 | 0.000 | 0.350 | 1.000 |

_All baselines (including Gradient-boosted / XGBoost) are shown UNMASKED. Applying the same eligibility mask to XGBoost drives its prereq-violation rate to 0.000 (from 0.115), confirming the mask is model-agnostic. [src] gradient_boosted.json :: variants._
