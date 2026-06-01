# CAMP / CAP-Bench — FACTS.md

**Single source of truth for the paper.** Every number below is copied verbatim
from a result JSON (or committed model artefact) in `data/cap_bench/v3_3inst/`.
The `[src]` tag after each fact gives `file :: json.path`. JSON wins over any
phase-log prose on discrepancy. British English; vendor-neutral (rule-based
academic planning systems, never a product name).

Two CAMP NDCG@10 numbers are kept **deliberately distinct** and must never be
merged: **0.591** = the finalised 200k-timestep model (the headline); **0.568 ±
0.008** = the 5-seed stability study at 100k timesteps. They measure different
things.

---

## 1. Dataset facts

| Fact | Value | [src] |
|---|---|---|
| Institutions / fields | Khalifa University — Computer Science; American University of Sharjah — Information Systems; UNC Chapel Hill — Economics | dataset_stats.json :: merge.courses_per_institution (keys); datasheet.md |
| Provenance | synthetic students over **real public course catalogues**; no real student records | datasheet.md (Provenance section) |
| Programmes | BSc Computer Science; BSBA Information Systems & Business Analytics; BA/BS Economics | datasheet.md |
| Total courses | 262 | dataset_stats.json :: merge.courses (262 = 59+129+74) |
| Courses per institution | khalifa 59 · aus 129 · unc 74 | dataset_stats.json :: merge.courses_per_institution |
| Total students | 4,500 (1,500 each) | dataset_stats.json :: n_students, n_students_per_institution |
| Graduation rate (overall) | 0.7411 | dataset_stats.json :: overall.graduation_rate |
| Graduation rate (per inst) | khalifa 0.7273 · aus 0.7373 · unc 0.7587 | dataset_stats.json :: per_institution.<inst>.graduation_rate |
| Mean final GPA | 2.9485 | dataset_stats.json :: overall.mean_final_gpa |
| Population pass rate | 0.9551 | dataset_stats.json :: overall.population_pass_rate |
| Mean terms to graduate | 10.7766 | dataset_stats.json :: overall.mean_terms_to_graduate |
| Enrolment rows | 182,355 (graded 180,022) | dataset_stats.json :: overall.total_enrolment_rows / graded_enrolment_rows |
| Courses-per-term mean / std | 3.744 / 1.2923 (range 1–6) | dataset_stats.json :: courses_per_term.{mean,std,min,max} |
| Courses-per-term histogram | 1:2453, 2:8554, 3:6027, 4:14338, 5:15238, 6:1473 | dataset_stats.json :: courses_per_term.histogram |
| Start-state mix | new 2682 · mid_degree 879 · transfer 700 · returning 239 | dataset_stats.json :: start_state_mix |
| Term-load mix | full_time 3124 · part_time 918 · overload 458 | dataset_stats.json :: term_load_mix |
| Gender | F 2253 · M 2247 | dataset_stats.json :: demographics.gender |
| GPA band | low 1092 · med 2252 · high 1156 | dataset_stats.json :: demographics.gpa_band |
| Splits (samples) | train 30,560 · val 6,417 · test 6,606 | task_summary.json :: splits.<split>.n_samples |
| Splits (students) | 3,150 / 675 / 675 (70/15/15, stratified by university) | datasheet.md (Splits); 4500×{0.7,0.15,0.15} |
| Native degree totals | khalifa 130 · aus 120 · unc 120 (= scoped total) | dataset_stats.json :: merge.per_institution.<inst>.{native_total,scoped_total} |
| Credit normalisation | published semester-credit integers carried through | datasheet.md (Credit normalisation) |

### 1.1 Per-institution prerequisite DAG (real + augmented hybrid)

| Inst | courses | real edges | augmented edges | acyclic | max chain depth | [src] |
|---|---|---|---|---|---|---|
| khalifa | 59 | 56 | 11 | true | 6 | dataset_stats.json :: merge.per_institution.khalifa.dag |
| aus | 129 | 180 | 10 | true | 4 | dataset_stats.json :: merge.per_institution.aus.dag |
| unc | 74 | 104 | 10 | true | 4 | dataset_stats.json :: merge.per_institution.unc.dag |

Graduation-threshold reconstruction (CORE gateway + SUPPORT gateway + ELECTIVE
credit minimum) per institution: khalifa core 13 courses/41 cr + support 6/21 cr
+ electives min 68 cr (pool 40 courses/120 cr); aus 3/9 + 25/75 + 36 (101/303);
unc 10/31 + 7/25 + 64 (57/151). [src] dataset_stats.json :: merge.per_institution.<inst>

---

## 2. Method facts

| Fact | Value | [src] |
|---|---|---|
| CAMP architecture | GraphSAGE encoder → state vector → MaskablePPO policy → constraint mask → next-term set | camp_results.json :: hyperparameters.note; src/models/{camp,rl_env}.py |
| RL algorithm | MaskablePPO (sb3-contrib), MlpPolicy | camp_results.json :: hyperparameters.{algorithm,policy} |
| Constraint mask | `ConstraintEngine.eligible_courses` — illegal (prereq-unmet / passed / over-cap) actions masked ⇒ **structural 0-violation guarantee** | src/models/rl_env.py :: action_masks; src/constraint_engine/engine.py :: eligible_courses |
| Reward weights | w_plan = 1.0, w_imit = 12.0 (both strictly > 0) | camp_results.json :: hyperparameters.{w_plan,w_imit} |
| Reward components | planning (progress to unmet required rules + downstream-unlock via DAG centrality + GPA-fit + graduation bonus − overload/unmet penalties) + imitation (first post-warm-start term vs actual next-term set) | src/models/rl_env.py |
| Warm start | episodes begin from a sampled train student's real mid-trajectory state | camp_results.json :: hyperparameters.warm_start (true); src/models/rl_env.py |
| Timesteps (final) | 200,000 per institution | camp_results.json :: hyperparameters.total_timesteps |
| Policies | three per-institution policies (distinct action spaces / DAGs) | camp_results.json :: training (khalifa/aus/unc) |
| PPO hyperparameters | lr 0.001 · n_steps 2048 · batch 64 · gamma 0.99 · ent_coef 0.01 | camp_results.json :: hyperparameters |
| Institution-masking | a model only recommends courses from the student's own institution | models_summary.json (per-model ndcg10_by_university); datasheet.md |
| GraphSAGE hyperparameters | emb dim 64 · 2 layers · dropout 0.3 · Adam lr 0.01 · aggr sum · val-edge fraction 0.15 | models/embeddings.pt :: hyperparams |

### 2.1 Baseline hyperparameters

| Baseline | Spec | [src] |
|---|---|---|
| Collaborative filtering | item–item cosine over train passed-incidence | results/baseline_collaborative_filtering.json :: hyperparameters |
| Matrix factorisation | TruncatedSVD, n_components 32, random_state 42 | results/baseline_matrix_factorisation.json :: hyperparameters |
| Random forest | RandomForestClassifier, 200 trees, min_samples_leaf 2, multi-output multilabel | results/baseline_random_forest.json :: hyperparameters |
| Gradient-boosted (XGBoost) | XGBoost 2.1.4 XGBClassifier, one-vs-rest over 262 courses, 300 trees, max_depth 6, lr 0.1, tree_method hist, CPU, random_state 42; same summary features as Random forest | gradient_boosted.json :: variants.gradient_boosted.hyperparameters |
| Deep NN | MLP [in→256→128→262], ReLU, dropout 0.3, BCEWithLogits, Adam lr 1e-3 | results/baseline_deep_nn.json :: hyperparameters |
| Pure GNN | GraphSAGE dot-product (inductive student = mean of history-course embeddings) | results/baseline_pure_gnn.json :: hyperparameters |

---

## 3. Experimental-setup facts

| Fact | Value | [src] |
|---|---|---|
| Task | next-term course-set prediction | models_summary.json :: task |
| n_test | 6,606 | models_summary.json :: n_test_samples; camp_results.json :: n_test_samples |
| Train / val / test samples | 30,560 / 6,417 / 6,606 | task_summary.json :: splits |
| Mean target-set size (test) | 3.7047 (std 1.304) | task_summary.json :: splits.test.{mean,std}_target_set_size |
| Vocabulary | 262 courses | task_summary.json :: vocab_size |
| Metric harness | Recall/Precision/NDCG/MAP/HitRatio @{1,3,5,10}; multilabel Acc/P/R/F1/ROC-AUC; prereq-violation rate; graduation-compliance; pathway-feasibility | models_summary.json :: models.*.{ranking_metrics,classification_metrics,...} |
| Seed | 42 | camp_results.json :: hyperparameters.seed |
| Compute | CPU-only | CLAUDE.md (conventions) |
| Graph | 262 course + 3,150 train-student nodes; 371 prereq / 121,888 took / 3,960 similar_to edges; course feat dim 30, student feat dim 11; Jaccard threshold 0.5 | models/graph_summary.json |

---

## 4. Results facts (test split, n = 6,606)

### 4.1 Seven-model comparison

| Model | NDCG@10 | Recall@10 | F1 (micro) | ROC-AUC (micro) | viol rate | grad-compliance | pathway-feasibility | [src] |
|---|---|---|---|---|---|---|---|---|
| Collaborative filtering | 0.540299 | 0.613094 | 0.174121 | 0.956613 | 0.215317 | 0.494803 | 0.784685 | models_summary.json :: models.collaborative_filtering |
| Matrix factorisation | 0.520557 | 0.648136 | 0.314611 | 0.951101 | 0.127286 | 0.377536 | 0.872711 | models_summary.json :: models.matrix_factorisation |
| Random forest | 0.722540 | 0.773236 | 0.410943 | 0.975347 | 0.141198 | 0.325512 | 0.858800 | models_summary.json :: models.random_forest |
| Gradient-boosted (XGBoost) | 0.701705 | 0.758777 | 0.499714 | 0.978147 | 0.114691 | 0.312040 | 0.885306 | gradient_boosted.json :: variants.gradient_boosted |
| Deep NN | 0.774549 | 0.815842 | 0.580822 | 0.983590 | 0.046809 | 0.335049 | 0.953184 | models_summary.json :: models.deep_nn |
| Pure GNN | 0.143449 | 0.221072 | 0.105994 | 0.881971 | 0.433617 | 0.245988 | 0.566399 | models_summary.json :: models.pure_gnn |
| **CAMP** | **0.590506** | 0.655127 | 0.333628 | 0.836197 | **0.000000** | 0.350086 | **1.000000** | models_summary.json :: models.camp; camp_results.json |

CAMP headline (finalised 200k): **NDCG@10 0.591, violation 0.000, pathway
feasibility 1.000, graduation-compliance 0.350**. [src] camp_results.json ::
{ranking_metrics.NDCG@10, prereq_violation_rate_topk, pathway_feasibility,
graduation_compliance}. CAMP is the only model with viol 0 and feasibility 1.0;
NDCG gap to Deep NN = 0.591 − 0.775 = −0.184.

**XGBoost (gradient-boosted) baseline.** XGBoost 2.1.4, 300 trees, depth 6, lr
0.1, `hist`, CPU, one-vs-rest over 262 courses, seed 42; same summary features as
the Random forest. Shown **unmasked** in the table above (NDCG@10 0.702, viol
0.115), consistent with how every other baseline is reported. It is a strong
classifier — second-highest F1 (0.500) and ROC-AUC (0.978) — yet still violates
prerequisites on 11.5 % of recommendations. **Model-agnostic-mask evidence:**
applying the identical eligibility mask to XGBoost (the same locked
`evaluate_model(eligible_mask=True) → ConstraintEngine.eligible_courses` path)
drives its prereq-violation rate to **0.000** (masked NDCG@10 rises to 0.724,
pathway-feasibility 1.000) — the mask is not CAMP-specific. [src]
gradient_boosted.json :: variants.{gradient_boosted, gradient_boosted_masked}.
(The masked variant is **not** a separate row in the seven-model main table.)

### 4.2 Per-institution CAMP NDCG@10

| Inst | CAMP NDCG@10 | CAMP viol | Deep NN NDCG@10 (contrast) | [src] |
|---|---|---|---|---|
| khalifa | 0.652293 | 0.0 | 0.807590 | models_summary.json :: models.camp.ndcg10_by_university / models.deep_nn.ndcg10_by_university; fairness.json :: attributes.university |
| aus | 0.590394 | 0.0 | 0.756382 | (same) |
| unc | 0.530489 | 0.0 | 0.759540 | (same) |

### 4.3 GNN encoder

| Fact | Value | [src] |
|---|---|---|
| Final validation link-prediction AUC | 0.976733 (≈ **0.977**) | models/embeddings.pt :: final_val_auc; models/gnn_training_curve.csv (max val_auc) |
| Best epoch / epochs trained | 98 / 100 | models/embeddings.pt :: best_epoch, epochs_trained |

### 4.4 CAMP training convergence + reward components

| Inst | converged | eval reward first-q → last-q (final) | mean planning | mean imitation | [src] camp_results.json :: training.<inst> |
|---|---|---|---|---|---|
| khalifa | true | 55.0414 → 60.4076 (58.519) | 42.0186 | 16.5 | .khalifa |
| aus | true | 45.6543 → 57.628 (58.747) | 43.4471 | 15.3 | .aus |
| unc | true | 42.2431 → 53.683 (54.771) | 42.4708 | 12.3 | .unc |

Planning (~42–43) dominates imitation (~12–17) ⇒ CAMP is a genuine RL planner,
not a behaviour-cloner; w_plan stays 1.0.

---

## 5. Ablation facts (variants 100k; CAMP-full 200k) [src] ablation.json :: variants

| Variant | NDCG@10 | viol rate | grad-compliance | pathway-feasibility |
|---|---|---|---|---|
| CAMP-full | 0.590506 | 0.000000 | 0.350086 | 1.000000 |
| CAMP-no-mask | 0.309129 | 0.413967 | 0.260268 | 0.586048 |
| CAMP-no-planning | 0.569039 | 0.000000 | 0.297911 | 1.000000 |
| CAMP-no-imitation | 0.382688 | 0.000000 | 0.328842 | 1.000000 |
| CAMP-no-GNN | 0.552325 | 0.000000 | 0.366535 | 1.000000 |

**Causal-mask reading:** removing the mask (at inference on the finalised policy)
flips the violation rate **0.000 → 0.414** and feasibility 1.000 → 0.586 — the
mask *causes* the zero-violation guarantee. NDCG@10 also falls (0.591 → 0.309):
the mask-trained policy depends on the mask. Removing imitation drops NDCG@10 to
0.383; removing planning drops graduation-compliance to 0.298; removing the GNN
drops NDCG@10 to 0.552. All directional effects hold. [src] ablation.json

### 5.1 Stronger-encoder test (encoder-capacity ablation, matched 100k budget) [src] camp_strong_encoder.json

A separate ablation-style test: does a **deeper + wider** GraphSAGE encoder help?
Both arms are trained at a **matched 100,000-timestep budget, seed 42** — this is
**NOT** the 200k finalised CAMP-full (0.591); the comparator is CAMP-full at 100k.
(The Phase D 5-seed 100k mean 0.568 ± 0.008 corroborates this comparator scale.)

| Arm | encoder | embed dim | layers | NDCG@10 | viol rate | pathway-feasibility | grad-compliance | [src] arms.<k> |
|---|---|---|---|---|---|---|---|---|
| CAMP-full (matched 100k) | GraphSAGE (standard) | 64 | 2 | 0.573808 | 0.000000 | 1.000000 | 0.347563 | .camp_full_64d_100k |
| CAMP-strong-encoder (100k) | GraphSAGE (deeper+wider) | 128 | 3 | 0.566690 | 0.000000 | 1.000000 | 0.346755 | .camp_strong_128d_100k |

**Δ NDCG@10 (strong − full) = −0.007118** (0.567 vs 0.574): the stronger 128-d
3-layer encoder gives **no NDCG gain** (a small drop) at matched budget; violations
stay 0.000 in both. The stronger encoder's link-prediction val-AUC is 0.977457
(vs 0.976733 committed) — marginally better at link prediction, no downstream
planning gain. Framing: a CAMP encoder-swap variant, **not** a new baseline or
headline. [src] camp_strong_encoder.json :: {arms, ndcg10_delta_strong_minus_full,
stronger_encoder.final_val_auc}.

---

## 6. Statistical facts [src] statistical_tests.json

| Fact | Value | [src] |
|---|---|---|
| CAMP 5-seed stability NDCG@10 (100k) | **0.568322 ± 0.008212** (seeds 42/123/2024/7/99: 0.570699, 0.568148, 0.553632, 0.570218, 0.578912) | camp_stability_over_seeds.NDCG@10 |
| — DISTINCT from the 200k finalised 0.591 | (never merge/average the two) | statistical_tests.json :: note |
| CAMP 5-seed violation variance | 0.0 (every seed 0.0) | camp_violation_rate_variance; camp_stability_over_seeds.violation_rate |
| CAMP 5-seed grad-compliance | 0.36159 ± 0.008933 | camp_stability_over_seeds.graduation_compliance |
| Baseline 5-seed NDCG@10 | RF 0.722424 ± 0.000278 · Deep NN 0.773869 ± 0.000827 | baseline_ndcg10_over_seeds |
| ANOVA (6 models) | F = 4610.4194, p ≈ 0.0 | anova_six_models |

### 6.1 Paired significance, CAMP vs each baseline (per-sample NDCG@10, n=6,606)

| Comparison | CAMP mean | other mean | paired t | t p-value | Wilcoxon p-value | [src] significance_per_sample_ndcg10.<k> |
|---|---|---|---|---|---|---|
| vs Collaborative filtering | 0.590506 | 0.540299 | 15.85 | 1.47e-55 | 3.80e-60 | .camp_vs_collaborative_filtering |
| vs Matrix factorisation | 0.590506 | 0.520557 | 21.3233 | 1.27e-97 | 1.83e-103 | .camp_vs_matrix_factorisation |
| vs Random forest | 0.590506 | 0.722540 | -33.8705 | 5.12e-232 | 8.46e-236 | .camp_vs_random_forest |
| vs Deep NN | 0.590506 | 0.774549 | -56.4608 | 0.0 | 0.0 | .camp_vs_deep_nn |
| vs Pure GNN | 0.590506 | 0.143449 | 98.703 | 0.0 | 0.0 | .camp_vs_pure_gnn |

CAMP differs significantly from every baseline (all p well below 1e-50):
significantly **above** CF, MF and Pure GNN; significantly **below** RF and Deep NN.

---

## 7. Fairness facts [src] fairness.json

| Attribute | largest NDCG@10 disparity (max−min) | max violation rate across groups | equal-opportunity gap (HitRatio@10 among graduates) | [src] attributes.<attr> |
|---|---|---|---|---|
| gpa_band | 0.008574 | 0.0 | 0.007313 | .gpa_band |
| gender | 0.015858 | 0.0 | 0.013335 | .gender |
| major_track | 0.131741 | 0.0 | 0.091982 | .major_track |
| cold_start | 0.188568 | 0.0 | 0.0 (one group only) | .cold_start |
| start_state_type | 0.096759 | 0.0 | 0.047804 | .start_state_type |
| university | 0.121804 | 0.0 | 0.049069 | .university |

**Violation rate = 0 in every subgroup of every attribute** — the mask is
group-independent (a fairness strength). [src] fairness.json ::
violation_rate_zero_in_every_subgroup (true). Disparities are small for gpa_band
(0.009) and gender (0.016); moderate for cold_start (0.189), major_track (0.132),
university (0.122), start_state_type (0.097). All equal-opportunity gaps ≤ 0.092.
(cold_start NDCG "disparity" reflects only 60 cold-start samples; its single
group has no graduate-subset equal-opportunity comparison.)

---

## 8. Explainability (XAI) facts [src] explainability.json

| Fact | Value | [src] |
|---|---|---|
| Method | permutation importance (fraction of decisions whose top recommendation changes when a feature group is shuffled); SHAP substituted | feature_importance_method |
| Top features (overall) | completed_courses 0.7387 · gnn_embedding 0.0733 · term_index 0.02 · credits_completed 0.016 · remaining_requirements 0.008 · gpa 0.0067 | top5_features; feature_importance_overall |
| Case studies | 3 (one per field) | n_case_studies |

### 8.1 Case studies (recommended set + graph-path + masked-out "why-not")

| Inst (track) | student / term | top reco | top's prereqs (graph path) | masked-out "why-not" examples | [src] case_studies[i] |
|---|---|---|---|---|---|
| khalifa (ai) | S_KHALIFA_00001 / term 1 | KHAL_COSC_230 | needs KHAL_COSC_114 | CCEN 356 (needs COSC 201); CCEN 446 (needs CCEN 356) | [0] |
| aus (information_systems) | S_AUS_00082 / term 1 | AUS_STA_201 | (none) | ACC 301 (needs ACC 202); ACC 302 (needs ACC 301) | [1] |
| unc (policy) | S_UNC_00004 / term 1 | UNC_ECON_410 | needs ECON 101 and MATH 231 | ECON 193 (needs ECON 125); ECON 290 (needs ECON 400) | [2] |

Recommended sets: khalifa [COSC 230, COSC 101, MATH 112, PHYS 121, COSC 202];
aus [STA 201, ACC 202, ECO 202, ECO 201]; unc [ECON 410, ECON 400, COMP 110,
ECON 370]. [src] explainability.json :: case_studies[i].recommended_next_term

---

## 9. Author checks (sanity / realism)

### 9.1 CHECK 1 — Does CAMP personalise on academic state? [src] check_personalisation.json

Top-5 next-term set probed for 5 genuinely-different mid-trajectory **test**
students per institution (real warm-start states, not from-scratch); read-out =
`camp._camp_scores`. **5/5 distinct, sensible plans in every institution**
(`n_distinct_plans = 5` for khalifa, aus, unc; 15/15 overall).

| Inst | students probed | distinct plans | early-trajectory (<40 % credits) picks toward unmet requirement | near-graduate (≥75 % credits) elective picks | [src] per_institution.<inst> |
|---|---|---|---|---|---|
| khalifa | 5 | 5 | mean 5.0 / 5 | mean 4.0 / 5 | .khalifa |
| aus | 5 | 5 | mean 5.0 / 5 | mean 2.0 / 5 | .aus |
| unc | 5 | 5 | mean 5.0 / 5 | mean 4.0 / 5 | .unc |

Early-trajectory students are steered toward outstanding required courses (mean
5.0 of 5 picks count toward an unmet required group); near-graduates shift toward
electives. `personalises_on_academic_state = true` in all three. [src]
check_personalisation.json :: per_institution.<inst>.{n_distinct_plans,
qualitative_note, personalises_on_academic_state}.

### 9.2 CHECK 2 — Is the synthetic failure/repeat behaviour realistic? [src] check_data_realism.json

Audit over all 4,500 committed transcripts (180,022 graded attempts; 8,076 failed
attempts). **Verdict: REALISTIC.**

| Fact | Value | [src] |
|---|---|---|
| Failed attempts ever repeated | **74.1 %** (0.740961) | item2_fraction_ever_repeated |
| — repeated within 1 term | **55.6 %** (0.555597) | item2_repeat_gap_distribution.repeated_within_1_term |
| — repeated within 2 terms | 61.9 % (0.5556 + 0.0630) | item2_repeat_gap_distribution |
| — never repeated | 25.9 % (0.259039) | item2_repeat_gap_distribution.never_repeated |
| Mean term-GPA through → after first failure | 2.5905 → 2.7702 (recovers) | item4_gpa_trajectory |
| Graduates with an unrepeated REQUIRED-course failure | **0** | item3_graduates_with_unrepeated_required_failure.count |
| Overall fail rate (by design, high pass population) | 0.044861 | item1_overall_fail_rate |
| Fail rate by GPA band | low 0.100 · med 0.034 · high 0.010 | item1_fail_rate_by_gpa_band |
| Graduation-rate / mean-terms sanity recompute | matches committed (0.7411; 10.7766) | item5_sanity_crosscheck |

74.1 % of failed courses are repeated (55.6 % the very next term), GPA recovers
across a student's first failure, and **no graduate ever abandons a required
course** (the graduation check is internally consistent). `realistic = true`.
[src] check_data_realism.json :: {item2_fraction_ever_repeated,
item2_repeat_gap_distribution, item4_gpa_trajectory,
item3_graduates_with_unrepeated_required_failure, item5_sanity_crosscheck,
realistic}.

---

## 10. Disclosed deviations (for the Limitations section) — verbatim

1. **No-mask ablation is at INFERENCE, not retrained.** CAMP-no-mask removes the
   eligibility mask at inference on the finalised policy; an unmasked policy is
   not retrained because, without the mask, episodes never terminate (the engine
   cache-refresh cost explodes). It isolates the mask's role on the same policy.
   [src] ablation.json :: note
2. **Reduced budget for ablation + 5-seed.** The retrained ablation variants and
   the 5-seed stability study use 100,000 timesteps/institution vs 200,000 for
   the finalised CAMP-full; directional effects are robust and the 0.568 stability
   mean is explicitly distinct from the 0.591 finalised headline.
   [src] ablation.json :: {variant_timesteps, full_timesteps}; statistical_tests.json :: {seed_timesteps, note}
3. **Permutation importance substituted for SHAP** (SHAP is awkward on a masked
   policy). [src] explainability.json :: feature_importance_method
4. **Prerequisite DAG is a real + augmented hybrid per institution** (real
   catalogue prerequisites plus minimal curriculum-informed augmentation for
   courses left without any prerequisite at level ≥ 200).
   [src] dataset_stats.json :: merge.per_institution.<inst>.dag (real_edges vs augmented_edges); datasheet.md
