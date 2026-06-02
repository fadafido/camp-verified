# CAMP — Constraint-Aware Multi-term Planner

**A Constraint-Aware Multi-term Planner Integrating Graph Neural Networks and Reinforcement Learning for Feasibility-Guaranteed Course Recommendation**

**Author:** Fadi Alazayem — MSc in Artificial Intelligence, The British University in Dubai
**Module:** AI503 Machine Learning — Assignment 2 (Empirical Project)
**Instructor:** Dr Manar Alkhatib · **Supervisor:** Prof. Khaled Shaalan

---

## Abstract

Course-recommendation research in higher education concentrates on single-term,
accuracy-focused next-course prediction; few systems plan over a multi-term horizon
and fewer still guarantee that recommended courses are actually takeable under
declared prerequisites. **CAMP** integrates a GraphSAGE encoder, a masked
reinforcement-learning policy (MaskablePPO) and a hard prerequisite-constraint mask
into a single explainable, fairness-evaluated, multi-term course recommender. It is
trained and evaluated on **CAP-Bench**, a reproducible three-institution mixed-field
benchmark — Khalifa University (Computer Science), the American University of Sharjah
(Information Systems) and UNC Chapel Hill (Economics): **262** real public-catalogue
courses with **~4,500** synthetic students. On a held-out test set of **6,606**
samples, CAMP is the only model that records a prerequisite-violation rate of exactly
**0.000** and a pathway-feasibility of **1.000** — a structural guarantee no
supervised baseline offers. An ablation shows the mask *causes* the guarantee:
removing it at inference flips the violation rate from 0.000 to **0.414**. The
guarantee carries a measured, honestly-reported accuracy cost (CAMP NDCG@10 0.591 vs
the strongest baseline Deep NN 0.775). Fairness analysis finds zero violations in
every demographic subgroup, and a permutation-importance study with worked case
studies makes each recommendation explainable.

---

## Headline results (test split, n = 6,606)

All baselines are shown **unmasked**; metrics to 3 decimal places.

| Model | NDCG@10 | Prereq-violation rate | Pathway-feasibility |
|---|---:|---:|---:|
| Collaborative filtering | 0.540 | 0.215 | 0.785 |
| Matrix factorisation | 0.521 | 0.127 | 0.873 |
| Random forest | 0.723 | 0.141 | 0.859 |
| Gradient-boosted (XGBoost) | 0.702 | 0.115 | 0.885 |
| Deep NN | 0.775 | 0.047 | 0.953 |
| Pure GNN | 0.143 | 0.434 | 0.566 |
| **CAMP (ours)** | **0.591** | **0.000** | **1.000** |

CAMP is the **only** model with a **0.000** prerequisite-violation rate and **1.000**
pathway-feasibility. Applying the same eligibility mask to the XGBoost baseline drives
*its* violation rate to 0.000 as well, confirming the mask is model-agnostic. The
GraphSAGE encoder reaches a validation link-prediction AUC of **0.977**. Full tables
and figures are in [`paper/`](paper/); every cited number is traced to a result JSON
in [`paper/FACTS.md`](paper/FACTS.md).

---

## Reproduce

CPU-only; **seed 42** throughout; British English. The committed result JSONs under
`data/cap_bench/v3_3inst/results/` are the source of truth; the paper tables and
figures regenerate from them.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# PyTorch (CPU) + PyTorch Geometric and XGBoost are installed separately —
# see the comments in requirements.txt (XGBoost needs libomp on arm64 macOS).

# Regenerate the paper tables + figures from the committed results:
python -m src.paper.make_tables
python -m src.paper.make_figures
```

Full pipeline (retrains everything from the catalogues; CPU, several hours):

```
generate the v3 three-institution bundle   →  src/dataset/generate_v3_3inst.py
build the course–student graph              →  src/models/graph.py
train the GraphSAGE encoder                 →  src/models/gnn.py
train + evaluate the baselines              →  src/models/baselines.py
                                               src/models/exp_gradient_boosted_xgb.py
train + evaluate CAMP                        →  src/models/camp.py
ablation / statistics / fairness / XAI       →  src/models/phase_d_*.py
stronger-encoder ablation + paper checks     →  src/models/exp_strong_encoder.py
                                               src/models/exp_paper_checks.py
verify every phase                           →  src/models/verify_phased.py
```

---

## Repository layout

```
camp/
├── README.md
├── LICENSE                       MIT licence
├── requirements.txt
├── src/
│   ├── constraint_engine/      prerequisite DAG + constraint engine (the mask) + tests
│   ├── dataset/                catalogue ingest, graduation thresholds, simulator,
│   │                           and the three-institution bundle generator
│   ├── models/                 task, metrics, graph, GraphSAGE (gnn), baselines,
│   │                           CAMP (rl_env + camp), XGBoost baseline,
│   │                           stronger-encoder ablation, paper checks,
│   │                           phase_d_* (ablation/statistical/fairness/xai), verify
│   ├── paper/                  make_figures.py, make_tables.py
│   └── utils/                  shared helpers (seed)
├── data/
│   ├── raw/{khalifa,aus,unc}/          public-catalogue inputs (the three institutions)
│   ├── intermediate/{khalifa,aus,unc}/ ingested per-institution entities
│   └── cap_bench/v3_3inst/             the published benchmark bundle
│       ├── intermediate/   merged courses, prerequisites, requirement rules
│       ├── students/        4,500 synthetic students + enrolments + 70/15/15 splits
│       ├── models/          GraphSAGE encoder + the three CAMP policies + curves
│       ├── results/         every result JSON the paper cites
│       ├── dataset_stats.json
│       └── datasheet.md
└── paper/
    ├── FACTS.md            single source of truth (every number → its result JSON)
    ├── CAMP_A2_paper.docx  the paper
    ├── figures/            the seven paper figures (300 dpi)
    ├── tables/             the seven paper tables (CSV + Markdown)
    └── sources/            references (ResearchRabbit.bib)
```

All student transcripts are **synthetic** and fully reproducible from seed 42; only the
course-catalogue structures are derived from the three universities' public catalogues.

---

*Released for academic review (AI503 Assignment 2). Licensed under the MIT Licence — see [`LICENSE`](LICENSE).*
