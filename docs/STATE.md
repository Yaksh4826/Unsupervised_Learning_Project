# Section 5 (Neural Network Classifier): working state

Newest entry first. Every number states when it was measured and on what data.

---

## 2026-12-12 14:40 EST: data and pipeline inspected; target chosen

**What changed**
- New branch `aboud/nn-classifier-v2` created from `main` at `4e410ba` (Yaksh's refactor + `data/umist_hierarchical_clustered_train.csv`).
- No code yet. The old draft PR #2 (`aboud/nn-classifier`) is left as it is; its results came from the old 402/86/87 split and are not reused.

**Decision (confirmed 2026-12-12)**
- Target = true person ID (0–19). Cluster labels are only extra input features, never the target.
- Models: 1-NN baseline; A = MLP on the CSV's 120 PCA features; B = CNN on the 112x92 images;
  C = MLP on the 120 PCA features + cluster features (cluster assignment one-hot and distance to each cluster centre).

**Facts measured on `main` @ 4e410ba, 2026-12-12 14:16–14:22 EST (read-only checks, nothing trained)**

| Item | Value |
|---|---|
| Raw images (`data/umist_cropped.mat`) | 575, 20 people, 112x92, uint8 1–239 |
| After removing exact duplicates (`script.py`) | 565 (10 removed, all person 1) |
| Team split (`umist_pixel_splits.npz`, stratified, seed 42) | train 395 / val 85 / test 85; all 20 people in each |
| Train images per person | 13–34 |
| `umist_hierarchical_clustered_train.csv` | 395 rows x 121 cols (`PC_1`…`PC_120`, `cluster_label`), 0 missing values |
| Rows covered by the CSV | training set only; no person-ID column |
| PCA in the CSV | 120 components, fit on standardized train only; 95.75% of train variance |
| Clustering in the CSV | Agglomerative Ward, k = 40, fit on train only; silhouette 0.2617 (k = 40 is the largest k tried) |
| CSV row order vs `y_train` | identical (PCA refit max abs diff 2.5e-4; Ward labels reproduced exactly) |
| Cluster vs person | ARI 0.438, NMI 0.779, purity 78.2%; 27 of 40 clusters hold one person; every person spans 2–5 clusters |
| Nearest-centre rule vs Ward labels (train) | 391 / 395 (99.0%) |
| Leakage check | scaler, both PCAs and the clustering were fit on training rows only (n_samples = 395) |
| 1-NN person ID, validation | 85/85 = 100% on raw pixels, on PCA-100 and on PCA-120 |
| TensorFlow | works in `.venv` (Python 3.13.14, TF 2.22.0, Keras 3.15.1) |

**Open**
- Adapt the old `nn_classifier.py` to the new data, tune on validation, train, evaluate on test once, write up.

**Do NOT do next**
- Do not predict `cluster_label`, and do not mix cluster numbers with person IDs.
- Do not re-split the data or refit anything on validation/test rows.
- Do not touch teammates' files (`script.py`, `pca_script.py`, `pca_apply.py`, `02_dim_reduction.py`, their outputs).
- Do not look at test-set scores before the final evaluation.
