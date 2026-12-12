# Section 5 (Neural Network Classifier): working state

Newest entry first. Every number states when it was measured and on what data.
Entry times are the times of the matching commits (corrected 17:43; some headings were first written a few minutes off).

---

## 2026-12-12 17:42 EST: branch pushed, draft PR #6 opened (handoff)

**What changed**
- `aboud/nn-classifier-v2` pushed to `origin`; draft PR #6 to `main`:
  https://github.com/Yaksh4826/Unsupervised_Learning_Project/pull/6
  (32 files added, 0 existing files changed; all commits by aboudElzubair; base `main` @ 4e410ba, unchanged
  since the branch was created).
- Before pushing, the wording of two lines in this file was changed in the unpushed checkpoint commits (text
  only, no number changed); the branch history was rewritten locally for that, never on the remote.

**Numbers**: none new. Final test results are in the 17:38 entry (measured 17:35:45–17:35:51 EST).

**Open**
- Team review of PR #6; copying `docs/Section5_NN_Classifier.md` into the group report; presentation slides.
- Old draft PR #2 (previous split) is still open; whether to close it is the author's decision.
- 17:43: two sentences in the write-up's training-curves paragraph corrected after re-checking the history CSVs
  (CNN validation accuracy dips to 81/85 after first reaching 100%, not "one image"; for C, training loss is above
  validation loss in 71 of 104 epochs, not always). The other derived claims were checked against the data and hold
  (27 of 40 clusters hold one person; each person spans 2 to 5 clusters; PC1/PC120 std ratio 19.4).

**Do NOT do next**
- Do not merge PR #6 or mark it ready for review without the author's go-ahead.
- Do not run `--evaluate` again or retrain and report new test numbers.
- Do not quote the old PR #2 numbers (402/86/87 split) anywhere in the report.

---

## 2026-12-12 17:41 EST: Section 5 write-up added

**What changed**
- `docs/Section5_NN_Classifier.md`: the Section 5 report text (data, architecture, rationale, tuning tables,
  cluster-feature study, validation/test metrics, sample predictions, baseline comparison, insights,
  limitations). Every number comes from the 2026-12-12 run's CSVs in `outputs/classifier/` (tables
  generated from the CSVs, summary claims re-checked against them).
- Corrections made while checking: the 15:15 entry said 9 of 16 MLP runs hit the 300-epoch cap (correct: 8);
  the 17:13 entry said augmentation helped in 2 of 4 CNN pairs (correct: 3 of 4). Both fixed in place and marked.

**Numbers**: none new; see the entries below.

**Open**
- Push `aboud/nn-classifier-v2`, open a draft PR to `main`.

**Do NOT do next**
- Do not merge the PR, and do not mark it ready for review; the team decides.
- Do not add numbers from the old PR #2 (old 402/86/87 split) to the report.

---

## 2026-12-12 17:38 EST: test set evaluated (once)

**What changed**
- `--evaluate` ran once, 2026-12-12 17:35:45–17:35:51 EST (log `outputs/classifier/logs/evaluate.log`):
  `test_results.csv`, `per_class_report.txt`, `per_person_test_B_cnn_images.csv`, `test_predictions.csv`,
  `test_errors.csv`, and the figures in `outputs/classifier/figures/`.
- Plotting fixes AFTER the evaluation (no number changed): the architecture figure showed "L2" on layers with
  L2 = 0 and now prints the real value; the misclassified-images figure had an overlapping caption. Added
  `--figures`, which redraws the figures from the saved results without running any model on the test set.
  The three result CSVs were checked byte-identical (md5) before and after; a second `--evaluate` is refused.

**Numbers** (test set, 85 images; models fixed at 17:35:18 EST; B was selected on validation beforehand)

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Errors | Test cross-entropy |
|---|---|---|---|---|---|---|
| 1-NN on 120 PCA | 0.9882 | 0.9900 | 0.9833 | 0.9844 | 1 | n/a |
| 1-NN on raw pixels | 0.9882 | 0.9900 | 0.9833 | 0.9844 | 1 | n/a |
| A: MLP, 120 PCA | 0.9647 | 0.9717 | 0.9542 | 0.9572 | 3 | 0.0659 |
| **B: CNN, images (selected)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0** | **0.0036** |
| C: MLP, 120 PCA + centre distances | 0.9882 | 0.9900 | 0.9833 | 0.9844 | 1 | 0.0375 |

- Errors: test row 14 (person 14 -> 15) is missed by both 1-NN baselines, A and C; A also misses row 9 (8 -> 13)
  and row 68 (1 -> 10). B: all 20 people at precision = recall = 1.0.
- Lowest confidence of a correct prediction: B 0.7473, A 0.6693, C 0.5289 (from `test_predictions.csv`).
- Validation: every model and baseline 1.0 (85/85).

**Open**
- Section 5 write-up (Markdown), push branch, draft PR.

**Do NOT do next**
- Do not run `--evaluate` again, retrain, or change settings and report new test numbers; the test set is used.

---

## 2026-12-12 17:35 EST: final models trained; final model selected on validation (before any test use)

**What changed**
- A, B, C trained with the fixed settings and saved (`outputs/classifier/models/`, without optimizer state:
  A 293,001 B, B 3,357,924 B, C 334,290 B). Histories, layer summaries, `validation_summary.csv`,
  log `outputs/classifier/logs/train_final.log`.
- Selected model: **B (CNN)**, lowest validation cross-entropy. Recorded in `validation_summary.csv`
  (`selected` column) before the test set was used.

**Numbers** (validation set, 85 images; run 2026-12-12 17:14:19–17:35:18 EST, detached process 31816, no restart)

| Model | Inputs | Parameters | Epochs run (best) | Val accuracy | Val macro F1 | Val cross-entropy | Train s |
|---|---|---|---|---|---|---|---|
| 1-NN PCA | 120 | 0 | n/a | 1.0 | 1.0 | n/a | n/a |
| 1-NN pixels | 10,304 | 0 | n/a | 1.0 | 1.0 | n/a | n/a |
| A: MLP, 120 PCA | 120 | 66,693 | 184 (159) | 1.0 | 1.0 | 0.001111 | 19.5 |
| B: CNN, images | 112x92x1 | 817,460 | 300 (300) | 1.0 | 1.0 | 0.000024 | 1212.2 |
| C: MLP, 120 PCA + 40 centre distances | 160 | 77,013 | 189 (164) | 1.0 | 1.0 | 0.002210 | 23.0 |

- Reproducibility: A, B and C reproduce their seed-42 tuning runs exactly (0.001111, 0.000024, 0.002210 and
  the same epochs).
- C (seed 42) is above A here, although distances had the lowest MEAN over 3 seeds in the ablation
  (0.001372 vs 0.003405): with every validation image already correct, these differences are seed noise.

**Open**
- `--evaluate` (the one test-set use), write-up, push, draft PR.

**Do NOT do next**
- Do not retrain or change any setting after `--evaluate` has run.

---

## 2026-12-12 17:13 EST: CNN hyperparameter search done

**What changed**
- `--tune cnn`: 8 settings (lr {1e-3, 3e-4} x dropout {0.3, 0.5} x augmentation {on, off}; batch 32, L2 1e-4).
  Results: `outputs/classifier/tuning_cnn.csv`; log of the cluster + CNN searches:
  `outputs/classifier/logs/tune_clusters_cnn.log`.
- `CNN_PARAMS` = lr 3e-4, batch 32, dropout 0.3, L2 1e-4, augmentation on (lowest validation cross-entropy).

**Numbers** (validation set, 85 images; runs 2026-12-12 15:41:43–17:12:58 EST in process 31404, one CNN at a
time, no restart; only the separate waiting task was stopped by a low-memory safeguard)

| lr | Dropout | Augmentation | Epochs run | Best epoch | Val accuracy | Val cross-entropy | Seconds |
|---|---|---|---|---|---|---|---|
| 3e-4 | 0.3 | on | 300 | 300 | 1.0 | 0.000024 | 1249.4 |
| 1e-3 | 0.5 | off | 81 | 56 | 1.0 | 0.000174 | 320.6 |
| 3e-4 | 0.3 | off | 209 | 184 | 1.0 | 0.000225 | 888.8 |
| 1e-3 | 0.3 | on | 147 | 122 | 1.0 | 0.000258 | 1120.3 |
| 3e-4 | 0.5 | on | 153 | 128 | 1.0 | 0.000304 | 719.8 |
| 1e-3 | 0.3 | off | 58 | 33 | 1.0 | 0.000429 | 228.0 |
| 3e-4 | 0.5 | off | 124 | 99 | 1.0 | 0.000442 | 517.6 |
| 1e-3 | 0.5 | on | 91 | 66 | 1.0 | 0.001394 | 429.1 |

- The chosen setting reached the 300-epoch cap (still improving). The cap stays at 300: it was the same for
  every setting, and raising it now would be an untested change.
- Augmentation lowered validation cross-entropy in 3 of 4 lr/dropout pairs and raised it only at lr 1e-3 / dropout 0.5
  [corrected 17:41; first written as "2 of 4"].

**Open**
- Train A, B, C with the fixed settings; evaluate on the test set once; write-up; push; draft PR.

**Do NOT do next**
- Do not change `CNN_PARAMS`, `MLP_PARAMS`, `C_CLUSTER_FEATURES` or `MAX_EPOCHS` from here on.

---

## 2026-12-12 15:59 EST: cluster-feature ablation done; model C input chosen

**What changed**
- `--tune clusters`: the tuned MLP (`MLP_PARAMS`) on the first 10 / 20 / 120 PCA features, with no cluster
  features, one-hot cluster assignment (40), distances to the 40 cluster centres (40), or both (80);
  3 seeds (42, 7, 123) each = 36 runs. Results: `outputs/classifier/cluster_features_runs.csv`,
  `outputs/classifier/cluster_features_summary.csv`.
- Model C changed from "one-hot + distances" to "distances only" (`C_CLUSTER_FEATURES = "distances"`), chosen
  on validation before any test use: lowest mean validation cross-entropy at 120 PCA features.

**Numbers** (validation set, 85 images, mean over 3 seeds; runs 2026-12-12 15:15:30–15:41:43 EST in
process 31404, no restart. A low-memory safeguard stopped only a separate waiting task at ~15:25, not
this process.)

| PCA features | Cluster features | Val accuracy | Val cross-entropy (mean ± std) | 1-NN val accuracy |
|---|---|---|---|---|
| 10 | none | 0.9647 | 0.082987 ± 0.014255 | 0.9412 |
| 10 | one-hot | 0.9412 | 0.159660 ± 0.027127 | 0.9412 |
| 10 | distances | 0.9961 | 0.012692 ± 0.008263 | 0.9412 |
| 10 | both | 0.9882 | 0.030505 ± 0.014912 | 0.9412 |
| 20 | none | 0.9921 | 0.016959 ± 0.012645 | 0.9647 |
| 20 | one-hot | 0.9726 | 0.095322 ± 0.028601 | 0.9647 |
| 20 | distances | 1.0000 | 0.010959 ± 0.002768 | 0.9647 |
| 20 | both | 0.9725 | 0.056630 ± 0.013794 | 0.9647 |
| 120 | none | 1.0000 | 0.003405 ± 0.003907 | 1.0000 |
| 120 | one-hot | 0.9961 | 0.009349 ± 0.011437 | 1.0000 |
| 120 | distances | 1.0000 | 0.001372 ± 0.000726 | 1.0000 |
| 120 | both | 1.0000 | 0.004904 ± 0.004612 | 1.0000 |

**Open**
- CNN search (8 settings) running in process 31404 since ~15:42; then set `CNN_PARAMS`, train, evaluate once.

**Do NOT do next**
- Do not change `C_CLUSTER_FEATURES` or `MLP_PARAMS` after seeing test results.

---

## 2026-12-12 15:15 EST: MLP hyperparameter search done

**What changed**
- `--tune mlp` ran 16 settings (lr {1e-3, 3e-4} x batch {16, 32} x dropout {0.3, 0.5} x L2 {0, 1e-4}) on the
  120 PCA features. Results: `outputs/classifier/tuning_mlp.csv`, log `outputs/classifier/logs/tune_mlp.log`.
- `MLP_PARAMS` set to the best setting: lr 1e-3, batch 32, dropout 0.5, L2 0 (also used by model C).

**Numbers** (validation set, 85 images; run 2026-12-12 14:52:28–15:14:48 EST, one process, no restarts)

| Item | Value |
|---|---|
| Validation accuracy | 1.0 (85/85) for all 16 settings |
| Best validation cross-entropy | 0.001111 (lr 1e-3, batch 32, dropout 0.5, L2 0; best epoch 159 of 184) |
| Worst validation cross-entropy | 0.010608 (lr 3e-4, batch 32, dropout 0.3, L2 1e-4) |
| Runs that reached the 300-epoch cap | 8 of 16 (6 of the 8 lr 3e-4 runs) [corrected 17:41; first written as 9] |
| CSV vs `apply_pca` refit, max abs diff | 4.8e-06 |

**Open**
- `--tune clusters cnn` (cluster-feature ablation, then the 8-setting CNN search), set `CNN_PARAMS`, train,
  evaluate once, write-up.

**Do NOT do next**
- Do not change `MLP_PARAMS` after seeing any later result; do not run `--evaluate` yet.

---

## 2026-12-12 14:52 EST: classifier script adapted to the new data (not yet tuned)

**What changed**
- `nn_classifier.py` rebuilt from the old script for the new data: person ID target, number of classes read
  from the data, 120 PCA features from the team's CSV (validation/test through `pca_script.apply_pca`, fit on
  train only), cluster features from the CSV's Ward labels (validation/test: nearest training-cluster centre),
  real face images from `umist_images.npz` for the figures.
- Built-in checks: CSV rows vs `y_train` (PCA refit must match), image labels vs split labels, labels 0..n-1.
- `--evaluate` refuses to run a second time once `test_results.csv` exists (test set used once).
- Models are saved without the optimizer state (CNN 3.4 MB instead of 9.9 MB in a 3-epoch trial).
- CNN search now also tries augmentation on/off.

**Evidence**
- End-to-end trial with 3-epoch models, 2026-12-12 14:48–14:51 EST, outputs in a temporary folder outside the
  repo, with the validation set standing in for the test set (the real test set was not touched). Every step
  and every figure ran; a second `--evaluate` was refused. Its scores are meaningless (3 epochs) and are not
  reported anywhere.

**Open**
- `--tune mlp`, then set `MLP_PARAMS`; `--tune clusters cnn`, then set `CNN_PARAMS`; train; evaluate once; write-up.

**Do NOT do next**
- Do not run `--evaluate` before `MLP_PARAMS` / `CNN_PARAMS` are fixed from the validation searches and the
  final models are trained.

---

## 2026-12-12 14:37 EST: data and pipeline inspected; target chosen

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
