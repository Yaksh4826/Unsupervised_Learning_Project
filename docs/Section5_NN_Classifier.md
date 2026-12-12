# 5. Image Recognition with a Neural Network Classifier

**Goal.** Identify which of the 20 people appears in each UMIST face image. The target is the true
person ID (0–19). The cluster numbers from Section 4 are used only as optional extra input features,
never as the target.

All numbers below come from one run of `nn_classifier.py` on 2026-12-12 (results in
`outputs/classifier/`). Training and tuning used only the training and validation sets. The test set
was used once, after every setting and the final model had been fixed on validation.

## 5.1 Data used

| Item | Value |
|---|---|
| Images | 565 grayscale faces, 112 x 92 pixels, 20 people (Section 1: 10 exact duplicates removed from the 575) |
| Split (shared with the whole project) | train 395 / validation 85 / test 85, stratified by person, seed 42 |
| Training images per person | 13 to 34 |
| Input 1: PCA features | the 120 principal components in `data/umist_hierarchical_clustered_train.csv` (PCA fit on the standardized training pixels only, 95.75% of the training variance). Validation and test images are projected with the same fitted PCA (`pca_script.apply_pca`). |
| Input 2: cluster features | the Ward clustering (k = 40) in the same CSV. For each image, the distance to the centre of each of the 40 clusters (centre = mean of the cluster's training rows). |
| Input 3: images | the standardized 112 x 92 pixels (scaler fit on the training set only) |

Checks run by the script before training:
- **CSV row order:** the CSV has no person column, so its rows must line up with the training labels. Refitting the team's PCA reproduces the CSV's training rows to within 4.8e-06, which shows the rows are in the same order.
- **Images:** the face images used for the figures have the same labels as the split.
- **Number of classes:** read from the data (20), not hard-coded.
- **Cluster labels for validation and test:** these images have no cluster label. They are assigned to the nearest cluster centre. On the training rows, this rule agrees with the Ward labels for 99.0% of images.

## 5.2 Models and architecture

Three networks were compared with two no-learning baselines. The baselines label an image with the
person of its nearest training image (1-NN).

![Network architectures](../outputs/classifier/figures/architectures.png)

| Model | Input | Layers | Parameters |
|---|---|---|---|
| A: ANN (MLP) | 120 PCA features | Standardize, Dense 256 ReLU, Dropout 0.5, Dense 128 ReLU, Dropout 0.5, Dense 20 softmax | 66,693 |
| B: CNN | 112 x 92 x 1 image | Augmentation (training only); 4 blocks of Conv 3x3 (32, 64, 128, 128 filters), BatchNorm, ReLU, MaxPool 2x2; Flatten (4,480 values); Dropout 0.3; Dense 128 ReLU; Dropout 0.3; Dense 20 softmax. L2 1e-4 on every convolution and on the hidden dense layer. | 817,460 |
| C: ANN (MLP) + cluster features | 120 PCA + 40 centre distances = 160 | same as A | 77,013 |

The "Standardize" layer in A and C rescales each input with the training mean and standard deviation.
PCA scores have very different scales: the first component's standard deviation is about 20 times
that of the 120th.

The CNN's four pooling steps shrink the image from 112 x 92 to 7 x 5 while the number of feature maps
grows to 128. Flatten keeps the position of each facial feature; averaging the feature maps would
throw it away.

## 5.3 Choices of activation, loss, optimizer and training strategy

- **Hidden activations: ReLU.** It is cheap and does not saturate for positive inputs, so gradients do not vanish in the hidden layers. It is the standard choice for dense and convolutional layers.
- **Output layer: 20 units with softmax.** One unit per person (the count is read from the data). Softmax turns the outputs into probabilities that sum to 1. The prediction is the most probable person, and its probability is the confidence shown in the figures.
- **Loss: sparse categorical cross-entropy.** This is the negative log-likelihood of the true person, the standard loss for single-label multi-class classification. The "sparse" form takes the integer person IDs directly.
- **Optimizer: Adam.** It adapts the step size of each weight from running gradient statistics, so it trains reliably with small batches. The learning rate was still tuned.
- **Training strategy: early stopping.** The networks train for at most 300 epochs. Training stops when the validation loss has not improved for 25 epochs, and the weights of the best epoch are restored. This sets the number of epochs automatically.
- **Regularization:** there are only 395 training images, so dropout, L2 weight decay and early stopping are used. Their strength was tuned.
- **Data augmentation (CNN only):** small random shifts (up to 5%), rotations (up to about 11 degrees) and zooms (up to 5%) are applied to each training batch. This is a regularizer, not preprocessing: the stored images are never changed, and augmentation is off at prediction time. The search decided whether to use it.
- **CNN-specific choices:**
  - BatchNorm momentum is 0.9 instead of 0.99. With about 13 batches per epoch, the default running statistics would lag behind the weights.
  - Convolutions share weights across the image, so they learn local patterns (eyes, hairline, outline) with far fewer weights than a dense layer on 10,304 pixels.
- **Class imbalance:** it is mild (13 to 34 training images per person) and the split is stratified, so no class weights are used. Precision, recall and F1 are macro-averaged, so every person counts equally.

## 5.4 Hyperparameter tuning

**Method.** The hyperparameters were tuned by grid search:
- **Training and scoring:** every setting was trained on the training set and scored on the validation set.
- **Selection rule:** settings were ranked by **validation cross-entropy**, because every MLP and CNN setting classified all 85 validation images correctly. Cross-entropy still separates them: it also rewards confident correct predictions. It is computed without the L2 term, so settings with and without L2 are compared fairly.
- **Number of epochs:** set by early stopping, so it was not a grid dimension.

**MLP on the 120 PCA features** (16 settings, lr x batch size x dropout x L2):

| lr | Batch | Dropout | L2 | Epochs run | Best epoch | Val accuracy | Val cross-entropy |
|---|---|---|---|---|---|---|---|
| **0.001** | **32** | **0.5** | **0** | **184** | **159** | **1.0** | **0.001111** |
| 0.0003 | 16 | 0.5 | 0 | 300 | 292 | 1.0 | 0.001146 |
| 0.001 | 16 | 0.5 | 0 | 98 | 73 | 1.0 | 0.001405 |
| 0.001 | 32 | 0.5 | 0.0001 | 184 | 159 | 1.0 | 0.001500 |
| 0.001 | 16 | 0.5 | 0.0001 | 98 | 73 | 1.0 | 0.001786 |
| 0.0003 | 16 | 0.5 | 0.0001 | 300 | 300 | 1.0 | 0.001853 |
| 0.001 | 32 | 0.3 | 0 | 199 | 174 | 1.0 | 0.001977 |
| 0.0003 | 16 | 0.3 | 0 | 300 | 278 | 1.0 | 0.002015 |
| 0.001 | 16 | 0.3 | 0 | 105 | 80 | 1.0 | 0.002157 |
| 0.001 | 16 | 0.3 | 0.0001 | 300 | 300 | 1.0 | 0.003123 |
| 0.0003 | 32 | 0.5 | 0 | 300 | 300 | 1.0 | 0.003238 |
| 0.0003 | 32 | 0.5 | 0.0001 | 300 | 300 | 1.0 | 0.003731 |
| 0.001 | 32 | 0.3 | 0.0001 | 300 | 293 | 1.0 | 0.005241 |
| 0.0003 | 16 | 0.3 | 0.0001 | 300 | 298 | 1.0 | 0.006889 |
| 0.0003 | 32 | 0.3 | 0 | 202 | 177 | 1.0 | 0.009575 |
| 0.0003 | 32 | 0.3 | 0.0001 | 202 | 177 | 1.0 | 0.010608 |

What the MLP search shows:
- **Dropout:** 0.5 was better than 0.3. The six lowest cross-entropies all use 0.5.
- **L2:** it added nothing on top of dropout. For every lr, batch and dropout combination, the L2 = 0 version scored lower than the L2 = 1e-4 version.
- **Learning rate:** with lr 3e-4, 6 of the 8 runs reached the 300-epoch limit.
- **Selected:** lr 0.001, batch 32, dropout 0.5, no L2. Model C uses the same settings, so A and C differ only in the cluster features.

**CNN on the images** (8 settings, lr x dropout x augmentation; batch 32, L2 1e-4):

| lr | Dropout | Augmentation | Epochs run | Best epoch | Val accuracy | Val cross-entropy | Training time (s) |
|---|---|---|---|---|---|---|---|
| **0.0003** | **0.3** | **on** | **300** | **300** | **1.0** | **0.000024** | **1249.4** |
| 0.001 | 0.5 | off | 81 | 56 | 1.0 | 0.000174 | 320.6 |
| 0.0003 | 0.3 | off | 209 | 184 | 1.0 | 0.000225 | 888.8 |
| 0.001 | 0.3 | on | 147 | 122 | 1.0 | 0.000258 | 1120.3 |
| 0.0003 | 0.5 | on | 153 | 128 | 1.0 | 0.000304 | 719.8 |
| 0.001 | 0.3 | off | 58 | 33 | 1.0 | 0.000429 | 228.0 |
| 0.0003 | 0.5 | off | 124 | 99 | 1.0 | 0.000442 | 517.6 |
| 0.001 | 0.5 | on | 91 | 66 | 1.0 | 0.001394 | 429.1 |

What the CNN search shows:
- **Selected:** lr 0.0003, dropout 0.3, augmentation on. Its best epoch was the last allowed one (300), so it was still improving when training stopped.
- **Augmentation:** it lowered the cross-entropy in 3 of the 4 lr and dropout pairs and raised it in one (lr 0.001, dropout 0.5), so it helped on balance, though not in every case.
- **7 of the 8 CNN settings beat the best MLP setting** on validation cross-entropy (the best MLP scored 0.001111).

## 5.5 Effect of the cluster features

The same MLP (the settings above) was trained on the first 10, 20 or all 120 PCA features. It was
trained without cluster features, with the one-hot cluster assignment (40 inputs), with the distances
to the 40 cluster centres (40 inputs), or with both. Each combination ran with 3 seeds (42, 7, 123).
Validation set, mean over the seeds:

| PCA features | Cluster features | Inputs | Val accuracy | Val cross-entropy (mean ± std) | 1-NN val accuracy |
|---|---|---|---|---|---|
| 10 | none | 10 | 0.9647 | 0.0830 ± 0.0143 | 0.9412 |
| 10 | one-hot | 50 | 0.9412 | 0.1597 ± 0.0271 | 0.9412 |
| 10 | **distances** | 50 | **0.9961** | **0.0127 ± 0.0083** | 0.9412 |
| 10 | both | 90 | 0.9882 | 0.0305 ± 0.0149 | 0.9412 |
| 20 | none | 20 | 0.9921 | 0.0170 ± 0.0126 | 0.9647 |
| 20 | one-hot | 60 | 0.9726 | 0.0953 ± 0.0286 | 0.9647 |
| 20 | **distances** | 60 | **1.0000** | **0.0110 ± 0.0028** | 0.9647 |
| 20 | both | 100 | 0.9725 | 0.0566 ± 0.0138 | 0.9647 |
| 120 | none | 120 | 1.0000 | 0.0034 ± 0.0039 | 1.0000 |
| 120 | one-hot | 160 | 0.9961 | 0.0093 ± 0.0114 | 1.0000 |
| 120 | **distances** | 160 | **1.0000** | **0.0014 ± 0.0007** | 1.0000 |
| 120 | both | 200 | 1.0000 | 0.0049 ± 0.0046 | 1.0000 |

- **Distances to the cluster centres helped.**
  - With only 10 PCA features, validation accuracy rose from 0.9647 to 0.9961 and cross-entropy fell from 0.0830 to 0.0127.
  - With 20 features, accuracy rose to 1.0.
  - With all 120 features, accuracy was already 1.0 and the cross-entropy fell from 0.0034 to 0.0014, a gain within the seed-to-seed spread.
  - The distances are measured in the full 120-dimensional PCA space, so they add information when the network sees only a few components.
- **The one-hot cluster assignment hurt** at every size, both on its own and added to the distances. The 40 clusters are not people: in the team's clustering only 27 of the 40 clusters hold a single person, and every person is spread over 2 to 5 clusters. A hard cluster label therefore points the network at sub-groups of faces (often several people) and adds noise.
- Model C was therefore built with the **distances only** (chosen on validation before the test set was used).
- **Final model C vs A** (seed 42):
  - Validation: both scored 1.0. C's cross-entropy (0.002210) was higher than A's (0.001111), which is within the seed spread shown above.
  - Test: C made 1 error against A's 3 (accuracy 0.9882 vs 0.9647).

## 5.6 Training curves and results

![Training curves](../outputs/classifier/figures/training_curves.png)

How to read the curves:
- First epoch with 100% validation accuracy: A at epoch 19 (it never drops below 100% afterwards), the CNN at epoch 15 (later epochs sometimes dip, at worst to 81/85), and C at epoch 85 (later dips of at most one image).
- After that, early stopping keeps the epoch with the lowest validation loss: epoch 159 for A, 300 for B and 164 for C.
- The training curves are measured with dropout (and, for the CNN, augmentation and the L2 penalty) switched on. That is why the training loss is usually above the validation loss: after the first 100% epoch it is higher in 164 of 165 epochs for A, 267 of 285 for the CNN and 71 of 104 for C.

**Final model selection, on validation only.** The CNN (B) had the lowest validation cross-entropy
(0.000024, against 0.001111 for A and 0.002210 for C), so it was chosen before the test set was used.

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 | Test errors (of 85) | Test cross-entropy |
|---|---|---|---|---|---|---|---|---|
| 1-NN on 120 PCA features (baseline) | 1.0000 | 1.0000 | 0.9882 | 0.9900 | 0.9833 | 0.9844 | 1 | n/a |
| 1-NN on raw pixels (baseline) | 1.0000 | 1.0000 | 0.9882 | 0.9900 | 0.9833 | 0.9844 | 1 | n/a |
| A: MLP, 120 PCA features | 1.0000 | 1.0000 | 0.9647 | 0.9717 | 0.9542 | 0.9572 | 3 | 0.0659 |
| **B: CNN, images (selected)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0** | **0.0036** |
| C: MLP, 120 PCA + centre distances | 1.0000 | 1.0000 | 0.9882 | 0.9900 | 0.9833 | 0.9844 | 1 | 0.0375 |

**Per-person results.** The CNN reached precision = recall = F1 = 1.0 for every one of the 20 people
on the test set (`per_person_test_B_cnn_images.csv`; all models in `per_class_report.txt`).

![Confusion matrix of the CNN on the test set](../outputs/classifier/figures/confusion_matrix_test_B_cnn_images.png)

## 5.7 Sample test predictions

![One test image per person, CNN predictions](../outputs/classifier/figures/test_predictions_B_cnn_images.png)

**How accurately the CNN classified the people.** It identified all 85 test images correctly:
- **Coverage:** all 20 people, in poses from frontal to profile, with and without glasses.
- **Confidence:** the median is 1.0. The least confident correct prediction is 0.7473, for one image of person 19. Only one test image had a confidence below 0.9.

![Misclassified test images, all models](../outputs/classifier/figures/test_errors.png)

**The other models' mistakes.** Only one test image is hard for most models: test image 14, of person 14. Both 1-NN baselines, model A and model C call it person 15. Model A also confuses
person 8 with person 13 and person 1 with person 10.

## 5.8 Comparison with the baseline

- **The baseline is strong:** the 1-NN baseline, which learns nothing, already classifies 84 of 85 test images correctly (0.9882), on PCA features and on raw pixels alike.
- **What the CNN adds:** the one remaining image. That is +1.18 percentage points, or 1 image out of 85.
- **The MLPs:** model C matches the baseline. Model A is below it (3 errors) even though it was perfect on validation.
- **Why the baseline is so strong:** UMIST was recorded as each person turning their head step by step, so neighbouring pictures of a person are almost identical. The random stratified split places such neighbours in the training, validation and test sets. Most test images therefore have a near-duplicate in the training set, which a nearest-neighbour lookup finds.
- **How to read the accuracies:** a high accuracy on this split shows that the networks match known people in poses close to ones they have seen. It does not show that they would recognise a person in an unseen pose.

## 5.9 Key insights

1. **The CNN on the raw images is the best model:** 85/85 on the test set, every person at precision, recall and F1 of 1.0, and the lowest test cross-entropy (0.0036). It is the only model that recognises test image 14. It learns from all 10,304 pixels, including details that the 120 PCA components discard.
2. **Validation accuracy could not separate the models.** All three networks and both baselines scored 85/85 on validation, so cross-entropy was needed to choose settings and the final model. The choice made on validation (the CNN) was also the best on test.
3. **Cluster features:** the distances to the cluster centres are useful extra inputs, especially when few PCA components are used. The one-hot cluster label hurts, because the 40 clusters split each person over several groups and mix people.
4. **Cost:** the CNN has about 12 times more parameters than MLP A (817,460 vs 66,693) and took 1212.2 s to train, against 19.5 s for A.

## 5.10 Limitations

- **Small evaluation sets.** With 85 validation and 85 test images, one image is 1.18 percentage points, so differences of 1 to 3 images between models are not strong evidence.
- **Optimistic validation scores.** The validation set was used both for early stopping and for choosing settings. The test set is the only unbiased estimate.
- **Near-duplicates.** Near-identical neighbouring frames in all three sets inflate every accuracy here (see 5.8). The project's shared random split was kept for consistency with Sections 1–4.
- **Epoch limit.** The selected CNN setting reached the 300-epoch limit while its validation loss was still falling, and 8 of the 16 MLP settings also ran to 300 epochs. A higher limit might help slightly. It was not raised after the search, to keep the comparison fair.
- **Seeds.** The final models use one seed (42); only the cluster-feature study used three seeds. The final runs reproduced their tuning runs exactly (same epochs and cross-entropy), so the seeding is consistent.
- **Cluster labels outside training.** Cluster labels exist only for training images. Validation and test images get the nearest cluster centre, a rule that matches the Ward labels on 99.0% of training images.

## How to reproduce

```
python nn_classifier.py --tune mlp            # MLP search (validation only)
python nn_classifier.py --tune clusters cnn   # cluster-feature study + CNN search (validation only)
python nn_classifier.py                       # train A, B, C with the chosen settings
python nn_classifier.py --evaluate            # the one test-set evaluation (refuses a second run)
python nn_classifier.py --figures             # redraw the figures from the saved results
```
