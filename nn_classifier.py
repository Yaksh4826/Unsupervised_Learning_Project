"""
Group 1 - Section 5: Image recognition with a neural network classifier (UMIST faces)

Target: the TRUE PERSON ID (0-19) of every face image. Cluster numbers from Section 4
are only used as extra input features (model C), never as the target.

Data, all produced by the earlier sections on the shared split (nothing is re-split here):
  umist_pixel_splits.npz                       script.py: duplicates removed, pixels / 255,
                                               stratified 70/15/15 split (seed 42), StandardScaler
                                               fit on train. Holds pixels, person IDs, indices.
  data/umist_hierarchical_clustered_train.csv  pca_script.py: 120 PCA features (fit on train) and
                                               the Ward cluster label (k = 40) of every TRAINING image.
  umist_images.npz                             the same faces in [0, 1], only used for the figures.
Validation and test images get their 120 PCA features from pca_script.apply_pca, the team's
own function (PCA fit on the training set only). The script checks that it reproduces the
CSV's training features row by row before using anything.

Models:
  1-NN  nearest-neighbour baselines, no training: on the 120 PCA features and on raw pixels
  A     MLP on the 120 PCA features
  B     CNN on the 112x92 face images
  C     MLP on the 120 PCA features + cluster features: the distance to each of the
        40 cluster centres (--tune clusters compared one-hot cluster assignment,
        distances and both on validation; distances alone were best)

Training and tuning only use the training and validation sets. The test set is used once,
by --evaluate, after every setting was fixed on validation; a second --evaluate refuses to run.

Run from the repo root (or open in Spyder and press F5; command line options go in
Run > Configuration per file):
    python nn_classifier.py                    # train + save A, B and C with the chosen settings
    python nn_classifier.py --models A C       # only some of them
    python nn_classifier.py --tune mlp         # MLP grid search on the validation set
    python nn_classifier.py --tune cnn         # CNN grid search on the validation set (slow)
    python nn_classifier.py --tune clusters    # do cluster features help? (3 seeds per setting)
    python nn_classifier.py --evaluate         # the ONE final test-set evaluation + figures
    python nn_classifier.py --figures          # redraw the figures from the saved results only
Outputs go to outputs/classifier/ (CSV results, saved models, figures).

Tested with Python 3.13, TensorFlow 2.22 / Keras 3.15, scikit-learn 1.9, NumPy 2.5.
"""

import argparse
import functools
import io
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import datetime

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # hide TensorFlow start-up messages


def _in_ipython():
    """True inside Spyder's IPython console (or Jupyter), False in a plain terminal."""
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False


# Matplotlib backend note: in Spyder the figures are saved AND shown in the Plots pane.
# From a terminal they are only saved to outputs/classifier/figures/: the non-interactive
# "Agg" backend is selected so a long run never waits on an open figure window.
import matplotlib
if not _in_ipython():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import keras
from keras import layers, regularizers
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, log_loss, precision_recall_fscore_support)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import KNeighborsClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)                 # so the team's pca_script.py can be imported

PIXEL_SPLITS_PATH = os.path.join(ROOT, "umist_pixel_splits.npz")
CLUSTERED_CSV_PATH = os.path.join(ROOT, "data", "umist_hierarchical_clustered_train.csv")
IMAGES_PATH = os.path.join(ROOT, "umist_images.npz")
OUT_DIR = os.path.join(ROOT, "outputs", "classifier")
MODELS_DIR = os.path.join(OUT_DIR, "models")
FIG_DIR = os.path.join(OUT_DIR, "figures")

RANDOM_STATE = 42                            # same seed as the rest of the project
SPLITS = ("train", "val", "test")
SPLIT_NAMES = {"val": "validation", "test": "test"}

# Every network is trained for at most MAX_EPOCHS; early stopping ends training when the
# validation loss has not improved for PATIENCE epochs and restores the best weights.
MAX_EPOCHS = 300
PATIENCE = 25

MODELS = {   # key: (description, name used for the saved model and its files)
    "A": ("MLP on 120 PCA features", "A_mlp_pca120"),
    "B": ("CNN on 112x92 images", "B_cnn_images"),
    "C": ("MLP on 120 PCA + cluster-centre distances", "C_mlp_pca120_clusters"),
}
BASELINES = {   # key: (description, input features)
    "1-NN PCA": ("1-NN on 120 PCA features (baseline)", "pca"),
    "1-NN pixels": ("1-NN on raw pixels (baseline)", "pixels"),
}

# Settings used for the final models, picked with --tune on the validation set
# (see outputs/classifier/tuning_mlp.csv and tuning_cnn.csv). Model C uses model A's
# settings, so the only difference between A and C is the cluster features.
MLP_PARAMS = {"lr": 1e-3, "batch_size": 32, "dropout": 0.5, "l2": 0.0}     # --tune mlp, 2026-12-12
CNN_PARAMS = {"lr": 3e-4, "batch_size": 32, "dropout": 0.3, "l2": 1e-4,
              "augment": True}                                              # --tune cnn, 2026-12-12
# Cluster features given to model C: "onehot" (cluster assignment), "distances" (distance to
# every cluster centre) or "both". Picked with --tune clusters (cluster_features_summary.csv):
# with all 120 PCA features, distances gave the lowest mean validation cross-entropy over
# 3 seeds, and the one-hot assignment made results worse at every PCA size tried.
C_CLUSTER_FEATURES = "distances"                                            # --tune clusters, 2026-12-12

# Search spaces for --tune
MLP_GRID = {"lr": [1e-3, 3e-4], "batch_size": [16, 32], "dropout": [0.3, 0.5], "l2": [0.0, 1e-4]}
CNN_GRID = {"lr": [1e-3, 3e-4], "batch_size": [32], "dropout": [0.3, 0.5], "l2": [1e-4],
            "augment": [True, False]}
CLUSTER_PCA_DIMS = [10, 20, 120]              # first k of the 120 PCA features
CLUSTER_FEATURE_SETS = ["none", "onehot", "distances", "both"]
CLUSTER_SEEDS = [42, 7, 123]


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ============================================================
# 1. DATA
# ============================================================

@functools.lru_cache(maxsize=1)
def load_data():
    """
    Load the shared split and the team's clustered training set, and build every input
    the models need. Cached, so each process loads the files (and refits the PCA) once.
    """
    d = np.load(PIXEL_SPLITS_PATH)
    y = {s: d[f"y_{s}"].astype("int64") for s in SPLITS}
    pixels = {s: d[f"X_{s}"].astype("float32") for s in SPLITS}
    idx = {s: d[f"idx_{s}"] for s in SPLITS}
    h, w = int(d["img_h"]), int(d["img_w"])

    # The number of classes is read from the data, not hard-coded
    classes = np.unique(y["train"])
    n_classes = len(classes)
    assert np.array_equal(classes, np.arange(n_classes)), "person IDs must be 0 .. n_classes-1"
    for s in ("val", "test"):
        assert set(np.unique(y[s])) <= set(classes), f"{s} has a person missing from train"

    # The team's clustered training set: 120 PCA features + Ward cluster label per row
    csv = pd.read_csv(CLUSTERED_CSV_PATH)
    pc_cols = [c for c in csv.columns if c.startswith("PC_")]
    assert len(csv) == len(y["train"]), "the CSV must hold exactly the training rows"

    # PCA features for validation and test, with the team's own function (fit on train only)
    import pca_script
    with redirect_stdout(io.StringIO()):     # pca_script prints its own report; not needed here
        pca, z_train, z_val, z_test = pca_script.apply_pca(pixels["train"], pixels["val"],
                                                           pixels["test"])
    assert pca.n_components_ == len(pc_cols), "PCA size differs from the CSV"
    # Row alignment: the CSV has no person ID, so its rows can only be matched to y_train by
    # position. Refitting the same PCA must reproduce the CSV row by row (feature std is
    # 2 to 44, so a gap below 0.01 means identical rows in the same order).
    csv_max_diff = float(np.abs(z_train - csv[pc_cols].to_numpy()).max())
    assert csv_max_diff < 1e-2, f"CSV rows do not match the training split ({csv_max_diff:.3g})"
    pca_feats = {"train": csv[pc_cols].to_numpy("float32"),
                 "val": z_val.astype("float32"), "test": z_test.astype("float32")}

    # Cluster features. Ward clustering cannot assign new images, so validation/test images
    # go to the nearest cluster centre (centres = mean of each cluster's TRAINING rows).
    # Training rows keep the team's Ward label.
    ward = csv["cluster_label"].to_numpy()
    n_clusters = len(np.unique(ward))
    assert np.array_equal(np.unique(ward), np.arange(n_clusters)), "cluster labels must be 0..k-1"
    centres = np.vstack([pca_feats["train"][ward == c].mean(axis=0) for c in range(n_clusters)])
    clusters = {}
    for s in SPLITS:
        dist = euclidean_distances(pca_feats[s], centres).astype("float32")
        assign = ward if s == "train" else dist.argmin(axis=1)
        clusters[s] = {"assign": assign, "distances": dist,
                       "onehot": np.eye(n_clusters, dtype="float32")[assign]}
    nearest_centre_agreement = float((clusters["train"]["distances"].argmin(axis=1) == ward).mean())

    # Face images in [0, 1] for the figures; same rows as the split (checked through the labels)
    im = np.load(IMAGES_PATH)
    faces = {}
    for s in SPLITS:
        assert np.array_equal(im["labels"][idx[s]], y[s]), f"{s} images and labels are misaligned"
        faces[s] = im["images"][idx[s]]

    return {"y": y, "pixels": pixels, "pca": pca_feats, "clusters": clusters, "faces": faces,
            "h": h, "w": w, "n_classes": n_classes, "n_clusters": n_clusters,
            "pca_variance": float(pca.explained_variance_ratio_.sum()),
            "csv_max_diff": csv_max_diff, "nearest_centre_agreement": nearest_centre_agreement}


def describe_data(data):
    y = data["y"]
    print(f"Images: train {len(y['train'])}, validation {len(y['val'])}, test {len(y['test'])} | "
          f"people (classes): {data['n_classes']} | clusters: {data['n_clusters']}")
    counts = np.bincount(y["train"], minlength=data["n_classes"])
    print(f"Training images per person: {counts.min()} to {counts.max()}")
    print(f"120 PCA features: {data['pca_variance']:.2%} of training variance; refit matches the "
          f"CSV (max abs diff {data['csv_max_diff']:.1e})")
    print(f"Nearest-centre rule agrees with the Ward labels on "
          f"{data['nearest_centre_agreement']:.1%} of training rows")


def mlp_inputs(data, split, pca_dims=None, cluster_set="none"):
    """PCA features (first `pca_dims` of 120), optionally followed by cluster features."""
    parts = [data["pca"][split][:, :pca_dims]]
    c = data["clusters"][split]
    if cluster_set in ("onehot", "both"):
        parts.append(c["onehot"])
    if cluster_set in ("distances", "both"):
        parts.append(c["distances"])
    return np.hstack(parts)


def images(data, split):
    """Standardized pixels reshaped back to (n, 112, 92, 1) images for the CNN."""
    return data["pixels"][split].reshape(-1, data["h"], data["w"], 1)


def model_inputs(data, key, split):
    if key == "A":
        return mlp_inputs(data, split)
    if key == "B":
        return images(data, split)
    if key == "C":
        return mlp_inputs(data, split, cluster_set=C_CLUSTER_FEATURES)
    raise ValueError(key)


def baseline_inputs(data, key, split):
    return data["pca"][split] if BASELINES[key][1] == "pca" else data["pixels"][split]


# ============================================================
# 2. MODELS
# ============================================================
# Design choices shared by all three networks:
#  - Hidden activations: ReLU. Cheap, does not saturate for positive inputs (so gradients
#    do not vanish in the hidden layers), and the standard choice for dense and conv layers.
#  - Output layer: one unit per person with softmax. Softmax turns the scores into
#    probabilities that sum to 1, so the prediction is the most probable person and the
#    probability is the model's confidence (shown in the figures).
#  - Loss: sparse categorical cross-entropy, the negative log-likelihood of the true person
#    under the softmax. It is the standard loss for single-label multi-class problems, and
#    the "sparse" version takes the integer person IDs directly (no one-hot labels needed).
#  - Optimizer: Adam. It adapts the step size of every weight from running gradient
#    statistics, so it trains reliably with small batches and little tuning; the learning
#    rate is still tuned on the validation set.
#  - Regularization, because there are only 395 training images: dropout, L2 weight decay
#    and early stopping on the validation loss (best weights restored). Dropout rate and L2
#    strength are tuned; the number of epochs is set by early stopping.
#  - Class imbalance is mild (13 to 34 training images per person) and the split is
#    stratified, so no class weights are used; results are reported with macro-averaged
#    precision / recall / F1 so every person counts equally.

def build_mlp(X_train, n_classes, hidden=(256, 128), dropout=0.3, l2=1e-4, lr=1e-3,
              seed=RANDOM_STATE, name="mlp"):
    """Fully connected network (ANN) for feature vectors (PCA, PCA + cluster features)."""
    keras.utils.set_random_seed(seed)        # seeds Python, NumPy and TensorFlow

    # The PCA scores have very different scales (std 44 for PC_1, 2.3 for PC_120), so every
    # input is standardized inside the model with the TRAINING mean and std.
    norm = layers.Normalization(name="standardize")
    norm.adapt(X_train)

    model = keras.Sequential(name=name)
    model.add(keras.Input(shape=(X_train.shape[1],), name="features"))
    model.add(norm)
    for i, units in enumerate(hidden, start=1):
        model.add(layers.Dense(units, activation="relu",
                               kernel_regularizer=regularizers.l2(l2), name=f"dense_{i}"))
        model.add(layers.Dropout(dropout, name=f"dropout_{i}"))
    model.add(layers.Dense(n_classes, activation="softmax", name="person"))

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_cnn(input_shape, n_classes, filters=(32, 64, 128, 128), dropout=0.4, l2=1e-4,
              lr=1e-3, augment=True, bn_momentum=0.9, seed=RANDOM_STATE, name="cnn"):
    """
    Small CNN on the face images: four blocks of 3x3 convolution -> batch normalization ->
    ReLU -> 2x2 max pooling, then a dense layer and the softmax output.

    Design notes:
      - Convolutions share weights across the image, so they learn local patterns (eyes,
        hairline, face outline) with far fewer weights than a dense layer on 10,304 pixels.
      - Flatten instead of global average pooling: averaging the feature maps throws away
        WHERE each facial feature is, which matters for telling people apart.
      - BatchNorm momentum 0.9 instead of Keras' 0.99: with only ~13 batches per epoch the
        running statistics would lag far behind the weights, and predictions at validation
        time would differ from training.
      - Optional augmentation (small random shifts, rotations, zooms of each TRAINING batch).
        The stored images are never changed and augmentation is off at prediction time; it
        is a regularizer, and whether it helps is decided by the validation search.
    """
    keras.utils.set_random_seed(seed)

    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    if augment:
        x = keras.Sequential([
            layers.RandomTranslation(0.05, 0.05, fill_mode="nearest"),   # up to 5% shift
            layers.RandomRotation(0.03, fill_mode="nearest"),            # up to ~11 degrees
            layers.RandomZoom(0.05, fill_mode="nearest"),                # up to 5% zoom
        ], name="augmentation")(x)
    for i, f in enumerate(filters, start=1):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False,       # BN adds the bias
                          kernel_regularizer=regularizers.l2(l2), name=f"conv_{i}")(x)
        x = layers.BatchNormalization(momentum=bn_momentum, name=f"bn_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}")(x)
        x = layers.MaxPooling2D(name=f"pool_{i}")(x)   # 112x92 -> 56x46 -> 28x23 -> 14x11 -> 7x5
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(dropout, name="dropout_1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2),
                     name="dense_1")(x)
    x = layers.Dropout(dropout, name="dropout_2")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="person")(x)

    model = keras.Model(inputs, outputs, name=name)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_network(key, data, X_train, params=None, seed=RANDOM_STATE):
    n = data["n_classes"]
    if key == "B":
        p = params or CNN_PARAMS
        return build_cnn(X_train.shape[1:], n, dropout=p["dropout"], l2=p["l2"], lr=p["lr"],
                         augment=p["augment"], seed=seed, name=MODELS[key][1])
    p = params or MLP_PARAMS
    return build_mlp(X_train, n, dropout=p["dropout"], l2=p["l2"], lr=p["lr"], seed=seed,
                     name=MODELS[key][1] if key in MODELS else "mlp")


# ============================================================
# 3. TRAINING AND VALIDATION
# ============================================================

def fit_and_score(model, X_train, y_train, X_val, y_val, n_classes, batch_size):
    """
    Train with early stopping on the validation loss (best weights restored), then score
    the restored model on the validation set.

    val_cross_entropy is computed from the predicted probabilities only. Keras' val_loss
    also contains the L2 penalty, which would make settings with L2 look worse when
    settings are compared with each other.
    """
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                         restore_best_weights=True)
    start = time.time()
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=MAX_EPOCHS,
                        batch_size=batch_size, callbacks=[stop], verbose=0)
    proba = model.predict(X_val, verbose=0)
    y_pred = proba.argmax(axis=1)
    return {"epochs_run": len(history.history["loss"]),
            "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
            "val_cross_entropy": round(log_loss(y_val, proba, labels=np.arange(n_classes)), 6),
            "val_accuracy": round(accuracy_score(y_val, y_pred), 4),
            "val_macro_f1": round(f1_score(y_val, y_pred, average="macro"), 4),
            "train_seconds": round(time.time() - start, 1),
            "history": history.history}


def history_path(key):
    return os.path.join(OUT_DIR, f"history_{MODELS[key][1]}.csv")


def model_path(key):
    return os.path.join(MODELS_DIR, f"{MODELS[key][1]}.keras")


def save_model_files(key, model, history, X_check):
    """Saved model (.keras), per-epoch training history (.csv) and layer summary (.txt)."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    # Saved without the optimizer state (Adam's running averages), which is only needed to
    # continue training and would make the file about three times larger: an uncompiled
    # copy is rebuilt from the model's config (clone_model would copy the optimizer too),
    # given the same weights, saved, then reloaded and checked.
    inference = model.__class__.from_config(model.get_config())
    inference.set_weights(model.get_weights())
    inference.save(model_path(key))
    reloaded = keras.models.load_model(model_path(key), compile=False)
    assert np.allclose(reloaded.predict(X_check[:16], verbose=0),
                       model.predict(X_check[:16], verbose=0), atol=1e-5), "saved model differs"

    hist = pd.DataFrame(history)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    hist.to_csv(history_path(key), index=False)

    lines = []
    model.summary(line_length=78, print_fn=lambda text, line_break=True: lines.append(text))
    with open(os.path.join(OUT_DIR, f"architecture_{MODELS[key][1]}.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def one_nn_predict(X_train, y_train, X):
    """Baseline: give each image the person of its closest training image (no learning)."""
    return KNeighborsClassifier(n_neighbors=1).fit(X_train, y_train).predict(X)


def train_final_models(keys):
    """Train the chosen models with MLP_PARAMS / CNN_PARAMS, save them, compare on validation."""
    print(f"[{stamp()}] training final models: {', '.join(keys)}")
    data = load_data()
    describe_data(data)
    y, n = data["y"], data["n_classes"]
    rows = []

    for key in BASELINES:
        y_pred = one_nn_predict(baseline_inputs(data, key, "train"), y["train"],
                                baseline_inputs(data, key, "val"))
        rows.append({"model": key, "description": BASELINES[key][0],
                     "input_shape": str(baseline_inputs(data, key, "train").shape[1:]),
                     "val_accuracy": round(accuracy_score(y["val"], y_pred), 4),
                     "val_macro_f1": round(f1_score(y["val"], y_pred, average="macro"), 4)})

    for key in keys:
        X_train, X_val = model_inputs(data, key, "train"), model_inputs(data, key, "val")
        model = build_network(key, data, X_train)
        batch_size = (CNN_PARAMS if key == "B" else MLP_PARAMS)["batch_size"]
        print(f"\n[{stamp()}] {key}: {MODELS[key][0]} | input {X_train.shape[1:]} | "
              f"{model.count_params():,} parameters")
        scores = fit_and_score(model, X_train, y["train"], X_val, y["val"], n, batch_size)
        save_model_files(key, model, scores["history"], X_val)
        row = {"model": key, "description": MODELS[key][0], "input_shape": str(X_train.shape[1:]),
               "parameters": model.count_params()}
        row.update({k: v for k, v in scores.items() if k != "history"})
        rows.append(row)
        print(f"  stopped after {row['epochs_run']} epochs (best epoch {row['best_epoch']}, "
              f"{row['train_seconds']} s) | validation accuracy {row['val_accuracy']:.4f} | "
              f"macro F1 {row['val_macro_f1']:.4f} | cross-entropy {row['val_cross_entropy']:.6f}")

    summary = pd.DataFrame(rows)
    path = os.path.join(OUT_DIR, "validation_summary.csv")
    if os.path.exists(path):                 # keep earlier rows of models not retrained now
        old = pd.read_csv(path)
        summary = pd.concat([old[~old["model"].isin(summary["model"])], summary])
    order = list(BASELINES) + list(MODELS)
    summary = summary.set_index("model").loc[[m for m in order if m in set(summary["model"])]]
    summary = summary.reset_index().drop(columns="selected", errors="ignore")

    # The final model is chosen HERE, on validation, before the test set is ever used:
    # lowest validation cross-entropy (accuracy alone cannot separate models that classify
    # every validation image correctly), then higher accuracy, then fewer parameters.
    nets = summary[summary["model"].isin(MODELS)]
    if len(nets):
        best = nets.sort_values(["val_cross_entropy", "val_accuracy", "parameters"],
                                ascending=[True, False, True]).iloc[0]["model"]
        summary["selected"] = summary["model"] == best
    int_cols = [c for c in ("parameters", "epochs_run", "best_epoch") if c in summary]
    summary[int_cols] = summary[int_cols].astype("Int64")
    print("\n=== Validation summary ===")
    print(summary.drop(columns="description").to_string(index=False))
    save_csv(summary, "validation_summary.csv")
    print(f"[{stamp()}] done")


# ============================================================
# 4. HYPERPARAMETER SEARCH (validation set only)
# ============================================================

def _init_worker(threads):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)


def _run_tuning_task(task):
    """One training run of a search (in a worker process, or in-process with --jobs 1)."""
    data = load_data()
    y = data["y"]
    if task["search"] == "cnn":
        key, params, seed = "B", task["params"], RANDOM_STATE
        X_train, X_val = images(data, "train"), images(data, "val")
    elif task["search"] == "mlp":
        key, params, seed = "A", task["params"], RANDOM_STATE
        X_train, X_val = mlp_inputs(data, "train"), mlp_inputs(data, "val")
    else:   # "clusters": the same MLP, with / without cluster features, on the first k PCs
        key, params, seed = "mlp", MLP_PARAMS, task["seed"]
        X_train = mlp_inputs(data, "train", task["pca_dims"], task["features"])
        X_val = mlp_inputs(data, "val", task["pca_dims"], task["features"])
    model = build_network(key, data, X_train, params=params, seed=seed)
    scores = fit_and_score(model, X_train, y["train"], X_val, y["val"], data["n_classes"],
                           params["batch_size"])
    scores.pop("history")
    row = {k: v for k, v in task.items() if k not in ("search", "params")}
    row.update(task.get("params", {}))
    row.update({"n_inputs": int(np.prod(X_train.shape[1:])), "parameters": model.count_params()})
    row.update(scores)
    return row


def run_tasks(tasks, jobs):
    """Run the tasks in `jobs` processes (or one by one in this process), printing results."""
    rows = []

    def show(i, row):
        shown = {k: v for k, v in row.items() if k not in ("n_inputs", "parameters", "epochs_run")}
        print(f"  [{stamp()}] [{i}/{len(tasks)}] {shown}", flush=True)

    if jobs <= 1:
        for i, task in enumerate(tasks, start=1):
            rows.append(_run_tuning_task(task))
            show(i, rows[-1])
        return pd.DataFrame(rows)

    threads = max(1, (os.cpu_count() or 4) // jobs)
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                             initargs=(threads,)) as pool:
        futures = [pool.submit(_run_tuning_task, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            show(i, rows[-1])
    return pd.DataFrame(rows)


def grid(space):
    keys = list(space)
    return [dict(zip(keys, values)) for values in itertools.product(*space.values())]


def rank(df):
    """Best first: lowest validation cross-entropy, then highest validation accuracy."""
    return df.sort_values(["val_cross_entropy", "val_accuracy"], ascending=[True, False])


def tune(searches, jobs):
    print(f"[{stamp()}] tuning: {', '.join(searches)}")
    data = load_data()
    describe_data(data)

    if "mlp" in searches:
        print(f"\n=== MLP search on the 120 PCA features: {len(grid(MLP_GRID))} settings ===")
        df = rank(run_tasks([{"search": "mlp", "params": p} for p in grid(MLP_GRID)], jobs))
        print(df.to_string(index=False))
        save_csv(df, "tuning_mlp.csv")

    if "clusters" in searches:
        print(f"\n=== Cluster features: PCA dims {CLUSTER_PCA_DIMS} x {CLUSTER_FEATURE_SETS}, "
              f"seeds {CLUSTER_SEEDS}, MLP settings {MLP_PARAMS} ===")
        tasks = [{"search": "clusters", "pca_dims": k, "features": f, "seed": s}
                 for k in CLUSTER_PCA_DIMS for f in CLUSTER_FEATURE_SETS for s in CLUSTER_SEEDS]
        runs = run_tasks(tasks, jobs).sort_values(["pca_dims", "features", "seed"])
        save_csv(runs, "cluster_features_runs.csv")

        table = (runs.groupby(["pca_dims", "features"], sort=False)
                     .agg(n_inputs=("n_inputs", "first"),
                          val_accuracy_mean=("val_accuracy", "mean"),
                          val_accuracy_std=("val_accuracy", "std"),
                          val_macro_f1_mean=("val_macro_f1", "mean"),
                          val_cross_entropy_mean=("val_cross_entropy", "mean"),
                          val_cross_entropy_std=("val_cross_entropy", "std"))
                     .reset_index())
        table["features"] = pd.Categorical(table["features"], CLUSTER_FEATURE_SETS, ordered=True)
        table = table.sort_values(["pca_dims", "features"])
        y = data["y"]
        nn1 = {k: accuracy_score(y["val"], one_nn_predict(data["pca"]["train"][:, :k], y["train"],
                                                          data["pca"]["val"][:, :k]))
               for k in CLUSTER_PCA_DIMS}
        table["one_nn_val_accuracy"] = table["pca_dims"].map(nn1)
        table = table.round(6)
        print(table.to_string(index=False))
        save_csv(table, "cluster_features_summary.csv")

    if "cnn" in searches:
        # One CNN at a time: each run already uses every CPU core, and memory is limited
        print(f"\n=== CNN search on the images: {len(grid(CNN_GRID))} settings ===")
        df = rank(run_tasks([{"search": "cnn", "params": p} for p in grid(CNN_GRID)], 1))
        print(df.to_string(index=False))
        save_csv(df, "tuning_cnn.csv")
    print(f"[{stamp()}] done")


# ============================================================
# 5. FINAL EVALUATION ON THE TEST SET (run once)
# ============================================================

def classification_scores(y_true, y_pred, proba, n_classes):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(n_classes), average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": precision,
            "macro_recall": recall, "macro_f1": f1, "errors": int((y_true != y_pred).sum()),
            "images": len(y_true),
            "cross_entropy": (log_loss(y_true, proba, labels=np.arange(n_classes))
                              if proba is not None else np.nan)}


def load_saved_model(key):
    if not os.path.exists(model_path(key)):
        raise SystemExit(f"{os.path.relpath(model_path(key), ROOT)} not found: run "
                         "`python nn_classifier.py` first to train and save the models.")
    return keras.models.load_model(model_path(key), compile=False)


def evaluate():
    """
    Score the saved models and the 1-NN baselines on validation and test, and make the
    report figures. Nothing is trained or tuned here, and the final model was already
    chosen on validation (validation_summary.csv).
    """
    results_path = os.path.join(OUT_DIR, "test_results.csv")
    if os.path.exists(results_path):
        raise SystemExit(f"{os.path.relpath(results_path, ROOT)} exists: the test set has already "
                         "been used. Delete it only if the models were retrained.")
    summary_path = os.path.join(OUT_DIR, "validation_summary.csv")
    if not os.path.exists(summary_path):
        raise SystemExit("validation_summary.csv not found: run `python nn_classifier.py` first.")
    summary = pd.read_csv(summary_path)
    assert set(MODELS) <= set(summary["model"]), "train A, B and C before evaluating"
    selected = summary.loc[summary["selected"].astype(bool), "model"].item()

    print(f"[{stamp()}] final evaluation (selected on validation: model {selected})")
    data = load_data()
    describe_data(data)
    y, n = data["y"], data["n_classes"]

    preds = {}    # model -> split -> (y_pred, proba or None)
    for key in BASELINES:
        X_train = baseline_inputs(data, key, "train")
        preds[key] = {s: (one_nn_predict(X_train, y["train"], baseline_inputs(data, key, s)), None)
                      for s in ("val", "test")}
    for key in MODELS:
        model = load_saved_model(key)
        preds[key] = {}
        for s in ("val", "test"):
            proba = model.predict(model_inputs(data, key, s), verbose=0)
            preds[key][s] = (proba.argmax(axis=1), proba)

    descriptions = {**{k: v[0] for k, v in BASELINES.items()}, **{k: v[0] for k, v in MODELS.items()}}
    rows = [{"model": key, "description": descriptions[key], "split": SPLIT_NAMES[s],
             "selected_on_validation": key == selected,
             **classification_scores(y[s], *preds[key][s], n)}
            for key in preds for s in ("val", "test")]
    results = pd.DataFrame(rows).round(4)

    # Per-person (per-class) reports for every model and both splits
    report_lines = []
    for key in preds:
        for s in ("val", "test"):
            report_lines += [f"=== {key}: {descriptions[key]} | {SPLIT_NAMES[s]} set ===",
                             classification_report(y[s], preds[key][s][0], labels=np.arange(n),
                                                   digits=4, zero_division=0), ""]
    with open(os.path.join(OUT_DIR, "per_class_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    y_pred, proba = preds[selected]["test"]
    precision, recall, f1, support = precision_recall_fscore_support(
        y["test"], y_pred, labels=np.arange(n), zero_division=0)
    per_person = pd.DataFrame({"person": np.arange(n), "precision": precision, "recall": recall,
                               "f1": f1, "test_images": support}).round(4)

    # Every test prediction, and every misclassified test image
    predictions = pd.DataFrame({"test_row": np.arange(len(y["test"])), "true_person": y["test"]})
    for key in preds:
        predictions[f"pred_{key}"] = preds[key]["test"][0]
        if preds[key]["test"][1] is not None:
            predictions[f"conf_{key}"] = preds[key]["test"][1].max(axis=1).round(4)
    errors = pd.DataFrame(
        [{"model": key, "test_row": int(i), "true_person": int(y["test"][i]),
          "predicted_person": int(preds[key]["test"][0][i]),
          "confidence": (round(float(preds[key]["test"][1][i].max()), 4)
                         if preds[key]["test"][1] is not None else None)}
         for key in preds for i in np.flatnonzero(preds[key]["test"][0] != y["test"])],
        columns=["model", "test_row", "true_person", "predicted_person", "confidence"])

    # Results are saved first; the figures are then drawn from the saved files, so they can
    # be redrawn later (--figures) without running any model on the test set again.
    save_csv(results, "test_results.csv")
    save_csv(per_person, f"per_person_test_{MODELS[selected][1]}.csv")
    save_csv(predictions, "test_predictions.csv")
    save_csv(errors, "test_errors.csv")
    print("\n=== Validation and test results ===")
    print(results.drop(columns="description").to_string(index=False))
    print(f"\nMisclassified test images: {len(errors)}")
    if len(errors):
        print(errors.to_string(index=False))
    make_figures(data)
    print(f"[{stamp()}] done")


def make_figures(data=None):
    """
    Draw the report figures from the SAVED results (training histories, saved models,
    test_predictions.csv, test_errors.csv). No model is run on the test set here.
    """
    paths = {name: os.path.join(OUT_DIR, name) for name in
             ("validation_summary.csv", "test_predictions.csv", "test_errors.csv")}
    missing = [name for name, path in paths.items() if not os.path.exists(path)]
    if missing:
        raise SystemExit(f"{', '.join(missing)} not found: run --evaluate first.")
    data = data or load_data()
    summary = pd.read_csv(paths["validation_summary.csv"])
    selected = summary.loc[summary["selected"].astype(bool), "model"].item()
    predictions = pd.read_csv(paths["test_predictions.csv"])
    errors = pd.read_csv(paths["test_errors.csv"])
    y_true = predictions["true_person"].to_numpy()
    assert np.array_equal(y_true, data["y"]["test"]), "saved predictions do not match the test split"
    y_pred = predictions[f"pred_{selected}"].to_numpy()
    confidence = predictions[f"conf_{selected}"].to_numpy()
    faces = data["faces"]["test"]

    plot_training_curves(list(MODELS))
    plot_architecture(list(MODELS), data)
    plot_confusion_matrix(y_true, y_pred, data["n_classes"],
                          f"Model {selected} ({MODELS[selected][0]}): test set, "
                          f"accuracy {accuracy_score(y_true, y_pred):.1%}",
                          f"confusion_matrix_test_{MODELS[selected][1]}.png")
    plot_sample_predictions(faces, y_true, y_pred, confidence, data["n_classes"],
                            f"Model {selected} ({MODELS[selected][0]}): one test image per "
                            "person, true and predicted person ID",
                            f"test_predictions_{MODELS[selected][1]}.png")
    if len(errors):
        plot_errors(faces, errors, "Misclassified test images (all models)", "test_errors.png")


# ============================================================
# 6. FIGURES
# ============================================================

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TRAIN_COLOR, VAL_COLOR, WRONG_COLOR = "#257de0", "#f47230", "#dc3c3d"
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
BOX_FILL, BOX_EDGE = "#f3f7fd", "#84b9f3"


def _style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(which="both", colors=INK_2, labelsize=9)


def _save_figure(fig, filename):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {os.path.relpath(path, ROOT)}")
    if _in_ipython():
        plt.show()                           # Spyder: also show it in the Plots pane
    else:
        plt.close(fig)


def plot_training_curves(keys):
    """Loss and accuracy per epoch for each trained model; dashed line = restored (best) epoch."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

    keys = [k for k in keys if os.path.exists(history_path(k))]
    if not keys:
        return
    fig, axes = plt.subplots(2, len(keys), figsize=(4.4 * len(keys), 6.2),
                             squeeze=False, sharex="col")
    for col, key in enumerate(keys):
        h = pd.read_csv(history_path(key))
        best = int(h.loc[h["val_loss"].idxmin(), "epoch"])
        for row, (metric, label) in enumerate((("loss", "Loss (cross-entropy + L2)"),
                                                ("accuracy", "Accuracy"))):
            ax = axes[row, col]
            _style_axes(ax)
            ax.plot(h["epoch"], h[metric], color=TRAIN_COLOR, linewidth=1.6, label="Training")
            ax.plot(h["epoch"], h[f"val_{metric}"], color=VAL_COLOR, linewidth=1.6,
                    label="Validation")
            ax.axvline(best, color=INK_2, linestyle="--", linewidth=1)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if row == 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                low, high = ax.get_ylim()
                # Label the minor ticks too when the loss stays within one power of ten
                ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}")
                                             if high / low < 10 else NullFormatter())
                ax.set_title(f"{key}: {MODELS[key][0]}", color=INK, fontsize=10.5, loc="left")
                ax.text(best, 1.0, f" best epoch {best}", transform=ax.get_xaxis_transform(),
                        color=INK_2, fontsize=8.5, va="top", ha="left")
            else:
                ax.set_ylim(0, 1.02)
                ax.set_xlabel("Epoch", color=INK_2, fontsize=9)
            if col == 0:
                ax.set_ylabel(label, color=INK_2, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(1.0, 1.03))
    fig.suptitle("Training curves", x=0.01, y=1.02, ha="left", color=INK, fontsize=12)
    fig.text(0.01, -0.03, "Training values are measured with dropout (and augmentation, if used) "
             "active. Early stopping restored the weights of the dashed epoch (lowest validation "
             "loss).", color=INK_2, fontsize=8.5)
    fig.tight_layout()
    _save_figure(fig, "training_curves.png")


def _shape_text(shape):
    return " x ".join(str(s) for s in shape)


def _layer_blocks(model):
    """(description, output shape, parameters) per layer; conv/BN/ReLU/pool shown as one block."""
    blocks = [("Input", _shape_text(model.inputs[0].shape[1:]), 0)]
    lays = [l for l in model.layers if type(l).__name__ != "InputLayer"]
    i = 0
    while i < len(lays):
        layer, kind = lays[i], type(lays[i]).__name__
        if kind == "Conv2D":
            group = lays[i:i + 4]           # Conv2D -> BatchNormalization -> ReLU -> MaxPooling2D
            k = layer.kernel_size[0]
            l2 = float(getattr(layer.kernel_regularizer, "l2", 0.0) or 0.0)
            blocks.append((f"Conv {k}x{k}, {layer.filters} filters, BatchNorm, ReLU, MaxPool 2x2"
                           + (f", L2 {l2:g}" if l2 > 0 else ""),
                           _shape_text(group[-1].output.shape[1:]),
                           sum(g.count_params() for g in group)))
            i += len(group)
            continue
        if kind == "Sequential":
            text = "Augmentation (training only): shift, rotate, zoom"
        elif kind == "Normalization":
            text = "Standardize each input (training mean / std)"
        elif kind == "Dense":
            act = layer.activation.__name__
            l2 = getattr(layer.kernel_regularizer, "l2", 0.0)   # L2(0) is no regularization
            text = (f"Dense {layer.units}, {'softmax output' if act == 'softmax' else act}"
                    + (f", L2 {float(l2):g}" if l2 and float(l2) > 0 else ""))
        elif kind == "Dropout":
            text = f"Dropout {layer.rate:g}"
        else:
            text = kind
        blocks.append((text, _shape_text(layer.output.shape[1:]), layer.count_params()))
        i += 1
    return blocks


def plot_architecture(keys, data):
    """One column per network: its layers top to bottom with output shape and parameters."""
    from matplotlib.patches import FancyBboxPatch

    models = {k: load_saved_model(k) for k in keys}
    blocks = {k: _layer_blocks(m) for k, m in models.items()}
    rows = max(len(b) for b in blocks.values())
    fig, axes = plt.subplots(1, len(keys), figsize=(6.4 * len(keys), 0.62 * rows + 1.4),
                             squeeze=False)
    for ax, key in zip(axes[0], keys):
        ax.set_xlim(0, 1)
        ax.set_ylim(rows, 0)
        ax.axis("off")
        ax.set_title(f"{key}: {MODELS[key][0]}\n{models[key].count_params():,} parameters",
                     color=INK, fontsize=10.5, loc="left")
        for r, (text, shape, params) in enumerate(blocks[key]):
            ax.add_patch(FancyBboxPatch((0.02, r + 0.12), 0.96, 0.62,
                                        boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=BOX_FILL, edgecolor=BOX_EDGE, linewidth=1))
            ax.text(0.05, r + 0.43, text, color=INK, fontsize=8.2, va="center")
            ax.text(0.95, r + 0.43, shape + (f"  ({params:,})" if params else ""),
                    color=INK_2, fontsize=7.8, va="center", ha="right")
            if r:
                ax.annotate("", xy=(0.5, r + 0.12), xytext=(0.5, r - 0.26),
                            arrowprops=dict(arrowstyle="-|>", color=AXIS, lw=1))
    fig.suptitle(f"Network architectures (output: one softmax probability per person, "
                 f"{data['n_classes']} people)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.005, "Right: output shape of each layer (parameters in brackets).",
             color=INK_2, fontsize=8.5)
    fig.tight_layout()
    _save_figure(fig, "architectures.png")


def plot_confusion_matrix(y_true, y_pred, n_classes, title, filename):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    image = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("blues", BLUES),
                      vmin=0, vmax=cm.max())
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                color="white" if cm[i, j] > 0.55 * cm.max() else INK)
        if i != j:                          # outline the mistakes so they are easy to find
            ax.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fill=False,
                                   edgecolor=WRONG_COLOR, linewidth=2))
    ticks = np.arange(n_classes)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_xticks(ticks[:-1] + 0.5, minor=True)
    ax.set_yticks(ticks[:-1] + 0.5, minor=True)
    ax.grid(which="minor", color=GRID, linewidth=0.6)
    ax.tick_params(which="both", length=0, colors=INK_2, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
    ax.set_xlabel("Predicted person ID", color=INK_2, fontsize=9)
    ax.set_ylabel("True person ID", color=INK_2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Test images", color=INK_2, fontsize=9)
    bar.ax.tick_params(colors=INK_2, labelsize=8)
    bar.outline.set_edgecolor(AXIS)
    _save_figure(fig, filename)


def _show_face(ax, face, caption, wrong):
    ax.imshow(face, cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(caption, fontsize=8, color=WRONG_COLOR if wrong else INK)
    for spine in ax.spines.values():
        spine.set_visible(wrong)
        spine.set_color(WRONG_COLOR)
        spine.set_linewidth(3)


def plot_sample_predictions(faces, y_true, y_pred, confidence, n_classes, title, filename,
                            ncols=5):
    """One test image per person; a misclassified image of that person is shown if there is one."""
    picks = []
    for person in range(n_classes):
        idx = np.flatnonzero(y_true == person)
        wrong = idx[y_pred[idx] != person]
        picks.append(wrong[0] if len(wrong) else idx[0])
    nrows = int(np.ceil(len(picks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.75 * ncols, 2.7 * nrows), squeeze=False)
    for ax, i in zip(axes.flat, picks):
        wrong = y_pred[i] != y_true[i]
        verdict = "wrong" if wrong else "correct"
        _show_face(ax, faces[i], f"true {y_true[i]} | pred {y_pred[i]}\n"
                   f"{verdict} ({confidence[i]:.0%})", wrong)
    for ax in axes.flat[len(picks):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    _save_figure(fig, filename)


def plot_errors(faces, errors, title, filename, ncols=5, max_images=20):
    errors = errors.head(max_images)
    nrows = int(np.ceil(len(errors) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.75 * ncols, 2.7 * nrows), squeeze=False)
    for ax, e in zip(axes.flat, errors.itertuples()):
        confidence = "" if pd.isna(e.confidence) else f" ({e.confidence:.0%})"
        _show_face(ax, faces[e.test_row],
                   f"model {e.model}\ntrue {e.true_person} | pred {e.predicted_person}{confidence}",
                   True)
    for ax in axes.flat[len(errors):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    _save_figure(fig, filename)


def save_csv(df, filename):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    df.to_csv(path, index=False)
    print(f"Saved: {os.path.relpath(path, ROOT)}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train / tune / evaluate the Section 5 classifiers.")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--evaluate", action="store_true",
                        help="the one final test-set evaluation, plus the report figures")
    parser.add_argument("--figures", action="store_true",
                        help="redraw the report figures from the saved results (no test-set run)")
    parser.add_argument("--tune", nargs="*", choices=["mlp", "cnn", "clusters"],
                        help="run a validation-set search instead of training the final models")
    parser.add_argument("--jobs", type=int, default=1 if _in_ipython() else 2,
                        help="parallel processes for the MLP searches (1 inside Spyder)")
    args = parser.parse_args()
    np.random.seed(RANDOM_STATE)

    if args.tune is not None:
        tune(args.tune or ["mlp", "clusters", "cnn"], args.jobs)
    elif args.evaluate:
        evaluate()
    elif args.figures:
        make_figures()
    else:
        train_final_models(args.models)
