"""
Group 1 - Task 5: Image recognition with a neural network classifier

Models compared on the shared UMIST split:
  1-NN  nearest-neighbour baseline on the 50 PCA features (no training)
  A     MLP on the 50 PCA features              (umist_pca_splits.npz)
  B     CNN on the full 112x92 face images      (umist_splits.npz)
  C     MLP on the PCA features + K-Means cluster features
        (one-hot cluster assignment and distance to every centroid)

Training and tuning only use the training and validation sets. The test set
is used once, by --evaluate, after all settings were fixed on validation.

Run from the repo root:
    python nn_classifier.py                   # train + save all models with the chosen settings
    python nn_classifier.py --models A C      # only some of them
    python nn_classifier.py --evaluate        # score the saved models on the test set, make figures
    python nn_classifier.py --tune mlp cnn    # hyperparameter search on the validation set
    python nn_classifier.py --tune clusters   # do cluster features help? (PCA-10/20/50)
"""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import keras
from keras import layers, regularizers
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import KNeighborsClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS_PATH = os.path.join(ROOT, "umist_splits.npz")
PCA_PATH = os.path.join(ROOT, "umist_pca_splits.npz")
OUT_DIR = os.path.join(ROOT, "outputs", "classifier")
MODELS_DIR = os.path.join(OUT_DIR, "models")
FIG_DIR = os.path.join(OUT_DIR, "figures")

RANDOM_STATE = 42
N_CLASSES = 20

BASELINE_DESCRIPTION = "1-nearest neighbour on PCA-50 (baseline)"
MODELS = {   # key: (description, name used for the saved model and its files)
    "A": ("MLP on PCA-50", "A_mlp_pca50"),
    "B": ("CNN on 112x92 images", "B_cnn_images"),
    "C": ("MLP on PCA-50 + K-Means features", "C_mlp_pca50_clusters"),
}
CENTROIDS_PATH = os.path.join(MODELS_DIR, "C_kmeans_centroids.npy")

# Settings used for the final models (picked with --tune, see outputs/classifier/tuning_*.csv)
MLP_PARAMS = {"lr": 1e-3, "batch_size": 16, "dropout": 0.5, "l2": 1e-4}
CNN_PARAMS = {"lr": 3e-4, "batch_size": 32, "dropout": 0.3, "l2": 1e-4}

# Search spaces for --tune
MLP_GRID = {"lr": [1e-3, 3e-4], "batch_size": [16, 32], "dropout": [0.3, 0.5], "l2": [0.0, 1e-4]}
CNN_GRID = {"lr": [1e-3, 3e-4], "batch_size": [32], "dropout": [0.3, 0.5], "l2": [1e-4]}
CLUSTER_PCA_DIMS = [10, 20, 50]
CLUSTER_SEEDS = [42, 7, 123]


# Data

def load_pca_features(path=PCA_PATH):
    """50-component PCA features (PCA fitted on the training set only)."""
    d = np.load(path)
    return (d["X_train_pca"], d["X_val_pca"], d["X_test_pca"],
            d["y_train"], d["y_val"], d["y_test"])


def load_images(path=SPLITS_PATH):
    """Standardized pixels reshaped back to (N, H, W, 1) images for the CNN."""
    d = np.load(path)
    h, w = int(d["img_h"]), int(d["img_w"])

    def to_images(X):
        return X.reshape(-1, h, w, 1).astype("float32")

    return (to_images(d["X_train"]), to_images(d["X_val"]), to_images(d["X_test"]),
            d["y_train"], d["y_val"], d["y_test"])


def cluster_features(X, centroids):
    """Describe every image by its nearest centroid (one-hot) and its distance to each centroid."""
    dist = euclidean_distances(X, centroids)                # (n, k), same as KMeans.transform
    onehot = np.eye(len(centroids))[dist.argmin(axis=1)]
    return np.hstack([onehot, dist])


def kmeans_features(X_train, X_val, X_test, n_clusters=N_CLASSES):
    """Fit K-Means on the TRAINING features only, then build cluster features for every split."""
    centroids = KMeans(n_clusters=n_clusters, n_init=10,
                       random_state=RANDOM_STATE).fit(X_train).cluster_centers_
    return (cluster_features(X_train, centroids), cluster_features(X_val, centroids),
            cluster_features(X_test, centroids), centroids)


# Models

def one_nn_scores(X_train, y_train, X_val, y_val):
    """Baseline: label each image with the person of its closest training image."""
    knn = KNeighborsClassifier(n_neighbors=1).fit(X_train, y_train)
    y_pred = knn.predict(X_val)
    return accuracy_score(y_val, y_pred), f1_score(y_val, y_pred, average="macro")


def build_mlp(X_train, hidden=(256, 128), dropout=0.3, l2=1e-4, lr=1e-3,
              seed=RANDOM_STATE, name="mlp"):
    """Fully connected network for feature vectors (PCA / PCA + cluster features)."""
    keras.utils.set_random_seed(seed)

    norm = layers.Normalization(name="input_scaling")
    norm.adapt(X_train)                     # mean/std from the training set only

    model = keras.Sequential(name=name)
    model.add(keras.Input(shape=(X_train.shape[1],)))
    model.add(norm)
    for i, units in enumerate(hidden, start=1):
        model.add(layers.Dense(units, activation="relu",
                               kernel_regularizer=regularizers.l2(l2), name=f"dense_{i}"))
        model.add(layers.Dropout(dropout, name=f"dropout_{i}"))
    model.add(layers.Dense(N_CLASSES, activation="softmax", name="person"))

    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_cnn(input_shape, filters=(32, 64, 128, 128), dropout=0.4, l2=1e-4, lr=1e-3,
              bn_momentum=0.9, seed=RANDOM_STATE, name="cnn"):
    """
    Small CNN for the raw face images, with light augmentation.

    Design notes (from validation runs):
      - Flatten instead of global average pooling: averaging the feature maps
        throws away *where* each facial feature is, and the GAP version stayed
        below 50% validation accuracy.
      - BatchNorm momentum 0.9 instead of the default 0.99: with only ~13
        batches per epoch the running statistics lagged far behind the
        weights, so predictions at validation time were much worse than
        during training.
    """
    keras.utils.set_random_seed(seed)

    # Small shifts / rotations / zooms of the training images (inactive at prediction time)
    augment = keras.Sequential([
        layers.RandomTranslation(0.05, 0.05, fill_mode="nearest"),
        layers.RandomRotation(0.03, fill_mode="nearest"),
        layers.RandomZoom(0.05, fill_mode="nearest"),
    ], name="augmentation")

    inputs = keras.Input(shape=input_shape)
    x = augment(inputs)
    for i, f in enumerate(filters, start=1):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False,
                          kernel_regularizer=regularizers.l2(l2), name=f"conv_{i}")(x)
        x = layers.BatchNormalization(momentum=bn_momentum, name=f"bn_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}")(x)
        x = layers.MaxPooling2D(name=f"pool_{i}")(x)       # 112x92 -> 56x46 -> 28x23 -> 14x11 -> 7x5
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(dropout, name="dropout_1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2), name="dense_1")(x)
    x = layers.Dropout(dropout, name="dropout_2")(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax", name="person")(x)

    model = keras.Model(inputs, outputs, name=name)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# Training / validation

def fit_and_score(model, X_train, y_train, X_val, y_val, batch_size=32,
                  epochs=300, patience=25):
    """
    Train with early stopping on validation loss (best weights are restored),
    then score the restored model on the validation set.

    val_cross_entropy is computed from the predicted probabilities only.
    Keras' val_loss also contains the L2 penalty, which would make settings
    with L2 look worse when settings are compared with each other.
    """
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                        batch_size=batch_size, callbacks=[stop], verbose=0)
    proba = model.predict(X_val, verbose=0)
    y_pred = proba.argmax(axis=1)
    return {"epochs_run": len(history.history["loss"]),
            "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
            "val_cross_entropy": round(log_loss(y_val, proba, labels=np.arange(N_CLASSES)), 4),
            "val_accuracy": round(accuracy_score(y_val, y_pred), 4),
            "val_macro_f1": round(f1_score(y_val, y_pred, average="macro"), 4),
            "history": history.history}


def history_path(key):
    return os.path.join(OUT_DIR, f"history_{MODELS[key][1]}.csv")


def save_model_files(key, model, history):
    """Saved model (.keras), per-epoch training history (.csv) and layer summary (.txt)."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(os.path.join(MODELS_DIR, f"{MODELS[key][1]}.keras"))

    hist = pd.DataFrame(history)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    hist.to_csv(history_path(key), index=False)

    lines = []
    model.summary(line_length=78, print_fn=lambda text, line_break=True: lines.append(text))
    with open(os.path.join(OUT_DIR, f"architecture_{MODELS[key][1]}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def train_final_models(selected):
    """Train the chosen models with MLP_PARAMS / CNN_PARAMS, save them and compare them on validation."""
    Xp_train, Xp_val, Xp_test, y_train, y_val, y_test = load_pca_features()
    print(f"PCA features: train {Xp_train.shape}, val {Xp_val.shape}, test {Xp_test.shape}")
    mlp_kwargs = {k: MLP_PARAMS[k] for k in ("dropout", "l2", "lr")}
    cnn_kwargs = {k: CNN_PARAMS[k] for k in ("dropout", "l2", "lr")}
    results = []

    def report(key, description, X_train, model=None, scores=None):
        row = {"model": key, "description": description, "input_shape": str(X_train.shape[1:]),
               "parameters": model.count_params() if model else None}
        row.update({k: v for k, v in scores.items() if k != "history"})
        results.append(row)
        if model:
            save_model_files(key, model, scores["history"])
        print(f"\n=== {key}: {description} ===")
        if model:
            print(f"  {model.count_params():,} parameters | stopped after {row['epochs_run']} "
                  f"epochs (best epoch {row['best_epoch']})")
        print(f"  validation accuracy = {row['val_accuracy']:.3f} | macro F1 = {row['val_macro_f1']:.3f}")

    if "1NN" in selected:
        acc, f1 = one_nn_scores(Xp_train, y_train, Xp_val, y_val)
        report("1-NN", BASELINE_DESCRIPTION, Xp_train,
               scores={"val_accuracy": round(acc, 4), "val_macro_f1": round(f1, 4)})

    if "A" in selected:
        model = build_mlp(Xp_train, name=MODELS["A"][1], **mlp_kwargs)
        scores = fit_and_score(model, Xp_train, y_train, Xp_val, y_val, MLP_PARAMS["batch_size"])
        report("A", MODELS["A"][0], Xp_train, model, scores)

    if "B" in selected:
        Xi_train, Xi_val, _, yi_train, yi_val, _ = load_images()
        assert np.array_equal(yi_train, y_train) and np.array_equal(yi_val, y_val), \
            "Image and PCA files must come from the same split"
        model = build_cnn(Xi_train.shape[1:], name=MODELS["B"][1], **cnn_kwargs)
        scores = fit_and_score(model, Xi_train, y_train, Xi_val, y_val, CNN_PARAMS["batch_size"])
        report("B", MODELS["B"][0], Xi_train, model, scores)

    if "C" in selected:
        C_train, C_val, _, centroids = kmeans_features(Xp_train, Xp_val, Xp_test)
        os.makedirs(MODELS_DIR, exist_ok=True)
        np.save(CENTROIDS_PATH, centroids)          # needed to build the same features at test time
        Xc_train, Xc_val = np.hstack([Xp_train, C_train]), np.hstack([Xp_val, C_val])
        model = build_mlp(Xc_train, name=MODELS["C"][1], **mlp_kwargs)
        scores = fit_and_score(model, Xc_train, y_train, Xc_val, y_val, MLP_PARAMS["batch_size"])
        report("C", MODELS["C"][0], Xc_train, model, scores)

    summary = pd.DataFrame(results)
    # 1-NN has no parameters/epochs; nullable ints keep the other rows as whole numbers
    int_cols = [c for c in ("parameters", "epochs_run", "best_epoch") if c in summary]
    summary[int_cols] = summary[int_cols].astype("Int64")
    print("\n=== Validation summary ===")
    print(summary.drop(columns="description").to_string(index=False))
    save_csv(summary, "validation_summary.csv")


# Final evaluation on the test set

def classification_scores(y_true, y_pred, proba=None):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(N_CLASSES), average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": precision,
            "macro_recall": recall, "macro_f1": f1,
            "cross_entropy": (log_loss(y_true, proba, labels=np.arange(N_CLASSES))
                              if proba is not None else np.nan)}


def load_saved_model(key):
    path = os.path.join(MODELS_DIR, f"{MODELS[key][1]}.keras")
    if not os.path.exists(path):
        raise SystemExit(f"{os.path.relpath(path, ROOT)} not found: run `python nn_classifier.py` "
                         "first to train and save the models.")
    return keras.models.load_model(path)


def evaluate(selected):
    """
    Score the saved models (and the 1-NN baseline) on validation and test, and
    make the report figures. Nothing is trained or tuned here.
    """
    Xp_train, Xp_val, Xp_test, y_train, y_val, y_test = load_pca_features()
    Xi_train, Xi_val, Xi_test, yi_train, yi_val, yi_test = load_images()
    assert all(np.array_equal(a, b) for a, b in
               ((yi_train, y_train), (yi_val, y_val), (yi_test, y_test))), \
        "Image and PCA files must come from the same split"

    inputs = {"1NN": (Xp_val, Xp_test), "A": (Xp_val, Xp_test), "B": (Xi_val, Xi_test)}
    if "C" in selected:
        if not os.path.exists(CENTROIDS_PATH):
            raise SystemExit(f"{os.path.relpath(CENTROIDS_PATH, ROOT)} not found: "
                             "run `python nn_classifier.py` first.")
        centroids = np.load(CENTROIDS_PATH)
        inputs["C"] = tuple(np.hstack([X, cluster_features(X, centroids)]) for X in (Xp_val, Xp_test))

    rows, test_pred = [], {}
    for key in selected:
        X_val, X_test = inputs[key]
        if key == "1NN":
            knn = KNeighborsClassifier(n_neighbors=1).fit(Xp_train, y_train)
            out = {"validation": (knn.predict(X_val), None), "test": (knn.predict(X_test), None)}
            description = BASELINE_DESCRIPTION
        else:
            model = load_saved_model(key)
            out = {}
            for split, X in (("validation", X_val), ("test", X_test)):
                proba = model.predict(X, verbose=0)
                out[split] = (proba.argmax(axis=1), proba)
            description = MODELS[key][0]
        test_pred[key] = out["test"]
        for split, y in (("validation", y_val), ("test", y_test)):
            rows.append({"model": "1-NN" if key == "1NN" else key, "description": description,
                         "split": split, **classification_scores(y, *out[split])})

    results = pd.DataFrame(rows).round(4)
    print("\n=== Validation and test results ===")
    print(results.drop(columns="description").to_string(index=False))
    save_csv(results, "test_results.csv")

    # Every misclassified test image, for every model
    errors = []
    for key, (y_pred, proba) in test_pred.items():
        for i in np.flatnonzero(y_pred != y_test):
            errors.append({"model": "1-NN" if key == "1NN" else key, "test_index": int(i),
                           "true_person": int(y_test[i]) + 1, "predicted_person": int(y_pred[i]) + 1,
                           "confidence": round(float(proba[i].max()), 4) if proba is not None else None})
    errors = pd.DataFrame(errors, columns=["model", "test_index", "true_person",
                                           "predicted_person", "confidence"])
    print(f"\nMisclassified test images: {len(errors)}")
    if len(errors):
        print(errors.to_string(index=False))
    save_csv(errors, "test_errors.csv")

    # The model to present in detail is picked on VALIDATION cross-entropy, not on test
    nets = [k for k in selected if k in MODELS]
    if not nets:
        return
    val = results[results["split"] == "validation"].set_index("model")
    best = min(nets, key=lambda k: val.loc[k, "cross_entropy"])
    y_pred, proba = test_pred[best]
    print(f"\nModel shown in detail (lowest validation cross-entropy): {best}")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=np.arange(N_CLASSES), zero_division=0)
    per_person = pd.DataFrame({"person": np.arange(1, N_CLASSES + 1), "precision": precision,
                               "recall": recall, "f1": f1, "test_images": support}).round(4)
    save_csv(per_person, f"per_person_test_{MODELS[best][1]}.csv")

    accuracy = accuracy_score(y_test, y_pred)
    plot_training_curves(nets)
    plot_confusion_matrix(y_test, y_pred,
                          f"Model {best} ({MODELS[best][0]}): test set, accuracy {accuracy:.1%}",
                          f"confusion_matrix_test_{MODELS[best][1]}.png")
    plot_sample_predictions(Xi_test, y_test, y_pred, proba,
                            f"Model {best} ({MODELS[best][0]}): one test image per person",
                            f"test_predictions_{MODELS[best][1]}.png")
    if len(errors):
        plot_errors(Xi_test, errors, "Misclassified test images (all models)", "test_errors.png")


# Figures

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TRAIN_COLOR, VAL_COLOR, WRONG_COLOR = "#257de0", "#f47230", "#dc3c3d"
BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")                   # write files only, never open a window
    import matplotlib.pyplot as plt
    return plt


def _style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)


def _save_figure(fig, filename):
    plt = _pyplot()
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {os.path.relpath(path, ROOT)}")


def plot_training_curves(keys):
    """Loss and accuracy per epoch for each trained model; dashed line = restored (best) epoch."""
    plt = _pyplot()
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
            ax.plot(h["epoch"], h[f"val_{metric}"], color=VAL_COLOR, linewidth=1.6, label="Validation")
            ax.axvline(best, color=INK_2, linestyle="--", linewidth=1)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if row == 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(NullFormatter())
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
    fig.text(0.01, -0.03, "Training values are measured with dropout and augmentation active. "
             "Early stopping restored the weights of the dashed epoch (lowest validation loss).",
             color=INK_2, fontsize=8.5)
    fig.tight_layout()
    _save_figure(fig, "training_curves.png")


def plot_confusion_matrix(y_true, y_pred, title, filename):
    plt = _pyplot()
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(N_CLASSES))
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    image = ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("blues", BLUES),
                      vmin=0, vmax=cm.max())
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                color="white" if cm[i, j] > 0.55 * cm.max() else INK)
        if i != j:                          # outline the mistakes so they are easy to find
            ax.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fill=False,
                                   edgecolor=WRONG_COLOR, linewidth=2))
    ticks = np.arange(N_CLASSES)
    ax.set_xticks(ticks, [str(t + 1) for t in ticks])
    ax.set_yticks(ticks, [str(t + 1) for t in ticks])
    ax.set_xticks(ticks[:-1] + 0.5, minor=True)
    ax.set_yticks(ticks[:-1] + 0.5, minor=True)
    ax.grid(which="minor", color=GRID, linewidth=0.6)
    ax.tick_params(which="both", length=0, colors=INK_2, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
    ax.set_xlabel("Predicted person", color=INK_2, fontsize=9)
    ax.set_ylabel("True person", color=INK_2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("Test images", color=INK_2, fontsize=9)
    bar.ax.tick_params(colors=INK_2, labelsize=8)
    bar.outline.set_edgecolor(AXIS)
    _save_figure(fig, filename)


def _show_face(ax, image, caption, wrong):
    ax.imshow(image[:, :, 0], cmap="gray")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(caption, fontsize=8, color=WRONG_COLOR if wrong else INK)
    for spine in ax.spines.values():
        spine.set_visible(wrong)
        spine.set_color(WRONG_COLOR)
        spine.set_linewidth(3)


def plot_sample_predictions(images, y_true, y_pred, proba, title, filename, ncols=5):
    """One test image per person; a misclassified image of that person is shown if there is one."""
    plt = _pyplot()
    picks = []
    for person in range(N_CLASSES):
        idx = np.flatnonzero(y_true == person)
        wrong = idx[y_pred[idx] != person]
        picks.append(wrong[0] if len(wrong) else idx[0])
    nrows = int(np.ceil(len(picks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.75 * ncols, 2.45 * nrows), squeeze=False)
    for ax, i in zip(axes.flat, picks):
        wrong = y_pred[i] != y_true[i]
        verdict = "✗ wrong" if wrong else "✓ correct"
        _show_face(ax, images[i], f"true {y_true[i] + 1} | pred {y_pred[i] + 1}\n"
                   f"{verdict} ({proba[i].max():.0%})", wrong)
    for ax in axes.flat[len(picks):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    _save_figure(fig, filename)


def plot_errors(images, errors, title, filename, ncols=5, max_images=20):
    plt = _pyplot()
    errors = errors.head(max_images)
    nrows = int(np.ceil(len(errors) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.75 * ncols, 2.45 * nrows), squeeze=False)
    for ax, e in zip(axes.flat, errors.itertuples()):
        confidence = "" if pd.isna(e.confidence) else f" ({e.confidence:.0%})"
        _show_face(ax, images[e.test_index],
                   f"model {e.model}\ntrue {e.true_person} | pred {e.predicted_person}{confidence}", True)
    for ax in axes.flat[len(errors):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    _save_figure(fig, filename)


# Hyperparameter search (validation set only)

def _init_worker(threads):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)


def _run_tuning_task(task):
    """One training run of the search; runs in a separate process."""
    Xp_train, Xp_val, Xp_test, y_train, y_val, _ = load_pca_features()
    p = task.get("params", MLP_PARAMS)
    kwargs = {k: p[k] for k in ("dropout", "l2", "lr")}

    if task["search"] == "mlp":
        model = build_mlp(Xp_train, **kwargs)
        scores = fit_and_score(model, Xp_train, y_train, Xp_val, y_val, p["batch_size"])
    elif task["search"] == "cnn":
        X_train, X_val, _, _, _, _ = load_images()
        model = build_cnn(X_train.shape[1:], **kwargs)
        scores = fit_and_score(model, X_train, y_train, X_val, y_val, p["batch_size"])
    else:   # "clusters": same MLP on the first k PCA components, with / without cluster features
        k = task["pca_dims"]
        X_train, X_val = Xp_train[:, :k], Xp_val[:, :k]
        if task["with_clusters"]:
            C_train, C_val, _, _ = kmeans_features(X_train, X_val, Xp_test[:, :k])
            X_train, X_val = np.hstack([X_train, C_train]), np.hstack([X_val, C_val])
        model = build_mlp(X_train, seed=task["seed"], **kwargs)
        scores = fit_and_score(model, X_train, y_train, X_val, y_val, p["batch_size"])

    scores.pop("history")
    row = {k: v for k, v in task.items() if k not in ("search", "params")}
    row.update(task.get("params", {}))
    row.update(scores)
    return row


def run_parallel(tasks, jobs):
    """Run the tasks in `jobs` processes, printing each result as it finishes."""
    threads = max(1, (os.cpu_count() or 4) // jobs)
    rows = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker, initargs=(threads,)) as pool:
        futures = [pool.submit(_run_tuning_task, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            shown = {k: v for k, v in row.items() if k not in ("epochs_run", "val_macro_f1")}
            print(f"  [{i}/{len(tasks)}] {shown}", flush=True)
    return pd.DataFrame(rows)


def grid(space):
    keys = list(space)
    return [dict(zip(keys, values)) for values in itertools.product(*space.values())]


def tune(searches, jobs):
    if "mlp" in searches:
        print(f"\n=== MLP search on PCA-50: {len(grid(MLP_GRID))} settings ===")
        df = run_parallel([{"search": "mlp", "params": p} for p in grid(MLP_GRID)], jobs)
        df = df.sort_values(["val_cross_entropy", "val_accuracy"], ascending=[True, False])
        print(df.to_string(index=False))
        save_csv(df, "tuning_mlp.csv")

    if "cnn" in searches:
        print(f"\n=== CNN search: {len(grid(CNN_GRID))} settings ===")
        df = run_parallel([{"search": "cnn", "params": p} for p in grid(CNN_GRID)], 1)   # one at a time: each CNN already uses all cores
        df = df.sort_values(["val_cross_entropy", "val_accuracy"], ascending=[True, False])
        print(df.to_string(index=False))
        save_csv(df, "tuning_cnn.csv")

    if "clusters" in searches:
        print("\n=== Cluster features: PCA-k vs PCA-k + K-Means, "
              f"k in {CLUSTER_PCA_DIMS}, seeds {CLUSTER_SEEDS} ===")
        tasks = [{"search": "clusters", "pca_dims": k, "with_clusters": c, "seed": s}
                 for k in CLUSTER_PCA_DIMS for c in (False, True) for s in CLUSTER_SEEDS]
        runs = run_parallel(tasks, jobs)
        save_csv(runs, "cluster_features_runs.csv")

        table = (runs.groupby(["pca_dims", "with_clusters"])
                     .agg(val_accuracy_mean=("val_accuracy", "mean"),
                          val_accuracy_std=("val_accuracy", "std"),
                          val_cross_entropy_mean=("val_cross_entropy", "mean"),
                          val_macro_f1_mean=("val_macro_f1", "mean"))
                     .round(4).reset_index())
        Xp_train, Xp_val, _, y_train, y_val, _ = load_pca_features()
        nn1 = {k: round(one_nn_scores(Xp_train[:, :k], y_train, Xp_val[:, :k], y_val)[0], 4)
               for k in CLUSTER_PCA_DIMS}
        table["one_nn_val_accuracy"] = table["pca_dims"].map(nn1)
        print(table.to_string(index=False))
        save_csv(table, "cluster_features_summary.csv")


def save_csv(df, filename):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    df.to_csv(path, index=False)
    print(f"Saved: {os.path.relpath(path, ROOT)}")


# Main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train / tune / evaluate the Task 5 classifiers.")
    parser.add_argument("--models", nargs="+", default=["1NN", "A", "B", "C"],
                        choices=["1NN", "A", "B", "C"])
    parser.add_argument("--evaluate", action="store_true",
                        help="score the saved models on the test set and make the figures")
    parser.add_argument("--tune", nargs="*", choices=["mlp", "cnn", "clusters"],
                        help="run a validation-set search instead of training the final models")
    parser.add_argument("--jobs", type=int, default=3, help="parallel processes for --tune")
    args = parser.parse_args()

    if args.tune is not None:
        tune(args.tune or ["mlp", "cnn", "clusters"], args.jobs)
    elif args.evaluate:
        evaluate(args.models)
    else:
        train_final_models(args.models)
