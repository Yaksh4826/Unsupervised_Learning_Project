"""
Group 1 - Task 5: Image recognition with a neural network classifier

Models compared on the shared UMIST split:
  1-NN  nearest-neighbour baseline on the 50 PCA features (no training)
  A     MLP on the 50 PCA features              (umist_pca_splits.npz)
  B     CNN on the full 112x92 face images      (umist_splits.npz)
  C     MLP on the PCA features + K-Means cluster features
        (one-hot cluster assignment and distance to every centroid)

Only the training and validation sets are used here; the test set is kept
aside for the final evaluation.

Run from the repo root:
    python nn_classifier.py                   # train all models with the chosen settings
    python nn_classifier.py --models A C      # only some of them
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
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neighbors import KNeighborsClassifier

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS_PATH = os.path.join(ROOT, "umist_splits.npz")
PCA_PATH = os.path.join(ROOT, "umist_pca_splits.npz")
OUT_DIR = os.path.join(ROOT, "outputs", "classifier")

RANDOM_STATE = 42
N_CLASSES = 20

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


def kmeans_features(X_train, X_val, X_test, n_clusters=N_CLASSES):
    """
    Fit K-Means on the TRAINING features only, then describe every image by
    its cluster (one-hot) and its distance to each centroid.
    """
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE).fit(X_train)

    def features(X):
        dist = km.transform(X)                              # (n, k) distances
        onehot = np.eye(n_clusters)[dist.argmin(axis=1)]    # nearest centroid
        return np.hstack([onehot, dist])

    return features(X_train), features(X_val), features(X_test), km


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


def train_final_models(selected):
    """Train the chosen models with MLP_PARAMS / CNN_PARAMS and compare them on validation."""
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
        print(f"\n=== {key}: {description} ===")
        if model:
            print(f"  {model.count_params():,} parameters | stopped after {row['epochs_run']} "
                  f"epochs (best epoch {row['best_epoch']})")
        print(f"  validation accuracy = {row['val_accuracy']:.3f} | macro F1 = {row['val_macro_f1']:.3f}")

    if "1NN" in selected:
        acc, f1 = one_nn_scores(Xp_train, y_train, Xp_val, y_val)
        report("1-NN", "1-nearest neighbour on PCA-50 (baseline)", Xp_train,
               scores={"val_accuracy": round(acc, 4), "val_macro_f1": round(f1, 4)})

    if "A" in selected:
        model = build_mlp(Xp_train, name="A_mlp_pca50", **mlp_kwargs)
        scores = fit_and_score(model, Xp_train, y_train, Xp_val, y_val, MLP_PARAMS["batch_size"])
        report("A", "MLP on PCA-50", Xp_train, model, scores)

    if "B" in selected:
        Xi_train, Xi_val, _, yi_train, yi_val, _ = load_images()
        assert np.array_equal(yi_train, y_train) and np.array_equal(yi_val, y_val), \
            "Image and PCA files must come from the same split"
        model = build_cnn(Xi_train.shape[1:], name="B_cnn_images", **cnn_kwargs)
        scores = fit_and_score(model, Xi_train, y_train, Xi_val, y_val, CNN_PARAMS["batch_size"])
        report("B", "CNN on 112x92 images", Xi_train, model, scores)

    if "C" in selected:
        C_train, C_val, _, _ = kmeans_features(Xp_train, Xp_val, Xp_test)
        Xc_train, Xc_val = np.hstack([Xp_train, C_train]), np.hstack([Xp_val, C_val])
        model = build_mlp(Xc_train, name="C_mlp_pca50_clusters", **mlp_kwargs)
        scores = fit_and_score(model, Xc_train, y_train, Xc_val, y_val, MLP_PARAMS["batch_size"])
        report("C", "MLP on PCA-50 + K-Means features", Xc_train, model, scores)

    summary = pd.DataFrame(results)
    # 1-NN has no parameters/epochs; nullable ints keep the other rows as whole numbers
    int_cols = [c for c in ("parameters", "epochs_run", "best_epoch") if c in summary]
    summary[int_cols] = summary[int_cols].astype("Int64")
    print("\n=== Validation summary ===")
    print(summary.drop(columns="description").to_string(index=False))
    save_csv(summary, "validation_summary.csv")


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
    parser = argparse.ArgumentParser(description="Train / tune the Task 5 classifiers.")
    parser.add_argument("--models", nargs="+", default=["1NN", "A", "B", "C"],
                        choices=["1NN", "A", "B", "C"])
    parser.add_argument("--tune", nargs="*", choices=["mlp", "cnn", "clusters"],
                        help="run a validation-set search instead of training the final models")
    parser.add_argument("--jobs", type=int, default=3, help="parallel processes for --tune")
    args = parser.parse_args()

    if args.tune is not None:
        tune(args.tune or ["mlp", "cnn", "clusters"], args.jobs)
    else:
        train_final_models(args.models)
