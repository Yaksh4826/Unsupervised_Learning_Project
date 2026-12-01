"""
Group 1 - Task 5: Image recognition with a neural network classifier

Trains and compares three models on the shared UMIST split:
  A  MLP on the 50 PCA features            (umist_pca_splits.npz)
  B  CNN on the full 112x92 face images    (umist_splits.npz)
  C  MLP on the PCA features + K-Means cluster features
     (one-hot cluster assignment and distance to every centroid)

Only the training and validation sets are used here; the test set is kept
aside for the final evaluation.

Run from the repo root:
    python nn_classifier.py              # all three models
    python nn_classifier.py --models A C
"""

import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import keras
from keras import layers, regularizers
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS_PATH = os.path.join(ROOT, "umist_splits.npz")
PCA_PATH = os.path.join(ROOT, "umist_pca_splits.npz")
OUT_DIR = os.path.join(ROOT, "outputs", "classifier")

RANDOM_STATE = 42
N_CLASSES = 20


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

def build_mlp(X_train, hidden=(256, 128), dropout=0.3, l2=1e-4, lr=1e-3, name="mlp"):
    """Fully connected network for feature vectors (PCA / PCA + cluster features)."""
    keras.utils.set_random_seed(RANDOM_STATE)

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
              bn_momentum=0.9, name="cnn"):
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
    keras.utils.set_random_seed(RANDOM_STATE)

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

def train(model, X_train, y_train, X_val, y_val, epochs=300, batch_size=32, patience=25):
    """Train with early stopping on validation loss; keep the best weights."""
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True)
    return model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=epochs, batch_size=batch_size, callbacks=[stop], verbose=0)


def validation_scores(model, X_val, y_val):
    y_pred = model.predict(X_val, verbose=0).argmax(axis=1)
    return accuracy_score(y_val, y_pred), f1_score(y_val, y_pred, average="macro")


def run_experiment(key, description, model, X_train, y_train, X_val, y_val):
    print(f"\n=== Model {key}: {description} ===")
    print(f"  input {X_train.shape[1:]} | {model.count_params():,} parameters")
    history = train(model, X_train, y_train, X_val, y_val)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    acc, f1 = validation_scores(model, X_val, y_val)
    print(f"  stopped after {len(history.history['loss'])} epochs (best epoch {best_epoch})")
    print(f"  validation accuracy = {acc:.3f} | macro F1 = {f1:.3f}")
    return {"model": key, "description": description, "input_shape": str(X_train.shape[1:]),
            "parameters": model.count_params(), "best_epoch": best_epoch,
            "val_accuracy": round(acc, 4), "val_macro_f1": round(f1, 4)}


# Main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Task 5 classifiers.")
    parser.add_argument("--models", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    args = parser.parse_args()

    Xp_train, Xp_val, Xp_test, y_train, y_val, y_test = load_pca_features()
    print(f"PCA features: train {Xp_train.shape}, val {Xp_val.shape}, test {Xp_test.shape}")

    results = []

    if "A" in args.models:
        model = build_mlp(Xp_train, name="A_mlp_pca50")
        results.append(run_experiment("A", "MLP on PCA-50", model,
                                      Xp_train, y_train, Xp_val, y_val))

    if "B" in args.models:
        Xi_train, Xi_val, _, yi_train, yi_val, _ = load_images()
        assert np.array_equal(yi_train, y_train) and np.array_equal(yi_val, y_val), \
            "Image and PCA files must come from the same split"
        model = build_cnn(Xi_train.shape[1:], name="B_cnn_images")
        results.append(run_experiment("B", "CNN on 112x92 images", model,
                                      Xi_train, y_train, Xi_val, y_val))

    if "C" in args.models:
        C_train, C_val, _, _ = kmeans_features(Xp_train, Xp_val, Xp_test)
        Xc_train = np.hstack([Xp_train, C_train])
        Xc_val = np.hstack([Xp_val, C_val])
        model = build_mlp(Xc_train, name="C_mlp_pca50_clusters")
        results.append(run_experiment("C", "MLP on PCA-50 + K-Means features", model,
                                      Xc_train, y_train, Xc_val, y_val))

    summary = pd.DataFrame(results)
    print("\n=== Validation summary ===")
    print(summary.drop(columns="description").to_string(index=False))

    os.makedirs(OUT_DIR, exist_ok=True)
    summary.to_csv(os.path.join(OUT_DIR, "validation_summary.csv"), index=False)
    print(f"\nSaved: {os.path.relpath(os.path.join(OUT_DIR, 'validation_summary.csv'), ROOT)}")
