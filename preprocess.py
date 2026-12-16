
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

MAT_PATH = "data/umist_cropped.mat"

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15


# ============================================================
# 1. LOAD DATASET
# ============================================================

def load_umist(path):
    mat = loadmat(path)

    print("MATLAB file contents:")
    for key, value in mat.items():
        if not key.startswith("__"):
            print(key, value.shape, value.dtype)

    if "facedat" not in mat:
        raise KeyError("Could not find 'facedat' in the MATLAB file.")

    images = []
    labels = []

    people = mat["facedat"][0]

    for person_id, person_data in enumerate(people):

        # Each person's data has shape (height, width, number_of_images)
        for image_index in range(person_data.shape[2]):

            images.append(person_data[:, :, image_index])
            labels.append(person_id)

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels, dtype=int)

    return images, labels


# ============================================================
# 2. BASIC DATASET AUDIT
# ============================================================

def audit_dataset(images, labels):

    n, height, width = images.shape
    flat = images.reshape(n, -1)

    print("\n========== DATASET AUDIT ==========")

    print("Dataset shape:", images.shape)
    print("Total images:", n)
    print("Number of people:", len(np.unique(labels)))
    print("Image dimensions:", height, "x", width)

    print("Pixel minimum:", np.nanmin(images))
    print("Pixel maximum:", np.nanmax(images))

    print("Images containing NaN:", np.isnan(flat).any(axis=1).sum())
    print("Images containing Inf:", np.isinf(flat).any(axis=1).sum())
    print("Constant images:", (np.nan_to_num(flat).std(axis=1) == 0).sum())

    counts = pd.Series(labels).value_counts().sort_index()

    print("\nImages per person:")
    print(counts)

    print("\nMinimum images per person:", counts.min())
    print("Maximum images per person:", counts.max())

    # Count exact duplicate images
    unique_images = np.unique(flat, axis=0)

    print("\nExact duplicate images:", n - len(unique_images))


# ============================================================
# 3. CLEAN DATASET
# ============================================================

def clean_dataset(images, labels):

    flat = images.reshape(len(images), -1)

    # Remove images containing NaN or Inf
    valid = np.isfinite(flat).all(axis=1)

    # Remove blank or constant images
    valid &= np.nan_to_num(flat).std(axis=1) > 0

    images = images[valid]
    labels = labels[valid]

    flat = images.reshape(len(images), -1)

    # Identify exact duplicates
    unique_flat, inverse = np.unique(flat, axis=0, return_inverse=True)
    inverse = inverse.ravel()          
    keep = np.zeros(len(images), dtype=bool)

    for group_id in range(len(unique_flat)):

        group_indices = np.where(inverse == group_id)[0]

        # Keep one copy when duplicates have the same label.
        # If identical pixels have different labels, keep all copies
        # and report the issue rather than silently deleting a label.
        group_labels = np.unique(labels[group_indices])

        if len(group_labels) == 1:
            keep[group_indices[0]] = True
        else:
            keep[group_indices] = True
            print(
                "Warning: identical image pixels have different labels:",
                group_labels
            )

    removed = len(images) - keep.sum()

    images = images[keep]
    labels = labels[keep]

    print("\nImages removed during cleaning:", removed)
    print("Images remaining:", len(images))

    return images, labels


# ============================================================
# 4. PIXEL NORMALIZATION
# ============================================================

def scale_pixels(images):

    if images.max() > 1:
        images = images / 255.0

    images = np.clip(images, 0, 1).astype(np.float32)

    print("\nNormalized pixel range:")
    print("Minimum:", images.min())
    print("Maximum:", images.max())

    return images


# ============================================================
# 5. DISPLAY SAMPLE IMAGES
# ============================================================

def display_samples(images, labels, n_people=10, per_person=5):

    fig, axes = plt.subplots(
        n_people, per_person,
        figsize=(per_person * 1.5, n_people * 1.8)
    )

    for p in range(n_people):

        indices = np.where(labels == p)[0]

        # Evenly spaced picks across the person's images, to cover different poses
        picks = indices[np.linspace(0, len(indices) - 1, per_person).astype(int)]

        for j, ax in enumerate(axes[p]):
            ax.imshow(images[picks[j]], cmap="gray")
            ax.axis("off")

        axes[p][0].set_title(f"Person {p}", fontsize=8, loc="left")

    plt.suptitle("Sample Images from UMIST Dataset", y=1.0)
    plt.tight_layout()
    plt.savefig("sample_faces.png", dpi=150)
    plt.show()

# ============================================================
# 6. EXPLORATION TECHNIQUE 1
# PIXEL INTENSITY DISTRIBUTION
# ============================================================

def explore_pixel_intensity(images):

    flat = images.reshape(-1)

    print("\n========== PIXEL INTENSITY ANALYSIS ==========")

    print("Mean intensity:", round(float(flat.mean()), 4))
    print("Standard deviation:", round(float(flat.std()), 4))
    print("Minimum intensity:", round(float(flat.min()), 4))
    print("Maximum intensity:", round(float(flat.max()), 4))

    plt.figure(figsize=(9, 5))

    plt.hist(flat, bins=50, edgecolor="black")

    plt.title("Distribution of Pixel Intensities")
    plt.xlabel("Normalized Pixel Intensity")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("pixel_intensity_distribution.png", dpi=150)
    plt.show()


# ============================================================
# 7. EXPLORATION TECHNIQUE 2
# PIXEL-WISE VARIANCE MAP
# ============================================================

def explore_pixel_variance(images):

    # Calculate variance at every pixel location
    variance_map = np.var(images, axis=0)

    print("\n========== PIXEL VARIANCE ANALYSIS ==========")

    print("Average pixel variance:", float(variance_map.mean()))
    print("Maximum pixel variance:", float(variance_map.max()))
    print("Minimum pixel variance:", float(variance_map.min()))

    plt.figure(figsize=(8, 6))

    plt.imshow(variance_map, cmap="hot")
    plt.colorbar(label="Pixel Variance")

    plt.title("Pixel-wise Variance Across All Face Images")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig("pixel_variance_map.png", dpi=150)
    plt.show()


# ============================================================
# 8. CREATE ORIGINAL PIXEL DATAFRAME
# ============================================================

def build_dataframe(images, labels):

    n, height, width = images.shape

    flat_images = images.reshape(n, height * width)

    pixel_columns = [
        f"px_{i}" for i in range(height * width)
    ]

    df = pd.DataFrame(
        flat_images,
        columns=pixel_columns
    )

    df["label"] = labels

    print("\n========== DATAFRAME ==========")

    print("DataFrame shape:", df.shape)
    print("Pixel columns:", height * width)
    print("Label column included:", "label" in df.columns)

    print("\nDataFrame preview:")
    print(df.iloc[:, :6].head())

    return df, height, width


# ============================================================
# 9. STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def stratified_split(df):

    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=VAL_SIZE + TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=y_temp,
        random_state=RANDOM_STATE
    )

    print("\n========== DATA SPLIT ==========")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# 10. VISUALIZE SPLIT DISTRIBUTION
# ============================================================

def plot_split_distribution(y_train, y_val, y_test):

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    subsets = [
        ("Training", y_train),
        ("Validation", y_val),
        ("Testing", y_test)
    ]

    for ax, (name, labels) in zip(axes, subsets):

        counts = labels.value_counts().sort_index()

        ax.bar(counts.index, counts.values)

        ax.set_title(f"{name} Set")
        ax.set_xlabel("Person ID")
        ax.set_ylabel("Number of Images")
        ax.set_xticks(counts.index)

    plt.tight_layout()
    plt.savefig("split_distribution.png", dpi=150)
    plt.show()


# ============================================================
# 11. SCALE PIXEL FEATURES
# FIT ON TRAINING DATA ONLY
# ============================================================

def normalize_data(X_train, X_val, X_test):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print("\n========== SCALING ==========")

    print("Training mean:", round(float(X_train_scaled.mean()), 4))
    print("Training standard deviation:", round(float(X_train_scaled.std()), 4))

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler

def verify_split(y_train, y_val, y_test, X_train_s, X_val_s, X_test_s):
    print("\n========== SPLIT VERIFICATION ==========")

    n_people = y_train.nunique()
    assert y_val.nunique() == n_people, "A person is missing from validation"
    assert y_test.nunique() == n_people, "A person is missing from test"
    print(f"All {n_people} people appear in train, validation and test.")

    for name, X in [("Train", X_train_s), ("Val", X_val_s), ("Test", X_test_s)]:
        print(f"{name}: mean={X.mean():+.3f}, std={X.std():.3f}")
# ============================================================
# 12. VERIFY AND SAVE DATA
# ============================================================
def save_data(
    X_train, X_val, X_test,
    X_train_s, X_val_s, X_test_s,
    y_train, y_val, y_test,
    images, labels,
    height, width,
    scaler
):
    

    # Check that the subsets do not overlap
    assert len(set(X_train.index) & set(X_val.index)) == 0
    assert len(set(X_train.index) & set(X_test.index)) == 0
    assert len(set(X_val.index) & set(X_test.index)) == 0

    print("\nNo overlap between dataset subsets.")

    # Scale was fitted on train only
    X_train_s, X_val_s, X_test_s, scaler = normalize_data(
        X_train, X_val, X_test
    )

    assert np.isfinite(X_train_s).all()
    assert np.isfinite(X_val_s).all()
    assert np.isfinite(X_test_s).all()

    np.savez_compressed(
        "umist_pixel_splits.npz",

        X_train=X_train_s,
        X_val=X_val_s,
        X_test=X_test_s,

        y_train=y_train.to_numpy(),
        y_val=y_val.to_numpy(),
        y_test=y_test.to_numpy(),

        idx_train=X_train.index.to_numpy(),
        idx_val=X_val.index.to_numpy(),
        idx_test=X_test.index.to_numpy(),

        img_h=height,
        img_w=width
    )

    # Keep normalized original images for visualization
    np.savez_compressed(
        "umist_images.npz",
        images=images,
        labels=labels
    )

    joblib.dump(scaler, "pixel_scaler.joblib")

    print("\nSaved successfully:")
    print("- umist_pixel_splits.npz")
    print("- umist_images.npz")
    print("- pixel_scaler.joblib")


# ============================================================
# 13. PCA vs KERAS AUTOENCODER
# ============================================================

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

import tensorflow as tf
from tensorflow.keras import backend, callbacks, layers, models, regularizers


def _set_tf_seed(seed=RANDOM_STATE):
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


# ------------------------------------------------------------
# 13.1 BUILD AUTOENCODER
# ------------------------------------------------------------

def _build_keras_autoencoder(n_features, encoding_dim, hidden_dim, l2):

    inputs = layers.Input(shape=(n_features,))

    x = layers.Dense(
        hidden_dim,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2)
    )(inputs)

    latent = layers.Dense(
        encoding_dim,
        activation="relu",
        name="latent",
        kernel_regularizer=regularizers.l2(l2)
    )(x)

    x = layers.Dense(hidden_dim, activation="relu")(latent)

    outputs = layers.Dense(n_features, activation="linear")(x)

    autoencoder = models.Model(inputs, outputs)
    encoder = models.Model(inputs, latent)

    return autoencoder, encoder


# ------------------------------------------------------------
# 13.2 AUTOENCODER TRANSFORMER
# ------------------------------------------------------------

class KerasAutoencoder(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        encoding_dim=40,
        hidden_dim=128,
        lr=1e-3,
        l2=1e-4,
        epochs=40,
        batch_size=32,
        random_state=RANDOM_STATE
    ):
        self.encoding_dim = encoding_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y=None):

        backend.clear_session()
        _set_tf_seed(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        self.n_features_in_ = X.shape[1]

        self.autoencoder_, self.encoder_ = _build_keras_autoencoder(
            self.n_features_in_,
            self.encoding_dim,
            self.hidden_dim,
            self.l2
        )

        self.autoencoder_.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr),
            loss="mse"
        )

        
        self.autoencoder_.fit(
            X,
            X,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.15,
            callbacks=[
                callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=8,
                    restore_best_weights=True
                )
            ],
            verbose=0
        )

        return self

    def transform(self, X):

        return self.encoder_.predict(
            np.asarray(X, dtype=np.float32),
            verbose=0
        )

    def reconstruct(self, X):

        return self.autoencoder_.predict(
            np.asarray(X, dtype=np.float32),
            verbose=0
        )


# ------------------------------------------------------------
# 13.3 HELPER FUNCTIONS
# ------------------------------------------------------------

def _latent_classifier():

    return LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        random_state=RANDOM_STATE
    )


def _run_autoencoder_search(X_train, y_train):

    print("\n========== AUTOENCODER GRIDSEARCH ==========")

    pipeline = Pipeline([
        ("model", KerasAutoencoder()),
        ("clf", _latent_classifier())
    ])

    param_grid = {
        "model__encoding_dim": [20, 40, 60, 80, 100],
        "model__hidden_dim": [128, 256],
        "model__lr": [1e-3],
        "model__l2": [1e-4, 1e-5],
        "model__epochs": [40],
        "clf__C": [1.0]
    }

    search = GridSearchCV(
        pipeline,
        param_grid,
        scoring="accuracy",
        cv=StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=RANDOM_STATE
        ),
        n_jobs=1,
        refit=True,
        verbose=1
    )

    search.fit(X_train, y_train)

    print("\nBest Autoencoder Parameters:")
    print(search.best_params_)

    print("Best CV Accuracy:", round(search.best_score_, 4))

    return search


# ------------------------------------------------------------
# 13.4 PCA COMPONENT EXPERIMENTS
# ------------------------------------------------------------

def run_pca_experiments(X_train, y_train, X_val, y_val):

    print("\n========== PCA COMPONENT EXPERIMENTS ==========")

    k_values = [ 40, 60, 80, 100, 120, 140, 160,180]

    results = []
    models_dict = {}

    for k in k_values:

        pca = PCA(
            n_components=k,
            svd_solver="full"
        )

        # Fit PCA using training data only
        X_train_pca = pca.fit_transform(X_train)
        X_val_pca = pca.transform(X_val)

        # Train classifier on reduced features
        clf = _latent_classifier()
        clf.fit(X_train_pca, y_train)

        val_accuracy = accuracy_score(
            y_val,
            clf.predict(X_val_pca)
        )

        captured_variance = np.sum(
            pca.explained_variance_ratio_
        )

        results.append({
            "components": k,
            "captured_variance": captured_variance,
            "val_accuracy": val_accuracy
        })

        models_dict[k] = (pca, clf)

        print(
            f"k={k:3d} | "
            f"Captured Variance={captured_variance:.4f} | "
            f"Validation Accuracy={val_accuracy:.4f}"
        )

    results_df = pd.DataFrame(results)

    # Plot captured variance
    plt.figure(figsize=(9, 5))

    plt.plot(
        results_df["components"],
        results_df["captured_variance"] * 100,
        marker="o"
    )

    plt.title("PCA: Explained Variance vs Number of Components")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance (%)")
    plt.xticks(k_values)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("pca_explained_variance.png", dpi=150)
    plt.show()

    # Select PCA with the highest validation accuracy
    best_index = results_df["val_accuracy"].idxmax()
    best_k = int(results_df.loc[best_index, "components"])

    best_pca, best_clf = models_dict[best_k]

    print("\nBest PCA Components:", best_k)
    print(
        "Best PCA Captured Variance:",
        round(float(results_df.loc[best_index, "captured_variance"]), 4)
    )
    print(
        "Best PCA Validation Accuracy:",
        round(float(results_df.loc[best_index, "val_accuracy"]), 4)
    )

    return best_pca, best_clf, results_df


# ------------------------------------------------------------
# 13.5 FACE RECONSTRUCTION COMPARISON
# ------------------------------------------------------------

def compare_face_reconstructions(
    X_test,
    pca,
    autoencoder,
    scaler,
    image_shape,
    y_test,
    n_faces=5
):

    print("\n========== FACE RECONSTRUCTION COMPARISON ==========")

    rng = np.random.default_rng(RANDOM_STATE)

    indices = rng.choice(
        len(X_test),
        size=min(n_faces, len(X_test)),
        replace=False
    )

    original_scaled = X_test[indices]

    # Reconstruct using both methods
    pca_reconstructed = pca.inverse_transform(
        pca.transform(original_scaled)
    )

    ae_reconstructed = autoencoder.reconstruct(original_scaled)

    # Return to original normalized pixel scale for display
    original = scaler.inverse_transform(original_scaled)
    pca_faces = scaler.inverse_transform(pca_reconstructed)
    ae_faces = scaler.inverse_transform(ae_reconstructed)

    height, width = image_shape

    fig, axes = plt.subplots(
        3,
        len(indices),
        figsize=(len(indices) * 2, 7)
    )

    if len(indices) == 1:
        axes = axes.reshape(3, 1)

    row_titles = [
        "Original Faces",
        "PCA Reconstruction",
        "Autoencoder Reconstruction"
    ]

    face_groups = [original, pca_faces, ae_faces]

    for row, (title, faces) in enumerate(
        zip(row_titles, face_groups)
    ):

        for col, face in enumerate(faces):

            axes[row, col].imshow(
                np.clip(face.reshape(height, width), 0, 1),
                cmap="gray"
            )

            axes[row, col].axis("off")

            if row == 0:
                label = np.asarray(y_test)[indices[col]]
                axes[row, col].set_title(
                    f"Person {label}",
                    fontsize=9
                )

        axes[row, 0].set_ylabel(
            title,
            fontsize=10
        )

    plt.suptitle("Original vs PCA vs Autoencoder Face Reconstruction")
    plt.tight_layout()

    plt.savefig("face_reconstruction_comparison.png", dpi=150)
    plt.show()


# ------------------------------------------------------------
# 13.6 FINAL PCA VS AUTOENCODER COMPARISON
# ------------------------------------------------------------

def compare_pca_and_autoencoder(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    scaler,
    image_shape
):

    _set_tf_seed()

    # 1. Run PCA experiments
    best_pca, pca_clf, pca_results = run_pca_experiments(
        X_train,
        y_train,
        X_val,
        y_val
    )

    # 2. Tune Autoencoder using GridSearchCV
    ae_search = _run_autoencoder_search(
        X_train,
        y_train
    )

    ae_model = ae_search.best_estimator_.named_steps["model"]
    ae_clf = ae_search.best_estimator_.named_steps["clf"]

    # 3. Evaluate both methods
    pca_train = best_pca.transform(X_train)
    pca_val = best_pca.transform(X_val)
    pca_test = best_pca.transform(X_test)

    ae_train = ae_model.transform(X_train)
    ae_val = ae_model.transform(X_val)
    ae_test = ae_model.transform(X_test)

    results = pd.DataFrame([

        {
            "method": "PCA",
            "latent_dim": best_pca.n_components_,
            "captured_variance": np.sum(
                best_pca.explained_variance_ratio_
            ),
            "cv_accuracy": None,
            "train_accuracy": accuracy_score(
                y_train, pca_clf.predict(pca_train)
            ),
            "val_accuracy": accuracy_score(
                y_val, pca_clf.predict(pca_val)
            ),
            "test_accuracy": accuracy_score(
                y_test, pca_clf.predict(pca_test)
            ),
            "val_recon_mse": mean_squared_error(
                X_val, best_pca.inverse_transform(pca_val)
            ),
            "test_recon_mse": mean_squared_error(
                X_test, best_pca.inverse_transform(pca_test)
            )
        },

        {
            "method": "Autoencoder",
            "latent_dim": ae_model.encoding_dim,
            "captured_variance": None,
            "cv_accuracy": ae_search.best_score_,
            "train_accuracy": accuracy_score(
                y_train, ae_clf.predict(ae_train)
            ),
            "val_accuracy": accuracy_score(
                y_val, ae_clf.predict(ae_val)
            ),
            "test_accuracy": accuracy_score(
                y_test, ae_clf.predict(ae_test)
            ),
            "val_recon_mse": mean_squared_error(
                X_val, ae_model.reconstruct(X_val)
            ),
            "test_recon_mse": mean_squared_error(
                X_test, ae_model.reconstruct(X_test)
            )
        }

    ])

    print("\n========== PCA VS AUTOENCODER RESULTS ==========")

    print(
        results.round(4).to_string(index=False)
    )

    print("\nBest Autoencoder Parameters:")
    print(ae_search.best_params_)

    # 4. Visual comparison of reconstructed faces
    compare_face_reconstructions(
        X_test,
        best_pca,
        ae_model,
        scaler,
        image_shape,
        y_test
    )

    return results, pca_results





# ============================================================
# MAIN PIPELINE
# ============================================================

if __name__ == "__main__":

    # 1. Load
    images, labels = load_umist(MAT_PATH)

    # 2. Audit
    audit_dataset(images, labels)

    # 3. Clean
    images, labels = clean_dataset(images, labels)

    # 4. Normalize pixels
    images = scale_pixels(images)

    # 5. Display sample faces
    display_samples(images, labels)

    # 6. First exploration technique
    explore_pixel_intensity(images)

    # 7. Second exploration technique
    explore_pixel_variance(images)

    # 8. Build original pixel DataFrame
    df, height, width = build_dataframe(images, labels)

    # 9. Split dataset
    X_train, X_val, X_test, y_train, y_val, y_test = (
        stratified_split(df)
    )

    # 10. Explore split distribution
    plot_split_distribution(y_train, y_val, y_test)

       # 11. Scale (fit on train only)
    X_train_s, X_val_s, X_test_s, scaler = normalize_data(X_train, X_val, X_test)

    # 12. Verify and save
    verify_split(y_train, y_val, y_test, X_train_s, X_val_s, X_test_s)
    save_data(
        X_train, X_val, X_test,
        X_train_s, X_val_s, X_test_s,
        y_train, y_val, y_test,
        images, labels,
        height, width,
        scaler
    )
    print("\nPreprocessing completed successfully!")

    # 13. PCA vs Keras autoencoder on the scaled splits
   
    # 13. PCA vs Keras Autoencoder
    compare_pca_and_autoencoder(
        X_train_s,
        X_val_s,
        X_test_s,
        y_train,
        y_val,
        y_test,
        scaler,
        (height, width)
    )
