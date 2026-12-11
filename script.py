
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
