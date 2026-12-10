"""
Group 1 - UMIST Faces: Data Preparation, Exploration and Preprocessing
Tasks 1 & 2 (revised). Dimensionality reduction (Task 3+) is applied on the
outputs saved here (umist_splits.npz).

Pipeline order (the order matters, see comments):
  1. Load + inspect structure
  2. Audit / EDA            (look before touching anything)
  3. Cleaning               (NaN, constant images, exact duplicates)
  4. Per-image preprocessing (scale to [0,1], optional hist-eq, optional downscale)
  5. Flatten to DataFrame
  6. Stratified 70/15/15 split
  7. Dataset-level normalization (StandardScaler fit on TRAIN only)
  8. Verification + save
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.ndimage import zoom, laplace, gaussian_filter, median_filter
from scipy.stats import skew
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

MAT_PATH = "data/umist_cropped.mat"
RANDOM_STATE = 42
TRAIN, VAL, TEST = 0.70, 0.15, 0.15

# Optional per-image preprocessing switches (leave "none" / 1.0 for the baseline run)
# Options: none | hist_eq | clahe | stretch | gamma | gaussian | median | tan_triggs | zscore_image
PREPROCESS_METHOD = "none"
DOWNSCALE = 1.0          # e.g. 0.5 -> 56x46 images (4x fewer features)
COMPARE_METHODS = True   # plot + score every method on the validation set to justify your choice


# ============================================================
# TASK 1 - Load and explore structure
# ============================================================
def explore_mat(mat):
    """Print every variable in the .mat file: name, type, shape."""
    print("=== Structure of the .mat file ===")
    for key, val in mat.items():
        if key.startswith("__"):
            continue
        shape = getattr(val, "shape", None)
        print(f"  {key:12s} type={type(val).__name__:10s} shape={shape} dtype={getattr(val, 'dtype', None)}")
    if "facedat" in mat:
        cells = mat["facedat"][0]
        print(f"\n'facedat' is a cell array with {len(cells)} cells (one per person).")
        print("Image array shape in each cell (H, W, n_images):")
        for i, c in enumerate(cells):
            print(f"  person {i:2d}: {c.shape}")


def load_umist(path=MAT_PATH):
    """Return images (N, H, W) as float32 and labels (N,) as ints 0..19."""
    try:
        mat = loadmat(path)
    except NotImplementedError:
        import h5py  # v7.3 files are HDF5
        with h5py.File(path, "r") as f:
            print("v7.3 file. Top-level keys:", list(f.keys()))
        raise SystemExit("Adapt this loader to the keys printed above.")

    explore_mat(mat)

    if "facedat" in mat:                       # standard UMIST layout
        images, labels = [], []
        for pid, person in enumerate(mat["facedat"][0]):   # person: (H, W, n_i)
            for k in range(person.shape[2]):
                images.append(person[:, :, k])
                labels.append(pid)
        return np.array(images, dtype=np.float32), np.array(labels)

    for xk, yk in [("X", "y"), ("data", "labels")]:       # fallback layouts
        if xk in mat and yk in mat:
            return mat[xk].astype(np.float32), mat[yk].ravel()

    raise KeyError("Unknown structure - check the printed variable names and adjust.")


# ============================================================
# EXPLORATION - audit the raw data BEFORE changing anything
# ============================================================
def audit_dataset(images, labels):
    """Print data-quality statistics. Returns a dict of findings."""
    n, h, w = images.shape
    flat = images.reshape(n, -1)
    print("\n=== Dataset Audit (raw) ===")
    print(f"Images: {n} | size: {h}x{w} | features per image: {h*w}")
    print(f"dtype: {images.dtype} | pixel range: {images.min():.0f} - {images.max():.0f}")

    # 1. Missing / invalid values
    n_nan = int(np.isnan(flat).any(axis=1).sum())
    n_inf = int(np.isinf(flat).any(axis=1).sum())
    print(f"Images with NaN: {n_nan} | with Inf: {n_inf}")

    # 2. Constant (blank) images: zero variance means no information
    n_const = int((flat.std(axis=1) == 0).sum())
    print(f"Constant/blank images: {n_const}")

    # 3. Exact duplicate images
    _, first_idx = np.unique(flat, axis=0, return_index=True)
    n_dup = n - len(first_idx)
    print(f"Exact duplicate images: {n_dup}")

    # 4. Class balance
    counts = pd.Series(labels).value_counts().sort_index()
    print(f"\nImages per person: min={counts.min()}, max={counts.max()}, "
          f"mean={counts.mean():.1f}, imbalance ratio={counts.max()/counts.min():.2f}")
    print(counts.to_string())

    # 5. Brightness / contrast per image and outlier flags (|z| > 3)
    bright, contrast = flat.mean(axis=1), flat.std(axis=1)
    z_b = (bright - bright.mean()) / bright.std()
    z_c = (contrast - contrast.mean()) / contrast.std()
    out_b, out_c = np.where(np.abs(z_b) > 3)[0], np.where(np.abs(z_c) > 3)[0]
    print(f"\nBrightness: mean={bright.mean():.1f}, std={bright.std():.1f} | outliers (|z|>3): {len(out_b)}")
    print(f"Contrast:   mean={contrast.mean():.1f}, std={contrast.std():.1f} | outliers (|z|>3): {len(out_c)}")

    # 6. Samples-vs-features ratio (motivates dimensionality reduction)
    print(f"\nSamples/features ratio: {n}/{h*w} = {n/(h*w):.4f}  (far fewer samples than features)")

    return dict(n_nan=n_nan, n_inf=n_inf, n_const=n_const, n_dup=n_dup,
                brightness_outliers=out_b, contrast_outliers=out_c,
                bright=bright, contrast=contrast)


def plot_eda(images, labels, findings, fname="eda_overview.png"):
    """2x3 overview: mean face, pixel-std map, pixel histogram, class counts, brightness, contrast."""
    flat = images.reshape(len(images), -1)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].imshow(images.mean(axis=0), cmap="gray")
    axes[0, 0].set_title("Mean face (all images)")
    axes[0, 0].axis("off")

    im = axes[0, 1].imshow(images.std(axis=0), cmap="viridis")
    axes[0, 1].set_title("Per-pixel std (where faces vary)")
    axes[0, 1].axis("off")
    plt.colorbar(im, ax=axes[0, 1], fraction=0.046)

    axes[0, 2].hist(flat.ravel(), bins=64, color="tab:gray")
    axes[0, 2].set_title("Pixel intensity histogram")
    axes[0, 2].set_xlabel("Intensity")
    axes[0, 2].set_ylabel("Pixel count")

    counts = pd.Series(labels).value_counts().sort_index()
    axes[1, 0].bar(counts.index, counts.values, color="tab:blue")
    axes[1, 0].set_title("Images per person (class balance)")
    axes[1, 0].set_xlabel("Person ID")
    axes[1, 0].set_ylabel("Images")

    axes[1, 1].hist(findings["bright"], bins=30, color="tab:orange")
    axes[1, 1].set_title("Per-image mean brightness")
    axes[1, 1].set_xlabel("Mean intensity")

    axes[1, 2].hist(findings["contrast"], bins=30, color="tab:green")
    axes[1, 2].set_title("Per-image contrast (std of pixels)")
    axes[1, 2].set_xlabel("Std of intensity")

    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


def plot_samples(images, labels, n_people=10, per_person=5, fname="sample_faces.png"):
    """Grid of sample faces, each row labeled with its person ID."""
    fig, axes = plt.subplots(n_people, per_person, figsize=(per_person * 1.5, n_people * 1.8))
    for p in range(n_people):
        idx = np.where(labels == p)[0]
        pick = idx[np.linspace(0, len(idx) - 1, per_person).astype(int)]  # spread across poses
        for j, ax in enumerate(axes[p]):
            ax.imshow(images[pick[j]], cmap="gray")
            ax.axis("off")
        axes[p][0].set_title(f"Person {p}", fontsize=8, loc="left")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


# ============================================================
# CLEANING
# ============================================================
def clean_dataset(images, labels):
    """Drop NaN/Inf images, constant (blank) images and exact duplicates."""
    n0 = len(images)
    flat = images.reshape(n0, -1)

    keep = ~(np.isnan(flat).any(axis=1) | np.isinf(flat).any(axis=1))
    keep &= flat.std(axis=1) > 0

    # Keep only the first occurrence of each exact duplicate
    _, first_idx = np.unique(flat, axis=0, return_index=True)
    is_first = np.zeros(n0, dtype=bool)
    is_first[first_idx] = True
    keep &= is_first

    print(f"\n=== Cleaning === removed {n0 - keep.sum()} of {n0} images ({keep.sum()} remain)")
    return images[keep], labels[keep]


# ============================================================
# PER-IMAGE PREPROCESSING (no information shared between images,
# so it is safe to do BEFORE the split)
# ============================================================
def scale_pixels(images):
    """Rescale pixel intensities from [0, 255] to [0, 1]."""
    if images.max() > 1.0:
        images = images / 255.0
    print(f"\nPixel range after scaling: {images.min():.3f} - {images.max():.3f}")
    return images.astype(np.float32)


def equalize_histograms(images):
    """Histogram equalization per image: spreads intensities to reduce lighting differences."""
    from skimage import exposure
    out = np.stack([exposure.equalize_hist(img) for img in images]).astype(np.float32)
    print("Applied per-image histogram equalization.")
    return out


def downscale_images(images, factor):
    """Shrink every image by `factor` (bilinear) to cut the number of features."""
    out = np.stack([zoom(img, factor, order=1) for img in images]).astype(np.float32)
    print(f"Downscaled images: {images.shape[1:]} -> {out.shape[1:]}")
    return out


def preprocess_images(images):
    """Apply the chosen enhancement + optional downscale. Expects images already scaled to [0, 1]."""
    if PREPROCESS_METHOD != "none":
        images = apply_method(images, PREPROCESS_METHOD)
        print(f"Applied per-image method: {PREPROCESS_METHOD}")
    if DOWNSCALE != 1.0:
        images = downscale_images(images, DOWNSCALE)
    return images


# ============================================================
# IMAGE-SPECIFIC TECHNIQUES
# Pixel-intensity analysis + illumination / contrast / noise methods commonly used
# for face recognition (HE, CLAHE, gamma correction, contrast stretching, smoothing,
# Tan & Triggs chain). All work on ONE image at a time, so they are leak-free
# before the split. Inputs/outputs: (N, H, W) float32.
# ============================================================
def _entropy(img, bins=256):
    hist, _ = np.histogram(img, bins=bins, range=(0, 1))
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def intensity_stats(images):
    """Per-image pixel-intensity descriptors (expects [0, 1] images)."""
    n = len(images)
    flat = images.reshape(n, -1)
    p1, p99 = np.percentile(flat, [1, 99], axis=1)
    return pd.DataFrame({
        "mean": flat.mean(axis=1),                                   # brightness
        "std": flat.std(axis=1),                                     # contrast
        "dynamic_range": p99 - p1,                                   # usable intensity span (robust)
        "entropy": [_entropy(im) for im in images],                  # information content (bits)
        "skewness": skew(flat, axis=1),                              # >0 dark-heavy, <0 bright-heavy
        "sharpness": [laplace(im).var() for im in images],           # Laplacian variance (blur check)
        "saturated_%": ((flat <= 0.01) | (flat >= 0.99)).mean(axis=1) * 100,  # clipped pixels
    })


def plot_intensity_stats(stats, fname="intensity_stats.png"):
    cols = ["mean", "std", "dynamic_range", "entropy", "skewness", "sharpness"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(stats[c], bins=30, color="tab:purple", alpha=0.85)
        ax.set_title(f"Per-image {c}")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


def contrast_stretch(images, low=2, high=98):
    """Linearly map the [low, high] percentile of each image to [0, 1]."""
    from skimage import exposure
    out = []
    for im in images:
        lo, hi = np.percentile(im, [low, high])
        out.append(exposure.rescale_intensity(im, in_range=(lo, hi), out_range=(0, 1)))
    return np.stack(out).astype(np.float32)


def clahe(images, clip_limit=0.02):
    """Contrast-Limited Adaptive Histogram Equalization: local HE with clipped amplification."""
    from skimage import exposure
    return np.stack([exposure.equalize_adapthist(im, clip_limit=clip_limit) for im in images]).astype(np.float32)


def gamma_normalize(images):
    """Per-image gamma so each image's mean brightness moves toward the dataset mean."""
    means = images.reshape(len(images), -1).mean(axis=1)
    target = means.mean()
    out = []
    for im, m in zip(images, means):
        m = np.clip(m, 0.01, 0.99)
        out.append(np.clip(im, 1e-6, 1) ** (np.log(target) / np.log(m)))
    return np.stack(out).astype(np.float32)


def gaussian_denoise(images, sigma=1.0):
    return np.stack([gaussian_filter(im, sigma) for im in images]).astype(np.float32)


def median_denoise(images, size=3):
    return np.stack([median_filter(im, size=size) for im in images]).astype(np.float32)


def tan_triggs(images, gamma=0.2, sigma0=1.0, sigma1=2.0, alpha=0.1, tau=10.0):
    """Tan & Triggs illumination chain: gamma -> Difference-of-Gaussians -> contrast equalization."""
    out = []
    for im in images:
        x = np.clip(im, 1e-6, 1) ** gamma
        x = gaussian_filter(x, sigma0) - gaussian_filter(x, sigma1)          # DoG band-pass
        x = x / (np.mean(np.abs(x) ** alpha) ** (1 / alpha) + 1e-8)          # contrast eq. stage 1
        x = x / (np.mean(np.minimum(tau, np.abs(x)) ** alpha) ** (1 / alpha) + 1e-8)  # stage 2
        x = tau * np.tanh(x / tau)                                           # squash extremes
        out.append((x - x.min()) / (x.max() - x.min() + 1e-8))
    return np.stack(out).astype(np.float32)


def zscore_image(images):
    """Standardize each image on its own (mean 0, std 1 per image)."""
    flat = images.reshape(len(images), -1)
    m, s = flat.mean(axis=1), flat.std(axis=1) + 1e-8
    return ((images - m[:, None, None]) / s[:, None, None]).astype(np.float32)


METHODS = {
    "none": lambda x: x,
    "hist_eq": lambda x: equalize_histograms(x),
    "clahe": clahe,
    "stretch": contrast_stretch,
    "gamma": gamma_normalize,
    "gaussian": gaussian_denoise,
    "median": median_denoise,
    "tan_triggs": tan_triggs,
    "zscore_image": zscore_image,
}


def apply_method(images, name):
    return METHODS[name](images)


def plot_method_comparison(images, labels, person=0, which=0, fname="method_comparison.png"):
    """Same face under every method, with its intensity histogram underneath."""
    im = images[np.where(labels == person)[0][which]][None]
    names = list(METHODS)
    fig, axes = plt.subplots(2, len(names), figsize=(2.3 * len(names), 5))
    for j, nm in enumerate(names):
        out = apply_method(im, nm)[0]
        axes[0, j].imshow(out, cmap="gray")
        axes[0, j].set_title(nm, fontsize=9)
        axes[0, j].axis("off")
        axes[1, j].hist(out.ravel(), bins=40, color="tab:gray")
        axes[1, j].set_yticks([])
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


def compare_methods(images, labels, n_components=50):
    """
    Objective check: for each method, stratified split -> StandardScaler -> PCA(50)
    -> 1-NN, scored on the VALIDATION set only (test set is never touched).
    Same split for every method, so differences come from the preprocessing alone.
    """
    idx = np.arange(len(images))
    tr, tmp = train_test_split(idx, test_size=VAL + TEST, stratify=labels, random_state=RANDOM_STATE)
    va, _ = train_test_split(tmp, test_size=TEST / (VAL + TEST), stratify=labels[tmp], random_state=RANDOM_STATE)

    rows = []
    for nm in METHODS:
        X = apply_method(images, nm).reshape(len(images), -1)
        sc = StandardScaler().fit(X[tr])
        pca = PCA(n_components=n_components, random_state=RANDOM_STATE).fit(sc.transform(X[tr]))
        Ztr, Zva = pca.transform(sc.transform(X[tr])), pca.transform(sc.transform(X[va]))
        acc = KNeighborsClassifier(n_neighbors=1).fit(Ztr, labels[tr]).score(Zva, labels[va])
        rows.append((nm, acc * 100, pca.explained_variance_ratio_.sum() * 100))
    res = pd.DataFrame(rows, columns=["method", "val_1NN_acc_%", f"var_in_{n_components}_PCs_%"]).round(2)
    print(f"\n=== Method comparison (validation only, PCA-{n_components} + 1-NN) ===\n", res.to_string(index=False))
    res.to_csv("method_comparison.csv", index=False)
    return res


# ============================================================
# DATAFRAME
# ============================================================
def build_dataframe(images, labels):
    """One row per image: pixel columns px_0 ... px_(H*W-1) plus a 'label' column."""
    n, h, w = images.shape
    df = pd.DataFrame(images.reshape(n, h * w), columns=[f"px_{i}" for i in range(h * w)])
    df["label"] = labels
    return df, (h, w)


# ============================================================
# TASK 2 - Stratified split + normalization
# ============================================================
def stratified_split(df):
    """70/15/15 split, stratified by person so every subset has every person."""
    X, y = df.drop(columns="label"), df["label"]

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=VAL + TEST, stratify=y, random_state=RANDOM_STATE)

    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=TEST / (VAL + TEST), stratify=y_tmp, random_state=RANDOM_STATE)

    return X_train, X_val, X_test, y_train, y_val, y_test


def normalize(X_train, X_val, X_test):
    """Fit the scaler on TRAIN only, then transform val and test (no leakage)."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    n_flat = int((scaler.var_ == 0).sum())
    print(f"\nZero-variance pixels in TRAIN (scaler leaves them unscaled): {n_flat}")
    return X_train_s, X_val_s, X_test_s, scaler


def plot_distributions(y_all, y_train, y_val, y_test, fname="split_distribution.png"):
    """Bar chart of images per person in each subset + a summary table."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    for ax, (name, y, c) in zip(axes, [("Train", y_train, "tab:blue"),
                                       ("Validation", y_val, "tab:orange"),
                                       ("Test", y_test, "tab:green")]):
        counts = y.value_counts().sort_index()
        ax.bar(counts.index, counts.values, color=c)
        ax.set_title(f"{name} set - images per person (n={len(y)})")
        ax.set_xlabel("Person ID")
        ax.set_ylabel("Number of images")
        ax.set_xticks(range(len(counts)))
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()

    summary = pd.DataFrame({
        "Total": y_all.value_counts().sort_index(),
        "Train": y_train.value_counts().sort_index(),
        "Val": y_val.value_counts().sort_index(),
        "Test": y_test.value_counts().sort_index(),
    })
    for col in ["Train", "Val", "Test"]:
        summary[f"{col}_%"] = (summary[col] / summary["Total"] * 100).round(1)
    print("\nImages per person in each subset:\n", summary.to_string())
    summary.to_csv("split_summary.csv")


# ============================================================
# VERIFICATION
# ============================================================
def verify_pipeline(X_train, X_val, X_test, y_train, y_val, y_test,
                    X_train_s, X_val_s, X_test_s):
    """Sanity checks that the split and scaling behaved as intended."""
    print("\n=== Verification ===")
    # No image appears in two subsets
    tr, va, te = set(X_train.index), set(X_val.index), set(X_test.index)
    assert not (tr & va) and not (tr & te) and not (va & te), "Overlap between subsets!"
    print("  [ok] no overlap between train / val / test")

    # Every person in every subset
    n_people = y_train.nunique()
    assert y_val.nunique() == n_people and y_test.nunique() == n_people, "Missing person in a subset!"
    print(f"  [ok] all {n_people} people appear in every subset")

    # Train is standardized exactly; val/test only approximately (expected)
    print(f"  Train mean={X_train_s.mean():.3f}, std={X_train_s.std():.3f}  (should be ~0 and ~1)")
    print(f"  Val   mean={X_val_s.mean():.3f}, std={X_val_s.std():.3f}  (close, not exact - expected)")
    print(f"  Test  mean={X_test_s.mean():.3f}, std={X_test_s.std():.3f}")

    assert np.isfinite(X_train_s).all() and np.isfinite(X_val_s).all() and np.isfinite(X_test_s).all()
    print("  [ok] no NaN/Inf after scaling")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    # ---- Task 1: load, explore, audit ----
    images, labels = load_umist()
    findings = audit_dataset(images, labels)
    plot_eda(images, labels, findings)
    plot_samples(images, labels)

    # ---- Cleaning + per-image preprocessing ----
    images, labels = clean_dataset(images, labels)
    images = scale_pixels(images)

    # ---- Image-specific analysis: pixel intensity, then pick an enhancement ----
    stats = intensity_stats(images)
    print("\n=== Pixel-intensity statistics (per image) ===\n", stats.describe().round(3).to_string())
    plot_intensity_stats(stats)
    if COMPARE_METHODS:
        plot_method_comparison(images, labels)
        compare_methods(images, labels)

    images = preprocess_images(images)

    df, (H, W) = build_dataframe(images, labels)
    print(f"\nDataFrame shape: {df.shape}  ({H}x{W} = {H*W} pixel columns + 'label')")
    print(df[["px_0", "px_1", "px_2", "label"]].head())

    # ---- Task 2: stratified split, then normalization (train-fit only) ----
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(df)
    print(f"\nSplit sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")
    plot_distributions(df["label"], y_train, y_val, y_test)

    X_train_s, X_val_s, X_test_s, scaler = normalize(X_train, X_val, X_test)
    verify_pipeline(X_train, X_val, X_test, y_train, y_val, y_test,
                    X_train_s, X_val_s, X_test_s)

    # Shared file so every teammate uses the identical split in Tasks 3-5
    np.savez_compressed("umist_splits.npz",
                        X_train=X_train_s, X_val=X_val_s, X_test=X_test_s,
                        y_train=y_train.values, y_val=y_val.values, y_test=y_test.values,
                        img_h=H, img_w=W)
    print("\nSaved: umist_splits.npz, split_summary.csv, eda_overview.png, "
          "sample_faces.png, intensity_stats.png, method_comparison.png, split_distribution.png")