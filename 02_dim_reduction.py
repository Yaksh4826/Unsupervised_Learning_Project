"""
PCA vs Keras Autoencoder on UMIST faces, with a principled choice of k for PCA.

Fair setup: TRAIN is split (stratified) into FIT 85% / STOP 15%. PCA is fit on FIT; the autoencoder
trains on FIT and early-stops on STOP. Every comparison metric is computed on validation only.

Choosing k for PCA (all computed on FIT, before any comparison)
  1. Explained-variance threshold : smallest k whose first k components explain >= THRESHOLD of the
                                    total variance (cumulative, default 95%).
  2. Scree-plot elbow             : point where the eigenvalue curve bends away from a straight line
                                    joining its ends (largest distance rule, no extra dependency).
  3. Eigenvalues & proportions    : table of each tested component's eigenvalue, its share of the
                                    variance and the running total, plus k at 80/90/95/99%.
  Recommended k = smallest tested size that meets the threshold (criterion 1); if none does, the
  largest tested size, with a warning. The elbow marks where the dominant structure ends, so it is
  reported as a lower bound rather than the answer.

Usage:  python pca_vs_autoencoder.py [--epochs 200] [--dims 10 20 50 70 100] [--vis-k 50]
                                     [--var-threshold 0.95]
Input:  umist_pixel_splits.npz (+ pixel_scaler.joblib, optional, for SSIM and display in [0, 1])
Output: pca_k_selection.csv/.png, pca_vs_ae_results.csv, pca_vs_ae_verdict.csv,
        pca_vs_ae_dashboard.png, pca_vs_ae_reconstructions.png
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")       # quieter TensorFlow
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

try:
    import keras
except ImportError:
    from tensorflow import keras
layers = keras.layers

SEED = 42
SPLITS_PATH, SCALER_PATH = "umist_pixel_splits.npz", "pixel_scaler.joblib"
DEFAULT_DIMS = [10, 20, 50, 70, 100]
N_BOOT, N_NEIGHBORS = 2000, 5
# A difference smaller than this counts as a tie (validation set is small, so tiny gaps are noise)
TIE_TOL = {"ssim": 0.01, "neighbourhood": 0.01, "knn1": 0.02, "silhouette": 0.02, "kmeans_nmi": 0.03}
METRIC_LABELS = {"val_r2": "Variance captured: R^2", "ssim": "Detail preserved: SSIM",
                 "neighbourhood": "Neighbourhood structure", "knn1": "Identity: 1-NN accuracy",
                 "silhouette": "Identity: silhouette", "kmeans_nmi": "Identity: K-Means NMI"}


# ============================================================ data
def load_data():
    d = np.load(SPLITS_PATH)
    X, y = d["X_train"], d["y_train"]
    fit, stop = train_test_split(np.arange(len(X)), test_size=0.15, stratify=y, random_state=SEED)
    data = dict(X_fit=X[fit], y_fit=y[fit], X_stop=X[stop], X_val=d["X_val"], y_val=d["y_val"],
                h=int(d["img_h"]), w=int(d["img_w"]))
    print(f"fit {data['X_fit'].shape} | stop {data['X_stop'].shape} | val {data['X_val'].shape}")
    scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    return data, scaler


def to_images(X, scaler, h, w):
    """Standardized rows -> images in [0, 1] (raw values if no scaler). Returns (images, data_range)."""
    if scaler is None:
        return X.reshape(-1, h, w), float(X.max() - X.min())
    return np.clip(scaler.inverse_transform(X), 0, 1).reshape(-1, h, w), 1.0


# ============================================================ PCA and choosing k
def pca_encode(pca, X, k):
    return (X - pca.mean_) @ pca.components_[:k].T


def pca_decode(pca, Z, k):
    return Z @ pca.components_[:k] + pca.mean_


def elbow_index(curve):
    """Index of the point farthest from the straight line joining the curve's first and last points."""
    x = np.linspace(0, 1, len(curve))
    y = (curve - curve.min()) / (curve.max() - curve.min())
    dist = np.abs((y[-1] - y[0]) * x - (y - y[0])) / np.hypot(y[-1] - y[0], 1.0)
    return int(np.argmax(dist))


def select_k(pca, dims, threshold):
    """Apply the three criteria to a fitted full PCA. Returns a dict of results."""
    eig, ratio = pca.explained_variance_, pca.explained_variance_ratio_
    cum = np.cumsum(ratio)
    n_comp = len(cum)
    k_at = lambda t: min(int(np.searchsorted(cum, t) + 1), n_comp)

    k_threshold = k_at(threshold)
    k_elbow = elbow_index(eig) + 1
    idx = np.array(dims) - 1
    table = pd.DataFrame({"k": dims, "eigenvalue": eig[idx],
                          "proportion_%": ratio[idx] * 100, "cumulative_%": cum[idx] * 100})
    reachable = [k for k in sorted(dims) if k >= k_threshold]
    k_rec = reachable[0] if reachable else max(dims)

    print(f"\n=== Choosing k for PCA (fit on {pca.n_samples_} images) ===")
    print(f"1. Explained variance >= {threshold*100:g}%: k = {k_threshold}")
    print(f"2. Scree elbow: k = {k_elbow}")
    print("3. Eigenvalues and proportions at the tested sizes:")
    print(table.round(3).to_string(index=False))
    print("   k needed for 80/90/95/99% of the variance: "
          + " | ".join(f"{int(t*100)}% -> {k_at(t)}" for t in (0.80, 0.90, 0.95, 0.99)))
    if reachable:
        print(f"-> Recommended k = {k_rec} (smallest tested size reaching {threshold*100:g}%; "
              f"cumulative variance {cum[k_rec-1]:.1%}).")
    else:
        print(f"-> WARNING: {threshold*100:g}% needs k = {k_threshold}, above the largest tested size. "
              f"Using k = {k_rec} ({cum[k_rec-1]:.1%} of variance). "
              f"Add {k_threshold} to --dims to test it, or lower --var-threshold.")
    if k_elbow > k_rec:
        print(f"   Note: the scree elbow (k={k_elbow}) is above the recommended k.")

    summary = pd.DataFrame([
        ("variance threshold", f">= {threshold*100:g}%", k_threshold),
        ("scree elbow", "max distance from end-to-end line", k_elbow),
        ("k at 80% / 90% / 99%", "cumulative proportion", f"{k_at(0.80)} / {k_at(0.90)} / {k_at(0.99)}"),
        ("RECOMMENDED", "smallest tested k meeting the threshold", k_rec)],
        columns=["criterion", "rule", "k"])
    summary.to_csv("pca_k_selection.csv", index=False)
    return dict(k_rec=k_rec, k_threshold=k_threshold, k_elbow=k_elbow, eig=eig, cum=cum, table=table)


def plot_k_selection(sel, dims, threshold, fname="pca_k_selection.png"):
    eig, cum = sel["eig"], sel["cum"]
    n_show = min(len(eig), max(max(dims) * 2, 60))
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))

    ax = axes[0]                                                    # scree plot
    ax.plot(range(1, n_show + 1), eig[:n_show], marker=".", color="tab:blue")
    ax.axvline(sel["k_elbow"], color="tab:red", ls="--", label=f"elbow k={sel['k_elbow']}")
    ax.set(title="Scree plot (eigenvalues)", xlabel="Component", ylabel="Eigenvalue", yscale="log")
    ax.legend()

    ax = axes[1]                                                    # cumulative variance
    ax.plot(range(1, len(cum) + 1), cum * 100, color="tab:green", lw=2)
    ax.axhline(threshold * 100, color="gray", ls=":", label=f"{threshold*100:g}% threshold")
    ax.axvline(sel["k_threshold"], color="tab:purple", ls="--", label=f"k={sel['k_threshold']} reaches it")
    ax.scatter(dims, cum[np.array(dims) - 1] * 100, color="k", zorder=3, label="tested sizes")
    ax.axvline(sel["k_rec"], color="tab:orange", lw=2, alpha=0.7, label=f"recommended k={sel['k_rec']}")
    ax.set(title="Cumulative explained variance", xlabel="Number of components", ylabel="%",
           xlim=(0, max(max(dims) * 2, sel["k_threshold"] * 1.2)))
    ax.legend(loc="lower right")

    ax = axes[2]                                                    # variance at each tested k
    bars = ax.bar([str(k) for k in dims], sel["table"]["cumulative_%"], color="tab:green", alpha=0.8)
    ax.bar_label(bars, fmt="%.1f%%")
    ax.axhline(threshold * 100, color="gray", ls=":")
    ax.set(title="Variance explained at each tested k", xlabel="k", ylabel="%", ylim=(0, 105))
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


# ============================================================ autoencoder
def build_autoencoder(dim, k):
    inp = keras.Input(shape=(dim,))
    x = layers.Dense(512, activation="relu")(inp)
    x = layers.Dense(128, activation="relu")(x)
    z = layers.Dense(k, name="latent")(x)                  # bottleneck
    x = layers.Dense(128, activation="relu")(z)
    x = layers.Dense(512, activation="relu")(x)
    out = layers.Dense(dim)(x)                             # linear: inputs are standardized
    return keras.Model(inp, out), keras.Model(inp, z)


def train_autoencoder(X_fit, X_stop, k, epochs):
    keras.utils.set_random_seed(SEED)
    ae, encoder = build_autoencoder(X_fit.shape[1], k)
    ae.compile(optimizer="adam", loss="mse")
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)
    start = time.time()
    ae.fit(X_fit, X_fit, validation_data=(X_stop, X_stop), epochs=epochs, batch_size=32,
           callbacks=[stop], verbose=0)
    return ae, encoder, time.time() - start


def run_model(model, X):
    """Direct forward pass (avoids the retracing warnings that repeated predict() calls trigger)."""
    return np.asarray(model(X, training=False))


# ============================================================ metrics
def evaluate(rec, Z_fit, Z_val, data, scaler):
    """All validation metrics for one (method, k). Returns (metrics dict, per-image MSE)."""
    X_val, y_val, y_fit = data["X_val"], data["y_val"], data["y_fit"]
    mse_per_image = ((X_val - rec) ** 2).mean(axis=1)

    orig, rng = to_images(X_val, scaler, data["h"], data["w"])
    recon, _ = to_images(rec, scaler, data["h"], data["w"])
    ssim = np.mean([structural_similarity(o, r, data_range=rng) for o, r in zip(orig, recon)])

    trust = trustworthiness(X_val, Z_val, n_neighbors=N_NEIGHBORS)
    cont = trustworthiness(Z_val, X_val, n_neighbors=N_NEIGHBORS)       # continuity = roles swapped

    kmeans = KMeans(n_clusters=len(np.unique(y_fit)), n_init=10, random_state=SEED).fit(Z_fit)
    return dict(
        val_r2=1 - np.sum((X_val - rec) ** 2) / np.sum((X_val - data["X_fit"].mean(axis=0)) ** 2),
        val_mse=mse_per_image.mean(),
        ssim=ssim,
        neighbourhood=(trust + cont) / 2,
        knn1=KNeighborsClassifier(n_neighbors=1).fit(Z_fit, y_fit).score(Z_val, y_val),
        silhouette=silhouette_score(Z_val, y_val),
        kmeans_nmi=normalized_mutual_info_score(y_val, kmeans.predict(Z_val)),
    ), mse_per_image


def paired_bootstrap(mse_pca, mse_ae, rng):
    """Mean and 95% CI of (PCA error - AE error) over validation images. Positive = AE better."""
    diff = mse_pca - mse_ae
    boots = [rng.choice(diff, size=len(diff)).mean() for _ in range(N_BOOT)]
    return diff.mean(), *np.percentile(boots, [2.5, 97.5])


# ============================================================ experiment
def run_comparison(pca, data, scaler, dims, epochs):
    X_fit, X_val = data["X_fit"], data["X_val"]
    rows, mse, recs, boot = [], {}, {}, []
    rng = np.random.default_rng(SEED)

    for k in dims:
        # PCA (already fitted once; slice the first k components)
        Z_fit, Z_val = pca_encode(pca, X_fit, k), pca_encode(pca, X_val, k)
        rec = pca_decode(pca, Z_val, k)
        m, mse[("PCA", k)] = evaluate(rec, Z_fit, Z_val, data, scaler)
        rows.append(dict(method="PCA", k=k, **m, fit_seconds=pca.fit_seconds,
                         n_params=(k + 1) * X_fit.shape[1]))             # components + mean
        recs[("PCA", k)] = rec

        # Autoencoder
        print(f"Training autoencoder, k={k} ...")
        ae, encoder, secs = train_autoencoder(X_fit, data["X_stop"], k, epochs)
        rec = run_model(ae, X_val)
        m, mse[("Autoencoder", k)] = evaluate(rec, run_model(encoder, X_fit), run_model(encoder, X_val),
                                              data, scaler)
        rows.append(dict(method="Autoencoder", k=k, **m, fit_seconds=secs, n_params=ae.count_params()))
        recs[("Autoencoder", k)] = rec

        mean, lo, hi = paired_bootstrap(mse[("PCA", k)], mse[("Autoencoder", k)], rng)
        boot.append(dict(k=k, mean_diff=mean, ci_low=lo, ci_high=hi,
                         winner="Autoencoder" if lo > 0 else "PCA" if hi < 0 else "tie"))

    results, boot = pd.DataFrame(rows), pd.DataFrame(boot)
    results.to_csv("pca_vs_ae_results.csv", index=False)
    return results, boot, recs


def build_verdict(results, boot):
    """Winner per metric and k; variance is decided by the bootstrap CI, the rest by tolerance."""
    rows = []
    for k, win in zip(boot["k"], boot["winner"]):
        sub = results[results["k"] == k].set_index("method")
        row = {"k": k, "val_r2": win}
        for col, tol in TIE_TOL.items():
            a, b = sub.loc["PCA", col], sub.loc["Autoencoder", col]
            row[col] = "tie" if abs(a - b) < tol else ("PCA" if a > b else "Autoencoder")
        rows.append(row)
    verdict = pd.DataFrame(rows).set_index("k")[list(METRIC_LABELS)]
    verdict.to_csv("pca_vs_ae_verdict.csv")
    return verdict


def print_summary(results, boot, verdict, k_rec):
    pd.set_option("display.width", 200)
    print("\n=== Validation results ===")
    print(results.drop(columns=["fit_seconds", "n_params"]).round(4).to_string(index=False))

    print("\n=== Paired bootstrap on per-image MSE (PCA - AE; positive = AE better) ===")
    print(boot.round(5).to_string(index=False))

    print("\n=== Winner per metric (tie = within tolerance / CI includes 0) ===")
    print(verdict.to_string())

    print("\n=== Tally across all k ===")
    tally = pd.DataFrame({m: verdict[m].value_counts() for m in verdict}).reindex(
        ["PCA", "Autoencoder", "tie"]).fillna(0).astype(int)
    tally["TOTAL"] = tally.sum(axis=1)
    print(tally.T.rename(index=METRIC_LABELS).to_string())

    print("\n=== Cost (mean over k) ===")
    print(results.groupby("method")[["fit_seconds", "n_params"]].mean().round(1).to_string())

    rec = results[(results["method"] == "PCA") & (results["k"] == k_rec)].iloc[0]
    print(f"\n=== PCA at the recommended k = {k_rec} ===")
    print(f"val R^2 {rec['val_r2']:.3f} | SSIM {rec['ssim']:.3f} | 1-NN {rec['knn1']:.3f} | "
          f"NMI {rec['kmeans_nmi']:.3f}")


# ============================================================ figures
def plot_dashboard(results, boot, k_rec, fname="pca_vs_ae_dashboard.png"):
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for ax, (col, title) in zip(axes.ravel(), METRIC_LABELS.items()):
        for method, sub in results.groupby("method"):
            ax.plot(sub["k"], sub[col], marker="o", label=method)
        ax.axvline(k_rec, color="gray", ls=":", label=f"recommended k={k_rec}")
        ax.set(title=title, xlabel="k (components / latent size)")
        ax.legend()
        ax.grid(alpha=0.3)

    ax = axes.ravel()[6]
    err = [boot["mean_diff"] - boot["ci_low"], boot["ci_high"] - boot["mean_diff"]]
    ax.bar(range(len(boot)), boot["mean_diff"], yerr=err, capsize=4, color="tab:gray")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(boot)), boot["k"])
    ax.set(title="Per-image MSE: PCA - AE, 95% CI\n(>0 AE better, CI touches 0 = tie)", xlabel="k")
    axes.ravel()[7].axis("off")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


def plot_reconstructions(data, scaler, recs, k, fname="pca_vs_ae_reconstructions.png"):
    _, first = np.unique(data["y_val"], return_index=True)
    picks = first[np.linspace(0, len(first) - 1, 6).astype(int)]        # six different identities
    get = lambda X: to_images(X[picks], scaler, data["h"], data["w"])[0]
    orig, pca_rec, ae_rec = get(data["X_val"]), get(recs[("PCA", k)]), get(recs[("Autoencoder", k)])
    err_p, err_a = np.abs(orig - pca_rec), np.abs(orig - ae_rec)
    vmax = max(err_p.max(), err_a.max())

    rows = [("Original", orig, "gray", 1), (f"PCA k={k}", pca_rec, "gray", 1),
            (f"Autoencoder k={k}", ae_rec, "gray", 1), ("|error| PCA", err_p, "magma", vmax),
            ("|error| Autoencoder", err_a, "magma", vmax)]
    fig, axes = plt.subplots(len(rows), len(picks), figsize=(2.2 * len(picks), 2.4 * len(rows)))
    for r, (name, imgs, cmap, top) in enumerate(rows):
        for c in range(len(picks)):
            axes[r, c].imshow(imgs[c], cmap=cmap, vmin=0, vmax=top)
            axes[r, c].axis("off")
        axes[r, 0].set_title(name, fontsize=10, loc="left")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.show()


# ============================================================ main
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--dims", type=int, nargs="+", default=DEFAULT_DIMS)
    parser.add_argument("--vis-k", type=int, default=50)
    parser.add_argument("--var-threshold", type=float, default=0.95)
    args = parser.parse_args()
    dims = sorted(args.dims)

    np.random.seed(SEED)
    data, scaler = load_data()

    # 1) Fit PCA once on FIT, then choose k with the three criteria
    start = time.time()
    pca = PCA(svd_solver="full", random_state=SEED).fit(data["X_fit"])
    pca.fit_seconds, pca.n_samples_ = time.time() - start, len(data["X_fit"])
    assert max(dims) <= len(pca.explained_variance_), "largest k exceeds the number of fitted components"
    selection = select_k(pca, dims, args.var_threshold)
    plot_k_selection(selection, dims, args.var_threshold)

    # 2) Compare PCA and the autoencoder across the tested sizes
    results, boot, recs = run_comparison(pca, data, scaler, dims, args.epochs)
    verdict = build_verdict(results, boot)
    print_summary(results, boot, verdict, selection["k_rec"])

    vis_k = min(dims, key=lambda d: abs(d - args.vis_k))               # nearest tested size
    plot_dashboard(results, boot, selection["k_rec"])
    plot_reconstructions(data, scaler, recs, vis_k)