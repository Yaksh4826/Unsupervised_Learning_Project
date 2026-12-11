"""Apply the chosen PCA (k = 100) to the UMIST splits. Fit on the FULL training set only."""

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

K = 100
SEED = 42

# 1. Load the standardized splits
d = np.load("umist_pixel_splits.npz")
X_train, X_val, X_test = d["X_train"], d["X_val"], d["X_test"]
y_train, y_val, y_test = d["y_train"], d["y_val"], d["y_test"]

# 2. Fit PCA on TRAIN only, then transform all three subsets with the same fitted model
pca = PCA(n_components=K, random_state=SEED).fit(X_train)
Z_train, Z_val, Z_test = pca.transform(X_train), pca.transform(X_val), pca.transform(X_test)

# 3. Sanity checks
def r2(X, Z):
    return 1 - np.sum((X - pca.inverse_transform(Z)) ** 2) / np.sum((X - pca.mean_) ** 2)

print(f"Shapes: train {Z_train.shape}, val {Z_val.shape}, test {Z_test.shape} "
      f"(from {X_train.shape[1]} pixels)")
print(f"Explained variance (train): {pca.explained_variance_ratio_.sum():.2%}")
print(f"Reconstruction R^2: val {r2(X_val, Z_val):.3f} | test {r2(X_test, Z_test):.3f}")
print(f"1-NN accuracy on reduced features (val): "
      f"{KNeighborsClassifier(n_neighbors=1).fit(Z_train, y_train).score(Z_val, y_val):.3f}")

# 4. Save for clustering (Task 4) and the neural network (Task 5)
np.savez_compressed("umist_pca_splits.npz",
                    X_train=Z_train, X_val=Z_val, X_test=Z_test,
                    y_train=y_train, y_val=y_val, y_test=y_test,
                    idx_train=d["idx_train"], idx_val=d["idx_val"], idx_test=d["idx_test"],
                    n_components=K, img_h=d["img_h"], img_w=d["img_w"])
joblib.dump(pca, "pca_k100.joblib")
print("Saved: umist_pca_splits.npz, pca_k100.joblib")