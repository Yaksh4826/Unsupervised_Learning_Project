
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA


import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score
)
# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "umist_pixel_splits.npz"

N_COMPONENTS = 120

RANDOM_STATE = 42


# ============================================================
# 1. LOAD SAVED DATA SPLITS
# ============================================================

def load_data():

    data = np.load(DATA_PATH)

    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]

    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    print("\n========== LOADED DATA ==========")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    return X_train, X_val, X_test, y_train, y_val, y_test


# ============================================================
# 2. APPLY PCA
# FIT ON TRAINING DATA ONLY
# ============================================================

def apply_pca(X_train, X_val, X_test):

    print("\n========== PCA DIMENSIONALITY REDUCTION ==========")

    pca = PCA(
        n_components=N_COMPONENTS,
        svd_solver="full",
        random_state=RANDOM_STATE,
        whiten=False

    )

    # Fit using training data only
    X_train_pca = pca.fit_transform(X_train)

    # Transform validation and test data
    X_val_pca = pca.transform(X_val)
    X_test_pca = pca.transform(X_test)

    captured_variance = np.sum(
        pca.explained_variance_ratio_
    )

    print("\nOriginal Features:", X_train.shape[1])
    print("Reduced Features:", N_COMPONENTS)

    print(
        "Captured Variance:",
        round(float(captured_variance * 100), 2), "%"
    )

    print("\nReduced Dataset Shapes:")
    print("Training:", X_train_pca.shape)
    print("Validation:", X_val_pca.shape)
    print("Testing:", X_test_pca.shape)

    return pca, X_train_pca, X_val_pca, X_test_pca


# ============================================================
# 3. PLOT EXPLAINED VARIANCE
# ============================================================

def plot_explained_variance(pca):

    cumulative_variance = np.cumsum(
        pca.explained_variance_ratio_
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, N_COMPONENTS + 1),
        cumulative_variance * 100
    )

    plt.axhline(
        y=cumulative_variance[-1] * 100,
        linestyle="--",
        label=f"180 Components: {cumulative_variance[-1] * 100:.2f}%"
    )

    plt.title("PCA Cumulative Explained Variance")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance (%)")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# ============================================================
# 4. K-MEANS CLUSTERING
# ============================================================

def run_kmeans(X_train, y_train):

    print("\n========== K-MEANS CLUSTERING ==========")

    k_values = [
    2, 4, 6, 8, 10, 12, 14, 16, 18,
    20, 22, 24, 26, 28, 30, 32, 35,
    38, 40, 43, 46, 50, 55, 60, 70, 80
]

    results = []
    models = {}

    for k in k_values:

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20
        )

        cluster_labels = model.fit_predict(X_train)

        inertia = model.inertia_

        silhouette = silhouette_score(
            X_train,
            cluster_labels
        )

        ari = adjusted_rand_score(
            y_train,
            cluster_labels
        )

        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette": silhouette,
            "ari": ari
        })

        models[k] = model

        print(
            f"K={k:2d} | "
            f"Inertia={inertia:.2f} | "
            f"Silhouette={silhouette:.4f} | "
            f"ARI={ari:.4f}"
        )

    results_df = pd.DataFrame(results)

    # Select K using silhouette score
    best_k = int(
        results_df.loc[
            results_df["silhouette"].idxmax(), "k"
        ]
    )

    best_model = models[best_k]

    print("\nBest K-Means Configuration:")
    print("K:", best_k)

    print(
        "Silhouette Score:",
        round(results_df["silhouette"].max(), 4)
    )

    print(
        "ARI:",
        round(
            results_df.loc[
                results_df["k"] == best_k, "ari"
            ].iloc[0],
            4
        )
    )

    # Elbow and Silhouette plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(
        results_df["k"],
        results_df["inertia"],
        marker="o"
    )

    axes[0].set_title("K-Means Elbow Method")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        results_df["k"],
        results_df["silhouette"],
        marker="o"
    )

    axes[1].set_title("K-Means Silhouette Scores")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    return best_model, results_df



# ============================================================
# 5. HIERARCHICAL CLUSTERING
# ============================================================

def run_hierarchical(X_train, y_train):

    print("\n========== HIERARCHICAL CLUSTERING ==========")

    k_values = [10, 15, 18, 20, 22, 25, 28, 30, 35, 40]

    linkage_methods = [
        "ward",
        "complete",
        "average"
    ]

    results = []
    models = {}

    for linkage in linkage_methods:

        print(f"\nLinkage Method: {linkage.upper()}")

        for k in k_values:

            model = AgglomerativeClustering(
                n_clusters=k,
                linkage=linkage,
                metric="euclidean"
            )

            cluster_labels = model.fit_predict(X_train)

            silhouette = silhouette_score(
                X_train,
                cluster_labels
            )

            ari = adjusted_rand_score(
                y_train,
                cluster_labels
            )

            results.append({
                "linkage": linkage,
                "k": k,
                "silhouette": silhouette,
                "ari": ari
            })

            models[(linkage, k)] = model

            print(
                f"K={k:2d} | "
                f"Silhouette={silhouette:.4f} | "
                f"ARI={ari:.4f}"
            )

    results_df = pd.DataFrame(results)

    # Select configuration using silhouette score
    best_index = results_df["silhouette"].idxmax()

    best_linkage = results_df.loc[
        best_index, "linkage"
    ]

    best_k = int(
        results_df.loc[best_index, "k"]
    )

    best_model = models[(best_linkage, best_k)]

    print("\nBest Hierarchical Configuration:")
    print("Linkage:", best_linkage)
    print("K:", best_k)

    print(
        "Silhouette Score:",
        round(results_df.loc[best_index, "silhouette"], 4)
    )

    print(
        "ARI:",
        round(results_df.loc[best_index, "ari"], 4)
    )

    # Compare linkage methods
    plt.figure(figsize=(10, 5))

    for linkage in linkage_methods:

        subset = results_df[
            results_df["linkage"] == linkage
        ]

        plt.plot(
            subset["k"],
            subset["silhouette"],
            marker="o",
            label=linkage.capitalize()
        )

    plt.title("Hierarchical Clustering - Linkage Comparison")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()

    return best_model, results_df



# ============================================================
# 6. CLUSTER PURITY AND COMPOSITION
# ============================================================

def analyze_clusters(cluster_labels, y_true, method_name):

    print(f"\n========== {method_name.upper()} CLUSTER ANALYSIS ==========")

    cluster_data = pd.DataFrame({
        "cluster": cluster_labels,
        "person": y_true
    })

    composition = pd.crosstab(
        cluster_data["cluster"],
        cluster_data["person"]
    )

    cluster_sizes = composition.sum(axis=1)

    dominant_counts = composition.max(axis=1)

    purity = dominant_counts / cluster_sizes

    overall_purity = dominant_counts.sum() / len(y_true)

    print("\nCluster Composition:")
    print(composition)

    print("\nCluster Purity:")

    for cluster in composition.index:

        top_people = composition.loc[cluster].nlargest(3)

        print(f"\nCluster {cluster}")
        print("Size:", cluster_sizes[cluster])
        print("Purity:", round(purity[cluster] * 100, 2), "%")

        print(
            "Dominant Individuals:",
            top_people[top_people > 0].to_dict()
        )

    print(
        "\nOverall Weighted Purity:",
        round(overall_purity * 100, 2), "%"
    )

    return composition, overall_purity



# ============================================================
# 7. 2D CLUSTER VISUALIZATION
# ============================================================

def visualize_clusters(
    X_train_pca,
    y_train,
    kmeans_labels,
    hierarchical_labels,
    pca
):

    print("\n========== 2D CLUSTER VISUALIZATION ==========")

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    cluster_results = [
        (kmeans_labels, "K-Means Clustering"),
        (hierarchical_labels, "Hierarchical Clustering")
    ]

    for ax, (labels, title) in zip(axes, cluster_results):

        scatter = ax.scatter(
            X_train_pca[:, 0],
            X_train_pca[:, 1],
            c=labels,
            cmap="tab20",
            s=35,
            alpha=0.8
        )

        ax.set_title(title)
        ax.set_xlabel(
            f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}%)"
        )

        ax.set_ylabel(
            f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}%)"
        )

        ax.grid(alpha=0.2)

    plt.suptitle("Clustering Results in 2D PCA Space")
    plt.tight_layout()
    plt.show()

# ============================================================
# 8. FINAL CLUSTERING COMPARISON
# ============================================================

def compare_clustering_results(
    kmeans_results,
    hierarchical_results
):

    print("\n========== FINAL CLUSTERING COMPARISON ==========")

    # Best configurations based on silhouette score
    kmeans_best = kmeans_results.loc[
        kmeans_results["silhouette"].idxmax()
    ]

    hierarchical_best = hierarchical_results.loc[
        hierarchical_results["silhouette"].idxmax()
    ]

    comparison = pd.DataFrame([

        {
            "method": "K-Means",
            "k": int(kmeans_best["k"]),
            "linkage": "N/A",
            "silhouette": kmeans_best["silhouette"],
            "ari": kmeans_best["ari"]
        },

        {
            "method": "Hierarchical",
            "k": int(hierarchical_best["k"]),
            "linkage": hierarchical_best["linkage"],
            "silhouette": hierarchical_best["silhouette"],
            "ari": hierarchical_best["ari"]
        }

    ])

    print(comparison.round(4).to_string(index=False))

    print("\nBest K-Means ARI Configuration:")

    best_kmeans_ari = kmeans_results.loc[
        kmeans_results["ari"].idxmax()
    ]

    print(best_kmeans_ari.to_string())

    print("\nBest Hierarchical ARI Configuration:")

    best_hierarchical_ari = hierarchical_results.loc[
        hierarchical_results["ari"].idxmax()
    ]

    print(best_hierarchical_ari.to_string())

    return comparison


# ============================================================
# 9. MAIN CLUSTERING PIPELINE
# ============================================================

if __name__ == "__main__":

    # Load saved data
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    # Apply PCA
    pca, X_train_pca, X_val_pca, X_test_pca = apply_pca(
        X_train,
        X_val,
        X_test
    )

    # Display explained variance
    plot_explained_variance(pca)

    # Run K-Means
    best_kmeans, kmeans_results = run_kmeans(
        X_train_pca,
        y_train
    )

    # Run Hierarchical Clustering
    best_hierarchical, hierarchical_results = run_hierarchical(
        X_train_pca,
        y_train
    )

    # Get cluster labels
    kmeans_labels = best_kmeans.labels_

    hierarchical_labels = best_hierarchical.labels_

    # Analyze cluster composition and purity
    analyze_clusters(
        kmeans_labels,
        y_train,
        "K-Means"
    )

    analyze_clusters(
        hierarchical_labels,
        y_train,
        "Hierarchical"
    )

    # Visualize both clustering methods
    visualize_clusters(
        X_train_pca,
        y_train,
        kmeans_labels,
        hierarchical_labels,
        pca
    )

    # Compare both methods
    comparison = compare_clustering_results(
        kmeans_results,
        hierarchical_results
    )

    print("\nClustering experiments completed successfully!")

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from sklearn.cluster import AgglomerativeClustering
    from scipy.cluster.hierarchy import dendrogram, linkage


    # 1. Generate hierarchical linkage matrix using training data
    print("\n========== HIERARCHICAL LINKAGE ==========")

    linked = linkage(
    X_train_pca,
    method="ward",
    metric="euclidean"
)


# 2. Plot dendrogram
    plt.figure(figsize=(14, 7))

    dendrogram(
    linked,
    truncate_mode="lastp",
    p=40,
    show_leaf_counts=True
)

    plt.title("UMIST Hierarchical Clustering Dendrogram")
    plt.xlabel("Cluster Groups")
    plt.ylabel("Ward Linkage Distance")
    plt.tight_layout()
    plt.show()


# 3. Apply selected hierarchical configuration
    print("\n========== FINAL HIERARCHICAL CLUSTERING ==========")

    hc_model = AgglomerativeClustering(
    n_clusters=40,
    linkage="ward",
    metric="euclidean"
)

    train_labels = hc_model.fit_predict(X_train_pca)

    print("Number of clusters:", len(np.unique(train_labels)))
    print("Training samples:", len(train_labels))


# 4. Inspect cluster distribution
    cluster_distribution = pd.Series(
    train_labels
).value_counts().sort_index()

    print("\nCluster Distribution:")
    print(cluster_distribution)


# 5. Create training dataframe
    feature_columns = [
    f"PC_{i + 1}" for i in range(X_train_pca.shape[1])
]

    train_df = pd.DataFrame(
    X_train_pca,
    columns=feature_columns
)

    train_df["cluster_label"] = train_labels


# 6. Save clustered training dataset
    os.makedirs("data", exist_ok=True)

    output_path = os.path.join(
    "data",
    "umist_hierarchical_clustered_train.csv"
)

    train_df.to_csv(output_path, index=False)

    print("\n========== DATASET EXPORTED ==========")
    print("File:", output_path)
    print("Shape:", train_df.shape)

    print("\nDataset Preview:")
    print(train_df.head())



import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ------------------------------
# 1. Prepare data
# ------------------------------

X_train = X_train_pca.astype("float32")
X_val = X_val_pca.astype("float32")
X_test = X_test_pca.astype("float32")

encoder = LabelEncoder()
y_train_encoded = encoder.fit_transform(y_train)
y_val_encoded = encoder.transform(y_val)
y_test_encoded = encoder.transform(y_test)

num_classes = len(encoder.classes_)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("Number of individuals:", num_classes)

# ------------------------------
# 2. Build ANN model
# ------------------------------

model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------------
# 3. Train model
# ------------------------------

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train_encoded,
    validation_data=(X_val, y_val_encoded),
    epochs=150,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# ------------------------------
# 4. Evaluate test data
# ------------------------------

predictions = model.predict(X_test)
y_pred_encoded = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_test_encoded, y_pred_encoded)

print(f"\nTest Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(
    y_test_encoded,
    y_pred_encoded,
    labels=np.arange(num_classes),
    target_names=[str(label) for label in encoder.classes_],
    zero_division=0
))

# ------------------------------
# 5. Training curves
# ------------------------------

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# ------------------------------
# 6. Confusion matrix
# ------------------------------

cm = confusion_matrix(
    y_test_encoded,
    y_pred_encoded,
    labels=np.arange(num_classes)
)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)
plt.title("Confusion Matrix - ANN")
plt.xlabel("Predicted Identity")
plt.ylabel("Actual Identity")
plt.tight_layout()
plt.show()

# ------------------------------
# 7. Display predictions
# ------------------------------

correct = np.where(y_test_encoded == y_pred_encoded)[0]
incorrect = np.where(y_test_encoded != y_pred_encoded)[0]

selected = np.concatenate([
    correct[:4],
    incorrect[:4]
])

if len(selected) > 0:
    plt.figure(figsize=(12, 5))

    for i, idx in enumerate(selected):
        plt.subplot(2, 4, i + 1)

        actual = encoder.classes_[y_test_encoded[idx]]
        predicted = encoder.classes_[y_pred_encoded[idx]]

        plt.bar(
            np.arange(num_classes),
            predictions[idx]
        )
        plt.title(f"Actual: {actual}\nPredicted: {predicted}")
        plt.xlabel("Identity")
        plt.ylabel("Probability")

    plt.tight_layout()
    plt.show()

# ------------------------------
# 8. Save model
# ------------------------------

  
  
  
model.save("mode.keras")