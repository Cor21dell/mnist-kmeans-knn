"""
Digit Recognition with K-Means and k-NN (MNIST Dataset)
Translated from MATLAB by Cordell Eddings Jr. (2025)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from collections import Counter

# ==========================================================
# 1. Load and normalize data
# ==========================================================

# Load CSVs (ensure they’re stored in ../data/)
train = np.loadtxt("data/mnist_train_1500.csv", delimiter=",")
test  = np.loadtxt("data/mnist_test_200_woutliers.csv", delimiter=",")

# Split features/labels and normalize
train_labels = train[:, 784]
train_data   = train[:, :784] / 255.0
test_labels  = test[:, 784]
test_data    = test[:, :784] / 255.0

# ==========================================================
# 2. Helper functions
# ==========================================================

def initialize_centroids(X, k):
    """Randomly select k points from X as initial centroids."""
    idx = np.random.permutation(X.shape[0])[:k]
    return X[idx]

def assign_vector_to_centroid(x, centroids):
    """Return (index, distance) of closest centroid."""
    distances = np.sum((centroids - x) ** 2, axis=1)
    idx = np.argmin(distances)
    return idx, distances[idx]

def update_centroids(X, assignments, k):
    """Compute new centroids as mean of assigned points."""
    new_centroids = np.zeros((k, X.shape[1]))
    for i in range(k):
        cluster_points = X[assignments == i]
        if len(cluster_points) > 0:
            new_centroids[i] = np.mean(cluster_points, axis=0)
        else:
            # Reinitialize empty cluster
            new_centroids[i] = X[np.random.randint(0, X.shape[0])]
    return new_centroids

# ==========================================================
# 3. Run K-Means clustering
# ==========================================================

k = 35
max_iter = 200
centroids = initialize_centroids(train_data, k)
cost_history = []

for _ in range(max_iter):
    assignments = np.zeros(train_data.shape[0], dtype=int)
    cost = 0
    for i, x in enumerate(train_data):
        idx, dist = assign_vector_to_centroid(x, centroids)
        assignments[i] = idx
        cost += dist
    cost_history.append(cost)
    centroids = update_centroids(train_data, assignments, k)

# ==========================================================
# 4. Plot cost vs. iteration
# ==========================================================
plt.figure()
plt.plot(range(1, max_iter + 1), cost_history, linewidth=2)
plt.title("K-Means Cost vs Iterations")
plt.xlabel("Iteration")
plt.ylabel("Cost (Sum of Squared Distances)")
plt.grid(True)
plt.show()

# ==========================================================
# 5. Label centroids by majority vote
# ==========================================================
centroid_labels = np.zeros(k, dtype=int)
for i in range(k):
    cluster_labels = train_labels[assignments == i]
    if len(cluster_labels) > 0:
        centroid_labels[i] = Counter(cluster_labels).most_common(1)[0][0]
    else:
        centroid_labels[i] = -1

print("Centroid labels assigned.\n")

# ==========================================================
# 6. Visualize centroids
# ==========================================================
plotsize = int(np.ceil(np.sqrt(k)))
plt.figure(figsize=(10, 10))
for i in range(k):
    plt.subplot(plotsize, plotsize, i + 1)
    plt.imshow(centroids[i].reshape(28, 28), cmap="gray")
    plt.axis("off")
    plt.title(str(int(centroid_labels[i])))
plt.suptitle("Centroid Visualizations", fontsize=14)
plt.show()

# ==========================================================
# 7. Evaluate on test set (centroid-based classifier)
# ==========================================================
predictions = np.zeros(len(test_data))
distances   = np.zeros(len(test_data))

for i, x in enumerate(test_data):
    idx, dist = assign_vector_to_centroid(x, centroids)
    predictions[i] = centroid_labels[idx]
    distances[i] = dist

# Outlier detection (95th percentile)
threshold = np.percentile(distances, 95)
outliers  = (distances > threshold).astype(int)
plt.figure()
x = np.arange(len(outliers))
markerline, stemlines, baseline = plt.stem(x, outliers)
plt.title("Outlier Detection (1 = Outlier)")
plt.xlabel("Test Image Index")
plt.ylabel("Outlier Flag")
plt.show()

centroid_accuracy = accuracy_score(test_labels, predictions) * 100
print(f"K-Means (Unsupervised) Accuracy: {centroid_accuracy:.2f}%")

# ==========================================================
# 8. k-NN baseline (supervised)
# ==========================================================
print("\n--- Running k-NN Classifier ---")
knn = KNeighborsClassifier(n_neighbors=6)
knn.fit(train_data, train_labels)
knn_preds = knn.predict(test_data)
knn_acc   = accuracy_score(test_labels, knn_preds) * 100
print(f"k-NN Accuracy: {knn_acc:.2f}%")

# ==========================================================
# 9. Compare & plot
# ==========================================================
print("\n===== SUMMARY =====")
print(f"K-Means Accuracy: {centroid_accuracy:.2f}%")
print(f"k-NN Accuracy:   {knn_acc:.2f}%")

plt.figure()
plt.plot(test_labels, "o", label="True Labels", markersize=5)
plt.plot(predictions, "x", label="K-Means Predictions", markersize=5)
plt.legend(loc="best")
plt.title("Prediction vs Correct Label (K-Means)")
plt.xlabel("Test Index")
plt.ylabel("Digit Label")
plt.show()
