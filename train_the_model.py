import pickle
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib
# Load features
with open("data/features.pkl", "rb") as f:
    X = pickle.load(f)

# Load labels
with open("data/labels.pkl", "rb") as f:
    y = pickle.load(f)

print("Features shape:", X.shape)
print("Labels shape:", y.shape)

# Safety check
#assert len(X) == len(y), "Feature-label mismatch!"

# Normalize (VERY important)
X = X / 255.0

# Train KNN
knn = KNeighborsClassifier(
    n_neighbors=5,
    metric="euclidean",
    weights="distance"
)

knn.fit(X, y)

print("✅ KNN trained successfully")
joblib.dump(knn, "data/knn_model.pkl")
print("💾 Model saved")
