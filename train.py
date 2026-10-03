import os
import cv2
import numpy as np
import pickle
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report

DATASET_FOLDER = "dataset"
CLASS_NAMES = ["rock", "paper", "scissors"]
IMAGE_SIZE = 64


def preprocess_image(image):
    # 1. Color image -> grayscale (3 channels become 1)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 2. Resize to 64 x 64
    small = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    # 3. Flatten: 64 x 64 grid becomes one list of 4096 numbers
    flat = small.flatten().astype(np.float32)
    # 4. Standardize THIS image: average becomes 0, spread becomes 1
    #    (the tiny 1e-8 avoids dividing by zero on a completely flat image)
    standardized = (flat - flat.mean()) / (flat.std() + 1e-8)
    return standardized


def load_dataset(split_name):
    features = []
    labels = []

    for class_index, class_name in enumerate(CLASS_NAMES):
        class_folder = os.path.join(DATASET_FOLDER, split_name, class_name)

        for file_name in os.listdir(class_folder):
            image = cv2.imread(os.path.join(class_folder, file_name))
            features.append(preprocess_image(image))
            labels.append(class_index)

    return np.array(features), np.array(labels)


print("Loading images...")
X_train, y_train = load_dataset("rps")
X_test, y_test = load_dataset("rps-test-set")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("First training image: mean =", X_train[0].mean(), " std =", X_train[0].std())

# ---- PCA ----
# Learn PCA from the TRAINING data only
pca = PCA(n_components=50)
X_train_pca = pca.fit_transform(X_train)
# Apply the SAME learned PCA to the test data (no re-learning)
X_test_pca = pca.transform(X_test)

print("X_train after PCA:", X_train_pca.shape)
print("Variance kept by 50 components:", pca.explained_variance_ratio_.sum())

# ---- KNN ----
knn = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
knn.fit(X_train_pca, y_train)
y_pred = knn.predict(X_test_pca)

# ---- Evaluation ----
accuracy = np.mean(y_pred == y_test)
print()
print("Accuracy:", accuracy)
print()
print("Confusion matrix (rows = true class, columns = predicted class):")
print("Order: rock, paper, scissors")
print(confusion_matrix(y_test, y_pred))
print()
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

# ---- Save the model so game.py can use it ----
with open("model.pkl", "wb") as file:
    pickle.dump({"pca": pca, "knn": knn}, file)

print()
print("Saved PCA + KNN to model.pkl")