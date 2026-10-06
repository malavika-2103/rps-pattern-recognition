import os
import pickle
import cv2
import numpy as np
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


def train_model(X, y):
    # PCA learns from the training data, then KNN is trained on the PCA output
    pca = PCA(n_components=50)
    X_pca = pca.fit_transform(X)
    knn = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
    knn.fit(X_pca, y)
    return pca, knn


def accuracy_of(pca, knn, X, y):
    predictions = knn.predict(pca.transform(X))
    return np.mean(predictions == y)


print("Loading images...")
X_public_train, y_public_train = load_dataset("rps")
X_public_test, y_public_test = load_dataset("rps-test-set")
X_web_train, y_web_train = load_dataset("webcam-train")
X_web_test, y_web_test = load_dataset("webcam-test")

print("Public train:", X_public_train.shape[0], " Public test:", X_public_test.shape[0])
print("Webcam train:", X_web_train.shape[0], " Webcam test:", X_web_test.shape[0])

# Public images + my own webcam images, stacked into one training set
X_combined = np.vstack([X_public_train, X_web_train])
y_combined = np.concatenate([y_public_train, y_web_train])

setups = [
    ("Public only", X_public_train, y_public_train),
    ("Webcam only", X_web_train, y_web_train),
    ("Public + webcam", X_combined, y_combined),
]

print()
print("Setup               Public test    Webcam test")
for name, X, y in setups:
    pca, knn = train_model(X, y)
    public_acc = accuracy_of(pca, knn, X_public_test, y_public_test)
    webcam_acc = accuracy_of(pca, knn, X_web_test, y_web_test)
    print(name.ljust(18), format(public_acc, ".3f").rjust(10), format(webcam_acc, ".3f").rjust(14))

# ---- Final model: public + webcam, with the full report on the webcam test set ----
pca, knn = train_model(X_combined, y_combined)
y_pred = knn.predict(pca.transform(X_web_test))

print()
print("Final model (public + webcam), evaluated on the WEBCAM test set")
print("Confusion matrix (rows = true class, columns = predicted class):")
print("Order: rock, paper, scissors")
print(confusion_matrix(y_web_test, y_pred))
print()
print(classification_report(y_web_test, y_pred, target_names=CLASS_NAMES))

# ---- Save the model so game.py can use it ----
with open("model.pkl", "wb") as file:
    pickle.dump({"pca": pca, "knn": knn}, file)

print("Saved PCA + KNN to model.pkl")