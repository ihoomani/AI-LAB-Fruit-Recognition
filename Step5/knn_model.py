
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier


# --------------------------------
# 1. Project configuration
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "data" / "processed" / "train"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "knn_model.joblib"

IMAGE_SIZE = (32, 32)
K = 3

MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# --------------------------------
# 2. Image preprocessing
# --------------------------------

def extract_pixel_features(image_path):
    """
    Read an image, resize it, normalize pixel values,
    and flatten it into a one-dimensional vector.
    """

    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.array(image, dtype=np.float32)

    # Normalize pixel values to [0, 1]
    image_array /= 255.0

    # Flatten image into 3072 features
    feature_vector = image_array.flatten()

    return feature_vector


# --------------------------------
# 3. Load training dataset
# --------------------------------

def load_training_data(dataset_path):
    X = []
    y = []

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Training directory not found: {dataset_path}"
        )

    class_names = sorted([
        folder.name
        for folder in dataset_path.iterdir()
        if folder.is_dir()
    ])

    if len(class_names) != 4:
        raise ValueError(
            f"Expected 4 fruit classes, found {len(class_names)}: "
            f"{class_names}"
        )

    print("\nLoading training dataset...\n")

    for class_name in class_names:
        class_path = dataset_path / class_name
        image_count = 0

        for image_path in class_path.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                features = extract_pixel_features(image_path)

                X.append(features)
                y.append(class_name)

                image_count += 1

            except Exception as error:
                print(
                    f"Skipped {image_path.name}: {error}"
                )

        print(f"{class_name}: {image_count} images")

        if image_count == 0:
            raise ValueError(
                f"No valid images found in {class_name}"
            )

    if len(X) < K:
        raise ValueError(
            f"Training dataset must contain at least {K} images."
        )

    return np.array(X), np.array(y), class_names


# --------------------------------
# 4. Load training data
# --------------------------------

X_train, y_train, class_names = load_training_data(
    TRAIN_DIR
)

print("\nTraining data loaded successfully!")
print("Number of images:", len(X_train))
print("Number of features:", X_train.shape[1])
print("Classes:", class_names)


# --------------------------------
# 5. Initialize KNN classifier
# --------------------------------

knn_model = KNeighborsClassifier(
    n_neighbors=K,
    metric="euclidean",
    weights="uniform"
)


# --------------------------------
# 6. Train the KNN model
# --------------------------------

print("\nTraining KNN model...\n")

knn_model.fit(X_train, y_train)

print("KNN training completed successfully!")


# --------------------------------
# 7. Save trained model
# --------------------------------

joblib.dump(
    {
        "model": knn_model,
        "classes": class_names,
        "image_size": IMAGE_SIZE,
        "k": K
    },
    MODEL_PATH
)

print("\nModel saved successfully!")
print("Model path:", MODEL_PATH)

print("\nKNN implementation completed!")

