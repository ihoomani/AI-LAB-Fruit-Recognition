

from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# --------------------------------
# 1. Project configuration
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

TEST_DIR = BASE_DIR / "data" / "processed" / "test"
MODEL_PATH = BASE_DIR / "models" / "knn_model.joblib"

RESULTS_DIR = BASE_DIR / "docs"
RESULTS_PATH = RESULTS_DIR / "knn_evaluation.txt"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# --------------------------------
# 2. Image preprocessing
# --------------------------------

def extract_pixel_features(image_path, image_size):
    image = Image.open(image_path).convert("RGB")

    image = image.resize(
        image_size,
        Image.Resampling.BILINEAR
    )

    image_array = np.array(image, dtype=np.float32)
    image_array /= 255.0

    return image_array.flatten()


# --------------------------------
# 3. Load test dataset
# --------------------------------

def load_test_data(dataset_path, image_size, expected_classes):
    X_test = []
    y_test = []

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Test directory not found: {dataset_path}"
        )

    print("\nLoading test dataset...\n")

    for class_name in expected_classes:
        class_path = dataset_path / class_name

        if not class_path.exists():
            raise FileNotFoundError(
                f"Class directory not found: {class_path}"
            )

        image_count = 0

        for image_path in class_path.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                features = extract_pixel_features(
                    image_path,
                    image_size
                )

                X_test.append(features)
                y_test.append(class_name)

                image_count += 1

            except Exception as error:
                print(f"Skipped {image_path.name}: {error}")

        print(f"{class_name}: {image_count} images")

        if image_count == 0:
            raise ValueError(
                f"No valid images found in {class_name}"
            )

    return np.array(X_test), np.array(y_test)


# --------------------------------
# 4. Load saved KNN model
# --------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

saved_data = joblib.load(MODEL_PATH)

knn_model = saved_data["model"]
class_names = saved_data["classes"]
image_size = saved_data["image_size"]

print("KNN model loaded successfully!")


# --------------------------------
# 5. Load test images
# --------------------------------

X_test, y_test = load_test_data(
    TEST_DIR,
    image_size,
    class_names
)

print("\nTest data loaded successfully!")
print("Number of test images:", len(X_test))


# --------------------------------
# 6. Predict test labels
# --------------------------------

print("\nEvaluating KNN model...\n")

y_pred = knn_model.predict(X_test)


# --------------------------------
# 7. Calculate evaluation metrics
# --------------------------------

accuracy = accuracy_score(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    labels=class_names,
    target_names=class_names,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=class_names
)


# --------------------------------
# 8. Display evaluation results
# --------------------------------

print("=" * 50)
print("KNN MODEL EVALUATION")
print("=" * 50)

print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\nClassification Report:")
print(report)

print("Confusion Matrix:")
print(matrix)


# --------------------------------
# 9. Save evaluation results
# --------------------------------

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with open(RESULTS_PATH, "w", encoding="utf-8") as file:

    file.write("KNN MODEL EVALUATION\n")
    file.write("=" * 50 + "\n\n")

    file.write(
        f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n\n"
    )

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(matrix))

    file.write("\n\nClass order:\n")
    file.write(", ".join(class_names))

print("\nEvaluation results saved successfully!")
print("Results path:", RESULTS_PATH)
