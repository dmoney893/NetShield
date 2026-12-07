import os
import time
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split
from joblib import dump

import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("Loading processed data...")

data = np.load("data/processed_data.npz", allow_pickle=True)

X_train = data["X_train"]
X_val = data["X_val"]
y_train = data["y_train"]
y_val = data["y_val"]

X_tune = X_train
y_tune = y_train

configurations = [
    {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 1, "class_weight": "balanced_subsample"},
    {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 1, "class_weight": None},
    {"n_estimators": 200, "max_depth": 30, "min_samples_leaf": 1, "class_weight": None},
    {"n_estimators": 200, "max_depth": 30, "min_samples_leaf": 1, "class_weight": "balanced"},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "class_weight": None},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1, "class_weight": "balanced_subsample"},
    {"n_estimators": 300, "max_depth": 40, "min_samples_leaf": 2, "class_weight": None},
    {"n_estimators": 300, "max_depth": 40, "min_samples_leaf": 2, "class_weight": "balanced"},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 5, "class_weight": None},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 5, "class_weight": "balanced"}
]

results = []

print("\nStarting hyperparameter tuning...")

for config in configurations:
    print(f"\nTesting: {config}")

    model = RandomForestClassifier(
        **config,
        random_state=42,
        n_jobs=-1
    )

    start = time.perf_counter()
    model.fit(X_tune, y_tune)
    train_time = time.perf_counter() - start

    predictions = model.predict(X_val)

    score = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        **config,
        "config_index": len(results),
        "accuracy": accuracy_score(y_val, predictions),
        "macro_precision": precision_score(y_val, predictions, average="macro", zero_division=0),
        "macro_recall": recall_score(y_val, predictions, average="macro", zero_division=0),
        "macro_f1": score,
        "training_time": train_time
    })

    print(f"Macro F1: {score:.4f}")
    print(f"Training time: {train_time:.2f} seconds")

results_df = pd.DataFrame(results)
results_df.to_csv(
    "results/random_forest_tuning.csv",
    index=False
)

best = results_df.sort_values(
    "macro_f1",
    ascending=False
).iloc[0]

print("\nBest hyperparameters:")
print(best)

best_config = configurations[int(best["config_index"])]

model = RandomForestClassifier(
    **best_config,
    random_state=42,
    n_jobs=-1
)

print("\nTraining final Random Forest...")

start = time.perf_counter()
model.fit(X_train, y_train)
training_time = time.perf_counter() - start

start = time.perf_counter()
y_pred = model.predict(X_val)
prediction_time = time.perf_counter() - start

accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(
    y_val, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_val, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_val, y_pred, average="macro", zero_division=0
)

print("\n=== RANDOM FOREST VALIDATION RESULTS ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1: {f1:.4f}")
print(f"Training time: {training_time:.2f} seconds")
print(f"Prediction time: {prediction_time:.2f} seconds")

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

metrics = pd.DataFrame([{
    "Model": "Random Forest",
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": f1,
    "Training Time": training_time,
    "Prediction Time": prediction_time
}])

metrics.to_csv(
    "results/random_forest_metrics.csv",
    index=False
)

ConfusionMatrixDisplay.from_predictions(
    y_val,
    y_pred,
    xticks_rotation=45,
    cmap="Blues",
    values_format="d"
)

plt.title("Random Forest Validation Confusion Matrix")
plt.tight_layout()
plt.savefig(
    "results/random_forest_confusion_matrix.png",
    dpi=150
)
plt.close()

dump(model, "models/random_forest.joblib")

print("\nRandom Forest completed successfully!")