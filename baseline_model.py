import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from joblib import dump

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("Loading preprocessed data...")

data = np.load(
    "data/processed_data.npz",
    allow_pickle=True
)

X_train = data["X_train"]
X_val = data["X_val"]
y_train = data["y_train"]
y_val = data["y_val"]

model = DummyClassifier(
    strategy="most_frequent"
)

print("\nTraining baseline model...")

start_time = time.perf_counter()
model.fit(X_train, y_train)
training_time = time.perf_counter() - start_time

start_time = time.perf_counter()
y_pred = model.predict(X_val)
prediction_time = time.perf_counter() - start_time

accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(
    y_val, y_pred,
    average="macro",
    zero_division=0
)
recall = recall_score(
    y_val, y_pred,
    average="macro",
    zero_division=0
)
f1 = f1_score(
    y_val, y_pred,
    average="macro",
    zero_division=0
)

print("\n=== BASELINE VALIDATION RESULTS ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1-score: {f1:.4f}")
print(f"Training time: {training_time:.4f} seconds")
print(f"Prediction time: {prediction_time:.4f} seconds")

print("\nClassification Report:")
print(
    classification_report(
        y_val, y_pred,
        zero_division=0
    )
)

metrics = pd.DataFrame([{
    "Model": "Dummy Classifier",
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": f1,
    "Training Time": training_time,
    "Prediction Time": prediction_time
}])

metrics.to_csv(
    "results/baseline_metrics.csv",
    index=False
)

labels = sorted(np.unique(y_train))

cm = confusion_matrix(
    y_val, y_pred,
    labels=labels
)

fig, ax = plt.subplots(figsize=(11, 9))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
).plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    values_format="d"
)

plt.title("Dummy Classifier - Validation Confusion Matrix")
plt.tight_layout()
plt.savefig(
    "results/baseline_confusion_matrix.png",
    dpi=150
)
plt.close()

dump(model, "models/baseline_model.joblib")

print("\nBaseline model saved successfully!")
print("Metrics and confusion matrix saved in results/")