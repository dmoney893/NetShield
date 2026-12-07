import os
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from joblib import load
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

data = np.load("data/processed_data.npz", allow_pickle=True)

X_test = data["X_test"]
y_test = data["y_test"]

encoder = load("models/label_encoder.joblib")
classes = encoder.classes_

class MLP(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)

baseline = load("models/baseline_model.joblib")
forest = load("models/random_forest.joblib")

device = torch.device("cpu")

mlp = MLP(X_test.shape[1], len(classes))
mlp.load_state_dict(
    torch.load(
        "models/mlp_model.pth",
        map_location=device,
        weights_only=True
    )
)
mlp.eval()

def predict_mlp(X):
    tensor = torch.from_numpy(
        np.nan_to_num(X.astype(np.float32))
    )
    predictions = []

    with torch.no_grad():
        for batch in torch.split(tensor, 2048):
            output = mlp(batch)
            predictions.extend(
                output.argmax(dim=1).numpy()
            )

    return encoder.inverse_transform(
        np.array(predictions)
    )

models = {
    "Dummy Classifier": lambda: baseline.predict(X_test),
    "Random Forest": lambda: forest.predict(X_test),
    "MLP": lambda: predict_mlp(X_test)
}

results = []

for name, predict in models.items():
    print(f"\nEvaluating {name}...")

    start = time.perf_counter()
    predictions = predict()
    prediction_time = time.perf_counter() - start

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )
    recall = recall_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )
    f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1,
        "Prediction Time": prediction_time
    })

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print(f"Prediction time: {prediction_time:.4f}s")

    print(
        classification_report(
            y_test,
            predictions,
            labels=classes,
            zero_division=0
        )
    )

    safe_name = name.lower().replace(" ", "_")

    pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions
    }).to_csv(
        f"results/{safe_name}_test_predictions.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(11, 9))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=classes,
        xticks_rotation=45,
        cmap="Blues",
        values_format="d",
        ax=ax
    )

    plt.title(f"{name} Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        f"results/{safe_name}_test_confusion_matrix.png",
        dpi=150
    )
    plt.close()

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/final_comparison.csv",
    index=False
)

print("\n=== FINAL TEST COMPARISON ===")
print(results_df.to_string(index=False))

print("\nFinal evaluation completed!")