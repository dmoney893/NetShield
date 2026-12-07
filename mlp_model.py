import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
from joblib import dump

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("Loading data...")

data = np.load(
    "data/processed_data.npz",
    allow_pickle=True
)

X_train = np.nan_to_num(
    data["X_train"].astype(np.float32)
)
X_val = np.nan_to_num(
    data["X_val"].astype(np.float32)
)

encoder = LabelEncoder()
y_train = encoder.fit_transform(data["y_train"])
y_val = encoder.transform(data["y_val"])

num_classes = len(encoder.classes_)
input_size = X_train.shape[1]

train_dataset = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(y_train.astype(np.int64))
)

train_loader = DataLoader(
    train_dataset,
    batch_size=512,
    shuffle=True
)

val_tensor = torch.from_numpy(X_val)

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

model = MLP(input_size, num_classes).to(device)

counts = np.bincount(y_train)
weights = np.sqrt(
    len(y_train) / (num_classes * counts)
)** 0.25

weights = torch.tensor(
    weights,
    dtype=torch.float32,
    device=device
)

criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

history = []
best_f1 = -1
patience = 10
wait = 0

print("\nTraining MLP...")

training_start = time.perf_counter()

for epoch in range(1, 101):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    average_loss = total_loss / len(train_dataset)

    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in torch.split(val_tensor, 2048):
            outputs = model(batch.to(device))
            predictions.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )

    predictions = np.array(predictions)

    val_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    scheduler.step(val_f1)

    history.append({
        "epoch": epoch,
        "training_loss": average_loss,
        "validation_macro_f1": val_f1
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Loss: {average_loss:.4f} | "
        f"Validation Macro F1: {val_f1:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        wait = 0

        torch.save(
            model.state_dict(),
            "models/mlp_model.pth"
        )
    else:
        wait += 1

    if wait >= patience:
        print("\nEarly stopping triggered.")
        break

training_time = time.perf_counter() - training_start

model.load_state_dict(
    torch.load(
        "models/mlp_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

start = time.perf_counter()
predictions = []

with torch.no_grad():
    for batch in torch.split(val_tensor, 2048):
        outputs = model(batch.to(device))
        predictions.extend(
            outputs.argmax(dim=1).cpu().numpy()
        )

if device.type == "cuda":
    torch.cuda.synchronize()

prediction_time = time.perf_counter() - start
predictions = np.array(predictions)

accuracy = accuracy_score(y_val, predictions)
precision = precision_score(
    y_val, predictions,
    average="macro",
    zero_division=0
)
recall = recall_score(
    y_val, predictions,
    average="macro",
    zero_division=0
)
f1 = f1_score(
    y_val, predictions,
    average="macro",
    zero_division=0
)

print("\n=== MLP VALIDATION RESULTS ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1: {f1:.4f}")
print(f"Training time: {training_time:.2f} seconds")
print(f"Prediction time: {prediction_time:.2f} seconds")

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        predictions,
        target_names=encoder.classes_,
        zero_division=0
    )
)

pd.DataFrame(history).to_csv(
    "results/mlp_training_history.csv",
    index=False
)

pd.DataFrame([{
    "Model": "MLP",
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": f1,
    "Training Time": training_time,
    "Prediction Time": prediction_time
}]).to_csv(
    "results/mlp_metrics.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(11, 9))

ConfusionMatrixDisplay.from_predictions(
    y_val,
    predictions,
    display_labels=encoder.classes_,
    xticks_rotation=45,
    cmap="Blues",
    values_format="d",
    ax=ax
)

plt.title("MLP Validation Confusion Matrix")
plt.tight_layout()
plt.savefig(
    "results/mlp_confusion_matrix.png",
    dpi=150
)
plt.close()

history_df = pd.DataFrame(history)

plt.figure(figsize=(9, 5))
plt.plot(
    history_df["epoch"],
    history_df["training_loss"]
)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("MLP Training Loss")
plt.tight_layout()
plt.savefig("results/mlp_training_loss.png", dpi=150)
plt.close()

plt.figure(figsize=(9, 5))
plt.plot(
    history_df["epoch"],
    history_df["validation_macro_f1"]
)
plt.xlabel("Epoch")
plt.ylabel("Macro F1")
plt.title("MLP Validation Macro F1")
plt.tight_layout()
plt.savefig("results/mlp_validation_f1.png", dpi=150)
plt.close()

dump(encoder, "models/label_encoder.joblib")

print("\nMLP training completed successfully!")