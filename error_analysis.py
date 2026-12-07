import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

os.makedirs("results", exist_ok=True)

models = {
    "Dummy Classifier": {
        "predictions": "results/dummy_classifier_test_predictions.csv",
        "file": "models/baseline_model.joblib"
    },
    "Random Forest": {
        "predictions": "results/random_forest_test_predictions.csv",
        "file": "models/random_forest.joblib"
    },
    "MLP": {
        "predictions": "results/mlp_test_predictions.csv",
        "file": "models/mlp_model.pth"
    }
}

summary = []
mistake_tables = []

for name, paths in models.items():
    print(f"\n{'=' * 55}")
    print(f"ANALYZING: {name}")
    print("=" * 55)

    df = pd.read_csv(paths["predictions"])

    actual = df["Actual"]
    predicted = df["Predicted"]

    correct = (actual == predicted).sum()
    incorrect = (actual != predicted).sum()
    total = len(df)

    model_size = os.path.getsize(
        paths["file"]
    ) / (1024 * 1024)

    print(f"\nTotal predictions: {total:,}")
    print(f"Correct predictions: {correct:,}")
    print(f"Incorrect predictions: {incorrect:,}")
    print(f"Model size: {model_size:.4f} MB")

    errors = df[actual != predicted].copy()

    top_errors = (
        errors.groupby(["Actual", "Predicted"])
        .size()
        .reset_index(name="Count")
        .sort_values("Count", ascending=False)
        .head(10)
    )

    top_errors["Model"] = name
    mistake_tables.append(top_errors)

    print("\nTop 10 misclassifications:")
    print(top_errors.to_string(index=False))

    attack_df = df[df["Actual"] != "Normal"]

    attack_correct = (
        attack_df["Actual"] == attack_df["Predicted"]
    ).sum()

    attack_incorrect = len(attack_df) - attack_correct

    print("\nAttack category classification:")
    print(f"Correct attack categories: {attack_correct:,}")
    print(f"Incorrect attack categories: {attack_incorrect:,}")

    binary_actual = actual != "Normal"
    binary_predicted = predicted != "Normal"

    tp = int((binary_actual & binary_predicted).sum())
    fn = int((binary_actual & ~binary_predicted).sum())
    fp = int((~binary_actual & binary_predicted).sum())
    tn = int((~binary_actual & ~binary_predicted).sum())

    binary_recall = tp / (tp + fn) if tp + fn else 0
    binary_precision = tp / (tp + fp) if tp + fp else 0
    binary_accuracy = (tp + tn) / total if total else 0

    binary_f1 = (
        2 * binary_precision * binary_recall /
        (binary_precision + binary_recall)
        if binary_precision + binary_recall else 0
    )

    false_positive_rate = fp / (fp + tn) if fp + tn else 0
    false_negative_rate = fn / (fn + tp) if fn + tp else 0

    print("\nBinary attack detection:")
    print(f"True positives: {tp:,}")
    print(f"False negatives: {fn:,}")
    print(f"False positives: {fp:,}")
    print(f"True negatives: {tn:,}")
    print(f"Attack detection accuracy: {binary_accuracy:.4f}")
    print(f"Attack detection precision: {binary_precision:.4f}")
    print(f"Attack detection recall: {binary_recall:.4f}")
    print(f"Attack detection F1: {binary_f1:.4f}")
    print(f"False positive rate: {false_positive_rate:.4f}")
    print(f"False negative rate: {false_negative_rate:.4f}")

    summary.append({
        "Model": name,
        "Total": total,
        "Correct": correct,
        "Incorrect": incorrect,
        "Model Size MB": model_size,
        "Correct Attack Categories": attack_correct,
        "Incorrect Attack Categories": attack_incorrect,
        "True Positives": tp,
        "False Negatives": fn,
        "False Positives": fp,
        "True Negatives": tn,
        "Attack Detection Accuracy": binary_accuracy,
        "Attack Detection Precision": binary_precision,
        "Attack Detection Recall": binary_recall,
        "Attack Detection F1": binary_f1,
        "False Positive Rate": false_positive_rate,
        "False Negative Rate": false_negative_rate
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "results/error_analysis_summary.csv",
    index=False
)

all_errors = pd.concat(
    mistake_tables,
    ignore_index=True
)

all_errors.to_csv(
    "results/top_misclassifications.csv",
    index=False
)

print("\n" + "=" * 55)
print("FINAL ERROR ANALYSIS SUMMARY")
print("=" * 55)

print(summary_df.to_string(index=False))

plt.figure(figsize=(9, 5))

plt.bar(
    summary_df["Model"],
    summary_df["Model Size MB"]
)

plt.ylabel("Model Size (MB)")
plt.title("Saved Model Size Comparison")
plt.tight_layout()

plt.savefig(
    "results/model_size_comparison.png",
    dpi=150
)

plt.close()

plt.figure(figsize=(9, 5))

plt.bar(
    summary_df["Model"],
    summary_df["Attack Detection Recall"]
)

plt.ylabel("Attack Detection Recall")
plt.ylim(0, 1)
plt.title("Binary Attack Detection Recall")
plt.tight_layout()

plt.savefig(
    "results/attack_detection_recall.png",
    dpi=150
)

plt.close()

plt.figure(figsize=(9, 5))

plt.bar(
    summary_df["Model"],
    summary_df["Attack Detection Accuracy"] * 100
)

plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.title("Binary Attack Detection Accuracy")
plt.tight_layout()
plt.savefig(
    "results/binary_accuracy_comparison.png",
    dpi=150
)
plt.close()

plt.figure(figsize=(9, 5))

plt.bar(
    summary_df["Model"],
    summary_df["False Positive Rate"] * 100
)

plt.ylabel("False Positive Rate (%)")
plt.ylim(0, 100)
plt.title("False Positive Rate Comparison")
plt.tight_layout()
plt.savefig(
    "results/false_positive_rate_comparison.png",
    dpi=150
)
plt.close()

plt.figure(figsize=(9, 5))

plt.bar(
    summary_df["Model"],
    summary_df["Attack Detection F1"] * 100
)

plt.ylabel("F1 Score (%)")
plt.ylim(0, 100)
plt.title("Binary Attack Detection F1 Comparison")
plt.tight_layout()
plt.savefig(
    "results/binary_f1_comparison.png",
    dpi=150
)
plt.close()

print("\nError analysis completed successfully!")