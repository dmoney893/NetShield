"""
NetShield improvement experiments.

Run AFTER preprocess_data.py (it needs data/processed_data.npz):

    python experiments.py              # Random Forest variants + LightGBM (if installed) + longer MLP
    python experiments.py --skip-mlp   # faster: tree models only

How it stays honest:
  * Every configuration is trained on the training set and compared on the VALIDATION set.
  * Only the winning configurations (best validation macro F1, best validation accuracy)
    are scored on the TEST set, once, at the end.
  * Results go to results/experiments_validation.csv and results/experiments_test.csv.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
os.makedirs("results", exist_ok=True)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
data = np.load("data/processed_data.npz", allow_pickle=True)
X_train = np.nan_to_num(data["X_train"].astype(np.float32))
X_val = np.nan_to_num(data["X_val"].astype(np.float32))
X_test = np.nan_to_num(data["X_test"].astype(np.float32))

encoder = LabelEncoder()
y_train = encoder.fit_transform(data["y_train"])
y_val = encoder.transform(data["y_val"])
y_test = encoder.transform(data["y_test"])
CLASSES = list(encoder.classes_)
NORMAL = CLASSES.index("Normal")

# Class-weight options
balanced = compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=y_train)
SQRT_WEIGHTS = {i: float(np.sqrt(w)) for i, w in enumerate(balanced)}  # same idea as mlp_model.py


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def score(y_true, y_pred):
    is_normal = y_true == NORMAL
    flagged = y_pred != NORMAL
    attacks = ~is_normal
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        # share of real normal traffic flagged as some attack
        "False Alarm Rate": float((flagged & is_normal).sum() / is_normal.sum()),
        # share of real attacks flagged as some attack (any category)
        "Attack Recall": float((flagged & attacks).sum() / attacks.sum()),
    }


# ----------------------------------------------------------------------------
# Model builders: each returns a fitted model with .predict(X) -> int labels
# ----------------------------------------------------------------------------
def random_forest(n_estimators, max_depth, class_weight):
    def build():
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return model
    return build


def lightgbm_model(class_weight):
    def build():
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            class_weight=class_weight,
            random_state=SEED,
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        return model
    return build


def mlp_longer(max_epochs=100, patience=10):
    def build():
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        net = nn.Sequential(  # same architecture as mlp_model.py
            nn.Linear(X_train.shape[1], 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, len(CLASSES)),
        ).to(device)

        weights = torch.tensor([SQRT_WEIGHTS[i] for i in range(len(CLASSES))],
                               dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3
        )
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.int64))),
            batch_size=512, shuffle=True,
        )

        def predict(X):
            net.eval()
            out = []
            with torch.no_grad():
                for batch in torch.split(torch.from_numpy(X), 4096):
                    out.append(net(batch.to(device)).argmax(dim=1).cpu().numpy())
            return np.concatenate(out)

        best_f1, best_state, wait = -1.0, None, 0
        for epoch in range(1, max_epochs + 1):
            net.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                criterion(net(xb), yb).backward()
                optimizer.step()
            val_f1 = f1_score(y_val, predict(X_val), average="macro", zero_division=0)
            scheduler.step(val_f1)
            if val_f1 > best_f1:
                best_f1, wait = val_f1, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
            print(f"    epoch {epoch:03d}  val macro F1 {val_f1:.4f}")
            if wait >= patience:
                print(f"    early stop at epoch {epoch} (best {best_f1:.4f})")
                break
        net.load_state_dict(best_state)

        class Wrapper:
            pass
        wrapped = Wrapper()
        wrapped.predict = predict
        return wrapped
    return build


# ----------------------------------------------------------------------------
# Experiment list
# ----------------------------------------------------------------------------
def experiments(skip_mlp, only_mlp=False):
    if only_mlp:
        return {"MLP up to 100 epochs + LR schedule": mlp_longer()}
    exps = {
        # what the project currently uses (tuned best: 100 trees, depth 20, balanced_subsample)
        "RF original (depth 20, balanced)": random_forest(100, 20, "balanced_subsample"),
        "RF depth 20, sqrt weights": random_forest(100, 20, SQRT_WEIGHTS),
        "RF depth 20, no weights": random_forest(100, 20, None),
        # depth 20 was the edge of the original grid, so go deeper
        "RF depth 30, balanced": random_forest(200, 30, "balanced_subsample"),
        "RF depth 30, sqrt weights": random_forest(200, 30, SQRT_WEIGHTS),
        "RF unlimited depth, sqrt weights": random_forest(200, None, SQRT_WEIGHTS),
    }
    try:
        import lightgbm  # noqa: F401
        exps["LightGBM, no weights"] = lightgbm_model(None)
        exps["LightGBM, sqrt weights"] = lightgbm_model(SQRT_WEIGHTS)
    except ImportError:
        print("LightGBM not installed; skipping (pip install lightgbm to include it).")
    if not skip_mlp:
        # original MLP was capped at 20 epochs while validation F1 was still rising
        exps["MLP up to 100 epochs + LR schedule"] = mlp_longer()
    return exps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-mlp", action="store_true")
    parser.add_argument("--only-mlp", action="store_true",
                        help="run just the MLP (avoids a LightGBM/PyTorch thread clash on macOS)")
    args = parser.parse_args()

    val_rows, models = [], {}
    for name, build in experiments(args.skip_mlp, args.only_mlp).items():
        print(f"\n>>> {name}")
        start = time.perf_counter()
        model = build()
        train_time = time.perf_counter() - start
        row = {"Model": name, **score(y_val, model.predict(X_val)), "Training Time (s)": train_time}
        val_rows.append(row)
        models[name] = model
        print("    " + "  ".join(f"{k}: {v:.4f}" for k, v in row.items() if k != "Model"))

    val_df = pd.DataFrame(val_rows)
    suffix = "_mlp" if args.only_mlp else ""
    val_df.to_csv(f"results/experiments_validation{suffix}.csv", index=False)
    print("\n=== VALIDATION RESULTS (used for choosing) ===")
    print(val_df.round(4).to_string(index=False))

    # Score the winners on the test set exactly once
    winners = {
        val_df.sort_values("Macro F1", ascending=False).iloc[0]["Model"],
        val_df.sort_values("Accuracy", ascending=False).iloc[0]["Model"],
    }
    if "RF original (depth 20, balanced)" in models:
        winners.add("RF original (depth 20, balanced)")  # reference point
    test_rows = []
    for name in winners:
        preds = models[name].predict(X_test)
        test_rows.append({"Model": name, **score(y_test, preds)})
        print(f"\n=== TEST per-class report: {name} ===")
        print(classification_report(y_test, preds, target_names=CLASSES, digits=3, zero_division=0))

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(f"results/experiments_test{suffix}.csv", index=False)
    print("\n=== TEST RESULTS (winners only) ===")
    print(test_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
