
import os
import pandas as pd
import numpy as np

from datasets import load_dataset
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from joblib import dump

# Create output folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("Loading UNSW-NB15 dataset...")

dataset = load_dataset(
    "lacg030175/UNSW-NB15",
    "temporal_3way"
)

train_df = dataset["train"].to_pandas()
val_df = dataset["validation"].to_pandas()
test_df = dataset["test"].to_pandas()

# Exclude the rare Worms class
def filter_classes(df):
    return df[df["attack_cat"] != "Worms"].copy()

train_df = filter_classes(train_df)
val_df = filter_classes(val_df)
test_df = filter_classes(test_df)

# Separate input features and target
def split_features_target(df):
    X = df.drop(columns=["attack_cat", "label"])
    y = df["attack_cat"]
    return X, y

X_train, y_train = split_features_target(train_df)
X_val, y_val = split_features_target(val_df)
X_test, y_test = split_features_target(test_df)

# Identify categorical and numerical columns
categorical_cols = X_train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

numerical_cols = [
    col for col in X_train.columns
    if col not in categorical_cols
]

print("\nCategorical columns:", categorical_cols)
print("Numerical columns:", len(numerical_cols))

# Preprocessing pipelines
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# Fit ONLY on training data
print("\nPreprocessing training data...")
X_train_processed = preprocessor.fit_transform(X_train)

print("Transforming validation data...")
X_val_processed = preprocessor.transform(X_val)

print("Transforming test data...")
X_test_processed = preprocessor.transform(X_test)

# Save processed datasets
np.savez_compressed(
    "data/processed_data.npz",
    X_train=X_train_processed,
    X_val=X_val_processed,
    X_test=X_test_processed,
    y_train=y_train.to_numpy(),
    y_val=y_val.to_numpy(),
    y_test=y_test.to_numpy()
)

dump(preprocessor, "models/preprocessor.joblib")

print("\nPreprocessing completed!")
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Testing shape:", X_test_processed.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nFiles saved successfully!")