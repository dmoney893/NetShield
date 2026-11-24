
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset

print("Loading UNSW-NB15 dataset...")

# Download the dataset from Hugging Face
dataset = load_dataset("lacg030175/UNSW-NB15")

# Display dataset information
print("\nDataset structure:")
print(dataset)

# Explore each available split
for split_name in dataset.keys():
    df = dataset[split_name].to_pandas()

    print(f"\n--- {split_name.upper()} ---")
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # Check for missing values
    print("\nMissing values:")
    print(df.isnull().sum()[lambda x: x > 0])

    # Check for duplicates
    print("\nDuplicate rows:", df.duplicated().sum())

    # Check class distribution
    if "attack_cat" in df.columns:
        print("\nAttack category distribution:")
        print(df["attack_cat"].value_counts())

        print("\nClass percentages:")
        print(
            df["attack_cat"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

print("\nDataset exploration completed!")


# Additional data quality analysis

print("\n=== ADDITIONAL DATA QUALITY ANALYSIS ===")

train_df = dataset["train"].to_pandas()
val_df = dataset["validation"].to_pandas()
test_df = dataset["test"].to_pandas()

# Check whether each class meets the minimum
print("\nTraining classes with fewer than 500 records:")
train_counts = train_df["attack_cat"].value_counts()
print(train_counts[train_counts < 500])

# Check duplicates based on features only
feature_columns = [
    col for col in train_df.columns
    if col not in ["attack_cat", "label"]
]

print("\nDuplicate feature rows within training:")
print(train_df.duplicated(subset=feature_columns).sum())

# Check feature rows appearing in multiple splits
train_features = train_df[feature_columns].drop_duplicates()
val_features = val_df[feature_columns].drop_duplicates()
test_features = test_df[feature_columns].drop_duplicates()

def count_overlap(left, right):
    return len(
        left.merge(
            right,
            on=feature_columns,
            how="inner"
        )
    )

print("\nUnique feature rows shared across splits:")
print(
    "Train / Validation:",
    count_overlap(train_features, val_features)
)
print(
    "Train / Test:",
    count_overlap(train_features, test_features)
)
print(
    "Validation / Test:",
    count_overlap(val_features, test_features)
)

# Check whether identical features have conflicting labels
all_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

conflicting = (
    all_df.groupby(feature_columns, dropna=False)["attack_cat"]
    .nunique()
)

print(
    "\nFeature patterns with conflicting attack labels:",
    (conflicting > 1).sum()
)

print("\nAdditional analysis completed!")