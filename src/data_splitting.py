
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

from src.data_loader import load_all_datasets


RANDOM_STATE = 42
TEST_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data_splits"


def create_arff_split(dataset, dataset_name):
    X = dataset["X"]
    y = dataset["y"]

    # Preserve the original row identifiers.
    # Newspaper has SubscriptionID; Eucalyptus has no ID,
    # so its original DataFrame index is used instead.
    if dataset_name == "newspaper":
        row_ids = X["SubscriptionID"].copy()
    else:
        row_ids = pd.Series(
            X.index,
            index=X.index,
            name="ID"
        )

    # Split features, labels and IDs together to preserve row alignment.
    X_dev, X_test, y_dev, y_test, ids_dev, ids_test = train_test_split(
        X,
        y,
        row_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    # Development file: ID + features + target.
    dev_data = X_dev.copy()

    if dataset_name == "newspaper":
        dev_data = dev_data.drop(columns=["SubscriptionID"])

    dev_data.insert(0, "ID", ids_dev.to_numpy())
    dev_data[y.name] = y_dev.to_numpy()

    # Test feature file: ID + features, without target.
    test_data = X_test.copy()

    if dataset_name == "newspaper":
        test_data = test_data.drop(columns=["SubscriptionID"])

    test_data.insert(0, "ID", ids_test.to_numpy())

    # Test label file: ID + original target column name.
    test_labels = pd.DataFrame({
        "ID": ids_test.to_numpy(),
        y.name: y_test.to_numpy()
    })

    dev_path = SPLITS_DIR / f"{dataset_name}_dev.csv"
    test_path = SPLITS_DIR / f"{dataset_name}_test.csv"
    labels_path = SPLITS_DIR / f"{dataset_name}_test_labels.csv"

    dev_data.to_csv(dev_path, index=False)
    test_data.to_csv(test_path, index=False)
    test_labels.to_csv(labels_path, index=False)

    print(f"Saved development data: {dev_path}")
    print(f"Saved test features with IDs: {test_path}")
    print(f"Saved test labels with IDs: {labels_path}")

    return {
        "name": dataset_name,
        "X_dev": X_dev,
        "y_dev": y_dev,
        "X_test": X_test,
        "y_test": y_test,
        "test_ids": ids_test,
        "target": y.name,
    }


def prepare_kaggle_split(dataset, dataset_name):
    """Use the original Kaggle training and test datasets."""

    return {
        "name": dataset_name,
        "X_dev": dataset["X_train"],
        "y_dev": dataset["y_train"],
        "X_test": dataset["X_test"],
        "test_ids": dataset["test_ids"],
        "target": dataset["target"],
    }


def create_all_splits():
    """Prepare all four datasets for model experiments."""

    datasets = load_all_datasets()

    splits = {}

    splits["eucalyptus"] = create_arff_split(
        datasets["eucalyptus"],
        "eucalyptus",
    )

    splits["newspaper"] = create_arff_split(
        datasets["newspaper"],
        "newspaper",
    )

    splits["speech"] = prepare_kaggle_split(
        datasets["speech"],
        "speech",
    )

    splits["voting"] = prepare_kaggle_split(
        datasets["voting"],
        "voting",
    )

    return splits


def inspect_splits(splits):
    """Display dataset sizes and class distributions."""

    for name, split in splits.items():

        print(f"\n{name.upper()}")
        print("-" * 40)

        print(f"Development samples: {len(split['X_dev'])}")
        print(f"Test samples: {len(split['X_test'])}")

        print("\nDevelopment class distribution:")
        print(
            split["y_dev"]
            .value_counts()
            .sort_index()
        )

        if "y_test" in split:

            print("\nTest class distribution:")
            print(
                split["y_test"]
                .value_counts()
                .sort_index()
            )

        else:

            print("\nTest labels: unavailable (Kaggle dataset)")


if __name__ == "__main__":

    dataset_splits = create_all_splits()

    inspect_splits(dataset_splits)
