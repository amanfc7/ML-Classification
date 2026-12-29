
from pathlib import Path

import pandas as pd
import arff


# Project root: parent directory of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"


def load_arff(path):
    """Load an ARFF file, including STRING attributes."""
    path = Path(path)

    with open(path, "r", encoding="utf-8") as file:
        dataset = arff.load(file)

    df = pd.DataFrame(
        dataset["data"],
        columns=[attribute[0] for attribute in dataset["attributes"]]
    )

    # Replace ARFF missing-value markers with pandas missing values.
    df = df.replace("?", pd.NA)

    return df


def load_arff_dataset(filename, target_column):
    """Load an ARFF dataset and separate features from target."""
    path = DATASETS_DIR / filename
    df = load_arff(path)

    if target_column not in df.columns:
        raise ValueError(
            f"Target '{target_column}' not found in {filename}. "
            f"Available columns: {df.columns.tolist()}"
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return {
        "name": path.stem,
        "data": df,
        "X": X,
        "y": y,
        "target": target_column,
    }


def load_kaggle_dataset(folder, train_filename, test_filename):
    """Load a Kaggle training/test CSV pair."""
    folder_path = DATASETS_DIR / folder

    train = pd.read_csv(folder_path / train_filename)
    test = pd.read_csv(folder_path / test_filename)

    if "ID" not in train.columns or "ID" not in test.columns:
        raise ValueError(f"ID column missing in dataset: {folder}")

    if "class" not in train.columns:
        raise ValueError(f"Target column 'class' missing in {train_filename}")

    # Keep IDs separate; never use them as model features.
    train_ids = train["ID"].copy()
    test_ids = test["ID"].copy()

    X_train = train.drop(columns=["ID", "class"])
    y_train = train["class"]
    X_test = test.drop(columns=["ID"])

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(f"Training/test feature mismatch in {folder}")

    return {
        "name": folder,
        "train": train,
        "test": test,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "target": "class",
    }


def load_all_datasets():
    """Load all four assignment datasets."""
    datasets = {}

    datasets["eucalyptus"] = load_arff_dataset(
        "eucalyptus.arff",
        target_column="Utility",
    )

    datasets["newspaper"] = load_arff_dataset(
        "NewspaperChurn.arff",
        target_column="Subscriber",
    )

    datasets["speech"] = load_kaggle_dataset(
        folder="Speech Authorship",
        train_filename="SpeechAuthorshipID.shuf.lrn.csv",
        test_filename="SpeechAuthorshipID.shuf.tes.csv",
    )

    datasets["voting"] = load_kaggle_dataset(
        folder="Voting",
        train_filename="ParliamentVotingID.shuf.lrn.csv",
        test_filename="ParliamentVotingID.shuf.tes.csv",
    )

    # Set outliers to None
    X = datasets["eucalyptus"]["X"]
    X.loc[X["DBH"] > 1000, "DBH"] = None
    return datasets



def inspect_datasets(datasets):
    for name, dataset in datasets.items():

        print("\n" + "=" * 65)
        print(f"DATASET: {name.upper()}")
        print("=" * 65)

        if "X_train" in dataset:
            X = dataset["X_train"]
            y = dataset["y_train"]
            X_test = dataset["X_test"]

            print(f"Training rows:       {len(X)}")
            print(f"Test rows:           {len(X_test)}")
            print(f"Training features:   {X.shape[1]}")
            print(f"Target:              {dataset['target']}")

        else:
            X = dataset["X"]
            y = dataset["y"]

            print(f"Rows:                {len(X)}")
            print(f"Features:            {X.shape[1]}")
            print(f"Target:              {dataset['target']}")

        # Actual missing values
        actual_missing = X.isna().sum().sum()

        print(f"Actual missing values: {actual_missing}")

        # Literal unknown values
        unknown_count = (
            X.astype("string")
            .eq("unknown")
            .sum()
            .sum()
        )

        print(f"Unknown values:        {unknown_count}")

        print("\nTarget distribution:")
        print(y.value_counts().sort_index())

        print("\nFeature types:")
        print(X.dtypes.value_counts())

