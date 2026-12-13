
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_output_directories():
    """Create output directories only when needed."""
    figures_dir = PROJECT_ROOT / "results" / "figures"
    tables_dir = PROJECT_ROOT / "results" / "tables"

    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    return figures_dir, tables_dir


def inspect_missing_values(datasets):
    """Show missing values for each dataset."""
    print("\n" + "=" * 70)
    print("MISSING VALUE ANALYSIS")
    print("=" * 70)

    for name, dataset in datasets.items():

        if "X_train" in dataset:
            X = dataset["X_train"]
        else:
            X = dataset["X"]

        missing = X.isna().sum()
        missing = missing[missing > 0]

        print(f"\n{name.upper()}")

        if missing.empty:
            print("No missing feature values.")
        else:
            print(missing.sort_values(ascending=False).to_string())


def inspect_feature_types(datasets):
    """Display numerical and categorical feature columns."""
    print("\n" + "=" * 70)
    print("FEATURE TYPE ANALYSIS")
    print("=" * 70)

    for name, dataset in datasets.items():

        X = dataset["X_train"] if "X_train" in dataset else dataset["X"]

        numerical = X.select_dtypes(include=["number"]).columns.tolist()
        categorical = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        print(f"\n{name.upper()}")
        print(f"Numerical features ({len(numerical)}): {numerical}")
        print(f"Categorical features ({len(categorical)}): {categorical}")


def plot_target_distributions(datasets):
    """Plot target class distributions for all datasets."""
    figures_dir, _ = create_output_directories()

    for name, dataset in datasets.items():

        y = dataset["y_train"] if "y_train" in dataset else dataset["y"]

        counts = y.value_counts().sort_index()

        plt.figure(figsize=(10, 5))
        counts.plot(kind="bar")

        plt.title(f"Target Distribution - {name.title()}")
        plt.xlabel("Class")
        plt.ylabel("Number of observations")
        plt.xticks(rotation=45)
        plt.tight_layout()

        output_path = figures_dir / f"{name}_target_distribution.png"
        plt.savefig(output_path, dpi=150)
        plt.close()

        print(f"Saved: {output_path.relative_to(PROJECT_ROOT)}")


def plot_missing_values(datasets):
    """Plot the number of missing values per feature."""
    figures_dir, _ = create_output_directories()

    for name, dataset in datasets.items():

        X = dataset["X_train"] if "X_train" in dataset else dataset["X"]
        missing = X.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)

        if missing.empty:
            continue

        plt.figure(figsize=(12, 6))
        missing.plot(kind="bar")

        plt.title(f"Missing Values - {name.title()}")
        plt.xlabel("Feature")
        plt.ylabel("Missing observations")
        plt.xticks(rotation=90)
        plt.tight_layout()

        output_path = figures_dir / f"{name}_missing_values.png"
        plt.savefig(output_path, dpi=150)
        plt.close()

        print(f"Saved: {output_path.relative_to(PROJECT_ROOT)}")



def run_exploration(datasets):
    """Run all exploratory data analysis functions."""
    print("\nStarting exploratory data analysis...")

    inspect_missing_values(datasets)
    inspect_feature_types(datasets)
    inspect_feature_details(datasets)
    inspect_speech_features(datasets)
    inspect_voting_unknowns(datasets)

    plot_target_distributions(datasets)
    plot_missing_values(datasets)

    print("\nExploratory analysis completed.")



def inspect_feature_details(datasets):
    """Inspect unique values, cardinality and representative values."""
    print("\n" + "=" * 70)
    print("FEATURE VALUE AND CARDINALITY ANALYSIS")
    print("=" * 70)

    for name, dataset in datasets.items():

        X = dataset["X_train"] if "X_train" in dataset else dataset["X"]

        # Avoid printing 10,000 Speech features individually.
        if name == "speech":
            continue

        print(f"\n{name.upper()}")

        for column in X.columns:
            series = X[column]
            unique_count = series.nunique(dropna=True)

            print(f"\n{column}")
            print(f"  Type: {series.dtype}")
            print(f"  Unique values: {unique_count}")
            print(f"  Missing: {series.isna().sum()}")

            if unique_count <= 15:
                print(f"  Values: {series.value_counts(dropna=False).to_dict()}")
            else:
                print(f"  Most common: {series.value_counts().head(8).to_dict()}")


def inspect_speech_features(datasets):
    """Inspect sparsity and feature activity in Speech Authorship."""
    X = datasets["speech"]["X_train"]

    zero_fraction = (X == 0).sum().sum() / X.size
    nonzero_per_row = (X != 0).sum(axis=1)

    print("\n" + "=" * 70)
    print("SPEECH FEATURE ANALYSIS")
    print("=" * 70)

    print(f"Overall zero fraction: {zero_fraction:.4f}")
    print(f"Overall nonzero fraction: {1 - zero_fraction:.4f}")
    print(f"Average nonzero features per document: {nonzero_per_row.mean():.2f}")
    print(f"Minimum nonzero features per document: {nonzero_per_row.min()}")
    print(f"Maximum nonzero features per document: {nonzero_per_row.max()}")

    active_features = (X != 0).sum(axis=0)

    print(f"Features never used: {(active_features == 0).sum()}")
    print(f"Features used in only one document: {(active_features == 1).sum()}")


def inspect_voting_unknowns(datasets):
    """Count unknown votes in each voting feature."""
    X = datasets["voting"]["X_train"]

    print("\n" + "=" * 70)
    print("VOTING UNKNOWN VALUE ANALYSIS")
    print("=" * 70)

    for column in X.columns:
        unknown_count = (X[column] == "unknown").sum()
        percentage = unknown_count / len(X) * 100

        print(
            f"{column}: {unknown_count} unknown "
            f"({percentage:.1f}%)"
        )
