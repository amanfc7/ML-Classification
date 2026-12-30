from pathlib import Path
from time import perf_counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.data_splitting import create_all_splits
from src.classifiers.random_forest import get_random_forest_configurations
from src.classifiers.svm import get_svm_configurations
from src.classifiers.naive_bayes import get_naive_bayes_configurations


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
BEST_DIR = RESULTS_DIR / "best_configurations"
EVALUATION_DIR = RESULTS_DIR / "evaluation"
FIGURES_DIR = RESULTS_DIR / "figures"

CLASSIFIERS = ["random_forest", "svm", "naive_bayes"]
DATASETS = ["eucalyptus", "newspaper", "speech", "voting"]


def create_directories():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for dataset in ["eucalyptus", "newspaper"]:
        (EVALUATION_DIR / dataset).mkdir(parents=True, exist_ok=True)


def get_summary_path(classifier_name):
    return BEST_DIR / f"{classifier_name}_best_configurations.csv"


def load_best_configuration_name(classifier_name, dataset_name):
    path = get_summary_path(classifier_name)

    if not path.exists():
        raise FileNotFoundError(
            f"Missing best-configuration summary: {path}"
        )

    summary = pd.read_csv(path)

    required = {"dataset", "experiment"}
    if not required.issubset(summary.columns):
        raise ValueError(
            f"{path} must contain columns: {required}"
        )

    name_column = (
        "best_configuration"
        if "best_configuration" in summary.columns
        else "configuration"
    )

    if name_column not in summary.columns:
        raise ValueError(
            f"No configuration-name column found in {path}"
        )

    rows = summary[
        (summary["dataset"] == dataset_name)
        & (summary["experiment"].str.lower() == "cv")
    ]

    if rows.empty:
        raise ValueError(
            f"No CV best configuration for {classifier_name}, "
            f"{dataset_name} in {path}"
        )

    return str(rows.iloc[-1][name_column])


def build_configurations(classifier_name, dataset_name, X_train):
    if classifier_name == "random_forest":
        return get_random_forest_configurations(dataset_name, X_train)

    if classifier_name == "svm":
        return get_svm_configurations(dataset_name, X_train)

    if classifier_name == "naive_bayes":
        return get_naive_bayes_configurations(dataset_name, X_train)

    raise ValueError(f"Unknown classifier: {classifier_name}")


def get_selected_pipeline(classifier_name, dataset_name, X_train):
    selected_name = load_best_configuration_name(
        classifier_name, dataset_name
    )

    configurations = build_configurations(
        classifier_name, dataset_name, X_train
    )

    for configuration in configurations:
        if configuration["name"] == selected_name:
            return clone(configuration["pipeline"]), selected_name

    available = [item["name"] for item in configurations]
    raise ValueError(
        f"Could not find configuration '{selected_name}' for "
        f"{classifier_name}/{dataset_name}. "
        f"Available configurations: {len(available)}"
    )


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
    }


def evaluate_arff_dataset(dataset_name, split):
    """Fit selected models on development data and evaluate on untouched test data."""
    all_metrics = []
    predictions_by_classifier = {}
    class_reports = []

    X_train = split["X_dev"]
    y_train = split["y_dev"]
    X_test = split["X_test"]
    y_test = split["y_test"]
    test_ids = split["test_ids"]

    for classifier_name in CLASSIFIERS:
        print(
            f"\n{dataset_name.upper()} - "
            f"{classifier_name.upper()} final test evaluation"
        )

        pipeline, configuration_name = get_selected_pipeline(
            classifier_name, dataset_name, X_train
        )

        start = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = perf_counter() - start

        start = perf_counter()
        predictions = pipeline.predict(X_test)
        predict_seconds = perf_counter() - start

        metrics = calculate_metrics(y_test, predictions)

        row = {
            "dataset": dataset_name,
            "classifier": classifier_name,
            "configuration": configuration_name,
            "evaluation_source": "independent_test_set",
            **metrics,
            "fit_time_seconds": fit_seconds,
            "prediction_time_seconds": predict_seconds,
        }
        all_metrics.append(row)
        predictions_by_classifier[classifier_name] = predictions

        prediction_frame = pd.DataFrame({
            "ID": np.asarray(test_ids),
            "actual": np.asarray(y_test),
            "predicted": np.asarray(predictions),
        })

        prediction_path = (
            EVALUATION_DIR
            / dataset_name
            / f"{classifier_name}_predictions.csv"
        )
        prediction_frame.to_csv(prediction_path, index=False)

        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        )

        for class_name, values in report.items():
            if class_name in ["accuracy", "macro avg", "weighted avg"]:
                continue
            if isinstance(values, dict):
                class_reports.append({
                    "dataset": dataset_name,
                    "classifier": classifier_name,
                    "class": class_name,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1_score": values["f1-score"],
                    "support": values["support"],
                })

        print(f"Configuration: {configuration_name}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Macro F1: {metrics['f1_macro']:.4f}")
        print(f"Fit time: {fit_seconds:.2f} seconds")
        print(f"Saved predictions: {prediction_path}")

    return all_metrics, class_reports, predictions_by_classifier


def save_confusion_matrix_plots(dataset_name, y_true, predictions):
    """Save one confusion matrix for each classifier."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    for ax, classifier_name in zip(axes, CLASSIFIERS):
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            predictions[classifier_name],
            ax=ax,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=90,
        )
        ax.set_title(classifier_name.replace("_", " ").title())
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")

    fig.suptitle(
        f"{dataset_name.title()} - Final Test Confusion Matrices"
    )
    fig.tight_layout()

    path = FIGURES_DIR / f"{dataset_name}_confusion_matrices.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")


def save_per_class_f1_plot(dataset_name, class_reports):
    """Compare per-class F1 scores for all classifiers."""
    frame = pd.DataFrame(class_reports)
    frame = frame[frame["dataset"] == dataset_name]

    if frame.empty:
        return

    pivot = frame.pivot(
        index="class",
        columns="classifier",
        values="f1_score",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(14, 6),
        width=0.8,
    )
    ax.set_title(f"{dataset_name.title()} - Per-Class F1 Scores")
    ax.set_xlabel("Class")
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1)
    ax.legend(title="Classifier")
    plt.xticks(rotation=45)
    plt.tight_layout()

    path = FIGURES_DIR / f"{dataset_name}_per_class_f1.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {path}")


def load_validation_summaries():
    """Load holdout and CV summaries for all classifiers and datasets."""
    frames = []

    for classifier_name in CLASSIFIERS:
        path = get_summary_path(classifier_name)

        if not path.exists():
            print(f"Warning: summary file not found: {path}")
            continue

        frame = pd.read_csv(path)
        frame["classifier"] = classifier_name
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(
            "No best-configuration summary files were found."
        )

    return pd.concat(frames, ignore_index=True)


def save_validation_comparison_plots():
    """Compare the existing CV and holdout results across all four datasets."""
    summaries = load_validation_summaries()

    for experiment in ["cv", "holdout"]:
        subset = summaries[
            summaries["experiment"].str.lower() == experiment
        ].copy()

        if subset.empty:
            continue

        metric = (
            "mean_f1_macro"
            if experiment == "cv" and "mean_f1_macro" in subset.columns
            else "f1_macro"
        )

        if metric not in subset.columns:
            print(f"Cannot plot {experiment}: missing {metric}")
            continue

        subset[metric] = pd.to_numeric(
            subset[metric], errors="coerce"
        )

        pivot = subset.pivot_table(
            index="dataset",
            columns="classifier",
            values=metric,
            aggfunc="first",
        )

        pivot = pivot.reindex(DATASETS)
        ax = pivot.plot(
            kind="bar",
            figsize=(12, 6),
            width=0.8,
        )
        ax.set_title(
            f"Classifier Comparison - {experiment.upper()} Macro F1"
        )
        ax.set_xlabel("Dataset")
        ax.set_ylabel("Macro F1")
        ax.set_ylim(0, 1)
        ax.legend(title="Classifier")
        plt.xticks(rotation=0)
        plt.tight_layout()

        path = FIGURES_DIR / f"{experiment}_macro_f1_comparison.png"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Saved plot: {path}")


def save_final_comparison_plots(metrics_frame):
    """Plot final test results for ARFF datasets and CV estimates for Kaggle datasets."""
    metrics = metrics_frame.copy()

    for metric in ["accuracy", "f1_macro"]:
        pivot = metrics.pivot(
            index="dataset",
            columns="classifier",
            values=metric,
        )
        pivot = pivot.reindex(DATASETS)

        ax = pivot.plot(
            kind="bar",
            figsize=(12, 6),
            width=0.8,
        )
        ax.set_title(
            f"Classifier Comparison - {metric.replace('_', ' ').title()}"
        )
        ax.set_xlabel("Dataset")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_ylim(0, 1)
        ax.legend(title="Classifier")
        plt.xticks(rotation=0)
        plt.tight_layout()

        path = FIGURES_DIR / f"final_{metric}_comparison.png"
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Saved plot: {path}")


def main():
    create_directories()

    print("=" * 65)
    print("FINAL MODEL EVALUATION")
    print("=" * 65)

    splits = create_all_splits()

    all_metrics = []
    all_class_reports = []

    # Genuine independent test evaluation for the two ARFF datasets.
    for dataset_name in ["eucalyptus", "newspaper"]:
        metrics, reports, predictions = evaluate_arff_dataset(
            dataset_name, splits[dataset_name]
        )
        all_metrics.extend(metrics)
        all_class_reports.extend(reports)

        save_confusion_matrix_plots(
            dataset_name,
            splits[dataset_name]["y_test"],
            predictions,
        )
        save_per_class_f1_plot(dataset_name, reports)

    # For Kaggle datasets, we use the existing CV results as the performance estimate
    summaries = load_validation_summaries()

    for dataset_name in ["speech", "voting"]:
        for classifier_name in CLASSIFIERS:
            rows = summaries[
                (summaries["dataset"] == dataset_name)
                & (summaries["classifier"] == classifier_name)
                & (summaries["experiment"].str.lower() == "cv")
            ]

            if rows.empty:
                raise ValueError(
                    f"Missing CV summary for {classifier_name}/{dataset_name}"
                )

            best = rows.iloc[-1]

            all_metrics.append({
                "dataset": dataset_name,
                "classifier": classifier_name,
                "configuration": best.get(
                    "best_configuration",
                    best.get("configuration", ""),
                ),
                "evaluation_source": "8_fold_cross_validation",
                "accuracy": best.get("accuracy", best.get("mean_accuracy")),
                "precision_macro": best.get(
                    "precision_macro", best.get("mean_precision_macro")
                ),
                "recall_macro": best.get(
                    "recall_macro", best.get("mean_recall_macro")
                ),
                "f1_macro": best.get(
                    "f1_macro", best.get("mean_f1_macro")
                ),
                "f1_weighted": np.nan,
                "fit_time_seconds": best.get(
                    "fit_time_seconds", best.get("mean_fit_time_seconds")
                ),
                "prediction_time_seconds": np.nan,
            })

    metrics_frame = pd.DataFrame(all_metrics)
    metrics_path = EVALUATION_DIR / "final_metrics.csv"
    metrics_frame.to_csv(metrics_path, index=False)

    class_frame = pd.DataFrame(all_class_reports)
    class_path = EVALUATION_DIR / "final_metrics_by_class.csv"
    class_frame.to_csv(class_path, index=False)

    save_validation_comparison_plots()
    save_final_comparison_plots(metrics_frame)

    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)
    print(metrics_frame[
        ["dataset", "classifier", "evaluation_source",
         "accuracy", "f1_macro"]
    ].to_string(index=False))

    print(f"\nSaved final metrics: {metrics_path}")
    print(f"Saved per-class metrics: {class_path}")
    print(f"Figures saved in: {FIGURES_DIR}")


if __name__ == "__main__":
    main()