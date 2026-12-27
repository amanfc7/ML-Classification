from pathlib import Path

import json
import time

import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    ParameterSampler,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    make_scorer,
)


# Import Naive Bayes configurations

from src.classifiers.naive_bayes import (
    get_naive_bayes_configurations,
)


# General settings


RANDOM_STATE = 42

VALIDATION_SIZE = 0.20

N_ITER = 30

CV_FOLDS = 8

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TABLES_DIR = PROJECT_ROOT / "results" / "tables" / "naive_bayes"

MODELS_DIR = PROJECT_ROOT / "results" / "models" / "naive_bayes"


# Helper functions


def create_directories():
    """Create output directories if they do not exist."""

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def create_candidate_pipeline():
    """
    Wrapper pipeline.

    The candidate step will be replaced by one of the
    complete Naive Bayes pipelines during random search.
    """

    return Pipeline([
        ("candidate", "passthrough")
    ])


def get_config_name(candidate, configurations):
    """Find the configuration name belonging to a pipeline."""

    for config in configurations:

        if candidate is config["pipeline"]:
            return config["name"]

    # Fallback in case the estimator object was copied.

    for config in configurations:

        if str(candidate) == str(config["pipeline"]):
            return config["name"]

    return "Unknown configuration"


def calculate_metrics(y_true, y_pred):
    """Calculate classification metrics."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
    }


def save_model(model, dataset_name, experiment_name):
    """Save a fitted model."""

    path = MODELS_DIR / (
        f"{dataset_name}_{experiment_name}_best.joblib"
    )

    joblib.dump(model, path)

    print(f"Saved model: {path}")


# Holdout experiment


def run_holdout_experiment(
    dataset_name,
    X_dev,
    y_dev,
    configurations,
):
    """
    Randomly sample configurations using ParameterSampler.

    Each configuration is trained on the internal training
    split and evaluated on the internal validation split.
    """

    print("\n" + "=" * 65)

    print(f"{dataset_name.upper()} - NAIVE BAYES HOLDOUT")

    print("=" * 65)

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_dev,
    )

    print(f"Training samples: {len(X_train)}")

    print(f"Validation samples: {len(X_val)}")

    print(f"Available configurations: {len(configurations)}")

    n_iter = min(N_ITER, len(configurations))

    print(f"Configurations to evaluate: {n_iter}")

    # Sample complete pipelines without replacement.

    parameter_samples = list(
        ParameterSampler(
            {
                "candidate": [
                    config["pipeline"]
                    for config in configurations
                ]
            },
            n_iter=n_iter,
            random_state=RANDOM_STATE,
        )
    )

    results = []

    search_start_time = time.perf_counter()

    for index, parameters in enumerate(
        parameter_samples,
        start=1,
    ):

        candidate = parameters["candidate"]

        config_name = get_config_name(
            candidate,
            configurations,
        )

        print(
            f"\n[{index}/{n_iter}] "
            f"Training {config_name}"
        )

        model = create_candidate_pipeline()

        model.set_params(
            candidate=clone(candidate)
        )

        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        predictions = model.predict(X_val)

        metrics = calculate_metrics(
            y_val,
            predictions,
        )

        config = next(
            item
            for item in configurations
            if item["name"] == config_name
        )

        row = {
            "dataset": dataset_name,

            "configuration": config_name,

            "classifier_parameters": json.dumps(
                config["parameters"],
                default=str,
            ),

            "training_time_seconds": training_time,

            **metrics,
        }

        results.append(row)

        print(
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f} | "
            f"Time: {training_time:.2f}s"
        )

    total_search_time = (
        time.perf_counter() - search_start_time
    )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1_macro",
        ascending=False,
    ).reset_index(drop=True)

    results_df["rank"] = range(
        1,
        len(results_df) + 1,
    )

    best_name = results_df.iloc[0]["configuration"]

    results_df["is_best"] = (
        results_df["configuration"] == best_name
    )

    results_df["total_search_duration_seconds"] = (
        total_search_time
    )

    # Save all holdout configuration results.

    output_path = TABLES_DIR / (
        f"{dataset_name}_holdout_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print(f"\nSaved holdout results: {output_path}")

    print(
        f"Total holdout search time: "
        f"{total_search_time:.2f}s"
    )

    print("\nBest holdout configuration:")

    print(results_df.iloc[0].to_string())

    # Refit the selected configuration on ALL development data.
    # This is the model to use later for final test predictions.

    best_config = next(
        item
        for item in configurations
        if item["name"] == best_name
    )

    best_model = create_candidate_pipeline()

    best_model.set_params(
        candidate=clone(best_config["pipeline"])
    )

    best_model.fit(X_dev, y_dev)

    save_model(
        best_model,
        dataset_name,
        "holdout",
    )

    return results_df, best_model


# Cross-validation experiment


def run_cv_experiment(
    dataset_name,
    X_dev,
    y_dev,
    configurations,
):
    """
    Run randomized 8-fold stratified cross-validation.

    RandomizedSearchCV evaluates the sampled complete
    pipelines and refits the best pipeline on all development
    data automatically.
    """

    print("\n" + "=" * 65)

    print(f"{dataset_name.upper()} - NAIVE BAYES CROSS-VALIDATION")

    print("=" * 65)

    n_iter = min(
        N_ITER,
        len(configurations),
    )

    print(f"Available configurations: {len(configurations)}")

    print(f"Configurations to evaluate: {n_iter}")

    print(f"Cross-validation folds: {CV_FOLDS}")

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Use the same zero-division handling as the holdout
    # experiment for consistent macro metrics.

    scoring = {
        "accuracy": "accuracy",

        "precision_macro": make_scorer(
            precision_score,
            average="macro",
            zero_division=0,
        ),

        "recall_macro": make_scorer(
            recall_score,
            average="macro",
            zero_division=0,
        ),

        "f1_macro": make_scorer(
            f1_score,
            average="macro",
            zero_division=0,
        ),
    }

    search = RandomizedSearchCV(
        estimator=create_candidate_pipeline(),

        param_distributions={
            "candidate": [
                config["pipeline"]
                for config in configurations
            ]
        },

        n_iter=n_iter,

        scoring=scoring,

        refit="f1_macro",

        cv=cv,

        random_state=RANDOM_STATE,

        n_jobs=1,

        return_train_score=False,

        error_score="raise",

        verbose=1,
    )

    search_start_time = time.perf_counter()

    search.fit(
        X_dev,
        y_dev,
    )

    total_search_time = (
        time.perf_counter() - search_start_time
    )

    cv_results = search.cv_results_

    results = []

    for index, parameters in enumerate(
        cv_results["params"]
    ):

        candidate = parameters["candidate"]

        config_name = get_config_name(
            candidate,
            configurations,
        )

        config = next(
            item
            for item in configurations
            if item["name"] == config_name
        )

        row = {
            "dataset": dataset_name,

            "configuration": config_name,

            "classifier_parameters": json.dumps(
                config["parameters"],
                default=str,
            ),

            "mean_fit_time_seconds": cv_results[
                "mean_fit_time"
            ][index],

            "std_fit_time_seconds": cv_results[
                "std_fit_time"
            ][index],

            "mean_accuracy": cv_results[
                "mean_test_accuracy"
            ][index],

            "std_accuracy": cv_results[
                "std_test_accuracy"
            ][index],

            "mean_precision_macro": cv_results[
                "mean_test_precision_macro"
            ][index],

            "std_precision_macro": cv_results[
                "std_test_precision_macro"
            ][index],

            "mean_recall_macro": cv_results[
                "mean_test_recall_macro"
            ][index],

            "std_recall_macro": cv_results[
                "std_test_recall_macro"
            ][index],

            "mean_f1_macro": cv_results[
                "mean_test_f1_macro"
            ][index],

            "std_f1_macro": cv_results[
                "std_test_f1_macro"
            ][index],
        }

        results.append(row)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "mean_f1_macro",
        ascending=False,
    ).reset_index(drop=True)

    results_df["rank"] = range(
        1,
        len(results_df) + 1,
    )

    best_name = results_df.iloc[0]["configuration"]

    results_df["is_best"] = (
        results_df["configuration"] == best_name
    )

    results_df["total_search_duration_seconds"] = (
        total_search_time
    )

    # Save all CV configuration results.

    output_path = TABLES_DIR / (
        f"{dataset_name}_cv_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print(f"\nSaved CV results: {output_path}")

    print(
        f"Total CV search time: "
        f"{total_search_time:.2f}s"
    )

    print("\nBest CV configuration:")

    print(results_df.iloc[0].to_string())

    # RandomizedSearchCV has already refitted its best
    # estimator on all development data.

    best_model = search.best_estimator_

    save_model(
        best_model,
        dataset_name,
        "cv",
    )

    return results_df, best_model


# Run both experiments for one dataset


def train_naive_bayes_for_dataset(
    dataset_name,
    split,
):
    """Run holdout and CV experiments for one dataset."""

    X_dev = split["X_dev"]

    y_dev = split["y_dev"]

    configurations = get_naive_bayes_configurations(
        dataset_name,
        X_train=(
            X_dev
            if dataset_name in ["eucalyptus", "newspaper"]
            else None
        ),
    )

    print("\n" + "#" * 65)

    print(f"NAIVE BAYES: {dataset_name.upper()}")

    print("#" * 65)

    print(
        f"Available configurations: "
        f"{len(configurations)}"
    )

    holdout_results, holdout_model = run_holdout_experiment(
        dataset_name,
        X_dev,
        y_dev,
        configurations,
    )

    cv_results, cv_model = run_cv_experiment(
        dataset_name,
        X_dev,
        y_dev,
        configurations,
    )

    return {
        "holdout_results": holdout_results,

        "cv_results": cv_results,

        "holdout_model": holdout_model,

        "cv_model": cv_model,
    }


# Main training function


def train_all_naive_bayes(splits):
    """
    Run Naive Bayes experiments on all four datasets.

    The splits dictionary is returned by create_all_splits()
    in src/data_splitting.py.
    """

    create_directories()

    all_results = {}

    for dataset_name in [
        "eucalyptus",
        "newspaper",
        "speech",
        "voting",
    ]:

        all_results[dataset_name] = (
            train_naive_bayes_for_dataset(
                dataset_name,
                splits[dataset_name],
            )
        )

    print("\n" + "=" * 65)

    print("ALL NAIVE BAYES EXPERIMENTS COMPLETED")

    print("=" * 65)

    print(f"Results saved in: {TABLES_DIR}")

    print(f"Models saved in: {MODELS_DIR}")

    return all_results


# Run directly


if __name__ == "__main__":

    from src.data_splitting import create_all_splits

    dataset_splits = create_all_splits()

    train_all_naive_bayes(dataset_splits)