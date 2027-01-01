from pathlib import Path
import json
import time
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, make_scorer
from src.classifiers.svm import get_svm_configurations

# General settings
RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
CV_FOLDS = 8
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "results" / "tables" / "svm"
MODELS_DIR = PROJECT_ROOT / "results" / "models" / "svm"
SUMMARY_DIR = PROJECT_ROOT / "results" / "best_configurations"

# Helper functions
def create_directories(tables_dir=None, models_dir=None):
    """Create output directories if they do not exist."""
    tables_dir = Path(tables_dir) if tables_dir is not None else TABLES_DIR
    models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)


def create_candidate_pipeline():
    """Create a wrapper pipeline for a complete classifier pipeline."""
    return Pipeline([("candidate", "passthrough")])


def get_config_name(candidate, configurations):
    """Find the configuration name belonging to a pipeline."""
    for config in configurations:
        if candidate is config["pipeline"]:
            return config["name"]
    for config in configurations:
        if str(candidate) == str(config["pipeline"]):
            return config["name"]
    raise ValueError("Could not identify the selected classifier configuration.")


def get_configuration(config_name, configurations):
    """Retrieve a configuration using its name."""
    for config in configurations:
        if config["name"] == config_name:
            return config
    raise ValueError(f"Configuration not found: {config_name}")


def calculate_metrics(y_true, y_pred):
    """Calculate classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def save_model(model, dataset_name, experiment_name, models_dir=None):
    """Save a fitted classification model."""
    models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{dataset_name}_{experiment_name}_best.joblib"
    joblib.dump(model, path)
    print(f"Saved model: {path}")


def save_best_configuration_summary(dataset_name, experiment_name, best_row, classifier_name="svm"):
    """Save or update the best configuration summary for one dataset and experiment."""
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    is_holdout = experiment_name == "holdout"
    row = {
        "dataset": dataset_name,
        "experiment": experiment_name,
        "best_configuration": best_row["configuration"],
        "classifier_parameters": best_row["classifier_parameters"],
        "accuracy": best_row["accuracy"] if is_holdout else best_row["mean_accuracy"],
        "precision_macro": best_row["precision_macro"] if is_holdout else best_row["mean_precision_macro"],
        "recall_macro": best_row["recall_macro"] if is_holdout else best_row["mean_recall_macro"],
        "f1_macro": best_row["f1_macro"] if is_holdout else best_row["mean_f1_macro"],
        "std_f1_macro": None if is_holdout else best_row["std_f1_macro"],
        "fit_time_seconds": best_row["training_time_seconds"] if is_holdout else best_row["mean_fit_time_seconds"],
        "total_search_duration_seconds": best_row["total_search_duration_seconds"],
    }
    summary_file = SUMMARY_DIR / f"{classifier_name}_best_configurations.csv"
    new_row = pd.DataFrame([row])
    if summary_file.exists():
        existing = pd.read_csv(summary_file)
        existing = existing[~((existing["dataset"] == dataset_name) & (existing["experiment"] == experiment_name))]
        new_row = pd.concat([existing, new_row], ignore_index=True)
    new_row = new_row.sort_values(["dataset", "experiment"]).reset_index(drop=True)
    new_row.to_csv(summary_file, index=False)
    print(f"Saved best-configuration summary: {summary_file}")


def evaluate_holdout_candidate(dataset_name, config, X_train, X_val, y_train, y_val):
    """Fit and evaluate one classifier configuration on the holdout split."""
    model = create_candidate_pipeline()
    model.set_params(candidate=clone(config["pipeline"]))
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time
    predictions = model.predict(X_val)
    metrics = calculate_metrics(y_val, predictions)
    return {
        "dataset": dataset_name,
        "configuration": config["name"],
        "classifier_parameters": json.dumps(config["parameters"], default=str),
        "training_time_seconds": training_time,
        **metrics,
    }


# Holdout experiment
def run_holdout_experiment(dataset_name, X_dev, y_dev, configurations, tables_dir=None, models_dir=None, classifier_name="svm", selection_metric="f1_macro"):
    """Train all supplied configurations in parallel and select the best using the specified metric."""
    if selection_metric not in ["accuracy", "f1_macro"]:
        raise ValueError("selection_metric must be 'accuracy' or 'f1_macro'.")
    tables_dir = Path(tables_dir) if tables_dir is not None else TABLES_DIR
    models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 65)
    print(f"{dataset_name.upper()} - HOLDOUT")
    print("=" * 65)
    print(f"Model selection metric: {selection_metric}")
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE, stratify=y_dev,
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Configurations to evaluate: {len(configurations)}")
    print("Parallel workers: all available CPU cores")
    search_start_time = time.perf_counter()
    results = joblib.Parallel(
        n_jobs=-1,
        verbose=10,
        pre_dispatch="2*n_jobs",
    )(
        joblib.delayed(evaluate_holdout_candidate)(
            dataset_name, config, X_train, X_val, y_train, y_val
        )
        for config in configurations
    )
    total_search_time = time.perf_counter() - search_start_time
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(selection_metric, ascending=False).reset_index(drop=True)
    results_df["rank"] = range(1, len(results_df) + 1)
    best_name = results_df.iloc[0]["configuration"]
    results_df["is_best"] = results_df["configuration"] == best_name
    results_df["selection_metric"] = selection_metric
    results_df["total_search_duration_seconds"] = total_search_time
    output_path = tables_dir / f"{dataset_name}_holdout_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\nSaved holdout results: {output_path}")
    print(f"Total holdout search time: {total_search_time:.2f}s")
    print("\nBest holdout configuration:")
    print(results_df.iloc[0].to_string())
    save_best_configuration_summary(dataset_name, "holdout", results_df.iloc[0], classifier_name)
    best_config = get_configuration(best_name, configurations)
    best_model = create_candidate_pipeline()
    best_model.set_params(candidate=clone(best_config["pipeline"]))
    best_model.fit(X_dev, y_dev)
    save_model(best_model, dataset_name, "holdout", models_dir)
    return results_df, best_model


# Cross-validation experiment
def run_cv_experiment(dataset_name, X_dev, y_dev, configurations, tables_dir=None, models_dir=None, classifier_name="svm", selection_metric="f1_macro"):
    """Run stratified cross-validation in parallel and refit the best pipeline on all development data."""
    if selection_metric not in ["accuracy", "f1_macro"]:
        raise ValueError("selection_metric must be 'accuracy' or 'f1_macro'.")
    tables_dir = Path(tables_dir) if tables_dir is not None else TABLES_DIR
    models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 65)
    print(f"{dataset_name.upper()} - CROSS-VALIDATION")
    print("=" * 65)
    n_configurations = len(configurations)
    print(f"Configurations to evaluate: {n_configurations}")
    print(f"Cross-validation folds: {CV_FOLDS}")
    print(f"Expected model fits: {n_configurations * CV_FOLDS}")
    print(f"Model selection metric: {selection_metric}")
    print("Parallel workers: all available CPU cores")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
        "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    }
    search = GridSearchCV(
        estimator=create_candidate_pipeline(),
        param_grid={"candidate": [config["pipeline"] for config in configurations]},
        scoring=scoring,
        refit=selection_metric,
        cv=cv,
        n_jobs=-1,
        pre_dispatch="2*n_jobs",
        return_train_score=False,
        error_score="raise",
        verbose=2,
    )
    search_start_time = time.perf_counter()
    search.fit(X_dev, y_dev)
    total_search_time = time.perf_counter() - search_start_time
    cv_results = search.cv_results_
    results = []
    for index, parameters in enumerate(cv_results["params"]):
        candidate = parameters["candidate"]
        config_name = get_config_name(candidate, configurations)
        config = get_configuration(config_name, configurations)
        row = {
            "dataset": dataset_name,
            "configuration": config_name,
            "classifier_parameters": json.dumps(config["parameters"], default=str),
            "mean_fit_time_seconds": cv_results["mean_fit_time"][index],
            "std_fit_time_seconds": cv_results["std_fit_time"][index],
            "mean_accuracy": cv_results["mean_test_accuracy"][index],
            "std_accuracy": cv_results["std_test_accuracy"][index],
            "mean_precision_macro": cv_results["mean_test_precision_macro"][index],
            "std_precision_macro": cv_results["std_test_precision_macro"][index],
            "mean_recall_macro": cv_results["mean_test_recall_macro"][index],
            "std_recall_macro": cv_results["std_test_recall_macro"][index],
            "mean_f1_macro": cv_results["mean_test_f1_macro"][index],
            "std_f1_macro": cv_results["std_test_f1_macro"][index],
        }
        results.append(row)
    results_df = pd.DataFrame(results)
    sort_column = f"mean_{selection_metric}"
    results_df = results_df.sort_values(sort_column, ascending=False).reset_index(drop=True)
    results_df["rank"] = range(1, len(results_df) + 1)
    best_name = results_df.iloc[0]["configuration"]
    results_df["is_best"] = results_df["configuration"] == best_name
    results_df["selection_metric"] = selection_metric
    results_df["total_search_duration_seconds"] = total_search_time
    output_path = tables_dir / f"{dataset_name}_cv_results.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\nSaved CV results: {output_path}")
    print(f"Total CV search time: {total_search_time:.2f}s")
    print("\nBest CV configuration:")
    print(results_df.iloc[0].to_string())
    save_best_configuration_summary(dataset_name, "cv", results_df.iloc[0], classifier_name)
    best_model = search.best_estimator_
    save_model(best_model, dataset_name, "cv", models_dir)
    return results_df, best_model


# Run both experiments for one dataset
def train_svm_for_dataset(dataset_name, split):
    """Run holdout and CV experiments for one dataset using SVM."""
    X_dev = split["X_dev"]
    y_dev = split["y_dev"]
    configurations = get_svm_configurations(
        dataset_name, X_train=X_dev if dataset_name == "newspaper" else None,
    )
    print("\n" + "#" * 65)
    print(f"SVM: {dataset_name.upper()}")
    print("#" * 65)
    print(f"Available configurations: {len(configurations)}")
    selection_metric = "accuracy" if dataset_name == "speech" else "f1_macro"
    holdout_results, holdout_model = run_holdout_experiment(
        dataset_name, X_dev, y_dev, configurations,
        selection_metric=selection_metric,
    )
    cv_results, cv_model = run_cv_experiment(
        dataset_name, X_dev, y_dev, configurations,
        selection_metric=selection_metric,
    )
    return {
        "holdout_results": holdout_results,
        "cv_results": cv_results,
        "holdout_model": holdout_model,
        "cv_model": cv_model,
    }


# Main training function
def train_all_svm(splits):
    """Run SVM experiments on all four datasets."""
    create_directories()
    all_results = {}
    for dataset_name in ["eucalyptus", "newspaper", "speech", "voting"]:
        all_results[dataset_name] = train_svm_for_dataset(dataset_name, splits[dataset_name])
    print("\n" + "=" * 65)
    print("ALL SVM EXPERIMENTS COMPLETED")
    print("=" * 65)
    print(f"Results saved in: {TABLES_DIR}")
    print(f"Models saved in: {MODELS_DIR}")
    print(f"Best configurations saved in: {SUMMARY_DIR / 'svm_best_configurations.csv'}")
    return all_results


# Run directly
if __name__ == "__main__":
    from src.data_splitting import create_all_splits
    dataset_splits = create_all_splits()
    train_all_svm(dataset_splits)