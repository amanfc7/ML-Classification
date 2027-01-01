
from functools import partial
from itertools import product

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    prepare_newspaper_features,
    build_newspaper_preprocessor,
    build_speech_preprocessor,
    build_voting_preprocessor,
)

RANDOM_STATE = 42
CLASS_WEIGHTS = [None, "balanced"]


def create_svm_pipeline(preprocessor, classifier):
    """Create a complete preprocessing and SVM pipeline."""
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier),
    ])


# Eucalyptus

def get_eucalyptus_svm_configurations():
    """
    Refined Eucalyptus SVM search.

    Focus:
    - Linear and RBF kernels
    - Previously successful CV and holdout configurations
    - C, gamma, tolerance and shrinking
    - Class weighting
    """
    candidates = []

    for kernel, C, class_weight, tol, shrinking in product(
        ["linear", "rbf"],
        [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
        CLASS_WEIGHTS,
        [1e-3, 1e-4],
        [True, False],
    ):
        gamma_values = (
            [None]
            if kernel == "linear"
            else ["scale", 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
        )

        for gamma in gamma_values:
            candidates.append({
                "kernel": kernel,
                "C": C,
                "gamma": gamma,
                "class_weight": class_weight,
                "tol": tol,
                "shrinking": shrinking,
            })

    configurations = []

    for params in candidates:
        preprocessor = build_eucalyptus_preprocessor(scale=True)

        classifier_params = {
            "kernel": params["kernel"],
            "C": params["C"],
            "class_weight": params["class_weight"],
            "tol": params["tol"],
            "shrinking": params["shrinking"],
        }

        if params["gamma"] is not None:
            classifier_params["gamma"] = params["gamma"]

        classifier = SVC(**classifier_params)

        name = (
            f"SVC_{params['kernel']}"
            f"_C_{params['C']}"
            f"_gamma_{params['gamma']}"
            f"_weight_{params['class_weight']}"
            f"_tol_{params['tol']}"
            f"_shrinking_{params['shrinking']}"
        )

        configurations.append({
            "name": name,
            "pipeline": create_svm_pipeline(preprocessor, classifier),
            "parameters": params.copy(),
        })

    return configurations


# Newspaper Churn

def get_newspaper_svm_configurations(X_train):
    """
    Refined LinearSVC search for Newspaper Churn.

    Focus:
    - One-hot and midpoint Age representations
    - C values around previously successful configurations
    - Hinge and squared-hinge losses
    - Valid dual settings
    - Class weighting and convergence tolerances
    """
    candidates = []

    c_values = [
        0.001, 0.003, 0.01, 0.03, 0.1, 0.3,
        1.0, 3.0, 10.0, 30.0, 100.0, 300.0,
        1000.0, 3000.0, 10000.0,
    ]

    for age_strategy, C, class_weight, loss, tol, dual in product(
        ["onehot", "midpoint"],
        c_values,
        CLASS_WEIGHTS,
        ["hinge", "squared_hinge"],
        [1e-3, 1e-4, 1e-5],
        [True, False],
    ):
        if loss == "hinge" and not dual:
            continue

        candidates.append({
            "age_strategy": age_strategy,
            "C": C,
            "class_weight": class_weight,
            "loss": loss,
            "tol": tol,
            "dual": dual,
        })

    configurations = []

    for params in candidates:
        age_strategy = params["age_strategy"]

        preparation_step = FunctionTransformer(
            partial(
                prepare_newspaper_features,
                age_strategy=age_strategy,
            ),
            validate=False,
        )

        X_prepared = prepare_newspaper_features(
            X_train,
            age_strategy=age_strategy,
        )

        preprocessor = build_newspaper_preprocessor(
            X_prepared,
            scale=True,
        )

        classifier = LinearSVC(
            C=params["C"],
            class_weight=params["class_weight"],
            loss=params["loss"],
            dual=params["dual"],
            max_iter=50000,
            tol=params["tol"],
            random_state=RANDOM_STATE,
        )

        pipeline = Pipeline([
            ("feature_preparation", preparation_step),
            ("preprocessing", preprocessor),
            ("classifier", classifier),
        ])

        name = (
            f"LinearSVC_age_{age_strategy}"
            f"_C_{params['C']}"
            f"_weight_{params['class_weight']}"
            f"_loss_{params['loss']}"
            f"_dual_{params['dual']}"
            f"_tol_{params['tol']}"
        )

        configurations.append({
            "name": name,
            "pipeline": pipeline,
            "parameters": {
                "age_strategy": age_strategy,
                "kernel": "linear",
                "C": params["C"],
                "class_weight": params["class_weight"],
                "loss": params["loss"],
                "dual": params["dual"],
                "max_iter": 50000,
                "tol": params["tol"],
            },
        })

    return configurations


# Speech Authorship

def get_speech_svm_configurations():
    """
    Refined SVM search for Speech Authorship.

    Focus:
    - TF-IDF LinearSVC as the primary approach
    - C values around the best-performing C=10 configuration
    - Raw and normalized count comparisons
    - Chi-squared feature selection
    - Limited RBF experiments
    - Class weighting, loss, dual and tolerance comparisons
    """
    candidates = []

    # Linear SVM without feature selection.
    for representation, C, class_weight, loss, sublinear_tf, tol, dual in product(
        ["tfidf", "raw", "normalize"],
        [0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
        CLASS_WEIGHTS,
        ["hinge", "squared_hinge"],
        [False, True],
        [1e-3, 1e-4],
        [True, False],
    ):
        if representation != "tfidf" and sublinear_tf:
            continue
        if loss == "hinge" and not dual:
            continue

        candidates.append({
            "representation": representation,
            "selection": "none",
            "k": None,
            "C": C,
            "class_weight": class_weight,
            "loss": loss,
            "sublinear_tf": sublinear_tf,
            "kernel": "linear",
            "tol": tol,
            "dual": dual,
        })

    # Linear SVM with chi-squared feature selection.
    for representation, k, C, class_weight, loss, tol, dual in product(
        ["tfidf", "raw"],
        [8000, 6000, 5000, 4000, 2000, 1000, 500],
        [0.1, 1.0, 10.0, 100.0],
        CLASS_WEIGHTS,
        ["hinge", "squared_hinge"],
        [1e-3, 1e-4],
        [True, False],
    ):
        if loss == "hinge" and not dual:
            continue

        candidates.append({
            "representation": representation,
            "selection": "chi2",
            "k": k,
            "C": C,
            "class_weight": class_weight,
            "loss": loss,
            "sublinear_tf": False,
            "kernel": "linear",
            "tol": tol,
            "dual": dual,
        })

    # RBF SVM: limited search, retaining useful comparisons.
    for representation, C, gamma, class_weight, tol, shrinking in product(
        ["tfidf", "normalize"],
        [0.1, 1.0, 10.0, 100.0],
        ["scale", "auto", 0.0001, 0.001, 0.01, 0.1],
        CLASS_WEIGHTS,
        [1e-3, 1e-4],
        [True, False],
    ):
        candidates.append({
            "representation": representation,
            "selection": "none",
            "k": None,
            "C": C,
            "class_weight": class_weight,
            "loss": None,
            "sublinear_tf": False,
            "kernel": "rbf",
            "gamma": gamma,
            "tol": tol,
            "shrinking": shrinking,
        })

    configurations = []

    for params in candidates:
        preprocessor = build_speech_preprocessor(
            method=params["representation"],
            selection=params["selection"],
            k=params["k"] if params["k"] is not None else 1000,
            sublinear_tf=params["sublinear_tf"],
        )

        if params["kernel"] == "linear":
            classifier = LinearSVC(
                C=params["C"],
                class_weight=params["class_weight"],
                loss=params["loss"],
                dual=params["dual"],
                max_iter=50000,
                tol=params["tol"],
                random_state=RANDOM_STATE,
            )
        else:
            classifier = SVC(
                kernel="rbf",
                C=params["C"],
                gamma=params["gamma"],
                class_weight=params["class_weight"],
                tol=params["tol"],
                shrinking=params["shrinking"],
            )

        pipeline = create_svm_pipeline(preprocessor, classifier)

        name = (
            f"SVM_{params['kernel']}_{params['representation']}"
            f"_{params['selection']}_{params['k']}"
            f"_C_{params['C']}"
            f"_weight_{params['class_weight']}"
            f"_loss_{params['loss']}"
            f"_gamma_{params.get('gamma')}"
            f"_sublinear_{params['sublinear_tf']}"
            f"_tol_{params['tol']}"
        )

        configurations.append({
            "name": name,
            "pipeline": pipeline,
            "parameters": {
                "representation": params["representation"],
                "kernel": params["kernel"],
                "C": params["C"],
                "gamma": params.get("gamma"),
                "class_weight": params["class_weight"],
                "loss": params["loss"],
                "feature_selection": params["selection"],
                "n_features": params["k"] or 10000,
                "sublinear_tf": params["sublinear_tf"],
                "dual": params.get("dual"),
                "tol": params["tol"],
                "shrinking": params.get("shrinking"),
                "max_iter": 50000 if params["kernel"] == "linear" else None,
            },
        })

    return configurations


# Parliament Voting

def get_voting_svm_configurations():
    """
    Refined SVM search for Parliament Voting.

    Focus:
    - Most-frequent imputation of unknown values
    - Linear and RBF kernels
    - Best CV RBF and holdout linear configurations
    - Wider C and gamma values
    - Class weighting, tolerance and shrinking
    """
    candidates = []

    for kernel, C, class_weight, tol, shrinking in product(
        ["linear", "rbf"],
        [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0],
        CLASS_WEIGHTS,
        [1e-3, 1e-4, 1e-5],
        [True, False],
    ):
        gamma_values = (
            [None]
            if kernel == "linear"
            else ["scale", "auto", 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
        )

        for gamma in gamma_values:
            candidates.append({
                "kernel": kernel,
                "C": C,
                "gamma": gamma,
                "class_weight": class_weight,
                "unknown_strategy": "most_frequent",
                "tol": tol,
                "shrinking": shrinking,
            })

    configurations = []

    for params in candidates:
        preprocessor = build_voting_preprocessor(
            unknown_strategy="most_frequent",
        )

        classifier_params = {
            "kernel": params["kernel"],
            "C": params["C"],
            "class_weight": params["class_weight"],
            "tol": params["tol"],
            "shrinking": params["shrinking"],
        }

        if params["gamma"] is not None:
            classifier_params["gamma"] = params["gamma"]

        classifier = SVC(**classifier_params)

        name = (
            f"SVC_{params['kernel']}"
            f"_unknown_{params['unknown_strategy']}"
            f"_C_{params['C']}"
            f"_gamma_{params['gamma']}"
            f"_weight_{params['class_weight']}"
            f"_tol_{params['tol']}"
            f"_shrinking_{params['shrinking']}"
        )

        configurations.append({
            "name": name,
            "pipeline": create_svm_pipeline(preprocessor, classifier),
            "parameters": params.copy(),
        })

    return configurations


# General configuration selector

def get_svm_configurations(dataset_name, X_train=None):
    """Return all SVM configurations for a given dataset."""
    if dataset_name == "eucalyptus":
        return get_eucalyptus_svm_configurations()
    elif dataset_name == "newspaper":
        if X_train is None:
            raise ValueError(
                "X_train is required for Newspaper SVM configurations."
            )
        return get_newspaper_svm_configurations(X_train)
    elif dataset_name == "speech":
        return get_speech_svm_configurations()
    elif dataset_name == "voting":
        return get_voting_svm_configurations()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
