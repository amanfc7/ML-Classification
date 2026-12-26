
from functools import partial

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    prepare_newspaper_features,
    build_newspaper_preprocessor,
    build_speech_preprocessor,
    build_voting_preprocessor,
)


def create_svm_pipeline(preprocessor, classifier):
    """Create a complete preprocessing and SVM pipeline."""
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier),
    ])


def get_eucalyptus_svm_configurations():
    """Create SVM configurations for the Eucalyptus dataset."""
    configurations = []

    for kernel in ["linear", "rbf"]:
        for C in [0.1, 1.0, 10.0]:

            preprocessor = build_eucalyptus_preprocessor(scale=True)

            classifier = SVC(
                kernel=kernel,
                C=C,
                gamma="scale",
            )

            configurations.append({
                "name": f"SVC_{kernel}_C_{C}",
                "pipeline": create_svm_pipeline(
                    preprocessor,
                    classifier,
                ),
                "parameters": {
                    "kernel": kernel,
                    "C": C,
                    "gamma": "scale",
                },
            })

    return configurations


def get_newspaper_svm_configurations(X_train):
    """Create linear SVM configurations for Newspaper Churn."""
    configurations = []

    for age_strategy in ["onehot", "midpoint"]:

        X_prepared = prepare_newspaper_features(
            X_train,
            age_strategy=age_strategy,
        )

        preprocessor = build_newspaper_preprocessor(
            X_prepared,
            scale=True,
        )

        preparation_step = Pipeline([
            (
                "feature_preparation",
                partial(
                    prepare_newspaper_features,
                    age_strategy=age_strategy,
                ),
            )
        ])

        for C in [0.1, 1.0, 10.0]:

            classifier = LinearSVC(
                C=C,
                max_iter=20000,
                random_state=42,
            )

            pipeline = Pipeline([
                ("feature_preparation", preparation_step),
                ("preprocessing", preprocessor),
                ("classifier", classifier),
            ])

            configurations.append({
                "name": f"LinearSVC_age_{age_strategy}_C_{C}",
                "pipeline": pipeline,
                "parameters": {
                    "age_strategy": age_strategy,
                    "C": C,
                    "max_iter": 20000,
                },
            })

    return configurations


def get_speech_svm_configurations():
    """Create linear and RBF SVM configurations for Speech Authorship."""
    configurations = []

    # Linear SVM configurations
    for representation in ["raw", "normalize", "tfidf"]:

        for C in [0.1, 1.0, 10.0]:

            preprocessor = build_speech_preprocessor(
                method=representation,
                selection="none",
            )

            classifier = LinearSVC(
                C=C,
                max_iter=20000,
                random_state=42,
            )

            configurations.append({
                "name": (
                    f"LinearSVC_{representation}_C_{C}"
                ),
                "pipeline": create_svm_pipeline(
                    preprocessor,
                    classifier,
                ),
                "parameters": {
                    "representation": representation,
                    "kernel": "linear",
                    "C": C,
                    "max_iter": 20000,
                },
            })

    # RBF SVM configurations
    for representation in ["normalize", "tfidf"]:

        for C in [1.0, 10.0]:

            preprocessor = build_speech_preprocessor(
                method=representation,
                selection="none",
            )

            classifier = SVC(
                kernel="rbf",
                C=C,
                gamma="scale",
            )

            configurations.append({
                "name": (
                    f"SVC_rbf_{representation}_C_{C}"
                ),
                "pipeline": create_svm_pipeline(
                    preprocessor,
                    classifier,
                ),
                "parameters": {
                    "representation": representation,
                    "kernel": "rbf",
                    "C": C,
                    "gamma": "scale",
                },
            })

    return configurations


def get_voting_svm_configurations():
    """Create SVM configurations for Parliament Voting."""
    configurations = []

    for unknown_strategy in ["category", "most_frequent"]:

        for kernel in ["linear", "rbf"]:

            for C in [0.1, 1.0, 10.0]:

                preprocessor = build_voting_preprocessor(
                    unknown_strategy=unknown_strategy,
                )

                classifier = SVC(
                    kernel=kernel,
                    C=C,
                    gamma="scale",
                )

                configurations.append({
                    "name": (
                        f"SVC_{kernel}_unknown_"
                        f"{unknown_strategy}_C_{C}"
                    ),
                    "pipeline": create_svm_pipeline(
                        preprocessor,
                        classifier,
                    ),
                    "parameters": {
                        "kernel": kernel,
                        "C": C,
                        "gamma": "scale",
                        "unknown_strategy": unknown_strategy,
                    },
                })

    return configurations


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
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )
