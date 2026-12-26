import numpy as np
from functools import partial
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import (
    GaussianNB,
    CategoricalNB,
    MultinomialNB,
    ComplementNB,
)

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    build_newspaper_categorical_nb_preprocessor,
    build_speech_preprocessor,
    build_voting_categorical_nb_preprocessor,
    prepare_newspaper_features,
    convert_to_dense,
)

from sklearn.preprocessing import FunctionTransformer


# ============================================================
# HELPER: CREATE A COMPLETE NAIVE BAYES PIPELINE
# ============================================================

def create_nb_pipeline(preprocessor, classifier):
    """
    Combine preprocessing and a Naive Bayes classifier.
    """

    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])


# ============================================================
# EUCALYPTUS: GAUSSIAN NAIVE BAYES
# ============================================================

def get_eucalyptus_nb_configurations():
    """
    GaussianNB configurations for Eucalyptus.
    """

    configurations = []

    smoothing_values = [
        1e-10,
        1e-9,
        1e-8,
        1e-7,
    ]

    for value in smoothing_values:

        preprocessor = Pipeline([
            ("features", build_eucalyptus_preprocessor(scale=True)),
            ("dense", FunctionTransformer(
                convert_to_dense,
                validate=False
            ))
        ])

        classifier = GaussianNB(
            var_smoothing=value
        )

        configurations.append({
            "name": f"GaussianNB_var_smoothing_{value}",
            "pipeline": create_nb_pipeline(
                preprocessor,
                classifier
            ),
            "parameters": {
                "var_smoothing": value
            }
        })

    return configurations


# ============================================================
# NEWSPAPER: CATEGORICAL NAIVE BAYES
# ============================================================

def get_newspaper_nb_configurations(X_train):
    """
    CategoricalNB configurations for Newspaper Churn.

    The deterministic feature preparation is included in the
    pipeline so that the pipeline accepts the original X data.
    """

    configurations = []

    alpha_values = [0.1, 0.5, 1.0, 2.0]
    age_strategies = ["onehot", "midpoint"]

    for age_strategy in age_strategies:

        X_prepared = prepare_newspaper_features(
            X_train,
            age_strategy=age_strategy
        )

        for alpha in alpha_values:

            preprocessor = build_newspaper_categorical_nb_preprocessor(
                X_prepared,
                n_bins=5
            )

            preparation_step = FunctionTransformer(
                partial(
                    prepare_newspaper_features,
                    age_strategy=age_strategy
                ),
                validate=False
            )

            classifier = CategoricalNB(alpha=alpha)

            pipeline = Pipeline([
                ("feature_preparation", preparation_step),
                ("preprocessing", preprocessor),
                ("classifier", classifier)
            ])

            configurations.append({
                "name": (
                    f"CategoricalNB_age_{age_strategy}"
                    f"_alpha_{alpha}"
                ),
                "pipeline": pipeline,
                "parameters": {
                    "alpha": alpha,
                    "age_strategy": age_strategy,
                    "n_bins": 5
                }
            })

    return configurations


# ============================================================
# SPEECH: MULTINOMIAL AND COMPLEMENT NAIVE BAYES
# ============================================================

def get_speech_nb_configurations():
    """
    MultinomialNB and ComplementNB configurations for Speech.

    Compare:
    - Raw word counts
    - TF-IDF

    ComplementNB additionally compares norm=True and norm=False.
    """

    configurations = []

    alpha_values = [
        0.1,
        0.5,
        1.0,
        2.0,
    ]

    representations = [
        "raw",
        "tfidf",
    ]

    for representation in representations:

        preprocessor = build_speech_preprocessor(
            method=representation,
            selection="none"
        )

        # Multinomial Naive Bayes
        for alpha in alpha_values:

            classifier = MultinomialNB(
                alpha=alpha
            )

            configurations.append({
                "name": (
                    f"MultinomialNB_{representation}"
                    f"_alpha_{alpha}"
                ),
                "pipeline": create_nb_pipeline(
                    preprocessor,
                    classifier
                ),
                "parameters": {
                    "alpha": alpha,
                    "representation": representation
                }
            })

        # Complement Naive Bayes
        for alpha in alpha_values:

            for norm in [False, True]:

                classifier = ComplementNB(
                    alpha=alpha,
                    norm=norm
                )

                configurations.append({
                    "name": (
                        f"ComplementNB_{representation}"
                        f"_alpha_{alpha}_norm_{norm}"
                    ),
                    "pipeline": create_nb_pipeline(
                        preprocessor,
                        classifier
                    ),
                    "parameters": {
                        "alpha": alpha,
                        "norm": norm,
                        "representation": representation
                    }
                })

    return configurations


# ============================================================
# PARLIAMENT VOTING: CATEGORICAL NAIVE BAYES
# ============================================================

def get_voting_nb_configurations():
    """
    CategoricalNB configurations for Parliament Voting.
    """

    configurations = []

    alpha_values = [
        0.1,
        0.5,
        1.0,
        2.0,
    ]

    for alpha in alpha_values:

        preprocessor = build_voting_categorical_nb_preprocessor()

        classifier = CategoricalNB(
            alpha=alpha
        )

        configurations.append({
            "name": f"CategoricalNB_alpha_{alpha}",
            "pipeline": create_nb_pipeline(
                preprocessor,
                classifier
            ),
            "parameters": {
                "alpha": alpha,
                "unknown_strategy": "category"
            }
        })

    return configurations


# ============================================================
# PUBLIC FUNCTION: GET CONFIGURATIONS FOR A DATASET
# ============================================================

def get_naive_bayes_configurations(dataset_name, X_train=None):
    """
    Return all Naive Bayes experiment configurations
    for the requested dataset.
    """

    if dataset_name == "eucalyptus":
        return get_eucalyptus_nb_configurations()

    elif dataset_name == "newspaper":
        if X_train is None:
            raise ValueError(
                "X_train is required for Newspaper configurations."
            )

        return get_newspaper_nb_configurations(X_train)

    elif dataset_name == "speech":
        return get_speech_nb_configurations()

    elif dataset_name == "voting":
        return get_voting_nb_configurations()

    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )