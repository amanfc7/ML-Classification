
from functools import partial

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    prepare_newspaper_features,
    build_newspaper_preprocessor,
    build_speech_preprocessor,
    build_voting_preprocessor
)


RANDOM_STATE = 42

# Shared hyperparameter ranges
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

CLASS_WEIGHTS = [None, "balanced"]

GAMMA_VALUES = [
    "scale",
    0.0001,
    0.001,
    0.01,
    0.1,
    1.0,
    10.0
]


def create_svm_pipeline(preprocessor, classifier):
    """Create a complete preprocessing and SVM pipeline."""

    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier),
    ])


# ============================================================
# Eucalyptus
# ============================================================

def get_eucalyptus_svm_configurations():
    """
    Extended SVM configurations for Eucalyptus.

    Compare:
    - Linear and RBF kernels
    - Wide range of C values
    - RBF gamma values
    - Class weights
    """

    configurations = []

    for kernel in ["linear", "rbf"]:

        for C in C_VALUES:

            for class_weight in CLASS_WEIGHTS:

                if kernel == "linear":
                    gamma_values = [None]
                else:
                    gamma_values = GAMMA_VALUES

                for gamma in gamma_values:

                    preprocessor = build_eucalyptus_preprocessor(
                        scale=True
                    )

                    classifier_params = {
                        "kernel": kernel,
                        "C": C,
                        "class_weight": class_weight,
                    }

                    if gamma is not None:
                        classifier_params["gamma"] = gamma

                    classifier = SVC(**classifier_params)

                    name = (
                        f"SVC_{kernel}"
                        f"_C_{C}"
                        f"_gamma_{gamma}"
                        f"_weight_{class_weight}"
                    )

                    configurations.append({
                        "name": name,

                        "pipeline": create_svm_pipeline(
                            preprocessor,
                            classifier
                        ),

                        "parameters": {
                            "kernel": kernel,
                            "C": C,
                            "gamma": gamma,
                            "class_weight": class_weight,
                        },
                    })

    return configurations


# ============================================================
# Newspaper Churn
# ============================================================

def get_newspaper_svm_configurations(X_train):
    """
    Extended LinearSVC configurations for Newspaper Churn.

    Compare:
    - Age representation: one-hot / midpoint
    - Wide range of C values
    - Class weighting
    - Hinge and squared-hinge losses
    """

    configurations = []

    for age_strategy in ["onehot", "midpoint"]:

        X_prepared = prepare_newspaper_features(
            X_train,
            age_strategy=age_strategy
        )

        preprocessor = build_newspaper_preprocessor(
            X_prepared,
            scale=True
        )

        preparation_step = FunctionTransformer(
            partial(
                prepare_newspaper_features,
                age_strategy=age_strategy
            ),
            validate=False
        )

        for C in C_VALUES:

            for class_weight in CLASS_WEIGHTS:

                for loss in ["hinge", "squared_hinge"]:

                    classifier = LinearSVC(
                        C=C,
                        class_weight=class_weight,
                        loss=loss,
                        dual=True,
                        max_iter=50000,
                        tol=1e-4,
                        random_state=RANDOM_STATE
                    )

                    pipeline = Pipeline([
                        ("feature_preparation", preparation_step),
                        ("preprocessing", preprocessor),
                        ("classifier", classifier),
                    ])

                    name = (
                        f"LinearSVC"
                        f"_age_{age_strategy}"
                        f"_C_{C}"
                        f"_weight_{class_weight}"
                        f"_loss_{loss}"
                    )

                    configurations.append({
                        "name": name,

                        "pipeline": pipeline,

                        "parameters": {
                            "age_strategy": age_strategy,
                            "kernel": "linear",
                            "C": C,
                            "class_weight": class_weight,
                            "loss": loss,
                            "dual": True,
                            "max_iter": 50000,
                            "tol": 1e-4,
                        },
                    })

    return configurations


# ============================================================
# Speech Authorship
# ============================================================

def get_speech_svm_configurations():
    """
    Extended SVM configurations for Speech Authorship.

    Linear SVM:
    - Raw word counts
    - L2-normalized counts
    - TF-IDF
    - Different C values
    - Different loss functions

    RBF SVM:
    - L2-normalized counts
    - TF-IDF
    - Different C and gamma values
    """

    configurations = []

    # --------------------------------------------------------
    # Linear SVM
    # --------------------------------------------------------

    for representation in [
        "raw",
        "normalize",
        "tfidf",
    ]:

        for C in C_VALUES:

            for class_weight in CLASS_WEIGHTS:

                for loss in ["hinge", "squared_hinge"]:

                    preprocessor = build_speech_preprocessor(
                        method=representation,
                        selection="none"
                    )

                    classifier = LinearSVC(
                        C=C,
                        class_weight=class_weight,
                        loss=loss,
                        dual=True,
                        max_iter=50000,
                        tol=1e-4,
                        random_state=RANDOM_STATE
                    )

                    configurations.append({
                        "name": (
                            f"LinearSVC"
                            f"_{representation}"
                            f"_C_{C}"
                            f"_weight_{class_weight}"
                            f"_loss_{loss}"
                        ),

                        "pipeline": create_svm_pipeline(
                            preprocessor,
                            classifier
                        ),

                        "parameters": {
                            "representation": representation,
                            "kernel": "linear",
                            "C": C,
                            "class_weight": class_weight,
                            "loss": loss,
                            "dual": True,
                            "max_iter": 50000,
                            "tol": 1e-4,
                        },
                    })

    # --------------------------------------------------------
    # RBF SVM
    # --------------------------------------------------------

    for representation in [
        "normalize",
        "tfidf",
    ]:

        for C in [0.01, 0.1, 1.0, 10.0, 100.0]:

            for gamma in GAMMA_VALUES:

                for class_weight in CLASS_WEIGHTS:

                    preprocessor = build_speech_preprocessor(
                        method=representation,
                        selection="none"
                    )

                    classifier = SVC(
                        kernel="rbf",
                        C=C,
                        gamma=gamma,
                        class_weight=class_weight
                    )

                    configurations.append({
                        "name": (
                            f"SVC_rbf"
                            f"_{representation}"
                            f"_C_{C}"
                            f"_gamma_{gamma}"
                            f"_weight_{class_weight}"
                        ),

                        "pipeline": create_svm_pipeline(
                            preprocessor,
                            classifier
                        ),

                        "parameters": {
                            "representation": representation,
                            "kernel": "rbf",
                            "C": C,
                            "gamma": gamma,
                            "class_weight": class_weight,
                        },
                    })

    return configurations


# ============================================================
# Parliament Voting
# ============================================================

def get_voting_svm_configurations():
    """
    Extended SVM configurations for Parliament Voting.

    Compare:
    - Unknown values: separate category / most frequent
    - Linear and RBF kernels
    - C values
    - Gamma values for RBF
    - Class weighting
    """

    configurations = []

    for unknown_strategy in [
        "category",
        "most_frequent",
    ]:

        for kernel in [
            "linear",
            "rbf",
        ]:

            for C in C_VALUES:

                for class_weight in CLASS_WEIGHTS:

                    if kernel == "linear":
                        gamma_values = [None]
                    else:
                        gamma_values = GAMMA_VALUES

                    for gamma in gamma_values:

                        preprocessor = build_voting_preprocessor(
                            unknown_strategy=unknown_strategy
                        )

                        classifier_params = {
                            "kernel": kernel,
                            "C": C,
                            "class_weight": class_weight,
                        }

                        if gamma is not None:
                            classifier_params["gamma"] = gamma

                        classifier = SVC(**classifier_params)

                        name = (
                            f"SVC_{kernel}"
                            f"_unknown_{unknown_strategy}"
                            f"_C_{C}"
                            f"_gamma_{gamma}"
                            f"_weight_{class_weight}"
                        )

                        configurations.append({
                            "name": name,

                            "pipeline": create_svm_pipeline(
                                preprocessor,
                                classifier
                            ),

                            "parameters": {
                                "kernel": kernel,
                                "C": C,
                                "gamma": gamma,
                                "class_weight": class_weight,
                                "unknown_strategy": unknown_strategy,
                            },
                        })

    return configurations


# ============================================================
# General configuration selector
# ============================================================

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
