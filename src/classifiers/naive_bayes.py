
from functools import partial

from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB, CategoricalNB, MultinomialNB, ComplementNB
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    build_eucalyptus_categorical_nb_preprocessor,
    build_newspaper_categorical_nb_preprocessor,
    build_speech_preprocessor,
    build_voting_categorical_nb_preprocessor,
    prepare_newspaper_features,
    convert_to_dense,
    replace_unknown_with_nan,
)

# Helper: Create a complete Naive Bayes pipeline
def create_nb_pipeline(preprocessor, classifier):
    """Combine preprocessing and a Naive Bayes classifier."""
    return Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier),
    ])

# Eucalyptus: GaussianNB and CategoricalNB
def get_eucalyptus_nb_configurations(X_train):
    """Generate GaussianNB and CategoricalNB configurations for Eucalyptus."""
    configurations = []
    # GaussianNB configurations
    smoothing_values = [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3]
    for scale in [True, False]:
        for value in smoothing_values:
            preprocessor = Pipeline([
                ("features", build_eucalyptus_preprocessor(scale=scale)),
                ("dense", FunctionTransformer(convert_to_dense, validate=False)),
            ])
            classifier = GaussianNB(var_smoothing=value)
            configurations.append({
                "name": f"GaussianNB_scale_{scale}_var_smoothing_{value}",
                "pipeline": create_nb_pipeline(preprocessor, classifier),
                "parameters": {
                    "classifier": "GaussianNB",
                    "scale": scale,
                    "var_smoothing": value,
                },
            })
    # CategoricalNB configurations
    categorical_alpha_values = [
        0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0
    ]
    bin_values = [3, 5, 6, 7, 8, 9, 10, 12, 15, 20]
    fit_prior_values = [True, False]
    for n_bins in bin_values:
        preprocessor = build_eucalyptus_categorical_nb_preprocessor(
            X_train, n_bins=n_bins,
        )
        for alpha in categorical_alpha_values:
            for fit_prior in fit_prior_values:
                classifier = CategoricalNB(
                    alpha=alpha,
                    fit_prior=fit_prior,
                )
                configurations.append({
                    "name": (
                        f"CategoricalNB_bins_{n_bins}"
                        f"_alpha_{alpha}_fit_prior_{fit_prior}"
                    ),
                    "pipeline": create_nb_pipeline(preprocessor, classifier),
                    "parameters": {
                        "classifier": "CategoricalNB",
                        "n_bins": n_bins,
                        "alpha": alpha,
                        "fit_prior": fit_prior,
                    },
                })
    return configurations

# Newspaper: CategoricalNB
def get_newspaper_nb_configurations(X_train):
    """Generate CategoricalNB configurations for Newspaper Churn."""
    configurations = []
    alpha_values = [
        0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0
    ]
    age_strategies = ["onehot", "midpoint"]
    bin_values = [3, 5, 6, 7, 8, 9, 10, 12, 15, 20]
    fit_prior_values = [True, False]
    for age_strategy in age_strategies:
        X_prepared = prepare_newspaper_features(
            X_train, age_strategy=age_strategy,
        )
        for n_bins in bin_values:
            preprocessor = build_newspaper_categorical_nb_preprocessor(
                X_prepared, n_bins=n_bins,
            )
            preparation_step = FunctionTransformer(
                partial(
                    prepare_newspaper_features,
                    age_strategy=age_strategy,
                ),
                validate=False,
            )
            for alpha in alpha_values:
                for fit_prior in fit_prior_values:
                    classifier = CategoricalNB(
                        alpha=alpha,
                        fit_prior=fit_prior,
                    )
                    pipeline = Pipeline([
                        ("feature_preparation", preparation_step),
                        ("preprocessing", preprocessor),
                        ("classifier", classifier),
                    ])
                    configurations.append({
                        "name": (
                            f"CategoricalNB_age_{age_strategy}"
                            f"_bins_{n_bins}_alpha_{alpha}"
                            f"_fit_prior_{fit_prior}"
                        ),
                        "pipeline": pipeline,
                        "parameters": {
                            "classifier": "CategoricalNB",
                            "alpha": alpha,
                            "age_strategy": age_strategy,
                            "n_bins": n_bins,
                            "fit_prior": fit_prior,
                        },
                    })
    return configurations

# Speech: MultinomialNB and ComplementNB
def get_speech_nb_configurations():
    """Generate MultinomialNB and ComplementNB configurations for Speech."""
    configurations = []
    alpha_values = [
        0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0
    ]
    fit_prior_values = [True, False]
    representations = ["raw", "normalize", "tfidf"]
    # Baseline configurations without feature selection
    for representation in representations:
        preprocessor = build_speech_preprocessor(
            method=representation,
            selection="none",
        )
        for alpha in alpha_values:
            for fit_prior in fit_prior_values:
                classifier = MultinomialNB(
                    alpha=alpha,
                    fit_prior=fit_prior,
                )
                configurations.append({
                    "name": (
                        f"MultinomialNB_{representation}"
                        f"_alpha_{alpha}_fit_prior_{fit_prior}"
                    ),
                    "pipeline": create_nb_pipeline(preprocessor, classifier),
                    "parameters": {
                        "classifier": "MultinomialNB",
                        "alpha": alpha,
                        "representation": representation,
                        "fit_prior": fit_prior,
                        "feature_selection": "none",
                        "n_features": 10000,
                    },
                })
                for norm in [False, True]:
                    complement = ComplementNB(
                        alpha=alpha,
                        norm=norm,
                        fit_prior=fit_prior,
                    )
                    configurations.append({
                        "name": (
                            f"ComplementNB_{representation}"
                            f"_alpha_{alpha}_norm_{norm}"
                            f"_fit_prior_{fit_prior}"
                        ),
                        "pipeline": create_nb_pipeline(preprocessor, complement),
                        "parameters": {
                            "classifier": "ComplementNB",
                            "alpha": alpha,
                            "norm": norm,
                            "representation": representation,
                            "fit_prior": fit_prior,
                            "feature_selection": "none",
                            "n_features": 10000,
                        },
                    })
    # Feature-selection configurations around the previous best:
    # raw counts + chi2 + 1000 features + alpha=0.1
    selected_feature_values = [
        500, 750, 1000, 1250, 1500, 2000, 3000, 5000
    ]
    selection_methods = ["chi2", "mutual_info"]
    for selection in selection_methods:
        for k in selected_feature_values:
            preprocessor = build_speech_preprocessor(
                method="raw",
                selection=selection,
                k=k,
            )
            for alpha in alpha_values:
                for fit_prior in fit_prior_values:
                    classifier = MultinomialNB(
                        alpha=alpha,
                        fit_prior=fit_prior,
                    )
                    configurations.append({
                        "name": (
                            f"MultinomialNB_raw_{selection}_{k}"
                            f"_alpha_{alpha}_fit_prior_{fit_prior}"
                        ),
                        "pipeline": create_nb_pipeline(preprocessor, classifier),
                        "parameters": {
                            "classifier": "MultinomialNB",
                            "alpha": alpha,
                            "representation": "raw",
                            "fit_prior": fit_prior,
                            "feature_selection": selection,
                            "n_features": k,
                        },
                    })
                    for norm in [False, True]:
                        complement = ComplementNB(
                            alpha=alpha,
                            norm=norm,
                            fit_prior=fit_prior,
                        )
                        configurations.append({
                            "name": (
                                f"ComplementNB_raw_{selection}_{k}"
                                f"_alpha_{alpha}_norm_{norm}"
                                f"_fit_prior_{fit_prior}"
                            ),
                            "pipeline": create_nb_pipeline(preprocessor, complement),
                            "parameters": {
                                "classifier": "ComplementNB",
                                "alpha": alpha,
                                "norm": norm,
                                "representation": "raw",
                                "fit_prior": fit_prior,
                                "feature_selection": selection,
                                "n_features": k,
                            },
                        })
    return configurations

# Parliament Voting: CategoricalNB
def get_voting_nb_configurations():
    """Generate CategoricalNB configurations using most-frequent imputation."""
    configurations = []
    # Dense exploration around the previous best alpha values.
    alpha_values = [
        0.0001, 0.0003, 0.001, 0.003, 0.005,
        0.01, 0.015, 0.025, 0.035, 0.05,
        0.075, 0.1, 0.15, 0.2, 0.3,
        0.5, 0.75, 1.0, 1.5, 2.0,
        3.0, 5.0, 10.0
    ]
    fit_prior_values = [True, False]
    categorical_preprocessor = build_voting_categorical_nb_preprocessor()
    preprocessor = Pipeline([
        (
            "replace_unknown",
            FunctionTransformer(
                replace_unknown_with_nan,
                validate=False,
            ),
        ),
        ("categorical", categorical_preprocessor),
    ])
    for alpha in alpha_values:
        for fit_prior in fit_prior_values:
            classifier = CategoricalNB(
                alpha=alpha,
                fit_prior=fit_prior,
            )
            configurations.append({
                "name": (
                    f"CategoricalNB_unknown_most_frequent"
                    f"_alpha_{alpha}_fit_prior_{fit_prior}"
                ),
                "pipeline": create_nb_pipeline(
                    preprocessor, classifier,
                ),
                "parameters": {
                    "classifier": "CategoricalNB",
                    "alpha": alpha,
                    "unknown_strategy": "most_frequent",
                    "fit_prior": fit_prior,
                },
            })
    return configurations

# Public function to get configurations for any dataset
def get_naive_bayes_configurations(dataset_name, X_train=None):
    """Return all Naive Bayes configurations for the requested dataset."""
    if dataset_name == "eucalyptus":
        if X_train is None:
            raise ValueError("X_train is required for Eucalyptus configurations.")
        return get_eucalyptus_nb_configurations(X_train)
    elif dataset_name == "newspaper":
        if X_train is None:
            raise ValueError("X_train is required for Newspaper configurations.")
        return get_newspaper_nb_configurations(X_train)
    elif dataset_name == "speech":
        return get_speech_nb_configurations()
    elif dataset_name == "voting":
        return get_voting_nb_configurations()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
