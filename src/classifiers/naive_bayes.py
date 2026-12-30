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
    """
    Configurations for Eucalyptus.
    GaussianNB:
        - Compare scaling on/off.
        - Compare several var_smoothing values.
    CategoricalNB:
        - Discretise numerical features.
        - Compare different numbers of bins and alpha values.
    """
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
    categorical_alpha_values = [0.1, 1.0, 10.0]
    bin_values = [3, 5, 8]
    for n_bins in bin_values:
        preprocessor = build_eucalyptus_categorical_nb_preprocessor(
            X_train, n_bins=n_bins,
        )
        for alpha in categorical_alpha_values:
            classifier = CategoricalNB(alpha=alpha, fit_prior=True)
            configurations.append({
                "name": f"CategoricalNB_bins_{n_bins}_alpha_{alpha}",
                "pipeline": create_nb_pipeline(preprocessor, classifier),
                "parameters": {
                    "classifier": "CategoricalNB",
                    "n_bins": n_bins,
                    "alpha": alpha,
                    "fit_prior": True,
                },
            })
    return configurations

# Newspaper: CategoricalNB

def get_newspaper_nb_configurations(X_train):
    """
    CategoricalNB configurations for Newspaper Churn.
    Compare:
        - Age range as a categorical or numerical feature.
        - Different numbers of numerical bins.
        - Different smoothing values.
        - Learned or uniform class priors.
    """
    configurations = []
    alpha_values = [0.01, 0.1, 1.0, 5.0, 10.0]
    age_strategies = ["onehot", "midpoint"]
    bin_values = [3, 5, 8]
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
                partial(prepare_newspaper_features, age_strategy=age_strategy),
                validate=False,
            )
            for alpha in alpha_values:
                for fit_prior in fit_prior_values:
                    classifier = CategoricalNB(
                        alpha=alpha, fit_prior=fit_prior,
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
    """
    MultinomialNB and ComplementNB configurations for Speech.
    Compare:
        - Raw word counts.
        - L2-normalised word counts.
        - TF-IDF.
        - Chi-squared feature selection.
        - Different numbers of selected features.
        - Different alpha values.
        - Different class-prior settings.
        - ComplementNB norm=True/False.
    """
    configurations = []
    alpha_values = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
    representations = ["raw", "normalize", "tfidf"]
    fit_prior_values = [True, False]

    # Baseline configurations without feature selection
    for representation in representations:
        preprocessor = build_speech_preprocessor(
            method=representation, selection="none",
        )
        # MultinomialNB
        for alpha in alpha_values:
            for fit_prior in fit_prior_values:
                classifier = MultinomialNB(alpha=alpha, fit_prior=fit_prior)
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
        # ComplementNB
        for alpha in alpha_values:
            for norm in [False, True]:
                for fit_prior in fit_prior_values:
                    classifier = ComplementNB(
                        alpha=alpha, norm=norm, fit_prior=fit_prior,
                    )
                    configurations.append({
                        "name": (
                            f"ComplementNB_{representation}"
                            f"_alpha_{alpha}_norm_{norm}"
                            f"_fit_prior_{fit_prior}"
                        ),
                        "pipeline": create_nb_pipeline(preprocessor, classifier),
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

    # Chi-squared feature selection configurations
    selected_feature_values = [6000, 4000, 2000, 1000, 500]
    for representation in representations:
        for k in selected_feature_values:
            preprocessor = build_speech_preprocessor(
                method=representation, selection="chi2", k=k,
            )
            # MultinomialNB with selected features
            for alpha in alpha_values:
                for fit_prior in fit_prior_values:
                    classifier = MultinomialNB(
                        alpha=alpha, fit_prior=fit_prior,
                    )
                    configurations.append({
                        "name": (
                            f"MultinomialNB_{representation}_chi2_{k}"
                            f"_alpha_{alpha}_fit_prior_{fit_prior}"
                        ),
                        "pipeline": create_nb_pipeline(preprocessor, classifier),
                        "parameters": {
                            "classifier": "MultinomialNB",
                            "alpha": alpha,
                            "representation": representation,
                            "fit_prior": fit_prior,
                            "feature_selection": "chi2",
                            "n_features": k,
                        },
                    })
            # ComplementNB with selected features
            for alpha in alpha_values:
                for norm in [False, True]:
                    for fit_prior in fit_prior_values:
                        classifier = ComplementNB(
                            alpha=alpha, norm=norm, fit_prior=fit_prior,
                        )
                        configurations.append({
                            "name": (
                                f"ComplementNB_{representation}_chi2_{k}"
                                f"_alpha_{alpha}_norm_{norm}"
                                f"_fit_prior_{fit_prior}"
                            ),
                            "pipeline": create_nb_pipeline(preprocessor, classifier),
                            "parameters": {
                                "classifier": "ComplementNB",
                                "alpha": alpha,
                                "norm": norm,
                                "representation": representation,
                                "fit_prior": fit_prior,
                                "feature_selection": "chi2",
                                "n_features": k,
                            },
                        })
    return configurations

# Parliament Voting: CategoricalNB

def get_voting_nb_configurations():
    """
    CategoricalNB configurations for Parliament Voting.
    Compare:
        - Different smoothing values.
        - Keeping unknown as its own category or imputing it.
        - Learned or uniform class priors.
    """
    configurations = []
    alpha_values = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    unknown_strategies = ["category", "most_frequent"]
    fit_prior_values = [True, False]
    for unknown_strategy in unknown_strategies:
        for alpha in alpha_values:
            for fit_prior in fit_prior_values:
                categorical_preprocessor = build_voting_categorical_nb_preprocessor()
                if unknown_strategy == "most_frequent":
                    preprocessor = Pipeline([
                        (
                            "replace_unknown",
                            FunctionTransformer(
                                replace_unknown_with_nan, validate=False,
                            ),
                        ),
                        ("categorical", categorical_preprocessor),
                    ])
                else:
                    preprocessor = categorical_preprocessor
                classifier = CategoricalNB(alpha=alpha, fit_prior=fit_prior)
                configurations.append({
                    "name": (
                        f"CategoricalNB_unknown_{unknown_strategy}"
                        f"_alpha_{alpha}_fit_prior_{fit_prior}"
                    ),
                    "pipeline": create_nb_pipeline(preprocessor, classifier),
                    "parameters": {
                        "classifier": "CategoricalNB",
                        "alpha": alpha,
                        "unknown_strategy": unknown_strategy,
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