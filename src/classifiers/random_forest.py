from functools import partial

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    build_newspaper_preprocessor,
    build_speech_preprocessor,
    build_voting_preprocessor,
    prepare_newspaper_features,
)

DEFAULTS = {"n_estimators": 100, "random_state": 42, "n_jobs": -1}

# E1 + E2: 
PARAMETERS = [
    {},
    {"n_estimators": 10},
    {"n_estimators": 300},
    {"n_estimators": 1000},
    {"max_features": "log2"},
    {"max_features": 0.1},
    {"max_features": 0.3},
    {"max_features": 1.0},
    {"min_samples_leaf": 2},
    {"min_samples_leaf": 5},
    {"min_samples_leaf": 10},
    {"class_weight": "balanced"},
    {"min_samples_leaf": 5, "class_weight": "balanced"},
]

# E3: preprocessing variants, tested with the default forest
PREPROCESSING = {
    "eucalyptus": [{"scale": True}],
    "newspaper": [{"scale": True}, {"age_strategy": "midpoint"}],
    "speech": [
        {"method": "normalize"},
        {"method": "tfidf"},
        {"selection": "chi2", "k": 500},
        {"selection": "chi2", "k": 1000},
        {"selection": "chi2", "k": 2000},
        {"selection": "mutual_info", "k": 1000},
    ],
    "voting": [{"unknown_strategy": "most_frequent"}],
}

# E6: combinations of the best single values
COMBINATIONS = {
    "eucalyptus": [{"n_estimators": 300, "max_features": 1.0}],
    "newspaper": [{"max_features": 0.3, "min_samples_leaf": 5, "class_weight": "balanced"}],
    "speech": [{"n_estimators": 1000, "max_features": 0.1}],
    "voting": [],
}


def build_preprocessing(dataset_name, X_train, options):
    """Return the preprocessing steps (without scaling unless it is switched on)."""
    if dataset_name == "eucalyptus":
        return [build_eucalyptus_preprocessor(scale=options.get("scale", False))]

    if dataset_name == "newspaper":
        prepare = partial(
            prepare_newspaper_features,
            age_strategy=options.get("age_strategy", "onehot"),
        )
        preprocessor = build_newspaper_preprocessor(
            prepare(X_train), scale=options.get("scale", False)
        )
        return [FunctionTransformer(prepare), preprocessor]

    if dataset_name == "speech":
        return [build_speech_preprocessor(**options)]

    return [build_voting_preprocessor(**options)]


def get_random_forest_configurations(dataset_name, X_train):
    """Return all Random Forest configurations for one dataset."""
    experiments = [(params, {}) for params in PARAMETERS + COMBINATIONS[dataset_name]]
    experiments += [({}, options) for options in PREPROCESSING[dataset_name]]

    configurations = []
    for params, options in experiments:
        changed = {**params, **options}
        name = "_".join(f"{key}_{value}" for key, value in changed.items())
        steps = build_preprocessing(dataset_name, X_train, options)
        configurations.append({
            "name": f"RandomForest_{name or 'default'}",
            "pipeline": make_pipeline(*steps, RandomForestClassifier(**{**DEFAULTS, **params})),
            "parameters": changed,
        })
    return configurations
