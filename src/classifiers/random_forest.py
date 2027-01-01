
from functools import partial
import random

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    build_newspaper_preprocessor,
    build_speech_preprocessor,
    build_voting_preprocessor,
    prepare_newspaper_features,
)

RANDOM_STATE = 42
DEFAULTS = {"n_estimators": 100, "random_state": RANDOM_STATE, "n_jobs": 1}

# Original individual hyperparameter experiments
PARAMETERS = [
    {},
    {"n_estimators": 10},
    {"n_estimators": 300},
    {"n_estimators": 1000},
    {"max_features": "sqrt"},
    {"max_features": "log2"},
    {"max_features": 0.1},
    {"max_features": 0.3},
    {"max_features": 1.0},
    {"min_samples_leaf": 2},
    {"min_samples_leaf": 5},
    {"min_samples_leaf": 10},
    {"class_weight": "balanced"},
    {"min_samples_leaf": 5, "class_weight": "balanced"},
    {"max_depth": None},
    {"max_depth": 10},
    {"max_depth": 20},
    {"max_depth": 30},
    {"min_samples_split": 5},
    {"min_samples_split": 10},
    {"max_depth": 10, "min_samples_split": 5},
    {"max_depth": 20, "min_samples_leaf": 5},
    {"max_depth": 20, "class_weight": "balanced"},
    {"max_samples": 0.7},
    {"max_samples": 0.9},
]

# Focused parameter grids for all datasets
PARAMETER_GRIDS = {
    "eucalyptus": {
        "n_estimators": [100, 200, 300, 500],
        "max_features": ["sqrt", 0.5, 0.75, 1.0],
        "max_depth": [None, 10, 20, 30],
        "min_samples_leaf": [1, 2, 4],
        "min_samples_split": [2, 5, 10],
        "class_weight": [None, "balanced"],
        "criterion": ["gini", "entropy"],
        "max_samples": [0.7, 0.9, 1.0],
    },
    "newspaper": {
        "n_estimators": [100, 200, 300, 500],
        "max_features": ["sqrt", 0.5, 0.75, 1.0],
        "max_depth": [None, 20, 40],
        "min_samples_leaf": [1, 2, 5],
        "min_samples_split": [2, 5, 10],
        "class_weight": [None, "balanced"],
        "criterion": ["gini", "entropy"],
        "max_samples": [0.7, 0.9, 1.0],
    },
    "speech": {
        "n_estimators": [200, 400, 600, 800],
        "max_features": ["sqrt", 0.01, 0.03, 0.05],
        "max_depth": [None, 40],
        "min_samples_leaf": [1, 2, 4],
        "min_samples_split": [2, 5],
        "class_weight": [None, "balanced"],
        "criterion": ["gini", "entropy", "log_loss"],
        "max_samples": [0.7, 0.9, 1.0],
        "max_leaf_nodes": [None, 100, 300],
    },
    "voting": {
        "n_estimators": [100, 200, 300, 500],
        "max_features": ["sqrt", 0.5, 0.75, 1.0],
        "max_depth": [None, 3, 5, 8, 12],
        "min_samples_leaf": [1, 2, 3, 5],
        "min_samples_split": [2, 5, 10],
        "class_weight": [None, "balanced", "balanced_subsample"],
        "criterion": ["gini", "entropy", "log_loss"],
        "max_samples": [0.7, 0.9, 1.0],
        "max_leaf_nodes": [None, 10, 20, 40],
    },
}

# Preprocessing variants
PREPROCESSING = {
    "eucalyptus": [
        {"scale": True},
        {"scale": False},
    ],
    "newspaper": [
        {"scale": True, "age_strategy": "onehot"},
        {"scale": True, "age_strategy": "midpoint"},
        {"scale": False, "age_strategy": "onehot"},
        {"scale": False, "age_strategy": "midpoint"},
    ],
    "speech": [
        {"method": "normalize"},
        {"method": "tfidf"},
        {"method": "tfidf", "sublinear_tf": True},
        {"method": "raw"},
        {"method": "raw", "selection": "chi2", "k": 8000},
        {"method": "raw", "selection": "chi2", "k": 6000},
        {"method": "raw", "selection": "chi2", "k": 5000},
        {"method": "raw", "selection": "chi2", "k": 4000},
        {"method": "raw", "selection": "chi2", "k": 2000},
        {"method": "raw", "selection": "chi2", "k": 1000},
        {"method": "raw", "selection": "chi2", "k": 500},
        {"method": "raw", "selection": "mutual_info", "k": 6000},
        {"method": "raw", "selection": "mutual_info", "k": 4000},
        {"method": "raw", "selection": "mutual_info", "k": 2000},
        {"method": "raw", "selection": "mutual_info", "k": 1000},
        {"method": "raw", "selection": "mutual_info", "k": 500},
    ],
    "voting": [
        {"unknown_strategy": "most_frequent"},
    ],
}

# Known strong configurations retained in every search
PREFERRED_CONFIGURATIONS = {
    "eucalyptus": [
        {"n_estimators": 10},
        {"max_features": 1.0},
    ],
    "newspaper": [
        {"max_features": 1.0},
    ],
    "speech": [
        {
            "n_estimators": 600,
            "max_features": 0.01,
            "max_depth": 40,
            "min_samples_leaf": 2,
            "min_samples_split": 5,
            "class_weight": "balanced",
            "criterion": "gini",
            "max_samples": 0.9,
        },
        {
            "n_estimators": 400,
            "max_features": "sqrt",
            "max_depth": 40,
            "min_samples_leaf": 2,
            "min_samples_split": 2,
            "class_weight": "balanced",
            "criterion": "gini",
            "max_samples": 0.9,
        },
        {
            "n_estimators": 800,
            "max_features": 0.01,
            "max_depth": 40,
            "min_samples_leaf": 2,
            "min_samples_split": 5,
            "class_weight": "balanced",
            "criterion": "gini",
            "max_samples": 0.9,
       },
],
    "voting": [
        {
            "n_estimators": 100,
            "max_features": 0.5,
            "max_depth": 8,
            "min_samples_leaf": 1,
            "min_samples_split": 5,
            "class_weight": "balanced",
            "criterion": "entropy",
            "max_samples": 1.0,
        },
        {
            "n_estimators": 300,
            "max_features": 0.5,
            "max_depth": 8,
            "min_samples_leaf": 1,
            "min_samples_split": 2,
            "class_weight": "balanced",
            "criterion": "entropy",
            "max_samples": 0.7,
        },
    ],
}

# Target number of configurations per dataset
TARGET_COUNTS = {
    "eucalyptus": 120,
    "newspaper": 350,
    "speech": 500,
    "voting": 350,
}

# E6: additional combinations can be added after evaluating experiments
ADDITIONAL_COMBINATIONS = {
    "eucalyptus": [],
    "newspaper": [],
    "speech": [],
    "voting": [],
}


def select_experiments(candidates, target_count, preferred=None):
    """Select a reproducible subset while retaining preferred experiments."""
    preferred = preferred or []
    selected = []
    seen = set()

    for params, options in preferred + candidates:
        key = (
            tuple(sorted(params.items())),
            tuple(sorted(options.items())),
        )

        if key not in seen:
            selected.append((params, options))
            seen.add(key)

    if len(selected) < target_count:
        raise ValueError(
            f"Not enough unique experiments: generated {len(selected)}, "
            f"but target is {target_count}."
        )

    if len(selected) == target_count:
        return selected

    preferred_keys = {
        (
            tuple(sorted(params.items())),
            tuple(sorted(options.items())),
        )
        for params, options in preferred
    }

    fixed = [
        experiment for experiment in selected
        if (
            tuple(sorted(experiment[0].items())),
            tuple(sorted(experiment[1].items())),
        ) in preferred_keys
    ]

    remaining = [
        experiment for experiment in selected
        if (
            tuple(sorted(experiment[0].items())),
            tuple(sorted(experiment[1].items())),
        ) not in preferred_keys
    ]

    # Select a random subset of the remaining experiments.
    rng = random.Random(RANDOM_STATE)
    remaining = rng.sample(
        remaining,
        target_count - len(fixed),
    )

    return fixed + remaining


def build_preprocessing(dataset_name, X_train, options):
    """Return preprocessing steps for the selected dataset."""
    if dataset_name == "eucalyptus":
        return [
            build_eucalyptus_preprocessor(
                scale=options.get("scale", False)
            )
        ]

    if dataset_name == "newspaper":
        prepare = partial(
            prepare_newspaper_features,
            age_strategy=options.get("age_strategy", "onehot"),
        )

        X_prepared = prepare(X_train)

        preprocessor = build_newspaper_preprocessor(
            X_prepared,
            scale=options.get("scale", False),
        )

        return [
            FunctionTransformer(prepare, validate=False),
            preprocessor,
        ]

    if dataset_name == "speech":
        return [build_speech_preprocessor(**options)]

    if dataset_name == "voting":
        return [build_voting_preprocessor(**options)]

    raise ValueError(f"Unknown dataset: {dataset_name}")


def get_random_forest_configurations(dataset_name, X_train):
    """Return a reproducible, bounded set of Random Forest configurations."""
    if dataset_name not in TARGET_COUNTS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    target_count = TARGET_COUNTS[dataset_name]
    preprocessing_options = PREPROCESSING[dataset_name]

    # Sample parameter combinations reproducibly instead of creating
    # and evaluating the full Cartesian product.
    sampled_parameters = list(
        ParameterSampler(
            PARAMETER_GRIDS[dataset_name],
            n_iter=target_count * 10,
            random_state=RANDOM_STATE,
        )
    )

    candidates = []

    # Retain original individual experiments.
    for params in PARAMETERS + ADDITIONAL_COMBINATIONS[dataset_name]:
        for options in preprocessing_options:
            candidates.append((params.copy(), options.copy()))

    # Combine sampled hyperparameters with preprocessing variants.
    rng = random.Random(RANDOM_STATE)

    for index, params in enumerate(sampled_parameters):
        # Ensure every preprocessing variant is represented.
        options = preprocessing_options[
            index % len(preprocessing_options)
        ]

        candidates.append((params.copy(), options.copy()))

    # Add known strong configurations with their corresponding preprocessing.
    preferred = []

    for params in PREFERRED_CONFIGURATIONS[dataset_name]:
        for options in preprocessing_options:
            preferred.append((params.copy(), options.copy()))

    experiments = select_experiments(
        candidates,
        target_count,
        preferred,
    )

    configurations = []

    for params, options in experiments:
        changed = {**params, **options}

        name = "_".join(
            f"{key}_{value}"
            for key, value in changed.items()
        )

        steps = build_preprocessing(
            dataset_name,
            X_train,
            options,
        )

        classifier = RandomForestClassifier(
            **{**DEFAULTS, **params}
        )

        configurations.append({
            "name": f"RandomForest_{name or 'default'}",
            "pipeline": make_pipeline(
                *steps,
                classifier,
            ),
            "parameters": changed,
        })

    return configurations
