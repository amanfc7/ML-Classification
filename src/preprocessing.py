import re

import numpy as np
import pandas as pd

from functools import partial

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer,
    Normalizer,
    KBinsDiscretizer,
    OrdinalEncoder,
)

from sklearn.feature_selection import (
    SelectKBest,
    chi2,
    mutual_info_classif,
)

from sklearn.feature_extraction.text import TfidfTransformer


# General preprocessing helpers


def make_one_hot_encoder():
    """Create a OneHotEncoder (requires scikit-learn >= 1.2)."""

    return OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
    )


def make_numeric_pipeline(scale=True):
    """Impute missing numerical values and optionally scale features."""

    steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
            ),
        )
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    return Pipeline(steps)


def make_categorical_pipeline():
    """Impute missing categorical values and apply one-hot encoding."""

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        ("onehot", make_one_hot_encoder()),
    ])


# Eucalyptus preprocessing


EUCALYPTUS_CATEGORICAL_COLUMNS = [
    "Abbrev",
    "Rep",
    "Locality",
    "Map_Ref",
    "Latitude",
    "Sp",
]

EUCALYPTUS_NUMERIC_COLUMNS = [
    "Altitude",
    "Rainfall",
    "Frosts",
    "Year",
    "PMCno",
    "DBH",
    "Ht",
    "Surv",
    "Vig",
    "Ins_res",
    "Stem_Fm",
    "Crown_Fm",
    "Brnch_Fm",
]


def build_eucalyptus_preprocessor(scale=True):
    """Build the standard mixed-feature Eucalyptus preprocessor."""

    return ColumnTransformer([
        (
            "numeric",
            make_numeric_pipeline(scale),
            EUCALYPTUS_NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            make_categorical_pipeline(),
            EUCALYPTUS_CATEGORICAL_COLUMNS,
        ),
    ])


def build_eucalyptus_categorical_nb_preprocessor(X, n_bins=5):
    """
    Prepare Eucalyptus features for CategoricalNB.

    Numerical features are discretised into quantile-based bins.
    Categorical features are encoded as nonnegative integer codes.
    """

    numeric_columns = [
        column
        for column in EUCALYPTUS_NUMERIC_COLUMNS
        if column in X.columns
    ]

    categorical_columns = [
        column
        for column in EUCALYPTUS_CATEGORICAL_COLUMNS
        if column in X.columns
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "discretizer",
            KBinsDiscretizer(
                n_bins=n_bins,
                encode="ordinal",
                strategy="quantile",
                quantile_method="linear",
            ),
        ),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
        (
            "shift_categories",
            FunctionTransformer(
                shift_category_codes,
                validate=False,
            ),
        ),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


# Newspaper Churn preprocessing


def parse_range_midpoint(value):
    """Convert income, fee, or age ranges into numerical midpoints."""

    if pd.isna(value):
        return np.nan

    text = str(value).strip().replace("$", "").replace(",", "")

    if text.lower().startswith("under"):
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        return float(numbers[0]) / 2 if numbers else np.nan

    if "or more" in text.lower():
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        return float(numbers[0]) if numbers else np.nan

    if "or less" in text.lower():
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        return float(numbers[0]) if numbers else np.nan

    numbers = re.findall(r"\d+(?:\.\d+)?", text)

    if len(numbers) >= 2:
        return (float(numbers[0]) + float(numbers[1])) / 2

    if len(numbers) == 1:
        return float(numbers[0])

    return np.nan


def prepare_newspaper_features(X, age_strategy="onehot"):
    """
    Remove identifiers and transform ordered range features.

    age_strategy:
        onehot    - keep Age range as a categorical feature
        midpoint  - convert Age range into a numerical midpoint
    """

    if age_strategy not in ["onehot", "midpoint"]:
        raise ValueError(
            f"Unknown Age range strategy: {age_strategy}"
        )

    X = X.copy()

    columns_to_drop = [
        "SubscriptionID",
        "State",
        "Address",
    ]

    X = X.drop(
        columns=columns_to_drop,
        errors="ignore",
    )

    for column in ["HH Income", "weekly fee"]:
        if column in X.columns:
            X[column] = X[column].apply(parse_range_midpoint)

    if "Zip Code" in X.columns:
        X["Zip Code"] = X["Zip Code"].map(
            lambda value: str(value) if pd.notna(value) else np.nan
        )

    if age_strategy == "midpoint" and "Age range" in X.columns:
        X["Age range"] = X["Age range"].apply(parse_range_midpoint)

    return X


def build_newspaper_preprocessor(X, scale=True):
    """Build standard preprocessing based on prepared Newspaper data."""

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    return ColumnTransformer([
        (
            "numeric",
            make_numeric_pipeline(scale),
            numeric_columns,
        ),
        (
            "categorical",
            make_categorical_pipeline(),
            categorical_columns,
        ),
    ])


# Speech Authorship preprocessing


def build_speech_preprocessor(
    method="raw",
    selection="none",
    k=1000,
):
    """
    Transform word-count features and optionally select features.

    method:
        raw       - original word counts
        normalize - L2 normalization
        tfidf     - TF-IDF followed by L2 normalization

    selection:
        none        - retain all features
        chi2        - select using chi-squared scores
        mutual_info - select using mutual information

    k:
        Number of features to retain.
    """

    steps = []

    if method == "normalize":
        steps.append(
            ("normalize", Normalizer(norm="l2"))
        )

    elif method == "tfidf":
        steps.append(
            ("tfidf", TfidfTransformer(norm="l2"))
        )

    elif method != "raw":
        raise ValueError(
            f"Unknown Speech preprocessing method: {method}"
        )

    if selection == "chi2":
        steps.append(
            (
                "selection",
                SelectKBest(
                    score_func=chi2,
                    k=k,
                ),
            )
        )

    elif selection == "mutual_info":

        if method != "raw":
            raise ValueError(
                "Mutual information selection is currently configured "
                "for raw word counts only."
            )

        steps.append(
            (
                "selection",
                SelectKBest(
                    score_func=partial(
                        mutual_info_classif,
                        discrete_features=True,
                        random_state=42,
                    ),
                    k=k,
                ),
            )
        )

    elif selection != "none":
        raise ValueError(
            f"Unknown feature selection method: {selection}"
        )

    if not steps:
        return FunctionTransformer(validate=False)

    return Pipeline(steps)


# Parliament Voting preprocessing


def replace_unknown_with_nan(X):
    """Replace the literal unknown category with missing values."""

    if isinstance(X, pd.DataFrame):
        return X.replace("unknown", np.nan)

    X = np.asarray(X, dtype=object).copy()
    X[X == "unknown"] = np.nan

    return X


def build_voting_preprocessor(unknown_strategy="category"):
    """
    One-hot encode the voting features.

    unknown_strategy:
        category      - keep unknown as its own category
        most_frequent - treat unknown as missing and impute it
    """

    if unknown_strategy not in ["category", "most_frequent"]:
        raise ValueError(
            f"Unknown Voting strategy: {unknown_strategy}"
        )

    categorical_columns = [
        f"vote-{i:02d}"
        for i in range(1, 17)
    ]

    categorical_steps = []

    if unknown_strategy == "most_frequent":
        categorical_steps.append(
            (
                "replace_unknown",
                FunctionTransformer(
                    replace_unknown_with_nan,
                    validate=False,
                ),
            )
        )

    categorical_steps.extend([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "onehot",
            make_one_hot_encoder(),
        ),
    ])

    return ColumnTransformer([
        (
            "categorical",
            Pipeline(categorical_steps),
            categorical_columns,
        ),
    ])


# Naive Bayes preprocessing helpers


def convert_to_dense(X):
    """Convert sparse matrices into dense arrays for GaussianNB."""

    if hasattr(X, "toarray"):
        return X.toarray()

    return np.asarray(X)


def shift_category_codes(X):
    """Shift encoded categories to nonnegative integer values."""

    return np.asarray(X, dtype=np.int64) + 1


def build_newspaper_categorical_nb_preprocessor(X, n_bins=5):
    """
    Prepare Newspaper features for CategoricalNB.

    Numerical features are discretised into quantile-based bins.
    Categorical features are encoded as nonnegative integers.
    """

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "discretizer",
            KBinsDiscretizer(
                n_bins=n_bins,
                encode="ordinal",
                strategy="quantile",
            ),
        ),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
        (
            "shift_categories",
            FunctionTransformer(
                shift_category_codes,
                validate=False,
            ),
        ),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def build_voting_categorical_nb_preprocessor():
    """
    Prepare Parliament Voting features for CategoricalNB.

    Each vote column is encoded independently.
    The unknown value remains a separate category.
    """

    categorical_columns = [
        f"vote-{i:02d}"
        for i in range(1, 17)
    ]

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
        (
            "shift_categories",
            FunctionTransformer(
                shift_category_codes,
                validate=False,
            ),
        ),
    ])

    return ColumnTransformer([
        (
            "categorical",
            categorical_pipeline,
            categorical_columns,
        ),
    ])