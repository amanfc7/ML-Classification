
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
    OrdinalEncoder
)
from sklearn.feature_selection import (
    SelectKBest,
    chi2,
    mutual_info_classif,
)
from sklearn.feature_extraction.text import TfidfTransformer


# General Helpers

def make_one_hot_encoder():
    """Create an encoder compatible with different sklearn versions."""
    return OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
    )


def make_numeric_pipeline(scale=True):
    """Numerical imputation and optional scaling."""
    steps = [
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True,
        ))
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    return Pipeline(steps)


def make_categorical_pipeline():
    """Categorical imputation and one-hot encoding."""
    return Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent",
        )),
        ("onehot", make_one_hot_encoder()),
    ])


# Eucalyptus dataset

def build_eucalyptus_preprocessor(scale=True):
    """Preprocessing for the Eucalyptus dataset."""

    categorical_columns = [
        "Abbrev",
        "Rep",
        "Locality",
        "Map_Ref",
        "Latitude",
        "Sp",
    ]

    numeric_columns = [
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


# Newspaper Churn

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
        midpoint  - convert Age range into a numerical midpoint/endpoint
    """

    if age_strategy not in ["onehot", "midpoint"]:
        raise ValueError(
            f"Unknown Age range strategy: {age_strategy}"
        )

    X = X.copy()

    # Remove identifier, constant, and high-cardinality address columns.
    columns_to_drop = [
        "SubscriptionID",
        "State",
        "Address",
    ]

    X = X.drop(
        columns=columns_to_drop,
        errors="ignore",
    )

    # Convert income and weekly fee ranges into numerical values.
    for column in ["HH Income", "weekly fee"]:
        if column in X.columns:
            X[column] = X[column].apply(parse_range_midpoint)

    # ZIP codes are identifiers for geographic areas, not measurements.
    # Convert them to categorical data instead of treating them as numbers.
    if "Zip Code" in X.columns:
        X["Zip Code"] = X["Zip Code"].astype(str)

    # Compare categorical and numerical representations of Age range.
    if age_strategy == "midpoint" and "Age range" in X.columns:
        X["Age range"] = X["Age range"].apply(parse_range_midpoint)

    return X


def build_newspaper_preprocessor(X, scale=True):
    """Build preprocessing based on the prepared Newspaper data."""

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


# Speech Authorship

def build_speech_preprocessor(
    method="raw",
    selection="none",
    k=1000,
):
    """
    Speech feature transformations and optional feature selection.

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

    # Representation / preprocessing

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

    # Optional feature selection

    if selection == "chi2":
        steps.append(
            ("selection", SelectKBest(
                score_func=chi2,
                k=k,
            ))
        )

    elif selection == "mutual_info":

        # Mutual information treats raw word counts as discrete values.
        # A fixed random state makes the feature selection reproducible.
        if method != "raw":
            raise ValueError(
                "Mutual information selection is currently configured "
                "for raw word counts only."
            )

        steps.append(
            ("selection", SelectKBest(
                score_func=partial(
                    mutual_info_classif,
                    discrete_features=True,
                    random_state=42,
                ),
                k=k,
            ))
        )

    elif selection != "none":
        raise ValueError(
            f"Unknown feature selection method: {selection}"
        )

    if not steps:
        return FunctionTransformer(validate=False)

    return Pipeline(steps)


# Parliament Voting

def replace_unknown_with_nan(X):
    """Replace the literal 'unknown' category with missing values."""

    if isinstance(X, pd.DataFrame):
        return X.replace("unknown", np.nan)

    X = np.asarray(X, dtype=object).copy()
    X[X == "unknown"] = np.nan

    return X


def build_voting_preprocessor(unknown_strategy="category"):
    """
    One-hot encode all voting columns.

    unknown_strategy:
        category       - keep 'unknown' as its own category
        most_frequent  - treat 'unknown' as missing and impute
                         the most frequent value for each feature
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

    # Alternative strategy: replace unknown with missing values.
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


# Naive Bayes Pre-processing

def convert_to_dense(X):
    """
    Convert sparse matrices to dense arrays.
    GaussianNB requires dense input.
    """
    if hasattr(X, "toarray"):
        return X.toarray()

    return np.asarray(X)


def build_newspaper_categorical_nb_preprocessor(X, n_bins=5):
    """
    Preprocessor for CategoricalNB on Newspaper Churn.

    Numerical columns are discretised into ordinal bins.
    Categorical columns are encoded as nonnegative integers.
    """

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("discretizer", KBinsDiscretizer(
            n_bins=n_bins,
            encode="ordinal",
            strategy="quantile"
        ))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=0
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])


def build_voting_categorical_nb_preprocessor():
    """
    Preprocessor for CategoricalNB on Parliament Voting.

    Each vote feature is encoded independently.
    'unknown' remains an ordinary category.
    """

    categorical_columns = [
        f"vote-{i:02d}" for i in range(1, 17)
    ]

    return ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("encoder", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=0
            ))
        ]), categorical_columns)
    ])