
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
    """Convert income/fee ranges into numerical midpoints."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().replace("$", "").replace(",", "")

    if text.lower().startswith("under"):
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        return float(numbers[0]) / 2 if numbers else np.nan

    if "or more" in text.lower():
        numbers = re.findall(r"\d+(?:\.\d+)?", text)
        return float(numbers[0]) if numbers else np.nan

    numbers = re.findall(r"\d+(?:\.\d+)?", text)

    if len(numbers) >= 2:
        return (float(numbers[0]) + float(numbers[1])) / 2

    if len(numbers) == 1:
        return float(numbers[0])

    return np.nan


def prepare_newspaper_features(X):
    """Remove identifiers and transform ordered range features."""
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
                mutual_info - select using mutual information (word counts treated as discrete)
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
        steps.append(
            ("selection", SelectKBest(
                score_func=partial(mutual_info_classif, discrete_features=True),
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

def build_voting_preprocessor():
    """One-hot encode all voting columns, keeping unknown as a category."""

    categorical_columns = [
        f"vote-{i:02d}"
        for i in range(1, 17)
    ]

    return ColumnTransformer([
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent",
                )),
                ("onehot", make_one_hot_encoder()),
            ]),
            categorical_columns,
        ),
    ])
