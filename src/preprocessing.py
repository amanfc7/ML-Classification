import re
from pathlib import Path
from functools import partial
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder, StandardScaler, FunctionTransformer, Normalizer,
    KBinsDiscretizer, OrdinalEncoder,
)
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.model_selection import train_test_split

# General preprocessing helpers

def make_one_hot_encoder():
    """Create a OneHotEncoder (requires scikit-learn >= 1.2)."""
    return OneHotEncoder(handle_unknown="ignore", sparse_output=True)

def make_numeric_pipeline(scale=True):
    """Impute missing numerical values and optionally scale features."""
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)

def make_categorical_pipeline():
    """Impute missing categorical values and apply one-hot encoding."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder()),
    ])

# Eucalyptus preprocessing

EUCALYPTUS_CATEGORICAL_COLUMNS = [
    "Abbrev", "Rep", "Locality", "Map_Ref", "Latitude", "Sp",
]
EUCALYPTUS_NUMERIC_COLUMNS = [
    "Altitude", "Rainfall", "Frosts", "Year", "PMCno", "DBH", "Ht",
    "Surv", "Vig", "Ins_res", "Stem_Fm", "Crown_Fm", "Brnch_Fm",
]

def build_eucalyptus_preprocessor(scale=True):
    """Build the standard mixed-feature Eucalyptus preprocessor."""
    return ColumnTransformer([
        ("numeric", make_numeric_pipeline(scale), EUCALYPTUS_NUMERIC_COLUMNS),
        ("categorical", make_categorical_pipeline(), EUCALYPTUS_CATEGORICAL_COLUMNS),
    ])

def build_eucalyptus_categorical_nb_preprocessor(X, n_bins=5):
    """
    Prepare Eucalyptus features for CategoricalNB.
    Numerical features are discretised into quantile-based bins.
    Categorical features are encoded as nonnegative integer codes.
    """
    numeric_columns = [c for c in EUCALYPTUS_NUMERIC_COLUMNS if c in X.columns]
    categorical_columns = [c for c in EUCALYPTUS_CATEGORICAL_COLUMNS if c in X.columns]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("discretizer", KBinsDiscretizer(
            n_bins=n_bins, encode="ordinal", strategy="quantile",
            quantile_method="linear",
        )),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1,
        )),
        ("shift_categories", FunctionTransformer(shift_category_codes, validate=False)),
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
    if "or more" in text.lower() or "or less" in text.lower():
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
    Literal 'unknown' values are converted into missing values.
    age_strategy:
        onehot    - keep Age range as a categorical feature
        midpoint  - convert Age range into a numerical midpoint
    """
    if age_strategy not in ["onehot", "midpoint"]:
        raise ValueError(f"Unknown Age range strategy: {age_strategy}")
    X = replace_unknown_with_nan(X.copy())
    columns_to_drop = ["SubscriptionID", "State", "Address"]
    X = X.drop(columns=columns_to_drop, errors="ignore")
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
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    return ColumnTransformer([
        ("numeric", make_numeric_pipeline(scale), numeric_columns),
        ("categorical", make_categorical_pipeline(), categorical_columns),
    ])

# Speech Authorship preprocessing

def build_speech_preprocessor(method="raw", selection="none", k=1000):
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
        steps.append(("normalize", Normalizer(norm="l2")))
    elif method == "tfidf":
        steps.append(("tfidf", TfidfTransformer(norm="l2")))
    elif method != "raw":
        raise ValueError(f"Unknown Speech preprocessing method: {method}")
    if selection == "chi2":
        steps.append(("selection", SelectKBest(score_func=chi2, k=k)))
    elif selection == "mutual_info":
        if method != "raw":
            raise ValueError(
                "Mutual information selection is currently configured "
                "for raw word counts only."
            )
        steps.append(("selection", SelectKBest(
            score_func=partial(
                mutual_info_classif,
                discrete_features=True,
                random_state=42,
            ),
            k=k,
        )))
    elif selection != "none":
        raise ValueError(f"Unknown feature selection method: {selection}")
    if not steps:
        return FunctionTransformer(validate=False)
    return Pipeline(steps)

# Parliament Voting preprocessing

def replace_unknown_with_nan(X):
    """Replace 'unknown' values with missing values, ignoring case and spaces."""
    if isinstance(X, pd.DataFrame):
        X = X.copy()
        for column in X.columns:
            if (
                pd.api.types.is_object_dtype(X[column])
                or isinstance(X[column].dtype, pd.StringDtype)
                or isinstance(X[column].dtype, pd.CategoricalDtype)
            ):
                values = X[column].astype("string").str.strip().str.lower()
                X.loc[values == "unknown", column] = np.nan
        return X
    X = np.asarray(X, dtype=object).copy()
    mask = np.array([
        isinstance(value, str) and value.strip().lower() == "unknown"
        for value in X.ravel()
    ]).reshape(X.shape)
    X[mask] = np.nan
    return X

def build_voting_preprocessor(unknown_strategy="category"):
    """
    One-hot encode the voting features.
    unknown_strategy:
        category      - keep unknown as its own category
        most_frequent - treat unknown as missing and impute it
    """
    if unknown_strategy not in ["category", "most_frequent"]:
        raise ValueError(f"Unknown Voting strategy: {unknown_strategy}")
    categorical_columns = [f"vote-{i:02d}" for i in range(1, 17)]
    categorical_steps = []
    if unknown_strategy == "most_frequent":
        categorical_steps.append((
            "replace_unknown",
            FunctionTransformer(replace_unknown_with_nan, validate=False),
        ))
    categorical_steps.extend([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder()),
    ])
    return ColumnTransformer([
        ("categorical", Pipeline(categorical_steps), categorical_columns),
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
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("discretizer", KBinsDiscretizer(
            n_bins=n_bins, encode="ordinal", strategy="quantile",
        )),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1,
        )),
        ("shift_categories", FunctionTransformer(shift_category_codes, validate=False)),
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
    categorical_columns = [f"vote-{i:02d}" for i in range(1, 17)]
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1,
        )),
        ("shift_categories", FunctionTransformer(shift_category_codes, validate=False)),
    ])
    return ColumnTransformer([
        ("categorical", categorical_pipeline, categorical_columns),
    ])

# PREPROCESSED DATA EXPORT
# Inspection only: these CSVs are NOT used for model training.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESSED_DIR = PROJECT_ROOT / "results" / "preprocessed_data"
INSPECTION_RANDOM_STATE = 42
INSPECTION_VALIDATION_SIZE = 0.20

def _get_feature_names(preprocessor, X, transformed):
    """Get transformed column names, with a safe fallback."""
    try:
        names = preprocessor.get_feature_names_out()
        if len(names) == transformed.shape[1]:
            return [str(name) for name in names]
    except (AttributeError, ValueError, TypeError):
        pass
    return [f"feature_{i + 1}" for i in range(transformed.shape[1])]

def _save_transformed_csv(
    transformed, preprocessor, X_original, y, ids, output_path,
):
    """Save one transformed training dataset as an ordinary CSV."""
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)
    feature_names = _get_feature_names(preprocessor, X_original, transformed)
    transformed_df = pd.DataFrame(transformed, columns=feature_names)
    output_df = pd.DataFrame({"ID": np.asarray(ids)})
    output_df = pd.concat([
        output_df.reset_index(drop=True),
        transformed_df.reset_index(drop=True),
    ], axis=1)
    output_df[y.name or "target"] = np.asarray(y)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(
        f"Saved {output_path} "
        f"({output_df.shape[0]} rows, {output_df.shape[1]} columns)"
    )

def _get_internal_training_part(split):
    """
    Recreate the internal 80/20 split of the development data.
    Only the internal training portion is returned.
    The validation portion is deliberately excluded.
    """
    X_dev = split["X_dev"]
    y_dev = split["y_dev"]
    dev_ids = split["dev_ids"]
    positions = np.arange(len(X_dev))
    train_positions, _ = train_test_split(
        positions,
        test_size=INSPECTION_VALIDATION_SIZE,
        random_state=INSPECTION_RANDOM_STATE,
        stratify=y_dev,
    )
    X_train = X_dev.iloc[train_positions].copy()
    y_train = y_dev.iloc[train_positions].copy()
    ids_train = np.asarray(dev_ids)[train_positions]
    return X_train, y_train, ids_train

def save_preprocessed_training_datasets(splits):
    """
    Save inspection-only preprocessed CSVs.
    These files are not used by the SVM or Naive Bayes pipelines.
    Only the internal training portion of each development dataset
    is included. Validation and final test rows are excluded.
    """
    print("\nSaving inspection-only preprocessed datasets...")
    print("Only internal training rows will be exported.\n")
    for dataset_name, split in splits.items():
        X_train, y_train, ids_train = _get_internal_training_part(split)
        dataset_dir = PREPROCESSED_DIR / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{dataset_name.upper()}")
        print("-" * 50)

        # Eucalyptus
        if dataset_name == "eucalyptus":
            preprocessor = build_eucalyptus_preprocessor(scale=True)
            transformed = preprocessor.fit_transform(X_train)
            _save_transformed_csv(
                transformed, preprocessor, X_train, y_train, ids_train,
                dataset_dir / "eucalyptus_preprocessed.csv",
            )

        # Newspaper
        elif dataset_name == "newspaper":
            prepared_X = prepare_newspaper_features(X_train, age_strategy="onehot")
            preprocessor = build_newspaper_preprocessor(prepared_X, scale=True)
            transformed = preprocessor.fit_transform(prepared_X)
            _save_transformed_csv(
                transformed, preprocessor, prepared_X, y_train, ids_train,
                dataset_dir / "newspaper_preprocessed.csv",
            )

        # Speech Authorship
        elif dataset_name == "speech":
            # Original representations without feature selection.
            for method in ["raw", "normalize", "tfidf"]:
                preprocessor = build_speech_preprocessor(
                    method=method, selection="none",
                )
                transformed = preprocessor.fit_transform(X_train, y_train)
                _save_transformed_csv(
                    transformed, preprocessor, X_train, y_train, ids_train,
                    dataset_dir / f"speech_{method}.csv",
                )

            # Feature selection using chi-squared scores.
            # The original Speech dataset has 10,000 features.
            for k in [6000, 4000, 2000, 1000, 500]:
                preprocessor = build_speech_preprocessor(
                    method="raw", selection="chi2", k=k,
                )
                transformed = preprocessor.fit_transform(X_train, y_train)
                _save_transformed_csv(
                    transformed, preprocessor, X_train, y_train, ids_train,
                    dataset_dir / f"speech_raw_chi2_{k}.csv",
                )

        # Parliament Voting
        elif dataset_name == "voting":
            for unknown_strategy in ["category", "most_frequent"]:
                preprocessor = build_voting_preprocessor(
                    unknown_strategy=unknown_strategy,
                )
                transformed = preprocessor.fit_transform(X_train)
                _save_transformed_csv(
                    transformed, preprocessor, X_train, y_train, ids_train,
                    dataset_dir / f"voting_{unknown_strategy}.csv",
                )
        else:
            print(f"No inspection export configured for {dataset_name}.")
    print("\nFinished saving inspection-only CSV files.")
    print(f"Output directory: {PREPROCESSED_DIR}")