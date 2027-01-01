
import re
from pathlib import Path
from functools import partial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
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

def make_one_hot_encoder(min_frequency=None):
    """Create a OneHotEncoder with optional infrequent-category grouping."""
    return OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=True,
        min_frequency=min_frequency,
    )

def make_numeric_pipeline(scale=True):
    """Impute missing numerical values and optionally scale features."""
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)

def make_categorical_pipeline(min_frequency=None):
    """Impute missing categorical values and apply one-hot encoding."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder(min_frequency)),
    ])

# Eucalyptus preprocessing

EUCALYPTUS_CATEGORICAL_COLUMNS = [
    "Abbrev", "Rep", "Locality", "Map_Ref", "Latitude", "Sp",
]
EUCALYPTUS_NUMERIC_COLUMNS = [
    "Altitude", "Rainfall", "Frosts", "Year", "PMCno", "DBH", "Ht",
    "Surv", "Vig", "Ins_res", "Stem_Fm", "Crown_Fm", "Brnch_Fm",
]

def build_eucalyptus_preprocessor(scale=True, min_frequency=None):
    """Build the standard mixed-feature Eucalyptus preprocessor."""
    return ColumnTransformer([
        ("numeric", make_numeric_pipeline(scale), EUCALYPTUS_NUMERIC_COLUMNS),
        (
            "categorical",
            make_categorical_pipeline(min_frequency),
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
        c for c in EUCALYPTUS_NUMERIC_COLUMNS if c in X.columns
    ]
    categorical_columns = [
        c for c in EUCALYPTUS_CATEGORICAL_COLUMNS if c in X.columns
    ]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("discretizer", KBinsDiscretizer(
            n_bins=n_bins,
            encode="ordinal",
            strategy="quantile",
            quantile_method="linear",
        )),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
        ("shift_categories", FunctionTransformer(
            shift_category_codes,
            validate=False,
        )),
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

def build_newspaper_preprocessor(
    X,
    scale=True,
    min_frequency=None,
):
    """
    Build standard preprocessing based on prepared Newspaper data.
    min_frequency:
        None - retain all categories
        int  - group categories occurring fewer than this number of times
    """
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    return ColumnTransformer([
        ("numeric", make_numeric_pipeline(scale), numeric_columns),
        (
            "categorical",
            make_categorical_pipeline(min_frequency),
            categorical_columns,
        ),
    ])

# Speech Authorship preprocessing

def build_speech_preprocessor(
    method="raw",
    selection="none",
    k=1000,
    sublinear_tf=False,
):
    """
    Transform the existing Speech word-count matrix.
    method:
        raw       - original word counts
        normalize - L2-normalised word counts
        tfidf     - TF-IDF followed by L2 normalisation
    selection:
        none        - retain all features
        chi2        - select using chi-squared scores
        mutual_info - select using mutual information
    k:
        Number of features to retain.
    sublinear_tf:
        Apply sublinear term-frequency scaling when method='tfidf'.
    """
    steps = []
    if method == "normalize":
        steps.append(("normalize", Normalizer(norm="l2")))
    elif method == "tfidf":
        steps.append((
            "tfidf",
            TfidfTransformer(
                norm="l2",
                sublinear_tf=sublinear_tf,
            ),
        ))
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
        steps.append((
            "selection",
            SelectKBest(
                score_func=partial(
                    mutual_info_classif,
                    discrete_features=True,
                    random_state=42,
                ),
                k=k,
            ),
        ))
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

def build_voting_preprocessor(unknown_strategy="most_frequent"):
    """
    One-hot encode Voting features.
    Unknown values are always replaced with missing values and
    imputed using the most frequent value in the training data.
    """
    if unknown_strategy != "most_frequent":
        raise ValueError(
            "Voting preprocessing now uses only "
            "unknown_strategy='most_frequent'."
        )
    categorical_columns = [f"vote-{i:02d}" for i in range(1, 17)]
    categorical_pipeline = Pipeline([
        (
            "replace_unknown",
            FunctionTransformer(
                replace_unknown_with_nan,
                validate=False,
            ),
        ),
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder()),
    ])
    return ColumnTransformer([
        ("categorical", categorical_pipeline, categorical_columns),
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
    Categorical features are encoded as nonnegative integer codes.
    """
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("discretizer", KBinsDiscretizer(
            n_bins=n_bins,
            encode="ordinal",
            strategy="quantile",
            quantile_method="linear",
        )),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
        ("shift_categories", FunctionTransformer(
            shift_category_codes,
            validate=False,
        )),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])

def build_voting_categorical_nb_preprocessor():
    """
    Prepare Parliament Voting features for CategoricalNB.
    Unknown values are treated as missing and imputed using
    the most frequent value in each training-fold feature.
    Each vote column is encoded independently.
    """
    categorical_columns = [f"vote-{i:02d}" for i in range(1, 17)]
    categorical_pipeline = Pipeline([
        (
            "replace_unknown",
            FunctionTransformer(
                replace_unknown_with_nan,
                validate=False,
            ),
        ),
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
        ("shift_categories", FunctionTransformer(
            shift_category_codes,
            validate=False,
        )),
    ])
    return ColumnTransformer([
        ("categorical", categorical_pipeline, categorical_columns),
    ])

# PREPROCESSED DATA EXPORT
# Inspection only: these CSVs are NOT used for model training.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESSED_DIR = PROJECT_ROOT / "results" / "preprocessed_data"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures" / "preprocessing"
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
    transformed,
    preprocessor,
    X_original,
    y,
    ids,
    output_path,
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
    These files are for inspection only and are not used by any
    model training pipeline.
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

        if dataset_name == "eucalyptus":
            preprocessor = build_eucalyptus_preprocessor(scale=True)
            transformed = preprocessor.fit_transform(X_train)
            _save_transformed_csv(
                transformed, preprocessor, X_train, y_train, ids_train,
                dataset_dir / "eucalyptus_preprocessed.csv",
            )

        elif dataset_name == "newspaper":
            prepared_X = prepare_newspaper_features(
                X_train, age_strategy="onehot",
            )
            preprocessor = build_newspaper_preprocessor(
                prepared_X, scale=True,
            )
            transformed = preprocessor.fit_transform(prepared_X)
            _save_transformed_csv(
                transformed, preprocessor, prepared_X, y_train, ids_train,
                dataset_dir / "newspaper_preprocessed.csv",
            )

        elif dataset_name == "speech":
            for method in ["raw", "normalize", "tfidf"]:
                preprocessor = build_speech_preprocessor(
                    method=method, selection="none",
                )
                transformed = preprocessor.fit_transform(X_train, y_train)
                _save_transformed_csv(
                    transformed, preprocessor, X_train, y_train, ids_train,
                    dataset_dir / f"speech_{method}.csv",
                )

            for sublinear_tf in [False, True]:
                preprocessor = build_speech_preprocessor(
                    method="tfidf",
                    selection="none",
                    sublinear_tf=sublinear_tf,
                )
                transformed = preprocessor.fit_transform(X_train, y_train)
                suffix = "sublinear" if sublinear_tf else "standard"
                _save_transformed_csv(
                    transformed, preprocessor, X_train, y_train, ids_train,
                    dataset_dir / f"speech_tfidf_{suffix}.csv",
                )

            for method in ["raw", "tfidf"]:
                for k in [8000, 6000, 4000, 5000, 2000, 1000, 500]:
                    preprocessor = build_speech_preprocessor(
                        method=method,
                        selection="chi2",
                        k=k,
                        sublinear_tf=False,
                    )
                    transformed = preprocessor.fit_transform(X_train, y_train)
                    _save_transformed_csv(
                        transformed, preprocessor, X_train, y_train, ids_train,
                        dataset_dir / f"speech_{method}_chi2_{k}.csv",
                    )

            for k in [6000, 4000, 2000, 1000]:
                preprocessor = build_speech_preprocessor(
                    method="raw",
                    selection="mutual_info",
                    k=k,
                )
                transformed = preprocessor.fit_transform(X_train, y_train)
                _save_transformed_csv(
                    transformed, preprocessor, X_train, y_train, ids_train,
                    dataset_dir / f"speech_raw_mutual_info_{k}.csv",
                )

        elif dataset_name == "voting":
            preprocessor = build_voting_preprocessor(
                unknown_strategy="most_frequent",
            )
            transformed = preprocessor.fit_transform(X_train)
            _save_transformed_csv(
                transformed, preprocessor, X_train, y_train, ids_train,
                dataset_dir / "voting_most_frequent.csv",
            )
        else:
            print(f"No inspection export configured for {dataset_name}.")

    print("\nFinished saving inspection-only preprocessed datasets.")
    print(f"Output directory: {PREPROCESSED_DIR}")

# PREPROCESSING VISUALIZATIONS
# All transformations are fitted only on
# the internal training portion of the development data.

PLOT_COLORS = {
    "original": "#526D82",
    "imputed": "#E07A5F",
    "scaled": "#3D8B7D",
    "discretized": "#E6A23C",
    "onehot": "#5776A8",
    "ordinal": "#9B72AA",
    "raw": "#526D82",
    "normalized": "#3D8B7D",
    "tfidf": "#E6A23C",
    "chi2": "#5776A8",
    "mutual_info": "#9B72AA",
}

def _plot_style():
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=0.9,
    )
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFC",
        "axes.titleweight": "bold",
        "axes.labelcolor": "#344054",
        "xtick.color": "#344054",
        "ytick.color": "#344054",
        "savefig.dpi": 300,
    })

def _save_figure(fig, filename):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"Saved figure: {path}")

def _to_dense(X):
    if sparse.issparse(X):
        return X.toarray()
    return np.asarray(X)

def _missing_count(X):
    return int(X.isna().sum().sum())

def _transformed_missing_count(X):
    if sparse.issparse(X):
        return int(np.isnan(X.data).sum())
    return int(np.isnan(np.asarray(X, dtype=float)).sum())

# FIGURE 1: Missing values and imputation

def plot_missing_values(splits):
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    dataset_names = ["eucalyptus", "newspaper", "voting"]

    for ax, name in zip(axes, dataset_names):
        X, _, _ = _get_internal_training_part(splits[name])

        if name == "eucalyptus":
            before = X.copy()
            preprocessor = build_eucalyptus_preprocessor()
            transformed = preprocessor.fit_transform(X)
            title = "Eucalyptus"

        elif name == "newspaper":
            before = replace_unknown_with_nan(X.copy())
            prepared = prepare_newspaper_features(
                X, age_strategy="onehot",
            )
            preprocessor = build_newspaper_preprocessor(prepared)
            transformed = preprocessor.fit_transform(prepared)
            before = prepared
            title = "Newspaper Churn"

        else:
            before = replace_unknown_with_nan(X.copy())
            preprocessor = build_voting_preprocessor(
                unknown_strategy="most_frequent",
            )
            transformed = preprocessor.fit_transform(X)
            title = "Parliament Voting"

        counts = before.isna().sum().sort_values(ascending=False)
        counts = counts[counts > 0].head(10)

        if counts.empty:
            ax.text(
                0.5, 0.5, "No missing values detected",
                ha="center", va="center", transform=ax.transAxes,
            )
            ax.set_title(title)
            continue

        plot_df = pd.DataFrame({
            "Feature": counts.index,
            "Before imputation": counts.values,
            "After imputation": np.zeros(len(counts)),
        })
        plot_df = plot_df.melt(
            id_vars="Feature",
            var_name="Stage",
            value_name="Missing values",
        )
        sns.barplot(
            data=plot_df,
            y="Feature",
            x="Missing values",
            hue="Stage",
            palette={
                "Before imputation": PLOT_COLORS["original"],
                "After imputation": PLOT_COLORS["imputed"],
            },
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Missing values")
        ax.set_ylabel("")
        ax.legend(fontsize=8, loc="lower right")

        remaining = _transformed_missing_count(transformed)
        ax.text(
            0.98, 0.02,
            f"Missing values after transformation: {remaining}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
        )

    fig.suptitle(
        "Missing-value handling before and after preprocessing",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_figure(fig, "figure_1_missing_values_imputation.png")

# FIGURE 2: Numerical transformations

def plot_numerical_transformations(splits):
    X_news, _, _ = _get_internal_training_part(splits["newspaper"])
    X_euc, _, _ = _get_internal_training_part(splits["eucalyptus"])

    fig = plt.figure(figsize=(18, 11))
    grid = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.3)

    range_features = ["HH Income", "weekly fee", "Age range"]

    prepared_midpoint = prepare_newspaper_features(
        X_news, age_strategy="midpoint",
    )

    for i, column in enumerate(range_features):
        ax = fig.add_subplot(grid[0, i])

        if column not in X_news.columns or column not in prepared_midpoint.columns:
            ax.set_visible(False)
            continue

        original = X_news[column].dropna().astype(str)
        original_counts = original.value_counts().head(8).sort_values()

        if not original_counts.empty:
            original_counts.plot(
                kind="barh",
                ax=ax,
                color=PLOT_COLORS["original"],
            )
        ax.set_title(f"{column}: original ranges")
        ax.set_xlabel("Number of records")
        ax.set_ylabel("Original range")

        midpoint = pd.to_numeric(
            prepared_midpoint[column], errors="coerce",
        ).dropna()

        ax2 = ax.twiny()
        if len(midpoint):
            sns.kdeplot(
                x=midpoint,
                ax=ax2,
                color=PLOT_COLORS["imputed"],
                fill=False,
                linewidth=2,
            )
        ax2.set_xlabel("Midpoint distribution", color=PLOT_COLORS["imputed"])
        ax2.tick_params(axis="x", colors=PLOT_COLORS["imputed"])

    numeric_columns = [
        c for c in EUCALYPTUS_NUMERIC_COLUMNS if c in X_euc.columns
    ]
    selected_columns = [
        c for c in ["Altitude", "Rainfall", "DBH"]
        if c in numeric_columns
    ]

    standard_pipeline = make_numeric_pipeline(scale=True)
    standard_pipeline.fit(X_euc[numeric_columns])
    standard_values = standard_pipeline.transform(X_euc[numeric_columns])

    nb_preprocessor = build_eucalyptus_categorical_nb_preprocessor(
        X_euc, n_bins=5,
    )
    nb_preprocessor.fit(X_euc)
    discretizer_pipeline = nb_preprocessor.named_transformers_["numeric"]
    discretized_values = discretizer_pipeline.transform(
        X_euc[numeric_columns],
    )

    for i, column in enumerate(selected_columns):
        ax = fig.add_subplot(grid[1, i])
        col_index = numeric_columns.index(column)

        scaled = standard_values[:, col_index]
        bins = discretized_values[:, col_index]

        ax.hist(
            scaled,
            bins=25,
            color=PLOT_COLORS["scaled"],
            alpha=0.85,
            edgecolor="white",
        )
        ax.set_title(f"{column}: standardized values")
        ax.set_xlabel("Standardized value")
        ax.set_ylabel("Frequency")

        ax2 = ax.twinx()
        bin_counts = pd.Series(bins).value_counts().sort_index()
        ax2.plot(
            bin_counts.index,
            bin_counts.values,
            marker="o",
            linewidth=2,
            color=PLOT_COLORS["discretized"],
        )
        ax2.set_ylabel("Records per quantile bin")
        ax2.set_xlabel("Quantile bin")

    fig.suptitle(
        "Numerical preprocessing: midpoint conversion, scaling and discretization",
        fontsize=16,
        fontweight="bold",
        y=0.99,
    )
    _save_figure(fig, "figure_2_numerical_transformations.png")

# FIGURE 3: Categorical encoding

def plot_categorical_encoding(splits):
    X, _, _ = _get_internal_training_part(splits["eucalyptus"])

    columns = [
        c for c in EUCALYPTUS_CATEGORICAL_COLUMNS if c in X.columns
    ][:5]

    if not columns:
        return

    sample = X[columns].head(25).copy()

    # Fit the categorical pipeline using exactly the selected columns.
    categorical_pipeline = make_categorical_pipeline()
    categorical_pipeline.fit(X[columns])

    # One-hot encoding.
    imputed = categorical_pipeline.named_steps["imputer"].transform(sample)
    onehot_encoder = categorical_pipeline.named_steps["onehot"]
    onehot = _to_dense(onehot_encoder.transform(imputed))

    # Ordinal encoding for CategoricalNB.
    nb_preprocessor = build_eucalyptus_categorical_nb_preprocessor(
        X, n_bins=5,
    )
    nb_preprocessor.fit(X)

    ordinal_pipeline = nb_preprocessor.named_transformers_["categorical"]

    # The ordinal pipeline was fitted on ALL categorical columns.
    # Transform using exactly those same columns.
    all_cat_cols = [
        c for c in EUCALYPTUS_CATEGORICAL_COLUMNS if c in X.columns
    ]

    ordinal = ordinal_pipeline.transform(X[all_cat_cols].head(25))

    fig, axes = plt.subplots(1, 3, figsize=(19, 7))

    # Original categorical values.
    original_codes = sample.apply(
        lambda col: pd.factorize(col.astype(str))[0],
    )

    sns.heatmap(
        original_codes,
        cmap="Blues",
        cbar=False,
        linewidths=0.25,
        ax=axes[0],
    )
    axes[0].set_title("Original categorical values")
    axes[0].set_xlabel("Original features")
    axes[0].set_ylabel("Sample records")

    # One-hot encoded representation.
    displayed_onehot = onehot[:, :min(30, onehot.shape[1])]

    sns.heatmap(
        displayed_onehot,
        cmap="YlGnBu",
        cbar=False,
        linewidths=0.15,
        ax=axes[1],
    )
    axes[1].set_title("One-hot encoded representation")
    axes[1].set_xlabel("Encoded columns (first 30)")
    axes[1].set_ylabel("Sample records")

    # Ordinal encoded representation.
    sns.heatmap(
        ordinal,
        cmap="Purples",
        cbar=True,
        linewidths=0.25,
        ax=axes[2],
    )

    axes[2].set_xticklabels(all_cat_cols, rotation=45, ha="right")
    axes[2].set_title("Ordinal encoded representation")
    axes[2].set_xlabel("Original features")
    axes[2].set_ylabel("Sample records")

    fig.suptitle(
        "Categorical encoding: original, one-hot and ordinal representations",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()
    _save_figure(fig, "figure_3_categorical_encoding.png")

# FIGURE 4: Speech representations

def plot_speech_representations(splits):
    X, _, _ = _get_internal_training_part(splits["speech"])

    if sparse.issparse(X):
        X_matrix = X.tocsr()
    else:
        X_matrix = np.asarray(X)

    total_counts = np.asarray(X_matrix.sum(axis=0)).ravel()
    selected = np.argsort(total_counts)[-25:]

    representations = {
        "Raw counts": build_speech_preprocessor(method="raw"),
        "L2 normalization": build_speech_preprocessor(method="normalize"),
        "TF-IDF": build_speech_preprocessor(method="tfidf"),
    }

    fig = plt.figure(figsize=(17, 10))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.2, 0.8])

    norm_results = {}
    sparsity_results = {}

    color_lookup = {
        "Raw counts": PLOT_COLORS["raw"],
        "L2 normalization": PLOT_COLORS["normalized"],
        "TF-IDF": PLOT_COLORS["tfidf"],
    }

    for i, (name, preprocessor) in enumerate(representations.items()):
        transformed = preprocessor.fit_transform(X_matrix)
        block = transformed[:30, selected]
        block = _to_dense(block)

        ax = fig.add_subplot(grid[0, i])
        sns.heatmap(
            block,
            cmap="mako",
            cbar=True,
            xticklabels=False,
            yticklabels=False,
            ax=ax,
        )
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Selected frequent word features")
        ax.set_ylabel("First 30 documents")

        if sparse.issparse(transformed):
            norms = np.sqrt(
                np.asarray(transformed.multiply(transformed).sum(axis=1)).ravel()
            )
            nonzero = transformed.nnz
            total = transformed.shape[0] * transformed.shape[1]
        else:
            dense = np.asarray(transformed)
            norms = np.linalg.norm(dense, axis=1)
            nonzero = np.count_nonzero(dense)
            total = dense.size

        norm_results[name] = norms
        sparsity_results[name] = 100 * (1 - nonzero / total)

    ax = fig.add_subplot(grid[1, :])
    for name, norms in norm_results.items():
        sns.kdeplot(
            norms,
            ax=ax,
            color=color_lookup[name],
            linewidth=2.3,
            label=name,
        )

    ax.set_title("Distribution of document vector norms")
    ax.set_xlabel("L2 vector norm")
    ax.set_ylabel("Density")
    ax.legend()

    sparsity_text = " | ".join(
        f"{name}: {value:.1f}% sparse"
        for name, value in sparsity_results.items()
    )
    fig.suptitle(
        "Speech Authorship: raw counts, normalization and TF-IDF",
        fontsize=16,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5, 0.015,
        sparsity_text,
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    _save_figure(fig, "figure_4_speech_representations.png")

# FIGURE 5: Speech feature selection

def plot_speech_feature_selection(splits):
    X, y, _ = _get_internal_training_part(splits["speech"])

    X_matrix = X.tocsr() if sparse.issparse(X) else np.asarray(X)
    original_count = X_matrix.shape[1]

    chi_selector = SelectKBest(score_func=chi2, k="all")
    chi_selector.fit(X_matrix, y)
    chi_scores = np.nan_to_num(
        chi_selector.scores_,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    mi_selector = SelectKBest(
        score_func=partial(
            mutual_info_classif,
            discrete_features=True,
            random_state=42,
        ),
        k="all",
    )
    mi_selector.fit(X_matrix, y)
    mi_scores = np.nan_to_num(
        mi_selector.scores_,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    for ax, scores, title, color in [
        (axes[0], chi_scores, "Chi-squared", PLOT_COLORS["chi2"]),
        (axes[1], mi_scores, "Mutual information", PLOT_COLORS["mutual_info"]),
    ]:
        top_indices = np.argsort(scores)[-15:][::-1]
        top_scores = scores[top_indices]
        ax.bar(
            range(1, 16),
            top_scores,
            color=color,
            edgecolor="white",
            width=0.75,
        )
        ax.set_title(f"Top 15 {title} scores")
        ax.set_xlabel("Feature rank")
        ax.set_ylabel("Selection score")
        ax.set_xticks(range(1, 16))

    k_values = [500, 1000, 2000, 4000, 6000, 8000]
    ax = axes[2]
    ax.plot(
        k_values,
        k_values,
        marker="o",
        linewidth=2.5,
        color=PLOT_COLORS["chi2"],
        label="Chi-squared",
    )
    ax.plot(
        k_values,
        k_values,
        marker="s",
        linewidth=2,
        linestyle="--",
        color=PLOT_COLORS["mutual_info"],
        label="Mutual information",
    )
    ax.axhline(
        original_count,
        color=PLOT_COLORS["original"],
        linestyle=":",
        linewidth=2,
        label=f"Original features ({original_count:,})",
    )
    ax.set_title("Number of retained features")
    ax.set_xlabel("Selected feature count (k)")
    ax.set_ylabel("Features retained")
    ax.legend(fontsize=8)

    fig.suptitle(
        "Speech Authorship: feature selection and dimensionality reduction",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_figure(fig, "figure_5_speech_feature_selection.png")

def run_preprocessing_visualizations(splits):
    """Generate exactly five preprocessing figures."""
    print("\n" + "=" * 60)
    print("GENERATING PREPROCESSING VISUALIZATIONS")
    print("=" * 60)

    _plot_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    plot_missing_values(splits)
    plot_numerical_transformations(splits)
    plot_categorical_encoding(splits)
    plot_speech_representations(splits)
    plot_speech_feature_selection(splits)

    print("\nAll five preprocessing figures generated.")
    print(f"Output directory: {FIGURE_DIR}")
