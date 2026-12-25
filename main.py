
from src.data_loader import load_all_datasets, inspect_datasets
from src.exploration import run_exploration

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    prepare_newspaper_features,
    build_newspaper_preprocessor,
    build_speech_preprocessor,
    build_voting_preprocessor,
)


def test_preprocessing(datasets):

    print("\n" + "=" * 60)
    print("TESTING PREPROCESSING")
    print("=" * 60)

    # Eucalyptus

    print("\n--- Eucalyptus ---")

    eucalyptus = datasets["eucalyptus"]

    prep = build_eucalyptus_preprocessor()

    X = prep.fit_transform(eucalyptus["X"])

    print("Original shape:", eucalyptus["X"].shape)
    print("Transformed shape:", X.shape)

    # Newspaper Churn

    print("\n--- Newspaper Churn ---")

    newspaper = datasets["newspaper"]

    print("Original shape:", newspaper["X"].shape)

    # Test 1: Age range as a categorical feature.

    print("\nNewspaper configuration 1: Age range = One-Hot")

    X_raw_onehot = prepare_newspaper_features(
        newspaper["X"],
        age_strategy="onehot",
    )

    prep_onehot = build_newspaper_preprocessor(
        X_raw_onehot
    )

    X_onehot = prep_onehot.fit_transform(X_raw_onehot)

    print("After preparation:", X_raw_onehot.shape)
    print("Transformed shape:", X_onehot.shape)

    print(
        "ZIP Code data type:",
        X_raw_onehot["Zip Code"].dtype,
    )

    # Test 2: Age range as a numerical midpoint.

    print("\nNewspaper configuration 2: Age range = Midpoint")

    X_raw_midpoint = prepare_newspaper_features(
        newspaper["X"],
        age_strategy="midpoint",
    )

    prep_midpoint = build_newspaper_preprocessor(
        X_raw_midpoint
    )

    X_midpoint = prep_midpoint.fit_transform(X_raw_midpoint)

    print("After preparation:", X_raw_midpoint.shape)
    print("Transformed shape:", X_midpoint.shape)

  
    # Speech Authorship

    print("\n--- Speech Authorship ---")

    speech = datasets["speech"]

    configurations = [
        ("raw", "none", 1000),
        ("raw", "chi2", 500),
        ("raw", "chi2", 1000),
        ("tfidf", "chi2", 1000),
        ("raw", "mutual_info", 1000),
    ]

    for method, selection, k in configurations:

        prep = build_speech_preprocessor(
            method=method,
            selection=selection,
            k=k,
        )

        X = prep.fit_transform(
            speech["X_train"],
            speech["y_train"],
        )

        print(
            f"{method}, {selection}, k={k}: {X.shape}"
        )

   
    # Parliament Voting

    print("\n--- Parliament Voting ---")

    voting = datasets["voting"]

    # Test 1: Keep unknown as a separate category.

    print("\nVoting configuration 1: Unknown = Category")

    prep_category = build_voting_preprocessor(
        unknown_strategy="category",
    )

    X_category = prep_category.fit_transform(
        voting["X_train"]
    )

    print("Original shape:", voting["X_train"].shape)
    print("Transformed shape:", X_category.shape)

    # Test 2: Replace unknown with missing and impute.

    print("\nVoting configuration 2: Unknown = Most Frequent")

    prep_imputed = build_voting_preprocessor(
        unknown_strategy="most_frequent",
    )

    X_imputed = prep_imputed.fit_transform(
        voting["X_train"]
    )

    print("Original shape:", voting["X_train"].shape)
    print("Transformed shape:", X_imputed.shape)


    # Finished

    print("\n" + "=" * 60)
    print("ALL PREPROCESSING TESTS COMPLETED!")
    print("=" * 60)


def main():

    print("Loading machine learning datasets...")

    datasets = load_all_datasets()

    print("\nAll datasets loaded successfully!")

    print("\nRunning dataset exploration...")

    inspect_datasets(datasets)

    run_exploration(datasets)

    test_preprocessing(datasets)


if __name__ == "__main__":
    main()
