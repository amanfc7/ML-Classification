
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

    # Newspaper
    print("\n--- Newspaper Churn ---")

    newspaper = datasets["newspaper"]

    X_raw = prepare_newspaper_features(newspaper["X"])

    prep = build_newspaper_preprocessor(X_raw)

    X = prep.fit_transform(X_raw)

    print("Original shape:", newspaper["X"].shape)
    print("After preparation:", X_raw.shape)
    print("Transformed shape:", X.shape)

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

    prep = build_voting_preprocessor()

    X = prep.fit_transform(voting["X_train"])

    print("Original shape:", voting["X_train"].shape)
    print("Transformed shape:", X.shape)

    print("\nAll preprocessing tests completed!")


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
