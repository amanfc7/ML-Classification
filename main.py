
from src.data_loader import load_all_datasets, inspect_datasets
from src.exploration import run_exploration
from src.data_splitting import create_all_splits, inspect_splits

from src.classifiers.naive_bayes import get_naive_bayes_configurations
from src.classifiers.svm import get_svm_configurations
from src.classifiers.random_forest import get_random_forest_configurations

from src.preprocessing import (
    build_eucalyptus_preprocessor,
    prepare_newspaper_features,
    build_newspaper_preprocessor,
    build_speech_preprocessor,
    build_voting_preprocessor,
)

from src.train_nb import train_all_naive_bayes
from src.train_svm import train_all_svm
from src.train_rf import train_random_forest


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
    X_raw_onehot = prepare_newspaper_features(newspaper["X"], age_strategy="onehot")
    prep_onehot = build_newspaper_preprocessor(X_raw_onehot)
    X_onehot = prep_onehot.fit_transform(X_raw_onehot)
    print("After preparation:", X_raw_onehot.shape)
    print("Transformed shape:", X_onehot.shape)
    print("ZIP Code data type:", X_raw_onehot["Zip Code"].dtype)

    # Test 2: Age range as a numerical midpoint.
    print("\nNewspaper configuration 2: Age range = Midpoint")
    X_raw_midpoint = prepare_newspaper_features(newspaper["X"], age_strategy="midpoint")
    prep_midpoint = build_newspaper_preprocessor(X_raw_midpoint)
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
        prep = build_speech_preprocessor(method=method, selection=selection, k=k)
        X = prep.fit_transform(speech["X_train"], speech["y_train"])
        print(f"{method}, {selection}, k={k}: {X.shape}")

    # Parliament Voting
    print("\n--- Parliament Voting ---")

    # Test 1: Keep unknown as a separate category.
    print("\nVoting configuration 1: Unknown = Category")
    prep_category = build_voting_preprocessor(unknown_strategy="category")
    voting = datasets["voting"]
    X_category = prep_category.fit_transform(voting["X_train"])
    print("Original shape:", voting["X_train"].shape)
    print("Transformed shape:", X_category.shape)

    # Test 2: Replace unknown with missing and impute.
    print("\nVoting configuration 2: Unknown = Most Frequent")
    prep_imputed = build_voting_preprocessor(unknown_strategy="most_frequent")
    X_imputed = prep_imputed.fit_transform(voting["X_train"])
    print("Original shape:", voting["X_train"].shape)
    print("Transformed shape:", X_imputed.shape)
    print("\n" + "=" * 60)
    print("ALL PREPROCESSING TESTS COMPLETED!")
    print("=" * 60)


def test_naive_bayes(datasets):
    print("\n" + "=" * 60)
    print("TESTING NAIVE BAYES CLASSIFIERS")
    print("=" * 60)

    # Eucalyptus
    print("\n--- Eucalyptus: GaussianNB and CategoricalNB ---")
    eucalyptus = datasets["eucalyptus"]
    configurations = get_naive_bayes_configurations("eucalyptus", X_train=eucalyptus["X"])
    model = configurations[0]["pipeline"]
    model.fit(eucalyptus["X"], eucalyptus["y"])
    predictions = model.predict(eucalyptus["X"])
    print("Configurations:", len(configurations))
    print("Model:", configurations[0]["name"])
    print("Predictions:", len(predictions))

    # Newspaper Churn
    print("\n--- Newspaper: CategoricalNB ---")
    newspaper = datasets["newspaper"]
    configurations = get_naive_bayes_configurations("newspaper", X_train=newspaper["X"])
    model = configurations[0]["pipeline"]
    model.fit(newspaper["X"], newspaper["y"])
    predictions = model.predict(newspaper["X"])
    print("Configurations:", len(configurations))
    print("Model:", configurations[0]["name"])
    print("Predictions:", len(predictions))

    # Speech Authorship
    print("\n--- Speech: MultinomialNB and ComplementNB ---")
    speech = datasets["speech"]
    configurations = get_naive_bayes_configurations("speech")
    multinomial = configurations[0]["pipeline"]
    multinomial.fit(speech["X_train"], speech["y_train"])
    predictions = multinomial.predict(speech["X_train"])
    print("MultinomialNB predictions:", len(predictions))
    complement_config = next(config for config in configurations if config["name"].startswith("ComplementNB"))
    complement = complement_config["pipeline"]
    complement.fit(speech["X_train"], speech["y_train"])
    predictions = complement.predict(speech["X_train"])
    print("ComplementNB predictions:", len(predictions))
    print("Total configurations:", len(configurations))

    # Parliament Voting
    print("\n--- Parliament Voting: CategoricalNB ---")
    voting = datasets["voting"]
    configurations = get_naive_bayes_configurations("voting")
    model = configurations[0]["pipeline"]
    model.fit(voting["X_train"], voting["y_train"])
    predictions = model.predict(voting["X_train"])
    print("Configurations:", len(configurations))
    print("Predictions:", len(predictions))
    print("\n" + "=" * 60)
    print("NAIVE BAYES PIPELINE TESTS COMPLETED!")
    print("=" * 60)


def test_svm_configurations(datasets):
    print("\n" + "=" * 60)
    print("TESTING SVM CLASSIFIERS")
    print("=" * 60)
    for name, dataset in datasets.items():
        print(f"\n--- {name.upper()} ---")
        if name in ["speech", "voting"]:
            X = dataset["X_train"]
            y = dataset["y_train"]
        else:
            X = dataset["X"]
            y = dataset["y"]
        if name == "newspaper":
            configurations = get_svm_configurations(name, X_train=X)
        else:
            configurations = get_svm_configurations(name)
        print("Available configurations:", len(configurations))
        config = configurations[0]
        model = config["pipeline"]
        model.fit(X, y)
        predictions = model.predict(X)
        assert len(predictions) == len(y)
        print(f"OK: {config['name']}")
    print("\n" + "=" * 60)
    print("SVM SMOKE TESTS COMPLETED!")
    print("=" * 60)


def test_random_forest_configurations(datasets):
    print("\n" + "=" * 60)
    print("TESTING RANDOM FOREST CLASSIFIERS")
    print("=" * 60)
    for name, dataset in datasets.items():
        print(f"\n--- {name.upper()} ---")
        if name in ["speech", "voting"]:
            X = dataset["X_train"]
            y = dataset["y_train"]
        else:
            X = dataset["X"]
            y = dataset["y"]
        configurations = get_random_forest_configurations(name, X)
        print("Available configurations:", len(configurations))

        # Fit only one representative configuration as a smoke test.
        config = configurations[0]
        model = config["pipeline"]
        model.fit(X, y)
        predictions = model.predict(X)
        assert len(predictions) == len(y)
        print(f"OK: {config['name']}")
    print("\n" + "=" * 60)
    print("RANDOM FOREST SMOKE TESTS COMPLETED!")
    print("=" * 60)


def main():
    print("Loading datasets...")
    datasets = load_all_datasets()
    print("\nInspecting datasets...")
    inspect_datasets(datasets)
    print("\nRunning exploratory data analysis...")
    run_exploration(datasets)
    print("\nCreating development/test splits...")
    dataset_splits = create_all_splits()
    inspect_splits(dataset_splits)
    print("\nRunning preprocessing tests...")
    test_preprocessing(datasets)

    # Naive Bayes experiments
    print("\n" + "=" * 60)
    print("STARTING NAIVE BAYES EXPERIMENTS")
    print("=" * 60)
    nb_results = train_all_naive_bayes(dataset_splits)
    print("\nNaive Bayes experiments completed.")

    # SVM experiments
    print("\n" + "=" * 60)
    print("STARTING SVM EXPERIMENTS")
    print("=" * 60)
    svm_results = train_all_svm(dataset_splits)
    print("\nSVM experiments completed.")
    
    # Random Forest experiments
    print("\n" + "=" * 60)
    print("STARTING RANDOM FOREST EXPERIMENTS")
    print("=" * 60)
    train_random_forest(dataset_splits, [
        "eucalyptus", "newspaper", "speech", "voting",
    ])
    print("\nRandom Forest experiments completed.")
    print("\nPipeline completed.")


if __name__ == "__main__":
    main()
