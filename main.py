
from src.data_loader import load_all_datasets, inspect_datasets


def main():
    print("Loading machine learning datasets...")

    datasets = load_all_datasets()

    print("\nAll datasets loaded successfully!")

    inspect_datasets(datasets)


if __name__ == "__main__":
    main()
