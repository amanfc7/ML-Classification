import sys

import src.train_svm as training
from src.classifiers.random_forest import get_random_forest_configurations
from src.data_splitting import create_all_splits

training.TABLES_DIR = training.PROJECT_ROOT / "results" / "tables" / "random_forest"
training.MODELS_DIR = training.PROJECT_ROOT / "results" / "models" / "random_forest"


def train_random_forest(splits, dataset_names):
    training.create_directories()
    for name in dataset_names:
        X_dev, y_dev = splits[name]["X_dev"], splits[name]["y_dev"]
        configurations = get_random_forest_configurations(name, X_dev)
        training.run_holdout_experiment(name, X_dev, y_dev, configurations)
        training.run_cv_experiment(name, X_dev, y_dev, configurations)


if __name__ == "__main__":
    train_random_forest(create_all_splits(), sys.argv[1:] or ["eucalyptus", "newspaper", "speech", "voting"])