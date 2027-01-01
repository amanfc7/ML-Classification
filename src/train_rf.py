
import sys
from pathlib import Path
import src.train_svm as training
from src.classifiers.random_forest import get_random_forest_configurations
from src.data_splitting import create_all_splits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "results" / "tables" / "random_forest"
MODELS_DIR = PROJECT_ROOT / "results" / "models" / "random_forest"

def train_random_forest(splits, dataset_names):
    """Run holdout and CV experiments for Random Forest."""
    training.create_directories(TABLES_DIR, MODELS_DIR)
    for name in dataset_names:
        print("\n" + "#" * 65)
        print(f"RANDOM FOREST: {name.upper()}")
        print("#" * 65)
        X_dev = splits[name]["X_dev"]
        y_dev = splits[name]["y_dev"]
        configurations = get_random_forest_configurations(name, X_dev)
        selection_metric = "accuracy" if name == "speech" else "f1_macro"
        print(f"Available configurations: {len(configurations)}")
        print(f"Model selection metric: {selection_metric}")
        print(f"Expected CV model fits: {len(configurations) * 8}")
        training.run_holdout_experiment(
            name, X_dev, y_dev, configurations,
            tables_dir=TABLES_DIR,
            models_dir=MODELS_DIR,
            classifier_name="random_forest",
            selection_metric=selection_metric,
        )
        training.run_cv_experiment(
            name, X_dev, y_dev, configurations,
            tables_dir=TABLES_DIR,
            models_dir=MODELS_DIR,
            classifier_name="random_forest",
            selection_metric=selection_metric,
        )
    print("\n" + "=" * 65)
    print("ALL RANDOM FOREST EXPERIMENTS COMPLETED")
    print("=" * 65)
    print(f"Results saved in: {TABLES_DIR}")
    print(f"Models saved in: {MODELS_DIR}")
    print(f"Best configurations saved in: {PROJECT_ROOT / 'results' / 'best_configurations' / 'random_forest_best_configurations.csv'}")

if __name__ == "__main__":
    train_random_forest(
        create_all_splits(),
        sys.argv[1:] or ["eucalyptus", "newspaper", "speech", "voting"],
    )
