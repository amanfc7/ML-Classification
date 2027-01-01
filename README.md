# Machine Learning Classification 

## 1. Project Overview

This project compares three classification algorithms across four datasets:

- **Naive Bayes (NB):** probabilistic classification.
- **Support Vector Machine (SVM):** margin-based classification.
- **Random Forest (RF):** ensemble learning using decision trees.

The objective is to investigate preprocessing strategies, compare different hyperparameter configurations, evaluate model performance and runtime, and identify suitable models for each dataset.

## 2. Datasets

| Dataset | Task | Characteristics | Evaluation metric |
|---|---|---|---|
| Eucalyptus | Predict tree utility | Mixed numerical and categorical features, missing values, 5 classes | Macro F1 |
| NewspaperChurn | Predict subscription churn | Mixed features, missing values, numerical ranges, binary target | Macro F1 |
| Speech Authorship | Identify the author of speech documents | 10,000 sparse word-count features, 50 classes | Accuracy |
| Parliament Voting | Predict parliamentary voting class | 16 categorical voting features, 9 classes | Macro F1 |

The competition datasets provide labelled `.lrn.csv` files and unlabelled `.tes.csv` files. The `.sol.ex.csv` files were not used for training or model selection.

## 3. Data Exploration and Preprocessing

The datasets were loaded and explored before model development. This included examining feature types, missing values, class distributions, numerical ranges, categorical variables and dataset dimensions.

Preprocessing was adapted to each dataset:

### Eucalyptus
- Missing values were handled using numerical and categorical imputation.
- DBH values above 1000 were treated as invalid and converted to missing values.
- Numerical and categorical features were processed separately.
- Naive Bayes configurations used numerical discretization with `KBinsDiscretizer` and categorical encoding.

### NewspaperChurn
- `SubscriptionID` was excluded from predictors.
- `State` and `Address` were excluded.
- Unknown and missing values were handled.
- Income and weekly fee ranges were converted to numerical midpoints.
- Age was represented using either one-hot encoding or midpoint conversion, depending on the configuration.
- Numerical and categorical features received appropriate imputation and encoding.

### Speech Authorship
- The document ID was excluded from predictors.
- The 10,000 word-count features were retained as text-derived numerical features.
- Different representations were investigated: raw counts, L2 normalization and TF-IDF.
- Sublinear term frequency and feature selection using chi-square and mutual information were also explored.
- Zero values were retained because they represent words absent from documents.

### Parliament Voting
- The ID column was excluded from predictors.
- Voting variables were treated as categorical features.
- Unknown voting values were handled using most-frequent imputation.
- Categorical encoding was used instead of treating arbitrary category labels as numerical quantities.

All learned preprocessing operations were implemented inside scikit-learn pipelines. This ensured that imputers, encoders, scalers, discretizers and feature selectors were fitted using the corresponding training data rather than validation or test data.

## 4. Experimental Methodology

### Initial experiments and iterative hyperparameter refinement

Initial experiments investigated multiple configurations for each classifier and dataset. Their results were inspected to identify promising preprocessing choices and hyperparameter settings.

Based on these observations, the candidate configurations were refined and expanded around promising parameter combinations. The experiments were then executed again to investigate whether performance could be improved.

This process is iterative hyperparameter tuning and search refinement. It is not neural-network fine-tuning.

### Holdout evaluation

An 80/20 stratified development split was used for holdout experiments:

- 80% for fitting candidate models.
- 20% for evaluating their performance.
- Random state: 42.

Candidate configurations were evaluated and ranked using the dataset's selected evaluation metric. The best holdout configuration was subsequently refitted using the complete development dataset.

### Cross-validation

An 8-fold stratified cross-validation procedure was used:

- `StratifiedKFold`
- `n_splits=8`
- `shuffle=True`
- `random_state=42`

The complete preprocessing and classification pipelines were evaluated within each fold.

Search strategies:

- **Naive Bayes:** `RandomizedSearchCV` over a finite candidate list, with all available configurations evaluated.
- **SVM:** `GridSearchCV`.
- **Random Forest:** sampled candidate configurations evaluated through the shared holdout and cross-validation training procedures.

The selection metrics were:

- Speech Authorship: accuracy.
- Eucalyptus, NewspaperChurn and Parliament Voting: macro F1.

Multiple metrics were recorded, including accuracy, macro precision, macro recall and macro F1. Cross-validation macro F1 standard deviation was also recorded to examine performance variation between folds.

## 5. Best Cross-Validation Configurations

The following configurations were selected using the corresponding dataset selection metric.

| Dataset | Classifier | Main configuration | Accuracy | Macro F1 |
|---|---|---|---:|---:|
| Eucalyptus | NB | CategoricalNB, 12 bins, alpha 0.001, no fitted prior | 0.5900 | 0.5741 |
| Eucalyptus | RF | 500 trees, entropy, max features 0.5, max samples 0.7 | 0.6957 | 0.6673 |
| Eucalyptus | SVM | RBF, C=100, gamma=0.003, balanced weights | 0.6719 | 0.6622 |
| Newspaper | NB | CategoricalNB, age one-hot, 20 bins, alpha 1.0 | 0.8160 | 0.7019 |
| Newspaper | RF | 500 trees, entropy, balanced weights, age midpoint | 0.8567 | 0.7601 |
| Newspaper | SVM | LinearSVC, age one-hot, C=0.01, balanced weights | 0.7394 | 0.6545 |
| Speech | NB | MultinomialNB, raw counts, mutual information, 1,250 features, alpha 0.5 | 0.8108 | 0.7710 |
| Speech | RF | 800 trees, normalized representation, balanced weights | 0.8227 | 0.7883 |
| Speech | SVM | Linear SVM, TF-IDF, 10,000 features, C=300 | **0.8508** | **0.8146** |
| Voting | NB | CategoricalNB, most-frequent unknown handling, alpha 0.075 | 0.8941 | 0.8035 |
| Voting | RF | 200 trees, depth 5, balanced weights | 0.8941 | **0.8249** |
| Voting | SVM | RBF, C=3, gamma=auto | **0.9045** | 0.8207 |

## 6. Holdout Results

The following are the best holdout configurations from the refined experiments. They were selected using the corresponding dataset selection metric.

| Dataset | Classifier | Accuracy | Macro F1 |
|---|---|---:|---:|
| Eucalyptus | NB | 0.5763 | 0.5555 |
| Eucalyptus | RF | 0.7034 | 0.6880 |
| Eucalyptus | SVM | 0.7034 | 0.6935 |
| Newspaper | NB | 0.8238 | 0.7210 |
| Newspaper | RF | 0.8479 | 0.7679 |
| Newspaper | SVM | 0.7655 | 0.6816 |
| Speech | NB | 0.8067 | 0.7786 |
| Speech | RF | 0.8000 | 0.7972 |
| Speech | SVM | **0.8600** | **0.8476** |
| Voting | NB | 0.8983 | 0.8682 |
| Voting | RF | 0.9322 | **0.9361** |
| Voting | SVM | 0.9322 | 0.9292 |

Holdout and cross-validation results can differ because they use different validation partitions. The holdout results are useful for comparison, while cross-validation provides a more robust estimate across multiple splits.

## 7. Final Evaluation

After selecting the best cross-validation configurations, the models were evaluated on the final datasets.

For Eucalyptus and NewspaperChurn, an independent test set was kept separate from model selection and used for final evaluation.

For Speech and Voting, no valid labelled local test set was available. Their reported final results therefore represent 8-fold cross-validation estimates rather than independent test performance.

| Dataset | Classifier | Evaluation source | Accuracy | Macro F1 |
|---|---|---|---:|---:|
| Eucalyptus | NB | Independent test | 0.5946 | 0.5726 |
| Eucalyptus | RF | Independent test | 0.6622 | 0.6238 |
| Eucalyptus | SVM | Independent test | **0.7095** | **0.6984** |
| Newspaper | NB | Independent test | 0.8054 | 0.6890 |
| Newspaper | RF | Independent test | **0.8464** | **0.7480** |
| Newspaper | SVM | Independent test | 0.7316 | 0.6502 |
| Speech | NB | 8-fold CV estimate | 0.8108 | 0.7710 |
| Speech | RF | 8-fold CV estimate | 0.8227 | 0.7883 |
| Speech | SVM | 8-fold CV estimate | **0.8508** | **0.8146** |
| Voting | NB | 8-fold CV estimate | 0.8941 | 0.8035 |
| Voting | RF | 8-fold CV estimate | 0.8941 | **0.8249** |
| Voting | SVM | 8-fold CV estimate | **0.9045** | 0.8207 |

### Interpretation

- **Eucalyptus:** SVM achieved the best independent-test performance, with macro F1 of 0.6984.
- **NewspaperChurn:** Random Forest achieved the best independent-test performance, with macro F1 of 0.7480.
- **Speech Authorship:** SVM achieved the highest cross-validation accuracy, 85.08%.
- **Parliament Voting:** Random Forest achieved the highest cross-validation macro F1, 0.8249, while SVM achieved the highest accuracy.

Accuracy and macro F1 are not interchangeable. Accuracy measures the overall proportion of correct predictions, whereas macro F1 gives equal weight to each class. Differences between these metrics can indicate that some classes are more difficult to predict or are underrepresented.

The Newspaper per-class results illustrate this issue. Random Forest achieved an F1 of 0.9055 for `NO` and 0.5904 for `YES`, showing that the minority class remains more difficult to classify.

## 8. Kaggle Notebooks

Two Kaggle notebooks were prepared:

- Speech Authorship.
- Parliament Voting.

The notebooks use the selected model configurations, train the pipelines using the labelled competition data and generate predictions for the unlabelled competition test data.

Submission files follow the required format:

```csv
ID,class
```

The competition metrics are accuracy for Speech Authorship and macro F1 for Parliament Voting.

## 9. Results and Visualizations

The project generates comparison tables and figures covering:

- Dataset exploration and class distributions.
- Preprocessing and feature representations.
- Holdout and cross-validation performance.
- Accuracy, macro precision, macro recall and macro F1.
- Classifier performance comparisons.
- Per-class evaluation metrics.
- Training and search runtimes.
- Final evaluation results.

Results are stored in the `results/` directory, including tables, models, evaluation metrics and figures.

## 10. Reproducibility

The experiments use a fixed random state of 42 for reproducible data splitting and cross-validation.

Preprocessing and classification are encapsulated in scikit-learn pipelines. The training scripts save experiment summaries and selected models, while the evaluation scripts generate final metrics and visualizations.

The main workflow is executed using:

```bash
python main.py
```

Install the required dependencies using:

```bash
python -m pip install -r requirements.txt
```

## 11. Conclusion

The experiments demonstrate that classifier performance depends on both the dataset and its preprocessing strategy.

Random Forest performed best on the NewspaperChurn independent test set and achieved the highest Voting cross-validation macro F1. SVM performed best on Eucalyptus independent-test macro F1 and Speech cross-validation accuracy. Naive Bayes provided a probabilistic baseline and showed improvements following hyperparameter refinement.

The results also demonstrate why multiple evaluation metrics and validation strategies are important. Accuracy alone can conceal differences in class-wise performance, while macro F1 provides a more balanced view of classification quality.

Overall, the project combines dataset-specific preprocessing, systematic hyperparameter search, stratified holdout evaluation, cross-validation and independent final testing to compare three classification approaches across four datasets.