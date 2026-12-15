# ETAI Predictive Pipeline

This project develops a machine learning pipeline for classification problems. It started with the COMPAS two-year recidivism dataset and was extended to work with the Adult income dataset.

The pipeline includes data loading, cleaning, preprocessing, feature selection, model construction, cross-validation, hyperparameter tuning, evaluation, fairness analysis and prediction of new observations.

Dataset notes and data dictionaries are available in [data/README.md](data/README.md) for COMPAS and [data/ADULT_README.md](data/ADULT_README.md) for the Adult extension.

## Project structure

```text
.
├── main.py
├── predict.py
├── config.yaml
├── config_adult.yaml
├── requirements.txt
├── W3_Notebooks/
│   └── W3_Notebooks/
│       ├── 01_eda_introduction.ipynb
│       ├── 02_preprocessing.ipynb
│       └── data/
│           └── compas_two_year_recidivism.csv
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluate.py
│   ├── tuning.py
│   ├── explain.py
│   └── results.py
├── data/
│   ├── compas_two_year_recidivism.csv
│   ├── compas_new_people.csv
│   ├── adult_train.csv
│   ├── adult_new.csv
│   ├── README.md
│   └── ADULT_README.md
├── models/
├── results/
└── results_adult/
    └── adult_predictions.csv
```

The `models/` directory is generated locally and is not tracked by Git.

## Pipeline progress

| Week | Focus | Main additions |
|---|---|---|
| 2 | Baseline pipeline | Data loading, basic preprocessing, logistic regression and fairness check. |
| 3 | EDA and preprocessing | Missing-value analysis, domain checks, duplicate handling and improved preprocessing. |
| 4 | Cross-validation | Locked test set, stratified 5-fold CV and out-of-fold evaluation. |
| 5 | Hyperparameter tuning | Optuna and nested cross-validation. |
| 6 | Ensembles | Random Forest, Oblique Random Forest, AdaBoost and corrected paired testing. |
| 7 | Model evaluation | Gradient Boosting, HistGradientBoosting, Naive Bayes, multiple metrics, probabilities and experiment scoreboard. |
| 8 | XGBoost and feature selection | XGBoost, VoteSelector and joint tuning of model parameters and the feature-selection threshold. |
| 9 | Beyond COMPAS | Configuration-based execution, generalised cleaning and fairness evaluation, Adult income predictions for new observations. |
| 10 | Missing values and deployment | Five numerical imputation strategies, scaling before imputation, saving fitted models and standalone prediction of new observations. |
| 11 | Outliers and anomaly detection | Isolation Forest, Local Outlier Factor and anomaly scores integrated into the pipeline. |
| 13 | Explaining the model | Permutation importance, SHAP global explanations, SHAP and LIME local explanations. |

## Available models

- Dummy classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Oblique Random Forest
- AdaBoost
- Gradient Boosting
- Histogram Gradient Boosting
- Naive Bayes
- XGBoost

The selected model and its parameters are configured in the YAML files.

## Environment setup

Create the virtual environment once, from the project root:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

For later sessions, activate the existing environment before running the project:

```powershell
venv\Scripts\Activate.ps1
```

The dependencies, including XGBoost, SHAP and LIME, are listed in `requirements.txt`. Re-run `pip install -r requirements.txt` when that file changes. Make sure the terminal is using the project's `venv`; otherwise Python may not find the installed packages.

## Running the project

Activate the virtual environment in PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

Run the original COMPAS pipeline:

```powershell
python main.py
```

Run the Adult income pipeline:

```powershell
python main.py config_adult.yaml
```

The configuration file determines the dataset, target, features, preprocessing, model, evaluation settings and output folder.

## Model evaluation

The pipeline uses stratified cross-validation on the development set. The final test set is kept separate and is not used during model selection or tuning.

The reported metrics include accuracy, balanced accuracy, precision, recall, F1-score, F-beta score, ROC-AUC and average precision. The selection metric is configured through `cv.selection_metric`; Optuna maximises it and the experiment scoreboard ranks runs by it.

Out-of-fold probabilities are used for the classification report and fairness analysis. The dummy classifier is also evaluated on the same folds to provide a baseline floor.

Each run is added to the configured scoreboard: `results/runs.csv` for COMPAS and `results_adult/runs.csv` for Adult. The table records the model, settings, mean and standard deviation of the selection metric, the untuned score, the dummy baseline and the score from each fold. The full report is saved in the corresponding configured results folder.

**Comparing two runs:** use the same dataset, cleaning rules and cross-validation splits. If the dataset, cleaning or CV random state changes, start a new scoreboard rather than comparing the old and new results.

For two runs evaluated on the same five folds, the corrected paired t-test can be used to account for the dependence between cross-validation folds:

```python
import pandas as pd
from src.evaluate import corrected_paired_test

runs = pd.read_csv("results/runs.csv")  # use results_adult/runs.csv for Adult
folds = [column for column in runs.columns if column.startswith("fold_")]

# Replace 0 and 1 with two rows from the same data and CV setup. For 5 folds, ratio = 1 / (5 - 1).
result = corrected_paired_test(
    runs.loc[0, folds],
    runs.loc[1, folds],
    test_train_ratio=1 / 4
)
print(result)
```

The function returns the mean score difference (first run minus second), the number of folds won by the first run, the t statistic and the p-value. A positive mean difference favours the first run; the p-value helps judge whether the observed difference is larger than expected from fold-to-fold variation.

## Hyperparameter tuning

Optuna is used to tune model hyperparameters. Search spaces are defined in `tuning.search_spaces` for each model type, using Pipeline parameter names such as `model__max_depth`.

When `tuning.enabled` is true:

1. Each outer fold runs an Optuna study using inner cross-validation, with tuning restricted to the outer training rows.
2. The selected pipeline is refitted on those outer training rows and evaluated on the held-out outer validation fold.
3. The outer-fold results provide the honest nested cross-validation estimate of the tuning procedure.
4. A final tuning study is performed on the complete development set.
5. The final selected pipeline is fitted on all development rows.

The best score from the final Optuna study is the maximum over many trials and is therefore optimistic. The nested cross-validation result is the score to use when reporting the tuned model. The locked test set is not used during tuning or model selection.

Tuning can be expensive: each trial fits the pipeline across the inner folds, and the tuning procedure is repeated for each outer fold plus once on all development rows. Reduce `tuning.n_trials` or temporarily disable tuning when checking a configuration.

## Feature selection

The `VoteSelector` class uses three models to select relevant features:

- Random Forest
- Gradient Boosting
- L1 Logistic Regression

Each model votes for the features it considers important. Features with at least the configured number of votes are kept.

Feature selection is inside the pipeline, so it is fitted separately on the training rows of each cross-validation fold.

## Preprocessing decisions

The Week 3 EDA identified missing values, invalid domain values, inconsistent categories, duplicate records and redundant columns in COMPAS. The main decisions carried into `config.yaml` are:

| Column(s) | Issue | Treatment |
|---|---|---|
| `age`, `juv_fel_count` | Small amounts of missing data, treated as MCAR in the EDA | Median imputation; no missingness indicator. |
| `priors_count` | About 7% missing, including placeholder tokens; missingness associated with `age_cat` | Median imputation plus `priors_count_was_missing`. |
| `c_charge_degree` | About 3.2% missing; missingness associated with `age_cat` | Most-frequent categorical imputation plus `c_charge_degree_was_missing`. |
| `race`, `sex` | Placeholder values and small amounts of missing data | Clean placeholders and impute; these columns are not model features. |
| `age`, `decile_score`, offence counts | Values outside the configured domain or negative counts | Convert invalid values to missing before imputation. |
| `sex`, `race`, `c_charge_degree`, `score_text` | Inconsistent spelling, casing or whitespace | Canonicalise category values. |
| Complete rows / `id` | Exact duplicate rows and repeated identifiers | Remove duplicates from training data before the development/test split. |
| `prior_offenses`, `age_in_months`, `juvenile_total` | Redundant information | Drop these columns before modelling. |

The COMPAS configuration uses **target encoding** and **robust scaling**. The scaler is fitted inside the preprocessing pipeline, so it only learns from the training portion of each fold. The Week 3 notebooks under `W3_Notebooks/W3_Notebooks/` contain the EDA and preprocessing walkthrough.

## Ensembles

The project includes several ensemble models. Their type is selected through `model.type`, and the corresponding search spaces are defined in the YAML configuration.

| Model | Approach |
|---|---|
| `random_forest` | Bagging: fits trees on bootstrap samples and averages their predictions. |
| `oblique_random_forest` | Randomly projects features before fitting each tree, allowing splits on combinations of input features. |
| `adaboost` | Boosting: fits weak learners sequentially, giving more attention to observations previous learners handled poorly. |
| `gradient_boosting` | Adds trees sequentially to improve the current ensemble. |
| `hist_gradient_boosting` | Gradient boosting using histogram-based feature binning. |
| `xgboost` | Gradient-boosted trees with regularisation and additional optimisation options. |

The tuning search spaces cover the model parameters defined for each supported model. When feature selection is enabled, `select.min_votes` can be tuned together with the model parameters. Ensemble tuning can require many model fits; use fewer trials or disable tuning while checking a configuration.

## Beyond COMPAS — Week 9, Option A

### Objective

The Adult income dataset changes the data but keeps the binary classification problem.

The objective is to predict whether a person earns more than 50,000 USD per year.

The training dataset contains 6,000 observations. The new dataset contains 2,000 observations without income labels.

### Running the Adult pipeline

```powershell
python main.py config_adult.yaml
```

The Adult configuration has its own data settings, preprocessing, model, tuning settings and output folder. The original COMPAS configuration remains available through `python main.py`.

### Data decisions

| Column or group | Decision |
|---|---|
| `income_over_50k` | Binary target: 1 means income above 50K. |
| `id` | Identifier only; preserved for the prediction output and never used as a feature. |
| `fnlwgt` | Excluded because it is a census sampling weight, not a characteristic of the person. |
| `education` | Excluded because `education_num` contains the same information in ordered form. |
| `sex` | Selected as the sensitive attribute for fairness evaluation and excluded from model features. |
| `race` | Also excluded from model features so that neither protected attribute is used to predict income. |
| `v01`–`v25` | Kept as candidate features; feature selection decides whether they are useful. |

### What broke, why and how it was fixed

| What broke | Why | Fix |
|---|---|---|
| The main program only used `config.yaml`. | The configuration path was fixed in the code. | `main.py` now accepts a configuration filename and still defaults to `config.yaml`. |
| Adult missing values written as `?` were not recognised. | The original cleaning handled placeholders only in columns with configured category mappings. | Cleaning now also uses the configured `categorical_columns` list. |
| The fairness report expected `score_text`. | That column belongs to COMPAS and does not exist in Adult. | Fairness evaluation now works with the configured sensitive attribute and only compares against COMPAS when its score column exists. |
| The new Adult file has no target column. | The original training workflow expected labelled observations. | The final fitted pipeline can predict a new file without requiring its target. |
| New observations must all receive predictions. | Training duplicate removal must not remove prediction rows. | New data is cleaned and transformed without dropping duplicate rows. |

### Adult preprocessing decisions

The three `?` placeholders are converted into missing values:

- `workclass`: 379 missing values.
- `occupation`: 381 missing values.
- `native_country`: 86 missing values.

Missingness indicators are used for `workclass` and `occupation`, since their missingness carries information about income. Other missing values are imputed without additional indicators.

The value `99999` in `capital_gain` is retained because it is a valid census top code, not an invalid value.

The age validity rule starts at 17 because 17-year-olds are valid observations in this dataset.

The original dataset contains no repeated IDs or duplicate rows.

### Experiment results

The professor's target scores are ROC-AUC at least 0.90, accuracy at least 0.855 and F1 at least 0.66.

| Run | ROC-AUC | Accuracy | F1 | Tuning |
|---|---:|---:|---:|---|
| XGBoost, default parameters | 0.913 | 0.864 | 0.686 | Off |
| XGBoost, nested CV | 0.910 | 0.860 | 0.674 | On |
| Required target | 0.900 | 0.855 | 0.660 | — |

Both runs reached all three targets. The final tuned run was retained because it evaluates the tuning procedure using nested cross-validation.

The corrected paired test comparing the two runs gave a mean ROC-AUC difference of 0.0036 in favour of the untuned model, with a p-value of 0.141. The difference was not statistically significant at the 5% level.

### Features selected

The final tuned model kept 8 of the 37 candidate features:

- `age`
- `education_num`
- `capital_gain`
- `capital_loss`
- `hours_per_week`
- `marital_status`
- `occupation`
- `relationship`

None of the anonymised `v01`–`v25` features was selected.

### Predictions for new observations

The final model generated predictions for all 2,000 observations in `adult_new.csv`.

The output is saved in:

`results_adult/adult_predictions.csv`

It contains three columns:

- `id`
- `probability`
- `prediction`

The original IDs and row count were verified. All probabilities were valid and predictions were binary.

### Reflection

The hardest assumptions to identify were the ones tied directly to COMPAS, especially the cleaning of placeholder values and the fairness report's dependence on `score_text`. Making these steps configurable allowed the same pipeline to work with Adult without changing the original COMPAS configuration. XGBoost, sensible preprocessing and feature selection allowed the Adult model to reach all three target scores. The untuned model performed slightly better, but the tuned model also met every target.

## Week 10 — Missing Values and Deployment

### Numerical imputation

The numerical preprocessing pipeline supports five imputation strategies:

| Strategy | Description |
|---|---|
| `median` | Replaces missing values with the training-set median. |
| `mean` | Replaces missing values with the training-set mean. |
| `knn` | Uses the nearest observations to estimate missing values. |
| `iterative` | Uses other numerical features to estimate missing values through iterative imputation. |
| `random_forest` | Uses an iterative imputer with a Random Forest estimator. |

The strategy is selected through `preprocessing.imputation.numeric_strategy` in the configuration file.

Numerical features are scaled before imputation. This is particularly important for KNN because distance calculations should not be dominated by features with larger numerical scales.

The imputation parameters can also be configured:

- `n_neighbors`: number of neighbours used by KNN.
- `max_iter`: maximum number of iterations for iterative imputation.
- `n_estimators`: number of trees used by the Random Forest imputer.

Categorical features continue to use the configured categorical imputation strategy.

All imputers are fitted inside the preprocessing pipeline, using only the training data of each cross-validation fold. The same fitted preprocessing steps are then used for new observations.

### Saving the fitted model

After training, the final fitted pipeline is saved with Joblib.

The pipeline includes preprocessing, feature selection when enabled, and the trained model.

The model paths are configured separately:

- COMPAS: `models/model.joblib`
- Adult: `models/model_adult.joblib`

The `models/` directory is excluded from Git because fitted model files are generated locally.

### Predicting new observations

The `predict.py` script loads a previously saved model and generates predictions without retraining.

For COMPAS:

```powershell
python predict.py data/compas_new_people.csv predictions.csv
```

For Adult:

```powershell
python predict.py data/adult_new.csv results_adult/predictions.csv config_adult.yaml
```

The prediction script accepts an input CSV, an optional output path and an optional configuration file.

Every input observation receives one prediction. The output contains:

- `id`: original observation identifier.
- `probability`: predicted probability of the positive class.
- `prediction`: binary prediction using a threshold of 0.5.

New observations are cleaned using the same configured rules as the training data. Duplicate rows are not removed, so every input observation is preserved.

### Week 10 testing

The following tests were performed:

- All five numerical imputation strategies were tested on COMPAS and Adult data.
- Scaling before imputation was verified.
- Missing and invalid transformed values were checked.
- Both COMPAS and Adult training workflows successfully saved fitted models.
- The saved models were loaded independently through `predict.py`.
- COMPAS standalone prediction generated 40 predictions for 40 input observations.
- Adult standalone prediction generated 2,000 predictions for 2,000 input observations.
- Prediction IDs, probabilities and binary labels were validated.

The small training samples used for the integration tests were only intended to verify the workflow. Their evaluation metrics are not reported as final model performance.

## Week 11 — Outliers and Anomaly Detection

### Objective

Anomaly detection identifies observations that are unusual compared with the other observations in the dataset.

Invalid values detected through domain rules are converted into missing values during cleaning. Anomalies are different: an observation can contain individually valid values but still represent an unusual combination of features.

Anomalous observations are real observations and should not be automatically deleted. Instead, the pipeline adds an `anomaly_score` feature to represent how unusual each observation is. Higher scores indicate more unusual observations.

### Available methods

The anomaly detection method is selected through the `anomaly.method` setting in the YAML configuration file.

| Method | Description | Typical score interpretation |
|---|---|---|
| `none` | Disables anomaly scoring. This is the default. | No anomaly score is added. |
| `isolation_forest` | Uses Isolation Forest to identify observations that are easier to isolate from the rest of the data. | Around 0.5 for ordinary observations and closer to 1 for anomalies. |
| `lof` | Uses Local Outlier Factor to compare an observation's local density with the density of its neighbours. | Around 1 for ordinary observations; substantially higher values indicate more unusual observations. |

Isolation Forest is generally fast and does not rely on distance calculations.

Local Outlier Factor (LOF) is distance-based and operates after preprocessing and scaling. Its `n_neighbors` parameter controls how many neighbouring observations are considered. This value should be larger than the largest group of identical rows to avoid unstable scores.

### Configuration

Anomaly detection is configured independently for COMPAS and Adult.

Example:

```yaml
anomaly:
  method: "none"  # none | isolation_forest | lof
  n_neighbors: 20
  random_state: 42
```

To enable Isolation Forest, set `method` to `isolation_forest`. To enable Local Outlier Factor, set it to `lof`.

The default method is `none`, so existing configurations retain their previous behaviour unless anomaly scoring is explicitly enabled.

The `contamination` parameter is not used because the pipeline adds a continuous anomaly score instead of applying a binary threshold to classify observations as normal or anomalous.

### Pipeline integration

The anomaly detector is added as a pipeline step after preprocessing and before feature selection:

```text
Preprocessing → Anomaly Score → Feature Selection → Model
```

The detector is fitted only on the training rows of each cross-validation fold. It does not use the target variable. Validation and test observations are scored using the detector fitted on the corresponding training rows.

This prevents information from validation or test observations from being used when fitting the anomaly detector.

### Prediction and deployment

The anomaly detector is part of the fitted pipeline. When a saved pipeline is loaded for prediction, it applies the fitted detector to new observations and generates their anomaly scores automatically.

Therefore, the standalone `predict.py` script does not need to be modified.

### Reporting

The selected anomaly method is recorded in the console output, experiment report and experiment scoreboard. The Local Outlier Factor neighbour setting is also included in the report when that method is selected.

### Week 11 integration testing

The anomaly detection integration was tested on both COMPAS and Adult using a 350-row sample from each dataset.

| Dataset | Method | Result |
|---|---|---|
| COMPAS | Isolation Forest | Passed |
| COMPAS | Local Outlier Factor | Passed |
| Adult | Isolation Forest | Passed |
| Adult | Local Outlier Factor | Passed |

The tests verified that:

- The pipeline follows the correct order: preprocessing, anomaly scoring, feature selection and model.
- The `anomaly_score` feature is added.
- Both anomaly detection methods can be fitted.
- Predictions can be generated for validation observations.
- Predicted probabilities are finite and within the valid range from 0 to 1.

Each test used 280 training observations and generated 70 test predictions. All four integration tests passed.

These tests verify pipeline integration and functionality; they are not a comparison of final predictive performance between anomaly detection methods.

## Week 13 - Explaining the Model

### Objective

The objective is to understand why the trained model makes its predictions, both across the dataset and for individual observations.

The pipeline provides two types of explanations:

- Global explanations describe which features influence the model overall.
- Local explanations describe why the model assigned a particular probability to an individual observation.

### Global explanations

Three methods are used:

- **Permutation importance:** measures how much the validation score decreases when an original input column is shuffled. Each fold uses a pipeline fitted on that fold's training observations. Results are summarised by their mean and standard deviation.
- **SHAP:** measures each feature's contribution to the predicted probability of the positive class. TreeExplainer is used when supported, with a model-agnostic explainer as a fallback.
- **Combined rankings:** places permutation importance and mean absolute SHAP values side by side.

SHAP explanations are calculated using a sample of development observations. The locked test set is not used.

### Local explanations

The observations to explain are selected through the `explain.ids` configuration setting. Their identifiers are matched against the configured diagnostics ID column.

For each selected development observation, the pipeline generates:

- A SHAP waterfall plot showing the base value and individual feature contributions.
- A LIME explanation showing the local feature weights.
- A combined plot comparing SHAP and LIME.

LIME also reports its local fidelity R2 score. A lower score indicates that its local approximation does not represent the original model particularly well for that observation.

Identifiers that are not present in the development set are skipped.

### Configuration

The explanation settings are configured in `config.yaml`:

```yaml
explain:
  enabled: true
  n_rows: 1000
  n_background: 100
  n_repeats: 5
  lime_num_features: 5
  random_state: 42
  ids: [9783, 2656]
```

Set `enabled` to `false` to disable explanations.

### Generated outputs

Explanations are saved under a run-specific folder:

`results/explain_<run>/`

Global plots:

- `permutation_importance.png`
- `shap_bar.png`
- `shap_beeswarm.png`
- `rankings.png`

For each selected observation:

- `shap_waterfall_<id>.png`
- `lime_<id>.png`
- `person_<id>.png`

The explanation summary is also included in the full experiment report.

### Week 13 testing

The implementation was tested in two stages:

- A reduced smoke test fitted the pipeline on a smaller sample and successfully generated all 10 expected explanation plots, including explanations for IDs 2656 and 9783.
- The complete COMPAS workflow successfully ran nested cross-validation, hyperparameter tuning, final model refitting and global and local explanations.

The complete run used 5,771 development observations. The locked test set remained separate and was not used for explanations.

All 10 expected plots were generated, the fitted pipeline was saved, and the full experiment report was produced.

The local LIME fidelity scores were 0.23 for ID 2656 and 0.73 for ID 9783. The lower score indicates that the LIME explanation for ID 2656 should be interpreted with caution.

These tests verify implementation and execution. They do not represent an evaluation on the locked test set.
