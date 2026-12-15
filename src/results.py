"""Saving experiment results and reports."""

import os

import pandas as pd


def save_scores(path, row):
    """Append one experiment to the scoreboard."""

    runs = (
        pd.read_csv(path, dtype={"run": str})
        if os.path.exists(path)
        else pd.DataFrame()
    )

    runs = pd.concat(
        [runs, pd.DataFrame([row])],
        ignore_index=True
    )

    os.makedirs(
        os.path.dirname(path) or ".",
        exist_ok=True
    )

    runs.to_csv(path, index=False)

    return runs


def save_run(results_dir, run, config, report_text):
    """Save the settings and full report for an experiment."""

    os.makedirs(results_dir, exist_ok=True)

    path = os.path.join(
        results_dir,
        f"run_{run}.txt"
    )

    data = config.get("data", {})
    cv = config.get("cv", {})
    tuning = config.get("tuning", {})
    selection = config.get("feature_selection") or {}
    preprocessing = config.get("preprocessing", {})
    imputation = preprocessing.get("imputation", {})
    anomaly = config.get("anomaly") or {}
    output = config.get("output", {})

    if tuning.get("enabled"):
        tuning_line = (
            f"Optuna, {tuning['n_trials']} trials x "
            f"{tuning['n_splits']} folds, nested CV, "
            f"random_state={tuning.get('random_state')}"
        )
    else:
        tuning_line = "off"

    if selection.get("enabled"):
        selection_line = (
            f"VoteSelector, min_votes={selection.get('min_votes', 2)}, "
            f"random_state={selection.get('random_state')}"
        )
    else:
        selection_line = "off"

    header = (
        f"Run: {run}\n"
        f"Data: {data.get('path', 'not specified')}\n"
        f"Target: {data.get('target', 'not specified')}\n"
        f"Sensitive attribute (excluded from model features): "
        f"{data.get('sensitive_attr', 'not specified')}\n"
        f"Model: {config['model']['type']} "
        f"params={config['model'].get('params')}\n"
        f"Preprocessing: encoder={preprocessing.get('encoder')} "
        f"scaler={preprocessing.get('scaler')}\n"
        f"Numeric imputer: "
        f"{imputation.get('numeric_strategy', 'median')}\n"
        f"Categorical imputer: "
        f"{imputation.get('categorical_strategy', 'most_frequent')}\n"
        f"Imputer parameters: "
        f"n_neighbors={imputation.get('n_neighbors', 5)}, "
        f"max_iter={imputation.get('max_iter', 10)}, "
        f"n_estimators={imputation.get('n_estimators', 50)}\n"
        f"Anomaly score: method={anomaly.get('method', 'none')}, "
        f"n_neighbors={anomaly.get('n_neighbors', 20)}, "
        f"random_state={anomaly.get('random_state')}\n"
        f"CV: {cv.get('n_splits', 'not specified')} stratified folds, "
        f"shuffle={cv.get('shuffle', True)}, "
        f"random_state={cv.get('random_state')}\n"
        f"Metrics: {cv.get('metrics', [])}\n"
        f"Selection metric: {cv.get('selection_metric', 'not specified')}\n"
        f"Feature selection: {selection_line}\n"
        f"Tuning: {tuning_line}\n"
        f"Locked test set: size={config['test_set']['size']} "
        f"random_state={config['test_set']['random_state']} "
        f"(not evaluated)\n"
        f"Saved model path: {output.get('model_path', 'models/model.joblib')}\n"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w", encoding="utf-8") as file:
        file.write(header + report_text)

    return path
