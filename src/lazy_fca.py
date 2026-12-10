"""Core implementation of the Top-k Lazy FCA experiments."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BENIGN = 0
MALIGNANT = 1
DEFAULT_K_VALUES = (1, 3, 5, 10)


def load_breast_cancer_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the scikit-learn Breast Cancer Wisconsin diagnostic dataset.

    The project uses the label convention benign=0 and malignant=1.
    This is the reverse of the original scikit-learn target encoding.
    """
    from sklearn.datasets import load_breast_cancer

    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    y = (dataset.target == 0).astype(int)
    y.name = "diagnosis"
    return X, y


def interval_meet(object_a: Sequence[float], object_b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinate-wise interval hull of two numerical objects."""
    a = np.asarray(object_a, dtype=float)
    b = np.asarray(object_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Both objects must have the same feature dimensions.")
    return np.minimum(a, b), np.maximum(a, b)


def get_covered_objects(
    X: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Return a Boolean mask for rows contained in all feature intervals."""
    values = np.asarray(X, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if values.ndim != 2 or lower.ndim != 1 or upper.ndim != 1:
        raise ValueError("X must be 2D and interval bounds must be 1D.")
    if values.shape[1] != lower.size or lower.shape != upper.shape:
        raise ValueError("X and interval bounds have incompatible dimensions.")
    return np.all((values >= lower) & (values <= upper), axis=1)


def calculate_candidate_metrics(
    supporters: int,
    opposers: int,
    class_count: int,
    reference_count: int,
) -> dict[str, float | int]:
    """Calculate precision, support and lift for one candidate."""
    total_covered = supporters + opposers
    precision = supporters / total_covered if total_covered else 0.0
    support = supporters / class_count if class_count else 0.0
    class_prior = class_count / reference_count if reference_count else 0.0
    lift = precision / class_prior if class_prior else 0.0
    return {
        "precision": float(precision),
        "support": float(support),
        "lift": float(lift),
        "supporters": int(supporters),
        "opposers": int(opposers),
    }


def prepare_fca_fold(
    X_reference: pd.DataFrame | np.ndarray,
    y_reference: pd.Series | np.ndarray,
    group_size: int = 5,
) -> dict[str, np.ndarray | int]:
    """Prepare training-fold arrays and same-class neighbour intervals.

    Distances are calculated after standardizing the training fold. The
    interval bounds and coverage checks use the original feature values.
    Each anchor is included among its own same-class nearest neighbours.
    """
    if group_size < 1:
        raise ValueError("group_size must be at least 1.")

    X_array = np.asarray(X_reference, dtype=float)
    y_array = np.asarray(y_reference, dtype=int)
    if X_array.ndim != 2 or y_array.ndim != 1:
        raise ValueError("X_reference must be 2D and y_reference must be 1D.")
    if X_array.shape[0] != y_array.shape[0]:
        raise ValueError("X_reference and y_reference must have equal row counts.")
    if X_array.shape[0] == 0:
        raise ValueError("The reference fold cannot be empty.")
    if not np.isfinite(X_array).all():
        raise ValueError("X_reference contains non-finite values.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_array)

    feature_ranges = np.ptp(X_array, axis=0)
    feature_ranges[feature_ranges == 0] = 1.0

    n_samples, n_features = X_array.shape
    group_lowers = np.empty((n_samples, n_features), dtype=float)
    group_uppers = np.empty((n_samples, n_features), dtype=float)

    for anchor_position in range(n_samples):
        same_class_positions = np.flatnonzero(y_array == y_array[anchor_position])
        distances = np.linalg.norm(
            X_scaled[same_class_positions] - X_scaled[anchor_position],
            axis=1,
        )
        nearest_order = np.argsort(distances)
        selected_positions = same_class_positions[nearest_order[:group_size]]
        group = X_array[selected_positions]
        group_lowers[anchor_position] = group.min(axis=0)
        group_uppers[anchor_position] = group.max(axis=0)

    return {
        "X": X_array,
        "y": y_array,
        "group_lowers": group_lowers,
        "group_uppers": group_uppers,
        "feature_ranges": feature_ranges,
        "group_size": int(group_size),
    }


def predict_fca_fast(
    query: Sequence[float],
    fold_data: dict[str, np.ndarray | int],
    k_values: Iterable[int] = DEFAULT_K_VALUES,
) -> dict[int, int]:
    """Predict a query for each requested per-class Top-k setting.

    The method constructs one interval candidate per reference observation,
    scores every candidate using precision multiplied by locality, and sums
    the top-k scores separately for the two classes. This follows the main
    five-fold implementation in the project notebook.
    """
    X_array = np.asarray(fold_data["X"], dtype=float)
    y_array = np.asarray(fold_data["y"], dtype=int)
    group_lowers = np.asarray(fold_data["group_lowers"], dtype=float)
    group_uppers = np.asarray(fold_data["group_uppers"], dtype=float)
    feature_ranges = np.asarray(fold_data["feature_ranges"], dtype=float)
    query_array = np.asarray(query, dtype=float)

    if query_array.shape != (X_array.shape[1],):
        raise ValueError("query must contain one value per feature.")
    requested_k = tuple(int(k) for k in k_values)
    if not requested_k or any(k < 1 for k in requested_k):
        raise ValueError("k_values must contain positive integers.")

    scores_by_class: dict[int, list[float]] = {BENIGN: [], MALIGNANT: []}

    for candidate_position in range(len(X_array)):
        lower = np.minimum(query_array, group_lowers[candidate_position])
        upper = np.maximum(query_array, group_uppers[candidate_position])

        covered = get_covered_objects(X_array, lower, upper)
        candidate_class = int(y_array[candidate_position])
        supporters = int(np.sum(covered & (y_array == candidate_class)))
        opposers = int(np.sum(covered & (y_array != candidate_class)))

        metrics = calculate_candidate_metrics(
            supporters=supporters,
            opposers=opposers,
            class_count=int(np.sum(y_array == candidate_class)),
            reference_count=len(y_array),
        )
        normalized_width = np.mean((upper - lower) / feature_ranges)
        locality = 1.0 / (1.0 + normalized_width)
        score = float(metrics["precision"] * locality)
        scores_by_class[candidate_class].append(score)

    predictions: dict[int, int] = {}
    majority_class = int(np.mean(y_array) > 0.5)

    for k in requested_k:
        benign_scores = np.sort(scores_by_class[BENIGN])[-k:]
        malignant_scores = np.sort(scores_by_class[MALIGNANT])[-k:]
        benign_total = float(benign_scores.sum())
        malignant_total = float(malignant_scores.sum())

        if malignant_total > benign_total:
            predictions[k] = MALIGNANT
        elif benign_total > malignant_total:
            predictions[k] = BENIGN
        else:
            predictions[k] = majority_class

    return predictions


def predict_vanilla_lazy_fca(
    query: Sequence[float],
    X_reference: pd.DataFrame | np.ndarray,
    y_reference: pd.Series | np.ndarray,
) -> dict[str, int]:
    """Run the project's vanilla-style numerical interval adaptation.

    A candidate is accepted when it has more than one same-class supporter
    and no opposite-class opposers. The class with more accepted candidates
    is predicted; ties are resolved as malignant, matching the notebook.
    """
    X_array = np.asarray(X_reference, dtype=float)
    y_array = np.asarray(y_reference, dtype=int)
    query_array = np.asarray(query, dtype=float)

    if X_array.ndim != 2 or query_array.shape != (X_array.shape[1],):
        raise ValueError("query and X_reference have incompatible dimensions.")
    if y_array.shape != (X_array.shape[0],):
        raise ValueError("y_reference must have one label per reference row.")

    accepted = {BENIGN: 0, MALIGNANT: 0}

    for source_position, source in enumerate(X_array):
        candidate_class = int(y_array[source_position])
        lower, upper = interval_meet(query_array, source)
        covered = get_covered_objects(X_array, lower, upper)
        supporters = int(np.sum(covered & (y_array == candidate_class)))
        opposers = int(np.sum(covered & (y_array != candidate_class)))

        if supporters > 1 and opposers == 0:
            accepted[candidate_class] += 1

    if accepted[MALIGNANT] > accepted[BENIGN]:
        prediction = MALIGNANT
    elif accepted[BENIGN] > accepted[MALIGNANT]:
        prediction = BENIGN
    else:
        prediction = MALIGNANT

    return {
        "prediction": prediction,
        "accepted_benign": accepted[BENIGN],
        "accepted_malignant": accepted[MALIGNANT],
    }


def evaluate_lazy_fca_cv(
    X: pd.DataFrame,
    y: pd.Series,
    group_size: int = 5,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Lazy FCA with stratified cross-validation.

    Returns a fold-level DataFrame and a summary DataFrame. Standard
    deviations use the sample standard deviation, as in pandas.
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold

    k_values = tuple(int(k) for k in k_values)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, float | int]] = []

    for fold_number, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        fold_data = prepare_fca_fold(X_train, y_train, group_size=group_size)
        predictions = {k: [] for k in k_values}

        for _, query in X_test.iterrows():
            query_predictions = predict_fca_fast(query.to_numpy(), fold_data, k_values)
            for k in k_values:
                predictions[k].append(query_predictions[k])

        for k in k_values:
            y_pred = np.asarray(predictions[k], dtype=int)
            rows.append({
                "Fold": fold_number,
                "k": k,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1": f1_score(y_test, y_pred, zero_division=0),
            })

    fold_results = pd.DataFrame(rows)
    summary = (
        fold_results.groupby("k")[["Accuracy", "Precision", "Recall", "F1"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "k" if col[0] == "k" else f"{col[0]} {col[1]}"
        for col in summary.columns.to_flat_index()
    ]
    return fold_results, summary


def evaluate_vanilla_lazy_fca_cv(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the vanilla-style numerical adaptation with the same folds."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, float | int]] = []

    for fold_number, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        X_train = X.iloc[train_idx].to_numpy(dtype=float)
        X_test = X.iloc[test_idx].to_numpy(dtype=float)
        y_train = y.iloc[train_idx].to_numpy(dtype=int)
        y_test = y.iloc[test_idx].to_numpy(dtype=int)

        predictions = [
            predict_vanilla_lazy_fca(query, X_train, y_train)["prediction"]
            for query in X_test
        ]
        y_pred = np.asarray(predictions, dtype=int)
        rows.append({
            "Fold": fold_number,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
        })

    fold_results = pd.DataFrame(rows)
    summary = pd.DataFrame([{
        "Model": "Vanilla-style Lazy FCA",
        "Accuracy mean": fold_results["Accuracy"].mean(),
        "Accuracy std": fold_results["Accuracy"].std(),
        "Precision mean": fold_results["Precision"].mean(),
        "Recall mean": fold_results["Recall"].mean(),
        "F1 mean": fold_results["F1"].mean(),
        "F1 std": fold_results["F1"].std(),
    }])
    return fold_results, summary


__all__ = [
    "BENIGN",
    "MALIGNANT",
    "DEFAULT_K_VALUES",
    "load_breast_cancer_data",
    "interval_meet",
    "get_covered_objects",
    "calculate_candidate_metrics",
    "prepare_fca_fold",
    "predict_fca_fast",
    "predict_vanilla_lazy_fca",
    "evaluate_lazy_fca_cv",
    "evaluate_vanilla_lazy_fca_cv",
]
