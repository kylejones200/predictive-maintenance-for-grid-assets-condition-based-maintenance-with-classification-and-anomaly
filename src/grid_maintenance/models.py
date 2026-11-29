"""Isolation Forest anomaly flags and Random Forest failure classification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from grid_maintenance.config import (
    CLASS_NAMES,
    FAILURE_COL,
    ISOLATION_FOREST_OUTLIER,
    SENSOR_COLUMNS,
    AnomalyConfig,
    ClassifierConfig,
)


@dataclass(frozen=True)
class FailurePrediction:
    """Hold-out evaluation of the failure classifier.

    Attributes:
        report: ``sklearn.metrics.classification_report`` text, as the article prints it.
        roc_auc: Area under the ROC curve of the predicted failure probability.
        n_train: Training rows.
        n_test: Held-out rows.
        test_failures: Failures among the held-out rows.
    """

    report: str
    roc_auc: float
    n_train: int
    n_test: int
    test_failures: int


def detect_anomalies(df: pd.DataFrame, config: AnomalyConfig | None = None) -> np.ndarray:
    """Flag readings an Isolation Forest isolates quickly, on standardized sensors.

    No failure labels are used.

    Args:
        df: SCADA table with the four sensor columns.
        config: Forest settings; the article's when None.

    Returns:
        Positional indices of the anomalous rows, ascending.
    """
    config = config or AnomalyConfig()
    scaled = StandardScaler().fit_transform(df[list(SENSOR_COLUMNS)])
    model = IsolationForest(contamination=config.contamination, random_state=config.random_state)
    labels = model.fit_predict(scaled)
    return np.where(labels == ISOLATION_FOREST_OUTLIER)[0]


def predict_failures(df: pd.DataFrame, config: ClassifierConfig | None = None) -> FailurePrediction:
    """Train a Random Forest on the sensors and score it on a stratified hold-out set.

    Args:
        df: SCADA table with the sensor columns and ``Failure``.
        config: Split and forest settings; the article's when None.

    Returns:
        The classification report and ROC AUC on the hold-out rows.
    """
    config = config or ClassifierConfig()
    features = df[list(SENSOR_COLUMNS)]
    target = df[FAILURE_COL]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.split_seed,
        stratify=target,
    )
    model = RandomForestClassifier(
        n_estimators=config.n_estimators, random_state=config.forest_seed
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    failure_probability = model.predict_proba(x_test)[:, 1]
    return FailurePrediction(
        report=classification_report(y_test, predicted, target_names=list(CLASS_NAMES)),
        roc_auc=float(roc_auc_score(y_test, failure_probability)),
        n_train=len(x_train),
        n_test=len(x_test),
        test_failures=int(y_test.sum()),
    )
