"""Isolation Forest flags and Random Forest evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from grid_maintenance.config import (
    CLASS_NAMES,
    FAILURE_COL,
    AnomalyConfig,
    ClassifierConfig,
)
from grid_maintenance.models import detect_anomalies, predict_failures


def test_anomaly_count_follows_contamination(small_scada: pd.DataFrame) -> None:
    anomalies = detect_anomalies(small_scada, AnomalyConfig(contamination=0.05))
    assert len(anomalies) == 20  # 5% of 400 rows
    assert np.all(np.diff(anomalies) > 0)


def test_injected_outlier_is_flagged(small_scada: pd.DataFrame) -> None:
    df = small_scada.copy()
    df.loc[10, "Temperature_C"] = 150.0  # far outside N(60, 5)
    df.loc[10, "Vibration_g"] = 1.5
    assert 10 in detect_anomalies(df)


def test_prediction_split_sizes_and_report(small_scada: pd.DataFrame) -> None:
    result = predict_failures(small_scada, ClassifierConfig(n_estimators=20))
    assert (result.n_train, result.n_test) == (300, 100)
    # Stratified split keeps the failure share of the full table in the test rows.
    share = small_scada[FAILURE_COL].mean()
    assert abs(result.test_failures / result.n_test - share) < 0.02
    assert 0.0 <= result.roc_auc <= 1.0
    for name in CLASS_NAMES:
        assert name in result.report


def test_classifier_separates_a_clear_signal() -> None:
    rng = np.random.default_rng(0)
    n = 400
    failure = rng.integers(0, 2, n)
    df = pd.DataFrame(
        {
            "Temperature_C": 60 + 10 * failure + rng.normal(0, 1, n),
            "Vibration_g": rng.normal(0.2, 0.05, n),
            "OilPressure_psi": rng.normal(25, 3, n),
            "Load_kVA": rng.normal(800, 100, n),
            FAILURE_COL: failure,
        }
    )
    assert predict_failures(df, ClassifierConfig(n_estimators=20)).roc_auc > 0.99
