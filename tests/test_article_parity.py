"""The package reproduces the output of the article's published code block."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from grid_maintenance.data import generate_synthetic_scada_data
from grid_maintenance.models import detect_anomalies, predict_failures

ARTICLE = Path(__file__).resolve().parents[1] / "article.md"


def extract_article_code() -> str:
    """Return the article's single Python code fence."""
    blocks = re.findall(r"```(?:python)?\n(.*?)```", ARTICLE.read_text(encoding="utf-8"), re.S)
    assert len(blocks) == 1
    return blocks[0]


def test_article_code_output_matches_package(tmp_path) -> None:
    script = tmp_path / "article_code.py"
    script.write_text(extract_article_code(), encoding="utf-8")
    env = {**os.environ, "MPLBACKEND": "Agg"}  # plt.show() returns immediately
    published = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert published.returncode == 0, published.stderr
    assert (tmp_path / "chapter5_sensor_trends.png").exists()
    assert (tmp_path / "chapter5_anomaly.png").exists()

    prediction = predict_failures(generate_synthetic_scada_data())
    expected = (
        "Failure Prediction Report:\n"
        f"{prediction.report}\n"
        f"ROC AUC Score: {prediction.roc_auc:.3f}\n"
    )
    assert published.stdout == expected


def test_article_anomalies_match_package() -> None:
    # The article's anomaly_detection uses the same scaler and forest settings.
    import numpy as np
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    df = generate_synthetic_scada_data()
    features = df[["Temperature_C", "Vibration_g", "OilPressure_psi", "Load_kVA"]]
    preds = IsolationForest(contamination=0.05, random_state=42).fit_predict(
        StandardScaler().fit_transform(features)
    )
    np.testing.assert_array_equal(np.where(preds == -1)[0], detect_anomalies(df))
