"""End-to-end CLI runs on small simulated data."""

from __future__ import annotations

import logging

from grid_maintenance import cli


def run_cli(tmp_path, name: str) -> tuple[str, bytes]:
    output_log = tmp_path / name / "output.log"
    figures = tmp_path / name / "figures"
    args = ["--samples", "400", "--n-estimators", "20", "--figures-dir", str(figures)]
    assert cli.main([*args, "--output-log", str(output_log)]) == 0
    figure_bytes = b"".join(
        (figures / f).read_bytes() for f in ("chapter5_sensor_trends.png", "chapter5_anomaly.png")
    )
    return output_log.read_text(encoding="utf-8"), figure_bytes


def test_cli_writes_log_and_figures(tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO)
    text, figures = run_cli(tmp_path, "a")
    lines = text.splitlines()
    assert lines[0].startswith("SIMULATED")
    assert "Anomalies flagged: 20 of 400 readings" in text
    assert "ROC AUC Score:" in text
    assert "Failure Prediction Report:" in text
    assert figures
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)


def test_cli_reruns_are_byte_identical(tmp_path) -> None:
    first = run_cli(tmp_path, "a")
    second = run_cli(tmp_path, "b")
    assert first[1] == second[1]
    # Logs differ only in the figure folder name.
    assert first[0].replace("/a/", "/b/") == second[0]


def test_cli_without_figures(tmp_path) -> None:
    output_log = tmp_path / "o.log"
    args = ["--samples", "300", "--n-estimators", "10", "--no-figures"]
    assert cli.main([*args, "--output-log", str(output_log)]) == 0
    assert "Figures:" not in output_log.read_text(encoding="utf-8")
