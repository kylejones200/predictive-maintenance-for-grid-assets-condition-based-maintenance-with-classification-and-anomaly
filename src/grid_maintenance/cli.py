"""Command line entry point: simulate SCADA data, flag anomalies, classify failures, plot."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from grid_maintenance.config import (
    ANOMALY_FIGURE,
    FAILURE_COL,
    FIGURES_DIR,
    OUTPUT_LOG,
    REPO_ROOT,
    SENSOR_TRENDS_FIGURE,
    TEMPERATURE_COL,
    AnalysisConfig,
)
from grid_maintenance.data import generate_synthetic_scada_data
from grid_maintenance.models import detect_anomalies, predict_failures
from grid_maintenance.plotting import plot_anomalies, plot_sensor_trends

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
SIMULATED_NOTICE = (
    "SIMULATED: transformer SCADA readings come from the article's seeded generator, "
    "not from a utility."
)
AUC_DECIMALS = 3  # the article prints ROC AUC with three decimals
PERCENT_PER_UNIT = 100

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line options; every default is the article's value.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.

    Returns:
        Parsed options.
    """
    defaults = AnalysisConfig()
    parser = argparse.ArgumentParser(prog="grid_maintenance", description=__doc__)
    parser.add_argument("--samples", type=int, default=defaults.scada.samples)
    parser.add_argument("--seed", type=int, default=defaults.scada.seed, help="Data seed.")
    parser.add_argument(
        "--contamination",
        type=float,
        default=defaults.anomaly.contamination,
        help="Share of readings the Isolation Forest flags.",
    )
    parser.add_argument("--n-estimators", type=int, default=defaults.classifier.n_estimators)
    parser.add_argument(
        "--test-size",
        type=float,
        default=defaults.classifier.test_size,
        help="Fraction of rows held out for the classifier.",
    )
    parser.add_argument(
        "--figures-dir", type=Path, default=FIGURES_DIR, help="Folder for the two figures."
    )
    parser.add_argument("--no-figures", action="store_true", help="Skip drawing figures.")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"File that receives a copy of every reported line (default: {OUTPUT_LOG.name}).",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    """Turn parsed options into an ``AnalysisConfig``.

    Args:
        args: Output of ``parse_args``.

    Returns:
        Configuration with command line overrides applied.
    """
    defaults = AnalysisConfig()
    return replace(
        defaults,
        scada=replace(defaults.scada, samples=args.samples, seed=args.seed),
        anomaly=replace(defaults.anomaly, contamination=args.contamination),
        classifier=replace(
            defaults.classifier, n_estimators=args.n_estimators, test_size=args.test_size
        ),
    )


def display_path(path: Path) -> Path:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Path to report.

    Returns:
        ``path`` relative to ``REPO_ROOT``, or unchanged when outside it.
    """
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else path


def run_analysis(config: AnalysisConfig, figures_dir: Path | None) -> dict[str, float]:
    """Run the article's pipeline and log its results.

    Args:
        config: Settings of the run.
        figures_dir: Folder for the figures, or None to skip them.

    Returns:
        Key numbers: rows, failures, anomalies, and ROC AUC.
    """
    df = generate_synthetic_scada_data(config.scada)
    failures = int(df[FAILURE_COL].sum())
    logger.info("%s", SIMULATED_NOTICE)
    logger.info("Simulated SCADA readings: %d rows, seed %d", len(df), config.scada.seed)
    logger.info("Failures: %d (%.1f%%)", failures, PERCENT_PER_UNIT * failures / len(df))

    anomalies = detect_anomalies(df, config.anomaly)
    temperature = df[TEMPERATURE_COL]
    logger.info("")
    logger.info(
        "Anomaly detection (Isolation Forest, contamination %s)", config.anomaly.contamination
    )
    logger.info("Anomalies flagged: %d of %d readings", len(anomalies), len(df))
    logger.info(
        "Failure rate: %.1f%% among anomalies, %.1f%% overall",
        PERCENT_PER_UNIT * df[FAILURE_COL].iloc[anomalies].mean(),
        PERCENT_PER_UNIT * df[FAILURE_COL].mean(),
    )
    logger.info(
        "Mean temperature (C): %.2f among anomalies, %.2f overall",
        temperature.iloc[anomalies].mean(),
        temperature.mean(),
    )

    prediction = predict_failures(df, config.classifier)
    logger.info("")
    logger.info(
        "Failure Prediction Report: (train %d rows, test %d rows, %d test failures)",
        prediction.n_train,
        prediction.n_test,
        prediction.test_failures,
    )
    logger.info("%s", prediction.report)
    logger.info("ROC AUC Score: %.*f", AUC_DECIMALS, prediction.roc_auc)

    if figures_dir is not None:
        trends = plot_sensor_trends(df, figures_dir / SENSOR_TRENDS_FIGURE, config.plot)
        scatter = plot_anomalies(df, anomalies, figures_dir / ANOMALY_FIGURE, config.plot)
        logger.info("")
        logger.info("Figures: %s, %s", display_path(trends), display_path(scatter))

    return {
        "rows": float(len(df)),
        "failures": float(failures),
        "anomalies": float(len(anomalies)),
        "roc_auc": prediction.roc_auc,
    }


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)  # basicConfig leaves the level alone once root has handlers
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def main(argv: Sequence[str] | None = None) -> int:
    """Run the article's pipeline from the command line.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.

    Returns:
        Process exit code.
    """
    args = parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run_analysis(build_config(args), None if args.no_figures else args.figures_dir)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
