"""The article's two figures: sensor trends and Isolation Forest anomalies (shared style)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are written to files; no display needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from grid_maintenance.config import TEMPERATURE_COL, VIBRATION_COL, PlotConfig  # noqa: E402

STYLE_PATH = Path(__file__).with_name("article.mplstyle")
VIBRATION_GRAY = "gray"  # article's colour for the vibration line
ANOMALY_RED = "red"  # article's colour for flagged readings
PNG_METADATA = {"Software": None}  # drop the matplotlib version so reruns are byte-identical


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Write a figure as PNG without version metadata and close it.

    Args:
        fig: Figure to write.
        path: Output path; parent folders are created.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata=PNG_METADATA)
    plt.close(fig)
    return path


def plot_sensor_trends(df: pd.DataFrame, path: Path, config: PlotConfig | None = None) -> Path:
    """Plot temperature and vibration over the first readings.

    Args:
        df: SCADA table.
        path: Output image path.
        config: Figure settings; the article's when None.

    Returns:
        The path written.
    """
    config = config or PlotConfig()
    plt.style.use(STYLE_PATH)
    window = df.iloc[: config.trend_window_samples]
    fig, ax = plt.subplots(figsize=config.trend_size_inches)
    ax.plot(window.index, window[TEMPERATURE_COL], label="Temperature (C)", color="black")
    ax.plot(window.index, window[VIBRATION_COL], label="Vibration (g)", color=VIBRATION_GRAY)
    ax.set_xlabel("Time (Sample Index)")
    ax.set_ylabel("Sensor Readings")
    ax.set_title("Transformer Sensor Trends (Sample Window)")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)


def plot_anomalies(
    df: pd.DataFrame, anomalies: np.ndarray, path: Path, config: PlotConfig | None = None
) -> Path:
    """Scatter temperature by sample with Isolation Forest anomalies highlighted.

    Args:
        df: SCADA table.
        anomalies: Positional indices of the anomalous rows.
        path: Output image path.
        config: Figure settings; the article's when None.

    Returns:
        The path written.
    """
    config = config or PlotConfig()
    plt.style.use(STYLE_PATH)
    fig, ax = plt.subplots(figsize=config.anomaly_size_inches)
    ax.scatter(df.index, df[TEMPERATURE_COL], c="black", label="Normal", alpha=config.normal_alpha)
    ax.scatter(
        df.index[anomalies], df[TEMPERATURE_COL].iloc[anomalies], c=ANOMALY_RED, label="Anomaly"
    )
    ax.set_xlabel("Sample")
    ax.set_ylabel("Temperature (C)")
    ax.set_title("Anomaly Detection in Transformer Sensor Data")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)
