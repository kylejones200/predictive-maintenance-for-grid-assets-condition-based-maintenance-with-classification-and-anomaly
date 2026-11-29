"""Named settings and fixed facts for the predictive maintenance companion.

Run settings an analyst might change live in frozen dataclasses and can be
overridden from the CLI. Fixed facts (file layout, column labels) are module
constants. The defaults are the article's values, so the CLI reproduces the post.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/grid_maintenance/config.py, so the root is two levels up.
REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "figures"
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
# File names the article's savefig calls use.
SENSOR_TRENDS_FIGURE = "chapter5_sensor_trends.png"
ANOMALY_FIGURE = "chapter5_anomaly.png"

# Columns of the simulated SCADA table, named as in the article.
TEMPERATURE_COL = "Temperature_C"  # transformer temperature, degrees Celsius
VIBRATION_COL = "Vibration_g"  # vibration amplitude, g
OIL_PRESSURE_COL = "OilPressure_psi"  # oil pressure, psi
LOAD_COL = "Load_kVA"  # load, kVA
FAILURE_COL = "Failure"  # 1 = failed, 0 = healthy
SENSOR_COLUMNS = (TEMPERATURE_COL, VIBRATION_COL, OIL_PRESSURE_COL, LOAD_COL)
CLASS_NAMES = ("Healthy", "Failure")  # label names for Failure = 0 and 1

# IsolationForest.fit_predict marks outliers with this label (inliers are 1).
ISOLATION_FOREST_OUTLIER = -1


@dataclass(frozen=True)
class SensorDistribution:
    """Normal distribution of one simulated sensor channel.

    Attributes:
        mean: Mean reading, in the channel's unit.
        std: Standard deviation, in the channel's unit.
    """

    mean: float
    std: float


@dataclass(frozen=True)
class ScadaConfig:
    """Settings of the simulated transformer SCADA data (article: generate_synthetic_scada_data).

    Failures are Bernoulli draws with probability
    ``1 / (1 + exp(-(temperature_weight * (T - temperature_pivot_c)
    + vibration_weight * (V - vibration_pivot_g))))``.

    Attributes:
        samples: Number of readings (rows).
        seed: Seed of the legacy NumPy generator; draws follow the article's order.
        temperature_c: Temperature distribution, degrees Celsius.
        vibration_g: Vibration distribution, g.
        oil_pressure_psi: Oil pressure distribution, psi.
        load_kva: Load distribution, kVA.
        temperature_weight_per_c: Log-odds of failure per degree Celsius above the pivot.
        temperature_pivot_c: Temperature at which the temperature term is zero, degrees Celsius.
        vibration_weight_per_g: Log-odds of failure per g of vibration above the pivot.
        vibration_pivot_g: Vibration at which the vibration term is zero, g.
    """

    samples: int = 2000
    seed: int = 42
    temperature_c: SensorDistribution = field(default_factory=lambda: SensorDistribution(60, 5))
    vibration_g: SensorDistribution = field(default_factory=lambda: SensorDistribution(0.2, 0.05))
    oil_pressure_psi: SensorDistribution = field(default_factory=lambda: SensorDistribution(25, 3))
    load_kva: SensorDistribution = field(default_factory=lambda: SensorDistribution(800, 100))
    temperature_weight_per_c: float = 0.05
    temperature_pivot_c: float = 65.0
    vibration_weight_per_g: float = 8.0
    vibration_pivot_g: float = 0.25


@dataclass(frozen=True)
class AnomalyConfig:
    """Isolation Forest settings (article: anomaly_detection).

    Attributes:
        contamination: Expected share of anomalous readings (fraction of rows flagged).
        random_state: Seed of the forest.
    """

    contamination: float = 0.05
    random_state: int = 42


@dataclass(frozen=True)
class ClassifierConfig:
    """Random Forest failure classifier settings (article: failure_prediction).

    Attributes:
        test_size: Fraction of rows held out for evaluation (stratified on Failure).
        split_seed: Seed of the train/test split.
        n_estimators: Number of trees.
        forest_seed: Seed of the forest.
    """

    test_size: float = 0.25
    split_seed: int = 42
    n_estimators: int = 100
    forest_seed: int = 42


@dataclass(frozen=True)
class PlotConfig:
    """Figure settings (article: plot_sensor_trends and anomaly_detection).

    Attributes:
        trend_window_samples: Number of leading readings drawn in the sensor trend figure.
        trend_size_inches: Width and height of the sensor trend figure.
        anomaly_size_inches: Width and height of the anomaly figure.
        normal_alpha: Opacity of the normal points in the anomaly figure.
    """

    trend_window_samples: int = 200
    trend_size_inches: tuple[float, float] = (12.0, 5.0)
    anomaly_size_inches: tuple[float, float] = (10.0, 4.0)
    normal_alpha: float = 0.5


@dataclass(frozen=True)
class AnalysisConfig:
    """Every setting of one run.

    Attributes:
        scada: Simulated data settings.
        anomaly: Isolation Forest settings.
        classifier: Random Forest settings.
        plot: Figure settings.
    """

    scada: ScadaConfig = field(default_factory=ScadaConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
