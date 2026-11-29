"""Simulated transformer SCADA readings with failure labels (SIMULATED data, as in the article)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from grid_maintenance.config import (
    FAILURE_COL,
    LOAD_COL,
    OIL_PRESSURE_COL,
    TEMPERATURE_COL,
    VIBRATION_COL,
    ScadaConfig,
)


def compute_failure_probability(
    temperature_c: np.ndarray, vibration_g: np.ndarray, config: ScadaConfig
) -> np.ndarray:
    """Return the logistic failure probability of each reading.

    Args:
        temperature_c: Temperatures, degrees Celsius.
        vibration_g: Vibration amplitudes, g.
        config: Weights and pivots of the logistic link.

    Returns:
        Failure probabilities in (0, 1).
    """
    # Same operation order as the article so the Bernoulli draws match bit for bit.
    log_odds = config.temperature_weight_per_c * (
        temperature_c - config.temperature_pivot_c
    ) + config.vibration_weight_per_g * (vibration_g - config.vibration_pivot_g)
    return 1 / (1 + np.exp(-log_odds))


def generate_synthetic_scada_data(config: ScadaConfig | None = None) -> pd.DataFrame:
    """Simulate temperature, vibration, oil pressure, load, and failure labels.

    Uses the legacy ``RandomState`` stream, so the default seed gives the same
    table as the article's ``np.random.seed(42)`` code.

    Args:
        config: Simulation settings; the article's when None.

    Returns:
        One row per reading with the four sensor columns and ``Failure`` (0 or 1).
    """
    config = config or ScadaConfig()
    rng = np.random.RandomState(config.seed)
    n = config.samples
    temperature = rng.normal(config.temperature_c.mean, config.temperature_c.std, n)
    vibration = rng.normal(config.vibration_g.mean, config.vibration_g.std, n)
    oil_pressure = rng.normal(config.oil_pressure_psi.mean, config.oil_pressure_psi.std, n)
    load = rng.normal(config.load_kva.mean, config.load_kva.std, n)
    failures = rng.binomial(1, compute_failure_probability(temperature, vibration, config))
    return pd.DataFrame(
        {
            TEMPERATURE_COL: temperature,
            VIBRATION_COL: vibration,
            OIL_PRESSURE_COL: oil_pressure,
            LOAD_COL: load,
            FAILURE_COL: failures,
        }
    )
