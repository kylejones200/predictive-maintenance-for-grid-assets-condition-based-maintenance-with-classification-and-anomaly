"""The simulated SCADA table matches the article's generator and its published dataset copy."""

from __future__ import annotations

import numpy as np
import pytest

from grid_maintenance.config import FAILURE_COL, SENSOR_COLUMNS, ScadaConfig
from grid_maintenance.data import compute_failure_probability, generate_synthetic_scada_data

# First and last rows of transformer_scada.csv in kylejones200/datasets
# (synthetic/predictive-maintenance-grid-assets, sha256 bc426eea...), a rerun of the article code.
DATASET_FIRST_ROW = (62.483570765056164, 0.16624108625128092, 22.409519185105196, 688.5918641766913)
DATASET_LAST_ROW = (56.27548677596776, 0.21803239457178974, 21.489157880809675, 1007.7777585198445)
DATASET_FAILURES = 722  # sum of the Failure column in that file


def test_default_table_matches_datasets_copy() -> None:
    df = generate_synthetic_scada_data()
    assert list(df.columns) == [*SENSOR_COLUMNS, FAILURE_COL]
    assert len(df) == 2000
    # Normal draws can differ in the last bit across platforms' libm, so compare to 1e-12.
    np.testing.assert_allclose(df.iloc[0][list(SENSOR_COLUMNS)], DATASET_FIRST_ROW, rtol=1e-12)
    np.testing.assert_allclose(df.iloc[-1][list(SENSOR_COLUMNS)], DATASET_LAST_ROW, rtol=1e-12)
    assert int(df[FAILURE_COL].sum()) == DATASET_FAILURES


def test_matches_legacy_global_seed_draws() -> None:
    # The article seeds the global generator; RandomState(seed) gives the same stream.
    np.random.seed(42)
    temperature = np.random.normal(60, 5, 50)
    df = generate_synthetic_scada_data(ScadaConfig(samples=50))
    np.testing.assert_array_equal(df["Temperature_C"].to_numpy(), temperature)


def test_same_seed_same_table_and_new_seed_differs() -> None:
    config = ScadaConfig(samples=100, seed=3)
    first = generate_synthetic_scada_data(config)
    assert first.equals(generate_synthetic_scada_data(config))
    assert not first.equals(generate_synthetic_scada_data(ScadaConfig(samples=100, seed=4)))


def test_failure_probability_is_half_at_the_pivots() -> None:
    config = ScadaConfig()
    p = compute_failure_probability(
        np.array([config.temperature_pivot_c]), np.array([config.vibration_pivot_g]), config
    )
    assert p[0] == pytest.approx(0.5)


def test_failure_probability_rises_with_temperature_and_vibration() -> None:
    config = ScadaConfig()
    temps = np.array([55.0, 65.0, 75.0])
    vibs = np.full(3, config.vibration_pivot_g)
    assert np.all(np.diff(compute_failure_probability(temps, vibs, config)) > 0)
    hot = np.full(3, config.temperature_pivot_c)
    assert np.all(np.diff(compute_failure_probability(hot, np.array([0.1, 0.25, 0.4]), config)) > 0)
