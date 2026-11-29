"""Shared fixtures: a small simulated SCADA table."""

from __future__ import annotations

import pandas as pd
import pytest

from grid_maintenance.config import ScadaConfig
from grid_maintenance.data import generate_synthetic_scada_data


@pytest.fixture(scope="session")
def small_scada() -> pd.DataFrame:
    """400 simulated readings: enough for both models, fast to fit."""
    return generate_synthetic_scada_data(ScadaConfig(samples=400, seed=7))
