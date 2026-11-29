"""Rolling RMS of a sensor signal: Python reference for the optional Rust port in ``rust/``.

The article does not use this feature; it is the hot loop the Rust crates
benchmark (see ``benchmark_rust.py``).
"""

from __future__ import annotations

import importlib
from types import ModuleType

import numpy as np

# Name of the PyO3 extension built by ``maturin develop -m rust/py/Cargo.toml``.
RUST_MODULE = (
    "predictive_maintenance_for_grid_assets_condition_based_maintenance_with_classification_"
    "and_anomaly_rs"
)


def rolling_rms_features(series: np.ndarray, window: int) -> np.ndarray:
    """Return the root mean square of each trailing window (shorter at the start).

    Args:
        series: Signal values.
        window: Trailing window length in samples; values below 1 are treated as 1.

    Returns:
        RMS per position, same length as ``series``.
    """
    values = np.asarray(series, dtype=float)
    width = max(window, 1)
    out = np.zeros(len(values), dtype=float)
    for i in range(len(values)):
        segment = values[max(0, i - width + 1) : i + 1]
        out[i] = (float((segment * segment).sum()) / len(segment)) ** 0.5
    return out


def load_rust_kernel() -> ModuleType | None:
    """Import the Rust extension when it has been built.

    Returns:
        The extension module, or None when it is not installed.
    """
    try:
        return importlib.import_module(RUST_MODULE)
    except ImportError:
        return None
