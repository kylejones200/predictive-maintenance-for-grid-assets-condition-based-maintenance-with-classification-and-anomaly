"""Rolling RMS reference kernel used by the Rust benchmark."""

from __future__ import annotations

import numpy as np

from grid_maintenance.kernels import load_rust_kernel, rolling_rms_features


def test_rolling_rms_matches_vectorized_definition() -> None:
    signal = np.sin(np.arange(200) * 0.1) + 3.0
    window = 7
    squares = np.concatenate([[0.0], np.cumsum(signal**2)])
    idx = np.arange(len(signal))
    start = np.maximum(0, idx - window + 1)
    expected = np.sqrt((squares[idx + 1] - squares[start]) / (idx + 1 - start))
    np.testing.assert_allclose(rolling_rms_features(signal, window), expected, rtol=1e-12)


def test_window_below_one_is_absolute_value() -> None:
    signal = np.array([-2.0, 3.0, -4.0])
    np.testing.assert_allclose(rolling_rms_features(signal, 0), np.abs(signal))


def test_rust_kernel_agrees_when_built() -> None:
    rust = load_rust_kernel()
    if rust is None:
        return  # extension not built in this environment; the Python kernel is the reference
    signal = np.ascontiguousarray(np.linspace(0.0, 5.0, 300))
    np.testing.assert_allclose(
        np.asarray(rust.rolling_rms_features_py(signal, 12)),
        rolling_rms_features(signal, 12),
        rtol=1e-10,
    )
