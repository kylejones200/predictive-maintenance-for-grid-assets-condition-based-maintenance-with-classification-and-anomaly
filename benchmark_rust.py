#!/usr/bin/env python3
"""Time the rolling RMS kernel in Python and, when built, in Rust; check they agree.

Build the Rust extension first with ``maturin develop --release -m rust/py/Cargo.toml``.
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np

from grid_maintenance.kernels import load_rust_kernel, rolling_rms_features

SIGNAL_LENGTH = 5000  # samples in the benchmark signal
SIGNAL_STEP = 0.01  # radians per sample of the test sine wave
SIGNAL_OFFSET = 50.0  # constant added so the RMS is dominated by the level
WINDOW_SAMPLES = 24
PYTHON_REPEATS = 200
RUST_REPEATS = 2000
RELATIVE_TOLERANCE = 1e-10

logger = logging.getLogger(__name__)


def main() -> int:
    """Run the benchmark and log timings per call.

    Returns:
        Process exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    signal = np.ascontiguousarray(np.sin(np.arange(SIGNAL_LENGTH) * SIGNAL_STEP) + SIGNAL_OFFSET)
    start = time.perf_counter()
    for _ in range(PYTHON_REPEATS):
        rolling_rms_features(signal, WINDOW_SAMPLES)
    python_per_call = (time.perf_counter() - start) / PYTHON_REPEATS
    rust = load_rust_kernel()
    if rust is None:
        logger.info("Rust extension not built: maturin develop --release -m rust/py/Cargo.toml")
        logger.info("Python %.6f s per call", python_per_call)
        return 0
    rust_per_call = rust.bench_kernel_py(signal, WINDOW_SAMPLES, RUST_REPEATS) / RUST_REPEATS
    logger.info(
        "Python %.6f s, Rust %.6f s per call, speedup %.1fx",
        python_per_call,
        rust_per_call,
        python_per_call / rust_per_call,
    )
    np.testing.assert_allclose(
        rolling_rms_features(signal, WINDOW_SAMPLES),
        np.asarray(rust.rolling_rms_features_py(signal, WINDOW_SAMPLES)),
        rtol=RELATIVE_TOLERANCE,
    )
    logger.info("Correctness: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
