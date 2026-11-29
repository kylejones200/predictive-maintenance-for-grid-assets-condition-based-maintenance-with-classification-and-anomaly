# Predictive Maintenance for Grid Assets

Companion code for the Medium article
[Predictive Maintenance for Grid Assets: Condition-based maintenance with classification and anomaly detection for assets](https://medium.com/@kyle-t-jones/predictive-maintenance-for-grid-assets-condition-based-maintenance-with-classification-and-anomaly-689ab3490a11)
(published 2025-10-05). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

Utilities can move from calendar-based to condition-based maintenance by scoring transformers on
their sensor readings. The demo builds a small pipeline on simulated SCADA data:

- **Simulated SCADA data**: temperature, vibration, oil pressure, and load for 2,000 readings, with
  failure labels drawn from a logistic function of temperature and vibration.
- **Anomaly detection**: an Isolation Forest on the standardized sensors flags the 5% of readings
  that deviate most from normal behaviour, without using failure labels.
- **Failure classification**: a Random Forest predicts failure from the four sensors, evaluated on
  a stratified 25% hold-out set with a classification report and ROC AUC.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m grid_maintenance          # results to stdout and output.log, figures to figures/
uv run python -m grid_maintenance --help   # seed, sample count, contamination, forest size, split
uv run pytest -q
```

## Article section to code

| Article code | Package function |
|---|---|
| `generate_synthetic_scada_data` | `data.generate_synthetic_scada_data` (link function: `data.compute_failure_probability`) |
| `plot_sensor_trends` | `plotting.plot_sensor_trends` |
| `anomaly_detection` | `models.detect_anomalies` + `plotting.plot_anomalies` |
| `failure_prediction` | `models.predict_failures` |
| `__main__` block | `cli.run_analysis` |

Every setting the article hard-codes (seed 42, 2,000 samples, sensor means and spreads, the logistic
weights, contamination 0.05, 100 trees, 25% test split, the 200-sample trend window) is a default in
the frozen dataclasses of [`config.py`](src/grid_maintenance/config.py).

## Data

SIMULATED. The article states that it uses simulated SCADA and asset data; the readings come from
the article's own seeded generator, not from a utility. The same table is published as
`synthetic/predictive-maintenance-grid-assets/transformer_scada.csv` in
[kylejones200/datasets](https://github.com/kylejones200/datasets) (2,000 rows, SHA-256
`bc426eeae97e077301d44773e09b90da375e4d74e9338fe8973888ad776d69f0`), produced by rerunning the
article's code. `tests/test_data.py` checks that the package's generator reproduces it (first and
last rows, 722 failures). Byte-level CSV checksums can differ across machines because the last bit
of a normal draw depends on the platform's math library.

## Results

`uv run python -m grid_maintenance` writes [`output.log`](output.log):

```
Failures: 722 (36.1%)
Anomalies flagged: 100 of 2000 readings
Failure rate: 48.0% among anomalies, 36.1% overall
Failure Prediction Report: (train 1500 rows, test 500 rows, 180 test failures)
              precision    recall  f1-score   support

     Healthy       0.65      0.78      0.71       320
     Failure       0.40      0.26      0.31       180

    accuracy                           0.59       500
ROC AUC Score: 0.540
```

The article shows its code but not its printed output. The report and ROC AUC above are exactly what
the article's code block prints (checked by `tests/test_article_parity.py`, which runs the published
block). The classifier is close to chance because the simulated failure probability varies little
over the simulated sensor ranges (0.20 to 0.54 for 90% of readings), so the labels carry little
signal; anomalous readings fail more often (48%) than the average reading (36%).

### Figures

| Generated | Published (archive copy) |
|---|---|
| [`figures/chapter5_sensor_trends.png`](figures/chapter5_sensor_trends.png) | [`figures/chapter5_sensor_trends-published.png`](figures/chapter5_sensor_trends-published.png) |
| [`figures/chapter5_anomaly.png`](figures/chapter5_anomaly.png) | [`figures/chapter5_anomaly-published.png`](figures/chapter5_anomaly-published.png) |

The generated figures plot the same data and the same flagged readings as the published images, in
the shared serif style (vibration drawn dashed) instead of matplotlib's default style.

## Rust performance port

A side-by-side Python and Rust implementation of a rolling RMS feature for sensor signals. The
article does not use this feature; it is a benchmark of a numeric hot loop.

| Path | Role |
|------|------|
| `src/grid_maintenance/kernels.py` | Python reference kernel and loader for the extension |
| `rust/core/` | Pure Rust library |
| `rust/py/` | PyO3 bindings |
| `rust/bench/` | Standalone CLI benchmark |
| `benchmark_rust.py` | Python vs Rust timing and correctness check |

```bash
# Rust-only CLI benchmark
cd rust && cargo run --release -p predictive_maintenance_for_grid_assets_condition_based_maintenance_with_classification_and_anomaly_bench

# Python vs Rust (PyO3)
uv run --with maturin maturin develop --release -m rust/py/Cargo.toml
uv run python benchmark_rust.py
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT; see [LICENSE](LICENSE).
