# Open30 Research

[Project site](https://mospira.github.io/ml-open30/) |
[Research report](https://mospira.github.io/ml-open30/research_report/)

A reproducible research stack for a 30-minute open-session equity
strategy. This contains the data pipeline, feature and label logic,
walk-forward backtest code, architecture manifests, and curated result artifacts.

## Repository Map

- `architectures/`: versioned strategy manifests
- `configs/`: pipeline, feature, and label configuration
- `src/`: ingestion, canonicalization, feature, label, modeling, and backtest code
- `run_pipeline.py`: raw data to assembled modeling dataset
- `run_backtest.py`: rolling walk-forward retraining and simulation
- `run_retrain_latest.py`: local model bundle export
- `results/`: curated result artifacts tracked for the public showcase
- `reports/`: generated full report outputs
- `models/`: generated model bundles
- `site/`: GitHub Pages source for the report

## Research Flow

Start with the [hosted dataset](https://huggingface.co/datasets/mospira/open30-equity-features)
or build it from minute bars and news. You can **backtest a strategy** and
**export a model** independently using the same dataset.

```mermaid
flowchart TD
  build["Build features and labels<br/>run_pipeline.py"] --> data[("Labeled dataset<br/>dataset_open30m.parquet")]
  download["Download the dataset<br/>from Hugging Face"] --> data
  data --> test["Walk-forward backtest<br/>run_backtest.py"]
  data --> exportModel["Train the latest model<br/>run_retrain_latest.py"]
  test --> reports["Trade logs and metrics<br/>reports/"]
  exportModel --> bundle["Local model bundle<br/>models/live/"]
```

**Walk-forward testing** trains and calibrates XGBoost on past data, then
simulates one long trade or no trade per strategy each day. At each retrain,
the training window moves forward and the process repeats.

| [Strategy](architectures/) | How it picks a trade |
| --- | --- |
| v1 and v1.x | Pick the trade with the highest expected value (EV) if it clears the threshold. |
| v2 | Pick the best eligible trade by EV for each reward multiple. A second model chooses the one with the highest predicted return, skipping the day if that return is zero or negative. |

See [Reproducibility](#reproducibility) for commands and the
[dependency graph](docs/DEPENDENCY_GRAPH.md) for individual scripts and files.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Fill `ALPHAVANTAGE_API_KEY` in `.env` if you want to rerun ingestion. `.env` is ignored.

Docker is also available:

```bash
docker compose run --rm research
```

## Reproducibility

This repository is set up so the tracked results can be regenerated from the
pipeline code and architecture manifests. The public export itself did not
rerun the pipeline or backtests.

The canonical modeling artifact is:

```text
data/processed/dataset_open30m.parquet
```

If you do not want to rerun ingestion and feature generation, download the
hosted dataset from Hugging Face and place `dataset_open30m.parquet` at that
path:

[mospira/open30-equity-features](https://huggingface.co/datasets/mospira/open30-equity-features)

To rebuild the artifact locally instead, run:

```bash
python run_pipeline.py --architecture architectures/open30_v2.yaml
```

The public pipeline config starts ingestion on `2010-02-02`. After feature
warm-up, the main tracked full-history backtest artifacts begin on
`2011-10-06`.

If only labels or stop geometry changed, rebuild labels and the final dataset
with the same architecture that will be backtested.

Canonical multi-head experiment:

```bash
python run_backtest.py --architecture architectures/open30_v2.yaml
```

Stronger single-head v1.x branch:

```bash
python run_backtest.py --architecture architectures/v1_3.yaml
```

ATR stop-distance sweep:

```bash
python run_v1_stop_distance_sweep.py
```

Generated outputs are written under `reports/` and are ignored by Git. Curated
outputs can be promoted manually into `results/` after review.

For each regenerated result, compare:

- `summary_metrics.csv`
- `run_metadata.json`
- `architecture_manifest.json`
- `head_selection_mix.csv`
- `equity_curves.csv`
- selected reliability CSVs and charts

Do not treat two runs as comparable unless they use the same dataset artifact,
date range, architecture manifest, starting capital, retrain schedule, embargo,
dynamic feature setting, meta-model setting, and realized-cost treatment.


## Research Ideas

Near-term work:

1. Deduct realized execution costs and test delayed-entry/slippage scenarios.
2. Promote a fixed long EV floor around `0.10` and compare it with a more
   conservative `0.20` setting on fresh data.
3. Train and validate a separate short-only model with stricter EV gating.
4. Replace the fixed top-25 universe with point-in-time membership and a
   broader liquidity screen.
5. Test staggered retrain consensus to reduce retrain-calendar phase risk.
6. Use cross-fitted calibration and threshold objectives based on daily net
   return or expected log growth.
7. Test stop distance and holding horizon jointly as separate candidate heads.

Lower-priority work:

- Direct return regression and pairwise ranker variants did not beat the
  classifier/EV design in the current controlled experiments.
- Heavier model families should wait until cost modeling, universe bias,
  calibration, and retrain stability are improved.

## Disclaimer

This repository is for research and educational use only. It is not financial
advice, investment advice, or a recommendation to trade any security.

Backtest results are historical simulations. They can be materially affected by
data quality, survivorship bias, transaction costs, slippage, borrow
availability, order timing, market regime changes, and implementation details.
Past simulated performance does not imply future performance.

The main research risks are:

- Fixed present-day top-25 universe can introduce survivorship and concentration
  bias.
- Realized backtest PnL does not yet deduct all execution costs and delayed-fill
  slippage scenarios.
- Entry labels assume the exact `09:31` open; live execution may arrive later.
- Isotonic calibration, early stopping, feature selection, and threshold tuning
  reuse adjacent held-out slices in ways that should be tightened.
- Dynamic threshold objectives can reward skipping more days rather than
  maximizing daily net return.
- Retrain-calendar phase sensitivity is material for some variants.
- Some account-equity curves are highly sensitive to starting capital and
  margin policy, so trade-level metrics are often safer for comparison.

The improvement audit in `results/improvement_audit/IMPROVEMENT_AUDIT.md`
prioritizes cost modeling, point-in-time universe construction, short-side
validation, staggered retrain consensus, and cross-fitted calibration.
