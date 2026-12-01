# Official baselines (unmodified)

These files are verbatim copies from [keras-team/keras-io](https://github.com/keras-team/keras-io) (`examples/timeseries/`), under the Apache License 2.0 (see `LICENSE-keras-io`). They stay untouched so the baseline remains reproducible. Modified versions live in `../experiments/`.

| File | Task | Dataset | Model | Source |
|---|---|---|---|---|
| `timeseries_classification_transformer.py` / `.ipynb` | Classification | FordA (UCR) | Transformer encoder | https://keras.io/examples/timeseries/timeseries_classification_transformer/ |
| `timeseries_weather_forecasting.py` / `.ipynb` | Forecasting | Jena Climate 2009-2016 | LSTM | https://keras.io/examples/timeseries/timeseries_weather_forecasting/ |

Both scripts download their dataset on first run.

## Running

In Colab, open a notebook from the links below, set the runtime type to GPU, then run all cells.

- [Transformer classification in Colab](https://colab.research.google.com/github/keras-team/keras-io/blob/master/examples/timeseries/ipynb/timeseries_classification_transformer.ipynb)
- [LSTM forecasting in Colab](https://colab.research.google.com/github/keras-team/keras-io/blob/master/examples/timeseries/ipynb/timeseries_weather_forecasting.ipynb)

Locally, from the repo root:

```bash
uv run baselines/timeseries_classification_transformer.py
uv run baselines/timeseries_weather_forecasting.py
```
