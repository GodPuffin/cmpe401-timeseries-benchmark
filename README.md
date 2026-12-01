# Time series modelling benchmark: Transformer classification and LSTM forecasting

CMPE 401 Instructor-defined Project 2: reproducing, organizing and improving two official Keras time-series examples.

## Summary

Both official examples were run unmodified, then again with instrumented copies over three seeds. The LSTM forecast reproduces. The Transformer, as currently published, stays at chance, and Task 1 traces this to a LayerNormalization over a single channel combined with a 2024 change to its pooling. Task 2 improves the LSTM one setting at a time.

| Result | Value |
|---|---|
| Transformer, official code: test accuracy | 0.5159, the majority-class rate (keras.io shows 0.8432) |
| Transformer, pre-2024 pooling (3 seeds) | 0.8442 ± 0.0054, with the attention weights never trained |
| LSTM, official configuration (3 seeds): validation MSE / MAE | 0.1333 ± 0.0010 / 2.470 ± 0.008 °C |
| Naive forecast "same time yesterday" | 0.1534 / 2.591 °C |
| LSTM, learning rate 3e-4 (best configuration) | 0.1058 ± 0.0010 / 2.207 ± 0.015 °C |

## Objective

- **Classification vs forecasting.** FordA classification maps a 500-sample engine-noise series to one of two labels, scored by test accuracy. Jena forecasting predicts the air temperature 13 h after the last of 5 days of hourly weather inputs, scored by MSE on standardized temperature. This report also gives the error in °C.
- **Transformer vs LSTM.** A Transformer relates every time step to every other through self-attention, in parallel, with no built-in notion of order. An LSTM reads the sequence one step at a time and carries a state, so order is built in but computation is sequential.

## Repository layout

```
baselines/      official Keras examples, unmodified (.py and Colab .ipynb)
experiments/    instrumented copies of both examples (defaults = official), shared helpers (runlog.py),
                and check_layernorm.py (CPU check of the Transformer problem in Task 1)
results/        official/ (logs of the unmodified scripts), lstm/ and transformer/ (per-seed metrics,
                summaries, figures)
```

## Setup

The project uses [uv](https://docs.astral.sh/uv/). `uv sync` installs Python 3.12 and the locked dependencies (TensorFlow 2.21, Keras 3.15.1).

```bash
uv sync
uv run baselines/timeseries_classification_transformer.py
uv run baselines/timeseries_weather_forecasting.py
```

TensorFlow uses the GPU on Linux. On native Windows it is CPU-only, so use Linux, WSL2 or Colab (see `baselines/README.md`). All runs here used an NVIDIA RTX 4060 Laptop GPU.

The instrumented copies in `experiments/` keep the official code and defaults, and add CLI options for the hyperparameters, seeding, per-epoch timing, and saved histories, metrics and figures. Run without options, they train exactly the official configuration. `diff -uw baselines/<script>.py experiments/<copy>.py` shows every change.

## Datasets

**FordA** (UCR archive) has 3,601 training and 1,320 test series of 500 samples each, with two roughly balanced classes. Each series is already z-normalized on its own. The script holds out 20% of the training set for validation. Always predicting the majority class gives 0.5159 test accuracy.

**Jena Climate** has 420,551 weather readings at 10-minute intervals (2009 to 2016). The model uses 7 of the 14 measurements, standardized with training-set statistics. The first 71.5% of rows is for training and the rest for validation, with no separate test set. Each input is 120 hourly steps (5 days), and the target is the temperature 13 h after the last input. The example's text says 12 h, counting from the end of the 5-day span.

The example also does not handle some data problems. Wind speed has 18 sentinel values of −9999 in the validation period, and the timestamps have duplicates and gaps. Task 1 shows these barely affect the results.

## Task 1: Baseline reproduction

Both official scripts were run unmodified (`uv run baselines/<script>.py`). Their console logs are in `results/official/`.

### LSTM forecasting (Jena Climate)

The model is one LSTM layer with 32 units over 120 hourly steps of 7 features, followed by one dense output (5,153 parameters). It is trained with Adam (learning rate 1e-3) on MSE for up to 10 epochs with early stopping. The saved checkpoint is the epoch with the lowest validation loss. The model left in memory is the last epoch's, and the tables report both.

| | Official script (unseeded) | Instrumented copy, seeds 1-3 |
|---|---|---|
| Epochs run | 7 of 10 (early stopping) | 7, 10, 7 |
| Time per epoch | 22-27 s | 25.9 ± 0.2 s |
| Best val MSE (saved checkpoint) | 0.1361 | 0.1333 ± 0.0010 |
| Final train / val MSE | 0.1054 / 0.1378 | 0.1032 ± 0.0027 / 0.1388 ± 0.0057 |
| Val MAE, saved checkpoint | n/a | 2.470 ± 0.008 °C |

| Forecast on the same validation windows | Val MSE | MAE (°C) |
|---|---:|---:|
| Last observed temperature (13 h earlier) | 0.4302 | 4.394 |
| Same time yesterday (24 h earlier) | 0.1534 | 2.591 |
| LSTM, saved checkpoint (3 seeds) | 0.1333 ± 0.0010 | 2.470 ± 0.008 |

![LSTM training curves](results/lstm/fig_baseline_curves.png)

![LSTM predictions, first 14 days of the validation period](results/lstm/baseline/seed1/predictions_14days.png)

- **The example reproduces.** All four runs reach a best validation MSE of 0.132 to 0.136, usually at epoch 2.
- **Validation loss stops improving after two epochs** while training loss keeps falling, and early stopping ends most runs at epoch 7. The final model is worse than the saved checkpoint and varies more across seeds.
- **The LSTM only narrowly beats a naive forecast.** Copying the temperature from 24 h earlier gives 2.59 °C MAE, and the LSTM improves on that by 0.12 °C. It follows the daily cycle but smooths the peaks.
- **The −9999 wind-speed values barely matter.** Excluding the affected windows changes the MAE by about 0.005 °C.

### Transformer classification (FordA)

The input is `(500, 1)`, one value per time step. Four encoder blocks (multi-head attention and a pointwise feed-forward part, each followed by LayerNormalization and a residual connection) feed `GlobalAveragePooling1D(data_format="channels_last")` and a small dense classifier. The model has 29,258 parameters and is trained with Adam (learning rate 1e-4) for up to 150 epochs with early stopping.

| | Official script | keras.io published output |
|---|---|---|
| Parameters | 29,258 | 93,130 |
| Epochs run | 43 (early stopping) | 150 |
| Train / val accuracy | 0.5069 / 0.5354 at every epoch from epoch 2 | 0.9459 / 0.8460 |
| Test accuracy | **0.5159** | 0.8432 |

The model never leaves chance. Test accuracy 0.5159 equals the majority-class rate, so it predicts the same class for every series.

![Transformer training curves](results/transformer/fig_transformer_curves.png)

**Why it cannot learn.** `experiments/check_layernorm.py` reproduces each step with the example's own functions (output in `results/transformer/layernorm_check.txt`).

1. The model keeps one channel per time step, so every LayerNormalization normalizes a single value. Its output is a constant, and no gradient passes through it.
2. Each encoder block therefore returns its input plus a constant. The attention and feed-forward weights receive exactly zero gradient and never change.
3. The pooling averages over time, and each FordA series is z-normalized, so every series reduces to the same number. The classifier can only learn the class prior.

**Where the published 84% came from.** The rendered output on keras.io comes from a 2023 version that pooled with `channels_first`. That averages over the single channel instead of over time, so all 500 raw values reach the dense classifier, which matches the published 93,130 parameters. A January 2024 change (PR #1733) switched to `channels_last` without regenerating the output, and a proposed revert (PR #2006) is still open. The LayerNorm problem exists in every version, so the published model is really a dense network on the raw series. The full history is in `results/transformer/keras_io_history.md`.

**Controlled check.** Two variants each change one thing, with three seeds each.

| Variant | Params | Test accuracy | Test accuracy, time steps shuffled | Attention weights trained? |
|---|---:|---:|---:|---|
| official code | 29,258 | 0.5159 | n/a | no |
| `pool-channels-first` (pre-2024 pooling) | 93,130 | 0.8442 ± 0.0054 | 0.5068 ± 0.0164 | no (unchanged after 107-139 epochs) |
| `embed32` (32-channel input projection) | 542,930 | 0.5159 ± 0.0000 | 0.5159 ± 0.0000 | yes, slightly |

- The pre-2024 pooling reproduces the published accuracy while the attention weights stay exactly at their initial values, which confirms the explanation. Shuffling the time steps drops it to chance, so this dense network relies on the order of the samples.
- Giving the encoder 32 channels lets gradient reach attention, but the model still predicts the majority class within 16 epochs. It has no positional encoding, which may be part of the reason. Making it learn would need further changes that the GPU budget did not cover.

```bash
uv run experiments/transformer_classification.py --name pool-channels-first --pooling-data-format channels_first --seed 1
uv run experiments/transformer_classification.py --name embed32 --embed-dim 32 --seed 1
uv run experiments/check_layernorm.py
```

## Task 2: Improvements (LSTM, Jena Climate)

Task 2 modifies the LSTM. It is cheap enough for three seeds per configuration (2 to 6 minutes per run), and the Transformer's listed settings (blocks, heads, dropout) sit inside an encoder that cannot train. Each configuration changes one setting from the official one and keeps everything else. Results are the mean ± std over seeds 1 to 3, and Welch's t-test compares each with the official configuration's MAE. Validation also selects the checkpoint, so all numbers are slightly optimistic in the same way.

| Config | Change | Best val MSE | Val MAE (°C) | Δ MAE (°C) | Welch p | s/epoch |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | official | 0.1333 ± 0.0010 | 2.470 ± 0.008 |  |  | 25.9 |
| `units64` | hidden size 64 | 0.1436 ± 0.0106 | 2.554 ± 0.089 | +0.084 | 0.243 | 23.0 |
| `units128` | hidden size 128 | 0.1309 ± 0.0017 | 2.459 ± 0.021 | −0.011 | 0.451 | 22.9 |
| `layers2` | two stacked LSTM layers | 0.1216 ± 0.0019 | 2.365 ± 0.019 | −0.105 | 0.004 | 30.8 |
| `dropout0.2` | input dropout 0.2 | 0.1651 ± 0.0026 | 2.763 ± 0.021 | +0.292 | <0.001 | 22.7 |
| `past360` | 2.5-day input window | 0.1235 ± 0.0020 | 2.374 ± 0.021 | −0.097 | 0.008 | 16.6 |
| `past1440` | 10-day input window | 0.1274 ± 0.0074 | 2.415 ± 0.062 | −0.055 | 0.262 | 28.8 |
| `lr3e-4` | learning rate 3e-4 | 0.1058 ± 0.0010 | 2.207 ± 0.015 | −0.264 | <0.001 | 22.2 |
| `lr3e-3` | learning rate 3e-3 | 0.1372 ± 0.0055 | 2.511 ± 0.054 | +0.041 | 0.320 | 20.9 |
| `combined` | 3e-4, two layers, 2.5 days | 0.1092 ± 0.0011 | 2.240 ± 0.011 | −0.230 | <0.001 | 26.1 |

Per-run values are in `results/lstm/runs.csv` and `results/lstm/summary.csv`.

![Task 2: validation MAE per configuration](results/lstm/fig_task2_val_mae.png)

```bash
uv run experiments/lstm_forecasting.py --name baseline --seeds 1 2 3
uv run experiments/lstm_forecasting.py --name lr3e-4 --learning-rate 3e-4 --seeds 1 2 3
# other configs: --units 64|128, --lstm-layers 2, --dropout 0.2, --past 360|1440, --learning-rate 3e-3
```

- **The learning rate matters most.** At 3e-4, validation MSE falls 21% and every seed beats every baseline seed. At 1e-3, validation loss stalls after two epochs, while at 3e-4 it keeps falling through epoch 10. One possible reason, not tested, is that the data is not shuffled, so a larger step leaves the weights tuned to the most recent batches.
- **Two layers and a shorter window each help by about 0.1 °C.** The 2.5-day window is also the fastest configuration. A 10-day window does not help reliably.
- **More hidden units do not help, and dropout makes it worse.** Capacity and overfitting are not the problem for a 5,153-parameter model trained on 300,000 windows.
- **The improvements do not add up.** The combined configuration (2.240 °C) is slightly worse than the learning rate change alone (2.207 °C). Depth and the shorter window helped by working around the stall at 1e-3, which the lower learning rate already fixes.
- **Statistics.** With a Bonferroni correction for eight comparisons, the learning rate, two layers and dropout remain significant, and the 2.5-day window is borderline. Three seeds cannot resolve differences much smaller than 0.05 °C.

## Task 3: Benchmark summary

| Task | Run | Params | Metric | Result | Reference point | s/epoch | Epochs |
|---|---|---:|---|---|---|---:|---|
| Forecasting | LSTM, official config (3 seeds) | 5,153 | val MSE / MAE | 0.1333 ± 0.0010 / 2.470 ± 0.008 °C | same time yesterday: 0.1534 / 2.591 °C | 25.9 | 7-10 |
| | LSTM, learning rate 3e-4 (3 seeds) | 5,153 | val MSE / MAE | 0.1058 ± 0.0010 / 2.207 ± 0.015 °C | as above | 22.2 | 10 |
| Classification | Transformer, official script | 29,258 | test accuracy | 0.5159 | majority class: 0.5159 | 7-11 | 43 |
| | Transformer, pre-2024 pooling (3 seeds) | 93,130 | test accuracy | 0.8442 ± 0.0054 | keras.io: 0.8432 | 9.0 | 107-139 |

- Both examples produce plausible loss curves, but only the LSTM learns its task. Neither result can be judged without a reference point: a naive forecast for the LSTM, and the majority-class rate and weight changes for the Transformer.
- The LSTM processes about 1,170 batches per epoch, and the Transformer 45 batches of long sequences. When the Transformer learns at all, it needs over 100 epochs.

## Task 4: Questions

### Which model did you find easier to understand and why?

The LSTM was easier to understand. The model is one LSTM layer and one dense output, and once I had worked out the data pipeline its behaviour was predictable. The windowing took the most effort, because `past`, `future` and `step` interact. Working through the indices showed that the target is 13 h after the last input, not the 12 h the example's text gives. After that, I could read every result in degrees Celsius against simple forecasts like "same time yesterday", so it was always clear whether a change helped.

The Transformer looked more standard, since its encoder blocks follow the usual attention, feed-forward and residual layout. Reading the code did not tell me what the model was doing, though. It trained without errors and its loss moved slightly, yet test accuracy sat at the majority-class rate. To find out why, I had to check tensor shapes and axes, gradients and weight changes. Its input is (batch, 500, 1), a single channel per time step, so every LayerNormalization works on one value and outputs a constant, and none of the attention weights ever train. Its parameter count (29,258) also said little about what it could do, since all the attention parameters are inert. The LSTM was easier to understand, but the Transformer taught me more, because its problems only showed up once I measured what each part was doing instead of relying on the code.

### What improvement did you try, and what did you learn from it?

I tried eight single-setting changes to the official LSTM, each with three seeds, then combined the three that helped. For the Transformer, I tested the pre-2024 pooling and an input projection to check why it does not learn.

- **The optimizer setting mattered more than the architecture.** Lowering the learning rate from 1e-3 to 3e-4 cut the MAE from 2.47 to 2.21 °C, more than twice the effect of any architectural change. The stall after two epochs looked like overfitting, but dropout made it worse and a smaller step size fixed it.
- **Improvements that each help do not necessarily add up.** Adding two layers and a shorter window to the lower learning rate gave 2.24 °C, slightly worse than the learning rate alone.
- **Single runs would have been misleading.** For 64 hidden units the three seeds ranged from 2.455 to 2.628 °C, wider than most of the effects I measured.
- **A reference point in real units changes how a result reads.** The official LSTM's MSE of 0.133 is only 0.12 °C better than copying the temperature from 24 hours earlier. For the Transformer, the majority-class rate showed that the official model learns nothing.
- **Check that every part of a model trains.** The Transformer runs without errors and its loss decreases slightly, yet its attention weights never change. I only found that by checking shapes, gradients and weight changes.

## Key findings

1. **The official Keras Transformer example, as currently published, cannot learn.** Its LayerNormalizations act on a single channel and output constants, so attention never trains, and the current pooling reduces every series to the same number. The published 84% comes from an older pooling that feeds the raw series to the dense classifier. That version reproduces at 0.8442 ± 0.0054, still without training the attention weights.
2. **The LSTM example reproduces,** but beats "same temperature as 24 h earlier" by only 0.12 °C MAE.
3. **Lowering the learning rate to 3e-4 gave the largest improvement,** from 2.47 to 2.21 °C MAE. Two layers and a shorter window each helped by about 0.1 °C, dropout made it worse, and combining the helpful changes did not beat the learning rate alone.
4. **With the official LSTM settings, the choice of model to evaluate matters.** The final model is worse and more variable than the saved checkpoint.

## Team and contributions

Individual project by Marcus Lee.

## References

- Keras, Timeseries classification with a Transformer model: https://keras.io/examples/timeseries/timeseries_classification_transformer/
- Keras, Timeseries forecasting for weather prediction: https://keras.io/examples/timeseries/timeseries_weather_forecasting/
- keras-io PR #1733 / commit a52a1c5 (pooling changed to `channels_last`): https://github.com/keras-team/keras-io/commit/a52a1c5fd913f4861146ea0779acd2c38dc6019f
- keras-io issue #1813 and PR #2006 (proposed revert): https://github.com/keras-team/keras-io/issues/1813, https://github.com/keras-team/keras-io/pull/2006
- H. A. Dau et al., The UCR Time Series Archive, IEEE/CAA Journal of Automatica Sinica, 2019 (FordA).
- Max Planck Institute for Biogeochemistry, Jena weather station: https://www.bgc-jena.mpg.de/wetter/
