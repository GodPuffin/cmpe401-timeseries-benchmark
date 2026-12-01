"""
Title: Timeseries forecasting for weather prediction
Authors: [Prabhanshu Attri](https://prabhanshu.com/github), [Yashika Sharma](https://github.com/yashika51), [Kristi Takach](https://github.com/ktakattack), [Falak Shah](https://github.com/falaktheoptimist)
Date created: 2020/06/23
Last modified: 2023/11/22
Description: This notebook demonstrates how to do timeseries forecasting using a LSTM model.
Accelerator: GPU
"""

"""
## About this copy (CMPE 401 project)

Instrumented, parameterized copy of baselines/timeseries_weather_forecasting.py (Apache
License 2.0; see baselines/LICENSE-keras-io). The data pipeline, model and training
procedure are unchanged, and with only --seeds given it trains exactly the official
configuration. Differences from the original:
  - CLI parameters for the hyperparameters (defaults = the official values), plus two
    model options whose defaults give the official model: --lstm-layers (stacking) and
    --dropout (LSTM input dropout);
  - seeding with keras.utils.set_random_seed (the original is unseeded); several seeds
    run in one process: the data pipeline is built once and the Keras session is
    cleared before each seed;
  - the CSV is extracted to data/jena/ instead of the working directory, and checkpoints
    go to checkpoints/lstm/<name>/seed<k>/;
  - logging and saving: verbose=2, per-epoch timing, history CSV, metrics JSON and plots
    in results/lstm/<name>/seed<k>/; figures are saved instead of shown (the raw-data
    figure only with --raw-plot, the five example predictions only with --pred-plots);
  - extra evaluation after training, with no effect on training: validation MSE, and MAE
    and RMSE in degrees C (de-normalized with the training-split mean and std of
    T (degC)), for the final model and for the best checkpoint, plus two naive
    baselines on the same validation windows;
  - --smoke (a few batches, 2 epochs) for testing the pipeline only.
`diff -uw baselines/timeseries_weather_forecasting.py experiments/lstm_forecasting.py`
shows every change (-w hides the indentation of the training code under the seed loop).

Usage (from the repo root):
    uv run experiments/lstm_forecasting.py --seeds 1 2 3
    uv run experiments/lstm_forecasting.py --name units64 --units 64 --seeds 1 2 3
"""

"""
## Setup
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras

from runlog import EpochTimer, command_line, environment, write_history, write_json

parser = argparse.ArgumentParser(description="Instrumented Keras LSTM weather forecasting example (Jena)")
parser.add_argument("--name", default="baseline", help="configuration name (results subfolder)")
parser.add_argument("--seeds", type=int, nargs="+", required=True)
parser.add_argument("--split-fraction", type=float, default=0.715)
parser.add_argument("--step", type=int, default=6)
parser.add_argument("--past", type=int, default=720)
parser.add_argument("--future", type=int, default=72)
parser.add_argument("--learning-rate", type=float, default=0.001)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--patience", type=int, default=5)
parser.add_argument("--units", type=int, default=32, help="LSTM hidden size")
parser.add_argument("--lstm-layers", type=int, default=1, help="number of stacked LSTM layers")
parser.add_argument("--dropout", type=float, default=0.0, help="LSTM input dropout")
parser.add_argument("--results-dir", default="results/lstm")
parser.add_argument("--data-dir", default="data/jena")
parser.add_argument("--raw-plot", action="store_true", help="save the raw-feature figure")
parser.add_argument("--pred-plots", action="store_true", help="save the example prediction figures")
parser.add_argument("--smoke", action="store_true", help="a few batches and 2 epochs, for testing only")
args = parser.parse_args()

run_name = args.name + ("-smoke" if args.smoke else "")
results_dir = Path(args.results_dir)

"""
## Climate Data Time-Series

We will be using Jena Climate dataset recorded by the
[Max Planck Institute for Biogeochemistry](https://www.bgc-jena.mpg.de/wetter/).
The dataset consists of 14 features such as temperature, pressure, humidity etc, recorded once per
10 minutes.

**Location**: Weather Station, Max Planck Institute for Biogeochemistry
in Jena, Germany

**Time-frame Considered**: Jan 10, 2009 - December 31, 2016


The table below shows the column names, their value formats, and their description.

Index| Features      |Format             |Description
-----|---------------|-------------------|-----------------------
1    |Date Time      |01.01.2009 00:10:00|Date-time reference
2    |p (mbar)       |996.52             |The pascal SI derived unit of pressure used to quantify internal pressure. Meteorological reports typically state atmospheric pressure in millibars.
3    |T (degC)       |-8.02              |Temperature in Celsius
4    |Tpot (K)       |265.4              |Temperature in Kelvin
5    |Tdew (degC)    |-8.9               |Temperature in Celsius relative to humidity. Dew Point is a measure of the absolute amount of water in the air, the DP is the temperature at which the air cannot hold all the moisture in it and water condenses.
6    |rh (%)         |93.3               |Relative Humidity is a measure of how saturated the air is with water vapor, the %RH determines the amount of water contained within collection objects.
7    |VPmax (mbar)   |3.33               |Saturation vapor pressure
8    |VPact (mbar)   |3.11               |Vapor pressure
9    |VPdef (mbar)   |0.22               |Vapor pressure deficit
10   |sh (g/kg)      |1.94               |Specific humidity
11   |H2OC (mmol/mol)|3.12               |Water vapor concentration
12   |rho (g/m ** 3) |1307.75            |Airtight
13   |wv (m/s)       |1.03               |Wind speed
14   |max. wv (m/s)  |1.75               |Maximum wind speed
15   |wd (deg)       |152.3              |Wind direction in degrees
"""

from zipfile import ZipFile

uri = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
zip_path = keras.utils.get_file(origin=uri, fname="jena_climate_2009_2016.csv.zip")
zip_file = ZipFile(zip_path)
csv_path = Path(args.data_dir) / "jena_climate_2009_2016.csv"
if not csv_path.exists():
    zip_file.extractall(args.data_dir)

df = pd.read_csv(csv_path)

"""
## Raw Data Visualization

To give us a sense of the data we are working with, each feature has been plotted below.
This shows the distinct pattern of each feature over the time period from 2009 to 2016.
It also shows where anomalies are present, which will be addressed during normalization.
"""

titles = [
    "Pressure",
    "Temperature",
    "Temperature in Kelvin",
    "Temperature (dew point)",
    "Relative Humidity",
    "Saturation vapor pressure",
    "Vapor pressure",
    "Vapor pressure deficit",
    "Specific humidity",
    "Water vapor concentration",
    "Airtight",
    "Wind speed",
    "Maximum wind speed",
    "Wind direction in degrees",
]

feature_keys = [
    "p (mbar)",
    "T (degC)",
    "Tpot (K)",
    "Tdew (degC)",
    "rh (%)",
    "VPmax (mbar)",
    "VPact (mbar)",
    "VPdef (mbar)",
    "sh (g/kg)",
    "H2OC (mmol/mol)",
    "rho (g/m**3)",
    "wv (m/s)",
    "max. wv (m/s)",
    "wd (deg)",
]

colors = [
    "blue",
    "orange",
    "green",
    "red",
    "purple",
    "brown",
    "pink",
    "gray",
    "olive",
    "cyan",
]

date_time_key = "Date Time"


def show_raw_visualization(data):
    time_data = data[date_time_key]
    fig, axes = plt.subplots(
        nrows=7, ncols=2, figsize=(15, 20), dpi=80, facecolor="w", edgecolor="k"
    )
    for i in range(len(feature_keys)):
        key = feature_keys[i]
        c = colors[i % (len(colors))]
        t_data = data[key]
        t_data.index = time_data
        t_data.head()
        ax = t_data.plot(
            ax=axes[i // 2, i % 2],
            color=c,
            title="{} - {}".format(titles[i], key),
            rot=25,
        )
        ax.legend([titles[i]])
    plt.tight_layout()
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(results_dir / "jena_raw_features.png")
    plt.close()


if args.raw_plot:
    show_raw_visualization(df)


"""
## Data Preprocessing

Here we are picking ~300,000 data points for training. Observation is recorded every
10 mins, that means 6 times per hour. We will resample one point per hour since no
drastic change is expected within 60 minutes. We do this via the `sampling_rate`
argument in `timeseries_dataset_from_array` utility.

We are tracking data from past 720 timestamps (720/6=120 hours). This data will be
used to predict the temperature after 72 timestamps (72/6=12 hours).

Since every feature has values with
varying ranges, we do normalization to confine feature values to a range of `[0, 1]` before
training a neural network.
We do this by subtracting the mean and dividing by the standard deviation of each feature.

71.5 % of the data will be used to train the model, i.e. 300,693 rows. `split_fraction` can
be changed to alter this percentage.

The model is shown data for first 5 days i.e. 720 observations, that are sampled every
hour. The temperature after 72 (12 hours * 6 observation per hour) observation will be
used as a label.
"""

split_fraction = args.split_fraction
train_split = int(split_fraction * int(df.shape[0]))
step = args.step

past = args.past
future = args.future
learning_rate = args.learning_rate
batch_size = args.batch_size
epochs = args.epochs


def normalize(data, train_split):
    data_mean = data[:train_split].mean(axis=0)
    data_std = data[:train_split].std(axis=0)
    return (data - data_mean) / data_std


"""
We can see from the correlation heatmap, few parameters like Relative Humidity and
Specific Humidity are redundant. Hence we will be using select features, not all.
"""

print(
    "The selected parameters are:",
    ", ".join([titles[i] for i in [0, 1, 5, 7, 8, 10, 11]]),
)
selected_features = [feature_keys[i] for i in [0, 1, 5, 7, 8, 10, 11]]
features = df[selected_features]
features.index = df[date_time_key]
features.head()

# Training-split mean and std of T (degC) (column 1), the same statistics normalize() uses;
# only used to convert errors back to degrees C.
temp_mean = float(features.values[:train_split, 1].mean())
temp_std = float(features.values[:train_split, 1].std())

features = normalize(features.values, train_split)
features = pd.DataFrame(features)
features.head()

train_data = features.loc[0 : train_split - 1]
val_data = features.loc[train_split:]

"""
# Training dataset

The training dataset labels starts from the 792nd observation (720 + 72).
"""

start = past + future
end = start + train_split

x_train = train_data[[i for i in range(7)]].values
y_train = features.iloc[start:end][[1]]

sequence_length = int(past / step)

"""
The `timeseries_dataset_from_array` function takes in a sequence of data-points gathered at
equal intervals, along with time series parameters such as length of the
sequences/windows, spacing between two sequence/windows, etc., to produce batches of
sub-timeseries inputs and targets sampled from the main timeseries.
"""

dataset_train = keras.preprocessing.timeseries_dataset_from_array(
    x_train,
    y_train,
    sequence_length=sequence_length,
    sampling_rate=step,
    batch_size=batch_size,
)

"""
## Validation dataset

The validation dataset must not contain the last 792 rows as we won't have label data for
those records, hence 792 must be subtracted from the end of the data.

The validation label dataset must start from 792 after train_split, hence we must add
past + future (792) to label_start.
"""

x_end = len(val_data) - past - future

label_start = train_split + past + future

x_val = val_data.iloc[:x_end][[i for i in range(7)]].values
y_val = features.iloc[label_start:][[1]]

dataset_val = keras.preprocessing.timeseries_dataset_from_array(
    x_val,
    y_val,
    sequence_length=sequence_length,
    sampling_rate=step,
    batch_size=batch_size,
)

if args.smoke:
    dataset_train, dataset_val = dataset_train.take(10), dataset_val.take(5)
    epochs = 2


for batch in dataset_train.take(1):
    inputs, targets = batch

print("Input shape:", inputs.numpy().shape)
print("Target shape:", targets.numpy().shape)

"""
## Validation targets and naive baselines (evaluation only; not in the original example)

Window i holds rows i, i+step, ..., i+past-step and its label is T at row i+past+future,
so the label is future+step rows (13 h by default) after the last input row.
Persistence predicts the last observed temperature; the 24 h baseline predicts the
temperature 144 rows (24 h) before the label row, which is one of the sampled inputs.

The selected feature wv (m/s) (column 6) has 18 rows of the sentinel value -9999 on
2015-07-13 in the validation period (none in the training period); after normalization
they are about -6500 standard deviations. Errors are therefore also reported on the
"clean" windows whose sampled inputs contain no such value.
"""

y_true, last_obs, day_before, sentinel = [], [], [], []
k_day = past + future - 144
k_day = k_day // step if k_day % step == 0 and 0 <= k_day // step < sequence_length else None
for x, y in dataset_val:
    y_true.append(y.numpy()[:, 0])
    last_obs.append(x.numpy()[:, -1, 1])
    sentinel.append((x.numpy()[:, :, 6] < -100).any(axis=1))
    if k_day is not None:
        day_before.append(x.numpy()[:, k_day, 1])
y_true = np.concatenate(y_true)
last_obs = np.concatenate(last_obs)
sentinel = np.concatenate(sentinel)
print("Validation windows:", len(y_true), "| with a wv sentinel input:", int(sentinel.sum()))


def errors_c(pred_norm):
    """MSE in normalized units, MAE and RMSE in degrees C: over all validation windows,
    and over the clean windows (no wv sentinel among the inputs)."""
    e = np.asarray(pred_norm).reshape(-1) - y_true
    out = {}
    for suffix, sel in (("", slice(None)), ("_clean", ~sentinel)):
        out["mse_norm" + suffix] = float(np.mean(e[sel] ** 2))
        out["mae_c" + suffix] = float(np.mean(np.abs(e[sel])) * temp_std)
        out["rmse_c" + suffix] = float(np.sqrt(np.mean(e[sel] ** 2)) * temp_std)
    out["mae_c_sentinel_windows"] = float(np.mean(np.abs(e[sentinel])) * temp_std) if sentinel.any() else None
    return out


naive = {"persistence_last": errors_c(last_obs)}
if k_day is not None:
    naive["persistence_24h"] = errors_c(np.concatenate(day_before))
print("Naive baselines on the validation windows:", naive)
write_json(results_dir / f"{run_name}-naive-baselines.json", {
    "past": past, "future": future, "step": step, "n_val_windows": int(len(y_true)),
    "n_val_windows_with_sentinel": int(sentinel.sum()),
    "temp_mean_c": temp_mean, "temp_std_c": temp_std, **naive,
})

"""
## Training
"""

for seed in args.seeds:
    out_dir = results_dir / run_name / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path("checkpoints/lstm") / run_name / f"seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)


    inputs = keras.layers.Input(shape=(inputs.shape[1], inputs.shape[2]))
    x = inputs
    for layer in range(args.lstm_layers):
        last_layer = layer == args.lstm_layers - 1
        x = keras.layers.LSTM(args.units, return_sequences=not last_layer, dropout=args.dropout)(x)
    lstm_out = x
    outputs = keras.layers.Dense(1)(lstm_out)

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    model.summary()

    """
    We'll use the `ModelCheckpoint` callback to regularly save checkpoints, and
    the `EarlyStopping` callback to interrupt training when the validation loss
    is not longer improving.
    """

    path_checkpoint = str(ckpt_dir / "model_checkpoint.weights.h5")
    es_callback = keras.callbacks.EarlyStopping(monitor="val_loss", min_delta=0, patience=args.patience)

    modelckpt_callback = keras.callbacks.ModelCheckpoint(
        monitor="val_loss",
        filepath=path_checkpoint,
        verbose=1,
        save_weights_only=True,
        save_best_only=True,
    )

    timer = EpochTimer()
    t0 = time.perf_counter()
    history = model.fit(
        dataset_train,
        epochs=epochs,
        validation_data=dataset_val,
        callbacks=[es_callback, modelckpt_callback, timer],
        verbose=2,
    )
    train_seconds = time.perf_counter() - t0

    """
    We can visualize the loss with the function below. After one point, the loss stops
    decreasing.
    """


    def visualize_loss(history, title):
        loss = history.history["loss"]
        val_loss = history.history["val_loss"]
        epochs = range(len(loss))
        plt.figure()
        plt.plot(epochs, loss, "b", label="Training loss")
        plt.plot(epochs, val_loss, "r", label="Validation loss")
        plt.title(title)
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.savefig(out_dir / "loss.png", dpi=120)
        plt.close()


    visualize_loss(history, f"Training and Validation Loss ({args.name}, seed {seed})")

    """
    ## Prediction

    The trained model above is now able to make predictions for 5 sets of values from
    validation set.
    """


    def show_plot(plot_data, delta, title):
        labels = ["History", "True Future", "Model Prediction"]
        marker = [".-", "rx", "go"]
        time_steps = list(range(-(plot_data[0].shape[0]), 0))
        if delta:
            future = delta
        else:
            future = 0

        plt.title(title)
        for i, val in enumerate(plot_data):
            if i:
                plt.plot(future, plot_data[i], marker[i], markersize=10, label=labels[i])
            else:
                plt.plot(time_steps, plot_data[i].flatten(), marker[i], label=labels[i])
        plt.legend()
        plt.xlim([time_steps[0], (future + 5) * 2])
        plt.xlabel("Time-Step")
        return


    # The original shows five figures; here they are panels of one saved figure.
    if args.pred_plots:
        plt.figure(figsize=(22, 3.6))
        for j, (x, y) in enumerate(dataset_val.take(5)):
            plt.subplot(1, 5, j + 1)
            show_plot(
                [x[0][:, 1].numpy(), y[0].numpy(), model.predict(x)[0]],
                12,
                "Single Step Prediction",
            )
        plt.tight_layout()
        plt.savefig(out_dir / "predictions_official.png", dpi=100)
        plt.close()

    """
    ## Record results (not part of the original example)

    The final (last-epoch) model is the one the original script keeps in memory and uses
    for its prediction plots; the best checkpoint is what ModelCheckpoint saved.
    """

    pred_final = model.predict(dataset_val, verbose=0)
    final = errors_c(pred_final)
    model.save_weights(str(ckpt_dir / "final.weights.h5"))
    model.load_weights(path_checkpoint)
    best_ckpt = errors_c(model.predict(dataset_val, verbose=0))

    hist = write_history(out_dir / "history.csv", history.history, timer.times)
    best = int(hist["val_loss"].idxmin())
    metrics = {
        "model": "lstm",
        "name": args.name,
        "seed": seed,
        "smoke": args.smoke,
        "command": command_line(),
        "config": {k: v for k, v in vars(args).items()
                   if k not in ("seeds", "name", "smoke", "raw_plot", "pred_plots")},
        "sequence_length": sequence_length,
        "n_params": int(model.count_params()),
        "n_val_windows": int(len(y_true)),
        "n_val_windows_with_sentinel": int(sentinel.sum()),
        "epochs_run": int(len(hist)),
        "early_stopped": bool(es_callback.stopped_epoch > 0),
        "final_train_loss": float(hist["loss"].iloc[-1]),
        "final_val_loss": float(hist["val_loss"].iloc[-1]),
        "best_epoch": best + 1,
        "best_val_loss": float(hist["val_loss"][best]),
        "val_final": final,
        "val_best_checkpoint": best_ckpt,
        "naive_baselines": naive,
        "temp_mean_c": temp_mean,
        "temp_std_c": temp_std,
        "train_seconds": train_seconds,
        "mean_epoch_seconds": float(np.mean(timer.times)),
        "median_epoch_seconds": float(np.median(timer.times)),
        "environment": environment(),
    }
    write_json(out_dir / "metrics.json", metrics)

    # First 14 days of validation targets, one window per hour (every 6th), in degrees C.
    n = min(14 * 24 * 6, len(y_true))
    idx = np.arange(0, n, 6)
    times = pd.to_datetime(df[date_time_key].iloc[label_start + idx].values, format="%d.%m.%Y %H:%M:%S")
    pred_c = pred_final.reshape(-1)[idx] * temp_std + temp_mean
    pd.DataFrame({
        "target_time": times,
        "observed_c": y_true[idx] * temp_std + temp_mean,
        "predicted_c": pred_c,
        "persistence_last_c": last_obs[idx] * temp_std + temp_mean,
    }).to_csv(out_dir / "val_predictions_14days.csv", index=False, float_format="%.3f")
    if args.pred_plots:
        fig, ax = plt.subplots(figsize=(12, 3.6))
        ax.plot(times, y_true[idx] * temp_std + temp_mean, "k-", lw=1, label="observed")
        ax.plot(times, pred_c, "g-", lw=1, label="LSTM prediction (final model)")
        ax.plot(times, last_obs[idx] * temp_std + temp_mean, color="gray", ls=":", lw=1,
                label="persistence (last input value)")
        ax.set_ylabel("temperature (degC)")
        ax.set_title(f"First 14 days of the validation period: {args.name}, seed {seed} "
                     f"(MAE over all validation windows {final['mae_c']:.2f} degC)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "predictions_14days.png", dpi=110)
        plt.close(fig)

    print(f"RESULT lstm name={args.name} seed={seed} epochs={len(hist)} "
          f"final_val_mse={metrics['final_val_loss']:.5f} best_val_mse={metrics['best_val_loss']:.5f} "
          f"val_mae_c={final['mae_c']:.3f} train_s={train_seconds:.0f} -> {out_dir}")
