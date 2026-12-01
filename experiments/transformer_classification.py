"""
Title: Timeseries classification with a Transformer model
Author: [Theodoros Ntakouris](https://github.com/ntakouris)
Date created: 2021/06/25
Last modified: 2021/08/05
Description: This notebook demonstrates how to do timeseries classification using a Transformer model.
Accelerator: GPU
"""

"""
## About this copy (CMPE 401 project)

Instrumented, parameterized copy of baselines/timeseries_classification_transformer.py
(Apache License 2.0; see baselines/LICENSE-keras-io). The model, data pipeline and
training procedure are unchanged, and with only --seed given it trains exactly the
official configuration. Differences from the original:
  - CLI parameters for the hyperparameters (defaults = the official values), plus two
    model options whose defaults give the official model: --pooling-data-format and
    --embed-dim (README.md, Task 1, explains why they matter);
  - seeding with keras.utils.set_random_seed (the original is unseeded, so its
    train/validation shuffle and weight initialization differ on every run);
  - the two .tsv files are downloaded once into data/FordA/ instead of read from the URL;
  - logging and saving: verbose=2, per-epoch timing, history CSV, metrics JSON and a
    training-curve plot in results/transformer/<name>/seed<k>/;
  - diagnostics after training, with no effect on training: how far each layer's weights
    moved from their initial values, the spread of the predicted probabilities, and test
    accuracy with the time axis reversed or randomly permuted;
  - --smoke (small subset, 2 epochs) for testing the pipeline only.
`diff -uw baselines/timeseries_classification_transformer.py experiments/transformer_classification.py`
shows every change.

Usage (from the repo root):
    uv run experiments/transformer_classification.py --seed 1
"""

"""
## Introduction

This is the Transformer architecture from
[Attention Is All You Need](https://arxiv.org/abs/1706.03762),
applied to timeseries instead of natural language.

This example requires TensorFlow 2.4 or higher.

## Load the dataset

We are going to use the same dataset and preprocessing as the
[TimeSeries Classification from Scratch](https://keras.io/examples/timeseries/timeseries_classification_from_scratch)
example.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import keras
from keras import layers

from runlog import EpochTimer, command_line, environment, write_history, write_json

parser = argparse.ArgumentParser(description="Instrumented Keras Transformer example (FordA)")
parser.add_argument("--name", default="baseline", help="configuration name (results subfolder)")
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--head-size", type=int, default=256)
parser.add_argument("--num-heads", type=int, default=4)
parser.add_argument("--ff-dim", type=int, default=4)
parser.add_argument("--num-transformer-blocks", type=int, default=4)
parser.add_argument("--mlp-units", type=int, nargs="*", default=[128])
parser.add_argument("--dropout", type=float, default=0.25)
parser.add_argument("--mlp-dropout", type=float, default=0.4)
parser.add_argument("--learning-rate", type=float, default=1e-4)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--epochs", type=int, default=150)
parser.add_argument("--patience", type=int, default=10)
parser.add_argument("--validation-split", type=float, default=0.2)
parser.add_argument("--pooling-data-format", default="channels_last", choices=["channels_last", "channels_first"],
                    help="data_format of GlobalAveragePooling1D (official: channels_last; keras-io used "
                         "channels_first before commit a52a1c5)")
parser.add_argument("--embed-dim", type=int, default=0,
                    help="if > 0, project the 1-channel input to this many channels with a Conv1D(kernel_size=1) "
                         "before the encoder blocks (official: 0, no projection)")
parser.add_argument("--results-dir", default="results/transformer")
parser.add_argument("--data-dir", default="data/FordA")
parser.add_argument("--smoke", action="store_true", help="small subset and 2 epochs, for testing only")
args = parser.parse_args()

out_dir = Path(args.results_dir) / (args.name + ("-smoke" if args.smoke else "")) / f"seed{args.seed}"
out_dir.mkdir(parents=True, exist_ok=True)
keras.utils.set_random_seed(args.seed)


def readucr(filename):
    data = np.loadtxt(filename, delimiter="\t")
    y = data[:, 0]
    x = data[:, 1:]
    return x, y.astype(int)


root_url = "https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/"



def cached(fname):
    """Download once into data/FordA/ (same files as root_url + fname)."""
    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)  # get_file falls back to /tmp/.keras otherwise
    return keras.utils.get_file(fname=fname, origin=root_url + fname, cache_dir=str(data_dir), cache_subdir=".")


x_train, y_train = readucr(cached("FordA_TRAIN.tsv"))
x_test, y_test = readucr(cached("FordA_TEST.tsv"))

x_train = x_train.reshape((x_train.shape[0], x_train.shape[1], 1))
x_test = x_test.reshape((x_test.shape[0], x_test.shape[1], 1))

n_classes = len(np.unique(y_train))

idx = np.random.permutation(len(x_train))
x_train = x_train[idx]
y_train = y_train[idx]

y_train[y_train == -1] = 0
y_test[y_test == -1] = 0

if args.smoke:
    x_train, y_train, x_test, y_test = x_train[:96], y_train[:96], x_test[:64], y_test[:64]
    args.epochs = 2

"""
## Build the model

Our model processes a tensor of shape `(batch size, sequence length, features)`,
where `sequence length` is the number of time steps and `features` is each input
timeseries.

You can replace your classification RNN layers with this one: the
inputs are fully compatible!

We include residual connections, layer normalization, and dropout.
The resulting layer can be stacked multiple times.

The projection layers are implemented through `keras.layers.Conv1D`.
"""

# This implementation applies Layer Normalization before the residual connection
# to improve training stability by producing better-behaved gradients and often
# eliminating the need for learning rate warm-up.


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    # Attention and Normalization
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(inputs, inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    # Feed Forward Part
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(res)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return x + res


"""
The main part of our model is now complete. We can stack multiple of those
`transformer_encoder` blocks and we can also proceed to add the final
Multi-Layer Perceptron classification head. Apart from a stack of `Dense`
layers, we need to reduce the output tensor of the `TransformerEncoder` part of
our model down to a vector of features for each data point in the current
batch. A common way to achieve this is to use a pooling layer. For
this example, a `GlobalAveragePooling1D` layer is sufficient.
"""


def build_model(
    input_shape,
    head_size,
    num_heads,
    ff_dim,
    num_transformer_blocks,
    mlp_units,
    dropout=0,
    mlp_dropout=0,
):
    inputs = keras.Input(shape=input_shape)
    x = inputs
    if args.embed_dim > 0:
        x = layers.Conv1D(filters=args.embed_dim, kernel_size=1, name="input_projection")(x)
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = layers.GlobalAveragePooling1D(data_format=args.pooling_data_format)(x)
    for dim in mlp_units:
        x = layers.Dense(dim, activation="relu")(x)
        x = layers.Dropout(mlp_dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)


"""
## Train and evaluate
"""

input_shape = x_train.shape[1:]

model = build_model(
    input_shape,
    head_size=args.head_size,
    num_heads=args.num_heads,
    ff_dim=args.ff_dim,
    num_transformer_blocks=args.num_transformer_blocks,
    mlp_units=args.mlp_units,
    mlp_dropout=args.mlp_dropout,
    dropout=args.dropout,
)

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
    metrics=["sparse_categorical_accuracy"],
)
model.summary()

initial_weights = {w.path: w.numpy().copy() for w in model.weights}

early_stopping = keras.callbacks.EarlyStopping(patience=args.patience, restore_best_weights=True)
timer = EpochTimer()
callbacks = [early_stopping, timer]

t0 = time.perf_counter()
history = model.fit(
    x_train,
    y_train,
    validation_split=args.validation_split,
    epochs=args.epochs,
    batch_size=args.batch_size,
    callbacks=callbacks,
    verbose=2,
)
train_seconds = time.perf_counter() - t0

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)

"""
## Conclusions

In about 110-120 epochs (25s each on Colab), the model reaches a training
accuracy of ~0.95, validation accuracy of ~84 and a testing
accuracy of ~85, without hyperparameter tuning. And that is for a model
with less than 100k parameters. Of course, parameter count and accuracy could be
improved by a hyperparameter search and a more sophisticated learning rate
schedule, or a different optimizer.

"""

"""
## Record results (not part of the original example)
"""

hist = write_history(out_dir / "history.csv", history.history, timer.times)
best = int(hist["val_loss"].idxmin())  # EarlyStopping restores the first epoch with the lowest val_loss
y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
confusion = [[int(np.sum((y_test == t) & (y_pred == p))) for p in range(n_classes)] for t in range(n_classes)]
n_fit = int(np.floor(len(x_train) * (1.0 - args.validation_split)))  # Keras splits off the last 20% at floor()

# Diagnostics (evaluation only). Largest absolute change of any weight since initialization,
# grouped by layer type and weight name (e.g. MultiHeadAttention/kernel).
weight_change = {}
for layer in model.layers:
    for w in layer.weights:
        key = f"{type(layer).__name__}/{w.name}"
        d = float(np.max(np.abs(w.numpy() - initial_weights[w.path])))
        weight_change[key] = max(weight_change.get(key, 0.0), d)
p_test = model.predict(x_test, verbose=0)[:, 1]
perm = np.random.default_rng(0).permutation(x_test.shape[1])
acc_reversed = float(model.evaluate(x_test[:, ::-1], y_test, verbose=0)[1])
acc_permuted = float(model.evaluate(x_test[:, perm], y_test, verbose=0)[1])
diagnostics = {
    "max_abs_weight_change_since_init": weight_change,
    "test_p_class1_std": float(np.std(p_test)),
    "test_p_class1_min_max": [float(p_test.min()), float(p_test.max())],
    "test_fraction_predicted_class1": float(np.mean(y_pred == 1)),
    "test_majority_class_accuracy": float(max(np.mean(y_test == 0), np.mean(y_test == 1))),
    "test_accuracy_time_reversed": acc_reversed,
    "test_accuracy_time_permuted": acc_permuted,
}
print("Diagnostics:", diagnostics)

metrics = {
    "model": "transformer",
    "name": args.name,
    "seed": args.seed,
    "smoke": args.smoke,
    "command": command_line(),
    "config": {k: v for k, v in vars(args).items() if k not in ("seed", "name", "smoke")},
    "n_params": int(model.count_params()),
    "n_train": n_fit,
    "n_val": int(len(x_train) - n_fit),
    "n_test": int(len(x_test)),
    "epochs_run": int(len(hist)),
    "early_stopped": bool(early_stopping.stopped_epoch > 0),
    "best_epoch": best + 1,
    "best_val_loss": float(hist["val_loss"][best]),
    "best_val_accuracy": float(hist["val_sparse_categorical_accuracy"][best]),
    "train_accuracy_at_best": float(hist["sparse_categorical_accuracy"][best]),
    "test_loss": float(test_loss),
    "test_accuracy": float(test_acc),
    "test_confusion_matrix": confusion,
    "train_seconds": train_seconds,
    "mean_epoch_seconds": float(np.mean(timer.times)),
    "median_epoch_seconds": float(np.median(timer.times)),
    "diagnostics": diagnostics,
    "environment": environment(),
}
write_json(out_dir / "metrics.json", metrics)

import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ep = hist["epoch"]
axes[0].plot(ep, hist["loss"], label="train")
axes[0].plot(ep, hist["val_loss"], label="validation")
axes[0].set_ylabel("cross-entropy loss")
axes[1].plot(ep, hist["sparse_categorical_accuracy"], label="train")
axes[1].plot(ep, hist["val_sparse_categorical_accuracy"], label="validation")
axes[1].set_ylabel("accuracy")
for ax in axes:
    ax.axvline(best + 1, color="gray", ls="--", lw=0.8, label=f"restored epoch {best + 1}")
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
axes[1].legend()
fig.suptitle(f"Transformer / FordA: {args.name}, seed {args.seed} (test accuracy {test_acc:.4f})")
fig.tight_layout()
fig.savefig(out_dir / "curves.png", dpi=120)

print(f"RESULT transformer name={args.name} seed={args.seed} epochs={len(hist)} best_epoch={best + 1} "
      f"test_acc={test_acc:.4f} test_loss={test_loss:.4f} train_s={train_seconds:.0f} -> {out_dir}")
