"""Shared logging/saving helpers for the instrumented experiment scripts.

Nothing in here changes how a model is built or trained: it only records what happened.
"""

import json
import platform
import sys
import time
from pathlib import Path

import keras


class EpochTimer(keras.callbacks.Callback):
    """Records wall-clock seconds per epoch (training + validation)."""

    def on_train_begin(self, logs=None):
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.perf_counter() - self._t0)


def environment():
    """Software and hardware the run used."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    gpu_names = []
    for g in gpus:
        try:
            gpu_names.append(tf.config.experimental.get_device_details(g).get("device_name", g.name))
        except Exception:  # noqa: BLE001
            gpu_names.append(g.name)
    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "platform": platform.platform(),
        "gpus": gpu_names,
    }


def command_line():
    return " ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:])


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")


def write_history(path, history, epoch_times):
    """history: keras History.history dict. One row per epoch."""
    import pandas as pd

    df = pd.DataFrame(history)
    df.insert(0, "epoch", range(1, len(df) + 1))
    df["epoch_seconds"] = epoch_times[: len(df)]
    df.to_csv(path, index=False)
    return df
