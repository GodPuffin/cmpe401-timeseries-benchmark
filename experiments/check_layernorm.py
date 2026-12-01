"""Check why the official FordA Transformer cannot learn (runs on CPU in about a minute).

The model-building functions are taken verbatim from baselines/timeseries_classification_transformer.py
(parsed with ast, not copied), and built with the official hyperparameters. The script prints:
  1. LayerNormalization over a feature axis of size 1: output and input gradient;
  2. the official model at initialization on 16 FordA test series: predicted probabilities,
     the pooled feature, the effect of shuffling the time axis, and the gradient norm of
     every weight group for one batch;
  3. the per-series mean of the FordA series (the only input information that survives);
  4. parameter count and pooled-feature shape with data_format="channels_first", the
     pooling the example used before keras-io commit a52a1c5.

    uv run experiments/check_layernorm.py > results/transformer/layernorm_check.txt
"""

import ast
from pathlib import Path

import numpy as np
import keras
import tensorflow as tf
from keras import layers

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "baselines" / "timeseries_classification_transformer.py").read_text()
tree = ast.parse(SRC)
defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("transformer_encoder", "build_model")]
ns = {"keras": keras, "layers": layers, "n_classes": 2}
exec(compile(ast.Module(body=defs, type_ignores=[]), "official", "exec"), ns)
OFFICIAL = dict(head_size=256, num_heads=4, ff_dim=4, num_transformer_blocks=4, mlp_units=[128], mlp_dropout=0.4, dropout=0.25)
print("keras", keras.__version__, "| tensorflow", tf.__version__)
print("functions taken from baselines/:", [d.name for d in defs])

print("\n1. LayerNormalization(epsilon=1e-6) on inputs of shape (2, 5, 1)")
keras.utils.set_random_seed(0)
ln = layers.LayerNormalization(epsilon=1e-6)
x = tf.constant(np.random.randn(2, 5, 1).astype("float32"))
print("   input :", np.round(x.numpy().ravel(), 3))
print("   output:", ln(x).numpy().ravel(), "(beta is initialized to 0)")
ln.beta.assign([0.7])
print("   output with beta = 0.7:", np.round(ln(x).numpy().ravel(), 4))
with tf.GradientTape() as tape:
    tape.watch(x)
    out = tf.reduce_sum(ln(x) * tf.random.normal(x.shape))
print("   d(output)/d(input):", tape.gradient(out, x).numpy().ravel())

def load(fname):
    data_dir = ROOT / "data" / "FordA"
    data_dir.mkdir(parents=True, exist_ok=True)
    path = keras.utils.get_file(fname=fname, origin="https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/" + fname,
                                cache_dir=str(data_dir), cache_subdir=".")
    d = np.loadtxt(path, delimiter="\t")
    return d[:, 1:].reshape(len(d), -1, 1).astype("float32"), (d[:, 0] > 0).astype(int)

x_test, y_test = load("FordA_TEST.tsv")
x_train, y_train = load("FordA_TRAIN.tsv")
xb, yb = x_test[:16], y_test[:16]

print("\n2. Official model at initialization (seed 1), 16 test series")
keras.utils.set_random_seed(1)
model = ns["build_model"](x_test.shape[1:], **OFFICIAL)
print("   total params:", model.count_params())
pool = next(l for l in model.layers if isinstance(l, layers.GlobalAveragePooling1D))
feat = keras.Model(model.input, pool.output)
print("   pooled feature shape:", feat.output.shape, "| values:", np.round(feat.predict(xb, verbose=0).ravel(), 6))
p = model.predict(xb, verbose=0)[:, 1]
perm = np.random.default_rng(0).permutation(x_test.shape[1])
p_perm = model.predict(xb[:, perm], verbose=0)[:, 1]
print("   P(class 1):", np.round(p, 6))
print("   max |P - P(time axis shuffled)|:", float(np.abs(p - p_perm).max()))
with tf.GradientTape() as tape:
    loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(yb, model(xb, training=True)))
grads = tape.gradient(loss, model.trainable_weights)
groups = {}
for w, g in zip(model.trainable_weights, grads):
    layer_type = w.path.split("/")[0].rstrip("_0123456789")
    key = f"{layer_type}/{w.name}"
    groups[key] = groups.get(key, 0.0) + (0.0 if g is None else float(tf.reduce_sum(g ** 2)))
print("   gradient norm per weight group (all blocks together), one batch of 16:")
for k, v in groups.items():
    print(f"     {k:40s} {np.sqrt(v):.3e}")

print("\n3. Per-series mean of the FordA series")
print("   train: max |mean| = %.2e, test: max |mean| = %.2e; mean per-series std = %.4f"
      % (np.abs(x_train.mean(axis=(1, 2))).max(), np.abs(x_test.mean(axis=(1, 2))).max(), x_train.std(axis=1).mean()))
print("   class balance: train", np.bincount(y_train).tolist(), "test", np.bincount(y_test).tolist(),
      "-> majority-class test accuracy %.4f" % (np.bincount(y_test).max() / len(y_test)))

print("\n4. Same model with GlobalAveragePooling1D(data_format='channels_first') (pre-a52a1c5 keras-io)")
src_cf = ast.unparse(defs[1]).replace('data_format="channels_last"', 'data_format="channels_first"').replace(
    "data_format='channels_last'", "data_format='channels_first'")
exec(src_cf, ns)
keras.utils.set_random_seed(1)
m_cf = ns["build_model"](x_test.shape[1:], **OFFICIAL)
pool = next(l for l in m_cf.layers if isinstance(l, layers.GlobalAveragePooling1D))
print("   total params:", m_cf.count_params(), "| pooled feature shape:", keras.Model(m_cf.input, pool.output).output.shape)
