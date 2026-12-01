# keras-io history of the Transformer classification example

Taken from the GitHub commit list of `examples/timeseries/timeseries_classification_transformer.py` in keras-team/keras-io, and from the raw `.py` and rendered `.md` files at each listed commit, as of the date of the runs.

| Commit (date) | Relevant change | Pooling `data_format` | LayerNorm placement | Epochs |
|---|---|---|---|---|
| `5940c076` (2021-07-07) | first version (tf.keras) | `channels_first` | on the block input, before attention and before the feed-forward part | 200 |
| `a40a7572` (2021-08-12, PR #574) | LayerNorm moved | `channels_first` | after attention and after the feed-forward part, before each residual addition (current) | 200 |
| `f50e7fd4`, `ee7ed540` (2023-11-19) | port to Keras 3; the rendered output still on keras.io comes from this version | `channels_first` | current | 150 |
| `a52a1c5f` (2024-01-16, PR #1733, merged) | pooling switched; rendered output not regenerated | `channels_last` | current | 150 |
| `857530a3` (2024-02-21) | reformatting | `channels_last` | current | 150 |
| `fed4e136` (2025-07-21, PR #2144) | adds a comment about LayerNorm placement; no code change | `channels_last` | current | 150 |

- The current master `.py` is byte-identical to `baselines/timeseries_classification_transformer.py`.
- The rendered `.md` on master has the same output section as at `ee7ed540`. It shows the pooling output as `(None, 500)`, `Total params: 93,130`, and the test evaluation `[0.3543623089790344, 0.843181848526001]`, while its code listing shows `data_format="channels_last"`.
- PR #2006 (opened 2024-12-18, still open and unmerged when checked) proposes reverting to `channels_first`.
- Issue #1813 reports that accuracy does not improve with the current code.
