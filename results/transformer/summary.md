| Run | Seeds | Params | Epochs run | Restored epoch | Train acc | Val acc | Test acc | Test acc, time reversed | Test acc, time steps permuted | Max change of attention weights | s/epoch | Train time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| official script (unseeded) | 1 | 29,258 | 43 | 33 | 0.5069 | 0.5354 | 0.5159 | n/a | n/a | n/a | 11.0 | n/a |
| pool-channels-first | 3 | 93,130 | 107 139 110 | 97 129 100 | 0.9394 ± 0.0083 | 0.8456 ± 0.0202 | 0.8442 ± 0.0054 | 0.8427 ± 0.0076 | 0.5068 ± 0.0164 | 0 | 9.0 | 1092 ± 154 |
| embed32 | 3 | 542,930 | 16 11 12 | 6 1 2 | 0.4935 ± 0.0068 | 0.5206 ± 0.0113 | 0.5159 ± 0.0000 | 0.5159 ± 0.0000 | 0.5159 ± 0.0000 | 0.00845 | 10.7 | 176 ± 28 |
