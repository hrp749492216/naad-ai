# Validation-only comparison of Nemotron 3 training duration

The lowest pooled strict diarization error rate (DER) in this 16-epoch run was 5.39% at epoch 11. Epoch 4 in the same run scored 5.87%. The difference was 0.48 percentage points. At the best epoch, DER was lower on 7 of 10 validation visits, unchanged on 0, and higher on 3.

![Validation learning curve](validation-curve.png)

| Epoch | Training loss | Validation loss | Validation DER at 0.60 | Validation DER at 0.50 |
|---:|---:|---:|---:|---:|
| 1 | 0.0701 | 0.0259 | 7.11% | 8.39% |
| 2 | 0.0225 | 0.0206 | 6.10% | 6.58% |
| 3 | 0.0197 | 0.0194 | 5.92% | 6.23% |
| 4 | 0.0185 | 0.0186 | 5.87% | 5.96% |
| 5 | 0.0176 | 0.0167 | 5.41% | 5.51% |
| 6 | 0.0170 | 0.0168 | 5.43% | 5.52% |
| 7 | 0.0163 | 0.0174 | 5.65% | 5.91% |
| 8 | 0.0157 | 0.0177 | 5.74% | 6.01% |
| 9 | 0.0151 | 0.0169 | 5.40% | 5.57% |
| 10 | 0.0144 | 0.0170 | 5.41% | 5.55% |
| 11 | 0.0138 | 0.0172 | 5.39% | 5.59% |
| 12 | 0.0131 | 0.0187 | 5.64% | 5.93% |
| 13 | 0.0125 | 0.0184 | 5.55% | 5.72% |
| 14 | 0.0118 | 0.0189 | 5.65% | 5.79% |
| 15 | 0.0112 | 0.0197 | 5.70% | 5.84% |
| 16 | 0.0106 | 0.0200 | 5.75% | 5.92% |

## How to interpret this run

Epoch 5 reached 5.41% DER, within 0.02 percentage points of the minimum at epoch 11. Epochs 12 through 16 all scored worse than epoch 11. Training loss continued to fall while validation loss rose overall, a pattern consistent with overfitting.

The run used the original 35 training visits and 10 validation visits. The original checkpoint contained weights only, so the run replayed the first four epochs from the same pretrained weights, with the same seed, optimizer and window shuffle. Epoch 4 in the previously reported run scored 5.86% validation DER. The replay differed by 0.014 percentage points at epoch 4. The table compares checkpoints within one continuous optimizer trajectory.

Before the extension, the comparison fixed the maximum at 16 epochs and the primary detection threshold at 0.60. The secondary column shows the model default of 0.50. DER pools reference speaker time over the same complete visits at every epoch and includes overlap using a zero boundary collar. Full-visit validation loss and training-window loss both use permutation-invariant binary cross-entropy, with speaker assignments computed over different durations.

The additional 12 epochs took 71.7 seconds of training in this run. The complete replay and validation took 149.0 seconds. A single seed and ten validation visits limit precision. Day 5 and the external recordings were excluded. External benchmark results already reported apply to the original four-epoch model.

[Per-epoch scores](epoch-scores.csv) · [Per-visit validation scores](validation-by-visit.csv) · [Study protocol](protocol.md)
