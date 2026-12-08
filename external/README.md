# Does fine-tuning transfer beyond PriMock57?

The four-epoch checkpoint improved speaker timing on AfriSpeech's simulated consultations and produced more false alarms on the two public DIHARD III catalog samples. The external study evaluated diarization only. Both checkpoints received the same full recordings, with no training on these datasets.

| Dataset and outcome at threshold 0.50 | Original Nemotron 3 | Four-epoch Nemotron 3 | Coverage |
| --- | ---: | ---: | --- |
| AfriSpeech-Dialog, strict DER ↓ | 35.09% | **30.02%** | 9 released medical conversations |
| DIHARD III catalog samples, strict DER ↓ | **8.34%** | 38.77% | 2 public clips, 169.3 s combined |
| Fareez simulated interviews, speaker assignment at word locations ↑ | **99.66%** | 98.90% | 7,931 locations across 228 interviews with both roles anchored |

**AfriSpeech-Dialog.** The released audio starts later than the recordings behind the authors' results CSV. The scorer aligns each reference to the available audio and excludes nonpositive-duration intervals. It also reports the sensitivity to reversing malformed intervals. On the authors' complete archived reference and predictions, it reproduces the published pyannote DER of 31.46%. On the matching public-audio region, those archived predictions score 31.65%. DER uses zero boundary collar and includes overlap. [Study](https://aclanthology.org/2025.naacl-long.426/) · [Dataset](https://huggingface.co/datasets/intronhealth/afrispeech-dialog) · [Boundary audit](../published/external/boundary-audit.csv)

**DIHARD III.** The LDC hosts two sample clips with timed speaker labels. Their catalog entries do not establish that the clips are clinical interviews. These scores describe only the samples. The fine-tuned model produced 55.07 false-alarm speaker-seconds, compared with 5.97 for the original. [Development catalog](https://catalog.ldc.upenn.edu/LDC2022S12) · [Evaluation catalog](https://catalog.ldc.upenn.edu/LDC2022S14)

**Fareez et al.** Both models processed all 272 recordings (51.90 hours). The original transcripts label doctor and patient turns but lack human timestamps. An independent speech model localized words in a central minute of each recording. Only unique five-word matches contributed locations. The accuracy measure covers these selected points, so it cannot count every missed turn or false alarm across an interview. At the separately locked thresholds of 0.02 for the original model and 0.60 for the fine-tuned one, point accuracy was 97.96% and 99.10%, respectively. [Paper](https://www.nature.com/articles/s41597-022-01423-1) · [Source recordings and transcripts](https://doi.org/10.6084/m9.figshare.16550013.v1)

[Timed summary](../published/external/timed-summary.csv) · [Timed results per recording](../published/external/timed-by-recording.csv) · [Fareez summary](../published/external/fareez-summary.csv) · [Fareez results per recording](../published/external/fareez-by-recording.csv)

## Repeat the external evaluation

Complete the [PriMock57 benchmark and four-epoch training](../REPRODUCE.md) first. Install FFmpeg. From the repository root, use a fresh external working directory:

```bash
./external/run.sh prepare runs/primock57 runs/external
./external/run.sh evaluate runs/primock57 runs/external
```

Preparation fetches the nine AfriSpeech medical recordings, the authors' scoring CSV, the two public LDC samples with annotations, the Fareez archive, and the pinned Wav2Vec2 model for locating words. Evaluation records the actual checkpoint hashes, decodes both diarizers at the shared and historical validation-selected thresholds, and writes scores to `runs/external/results/`. The historical four-epoch checkpoint SHA-256 was `463497b126057a5f4f882ed5074b7fd2d62a0dc3866566beb6b87f0c89495852`. Retraining can produce a different checkpoint.
