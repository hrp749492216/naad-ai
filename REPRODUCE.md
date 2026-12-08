# Run Naad AI

## Check the reported numbers without a GPU

From a clone of this repository, run `python3 scripts/check_scores.py`. It uses the Python standard library to pool errors from the published per-visit CSVs. This takes no model or dataset download. To regenerate predictions from audio, use the steps below.

## Set up a GPU workstation

The reference machine ran Linux x86-64, a 32 GB NVIDIA GeForce RTX 5090, driver 620.73.04, Python 3.12.13, PyTorch 2.15.0 (CUDA 13.2), and Ollama 0.40.12. Allow disk space for two Python environments, CUDA libraries, audio, and model weights. The GPU runner uses one visible CUDA device and BF16 for Cohere. It has been tested on the RTX 5090.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), Git with [Git LFS](https://git-lfs.com/), Linux `flock` (util-linux), and [Ollama](https://ollama.com/download/linux). Start the Ollama service locally at `127.0.0.1:11434`. Confirm that `nvidia-smi` and `ollama list` work.
2. For the paired benchmark, sign in to Hugging Face and accept the access conditions for [Google MedASR](https://huggingface.co/google/medasr). Make the approved account available locally using `hf auth login` or the standard `HF_TOKEN` environment variable. The public benchmark scores can be read without an account.
3. Install the pinned environments and download the inputs:

```bash
git clone https://github.com/hrp749492216/naad-ai.git
cd naad-ai
./scripts/setup.sh
```

The three setup steps can also run independently as `./scripts/setup.sh env`, `./scripts/setup.sh data`, and `./scripts/setup.sh models`. The dataset checkout is pinned and verified with Git LFS. Each model loads from a local snapshot. Ollama's model tag is checked against the published digest. A publisher changing a tag can require restoring the corresponding manifest for an exact replay. [Dataset revision](https://github.com/babylonhealth/primock57/tree/cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5) · [Checkpoint revisions](scripts/fetch_models.py) · [Ollama manifest and prompt](reference/note-settings.json)

## Generate one draft

```bash
./run.sh scribe visit.wav runs/my-visit
```

For a scribe-only installation, use `./scripts/setup.sh scribe` in place of the full setup. This downloads Cohere, Nemotron, and the Ollama model without requiring a PriMock57 checkout or access to MedASR.

Use a WAV file containing the consultation. The runner averages channels and resamples to 16 kHz as needed. It writes the anonymous speaker transcript to `transcript.txt`, the draft to `soap.md`, and timed words and speaker segments under `visits/` in the requested output folder. Supply a new folder for each recording. A transcription with no recognized words or a visit that exceeds the drafting context cannot produce a complete draft.

## Repeat the 57-visit benchmark

```bash
./run.sh benchmark runs/primock57
python3 scripts/check_scores.py runs/primock57/results
```

The runner verifies every waveform against its published SHA-256 before inference. It runs MedASR, original Nemotron, and Cohere sequentially, scores both transcripts, and drafts a note per visit using Cohere and original Nemotron. It holds one checkout-level GPU lock. Local results under `runs/primock57/results/` include the overall WER counts, medical-term scores, strict DER, note ROUGE-L, and stage timings. The per-visit transcripts and drafts stay under `runs/primock57/visits/`. Compare your results with the [historical scores](published/summary.json) and [pipeline summary](published/pipeline-summary.json). Hardware load, library builds, and model initialization affect runtime.

## Repeat supervised diarization training

```bash
./run.sh finetune runs/primock57
./run.sh epochs runs/primock57
```

Run these after the benchmark. Training checks the original model's error counts against the just-computed baseline. The four-epoch experiment writes its selected checkpoint, threshold, validation history, and day-5 test counts in `runs/primock57/finetune/`. The optional 16-epoch study starts again from the original weights and uses only training and validation days. It verifies the saved checkpoint against day 4 and writes to `runs/primock57/epochs/`. Seeds and data splits are fixed. Small floating-point differences can affect epoch selection. [Historical test counts](published/diarization.json) · [Validation study](published/epochs/Epoch-comparison.md) · [External evaluation instructions](external/README.md)

## Existing local inputs

Set `NAAD_DATASET` to a prepared PriMock57 checkout and `NAAD_MODELS` to a directory containing the three pinned snapshot directories named by full revision. To reuse compatible environments, point `NAAD_BASE_PYTHON` and `NAAD_COHERE_PYTHON` at their Python executables. The scribe command needs Cohere, Nemotron, and the local Ollama model. The benchmark additionally needs MedASR and PriMock57. Original packages and the Cohere Transformers commit are pinned in [baseline requirements](requirements/baseline.txt) and [Cohere requirements](requirements/cohere.txt).

## Verification on the RTX 5090

The packaged benchmark ran from empty prediction folders on all 57 visits. It reused the pinned recordings, model snapshots, and Python environments from the original experiment. Both models reproduced the historical overall and medical error counts. The original diarizer again scored 24.34% strict DER, and all 57 drafts completed.

A separate installation fetched PriMock57 and the model snapshots from their publishers and installed the pinned Python environments. From a public GitHub clone, the single-file command processed one complete stereo visit. Its words, speaker intervals, and SOAP draft matched the batch output for that visit. Setup verified the Ollama manifest against the locally served model.

Repeating four-epoch training gave 6.20% day-5 DER at threshold 0.50, compared with the historical 6.19%. In the longer replay, epochs 9 and 11 were selected in different runs, each at 5.39% validation DER when rounded. That variation matters when interpreting a difference of a few hundredths of a percentage point.

The public external runner processed all nine AfriSpeech visits, both LDC clips, and all 272 Fareez interviews using the newly trained model. At threshold 0.50, its strict DER was 30.01% on AfriSpeech and 38.78% on the LDC clips. Its Fareez word-point accuracy was 98.90%. Independently rescoring the archived predictions reproduced both original external summary tables. [Machine-readable verification results](published/replay.json)
