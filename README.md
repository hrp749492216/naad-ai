# Naad AI

Naad AI turns a recorded English mock consultation into a speaker-labeled transcript and a draft SOAP note (Subjective, Objective, Assessment, Plan). It runs locally on a single GPU. Cohere Transcribe 2 supplies words and timestamps, NVIDIA Nemotron 3 estimates who spoke when, and MedGemma 2 drafts the note for clinician review.

**[Read the PriMock57 benchmark](REPORT.md)** · **[Run Naad AI](REPRODUCE.md)** · **[External diarization results](external/README.md)**

## Why Cohere Transcribe 2?

On the same 57 simulated primary-care visits, Cohere made fewer transcription errors than MedASR on every visit. The medical and medication columns below count errors on terms in the project glossary.

| Model on one RTX 5090 | Overall word error rate | Medical word error rate | Medication-name error rate |
| --- | ---: | ---: | ---: |
| Cohere Transcribe 2 | **11.5%** | **9.1%** | **26.6%** |
| Google MedASR | 61.8% | 42.9% | 59.4% |

The pipeline produced 57 SOAP drafts. Medication names remained a source of errors even with Cohere. Physician review of draft accuracy is an open evaluation question. [Methods, denominators, and limitations](REPORT.md)

## Try it

To verify the published speech error rates with Python alone, clone this repository and run:

```bash
git clone https://github.com/hrp749492216/naad-ai.git
cd naad-ai
python3 scripts/check_scores.py
```

To generate a note on a Linux CUDA workstation, follow the prerequisites in the [setup guide](REPRODUCE.md), then run:

```bash
./scripts/setup.sh scribe
./run.sh scribe visit.wav runs/my-visit
```

Open `runs/my-visit/transcript.txt` and `runs/my-visit/soap.md`. For the paired benchmark, run the full `./scripts/setup.sh` followed by `./run.sh benchmark runs/primock57` to evaluate all 57 visits. The repository also includes the [four-epoch fine-tuning experiment](REPORT.md#speaker-diarization), [16-epoch validation study](published/epochs/Epoch-comparison.md), and [external evaluation](external/README.md).

## Attribution

Hari Raman Pokhrel released the Naad AI code under the [MIT License](LICENSE). The PriMock57 authors released their dataset under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Setup retrieves the original data and model weights from their publishers. Their separate terms and the dataset citation are linked in the [benchmark report](REPORT.md#sources-and-licenses).
