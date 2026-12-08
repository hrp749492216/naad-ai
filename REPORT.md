# Naad AI benchmark on one RTX 5090

Hari Raman Pokhrel · December 8, 2026 · [Reproduction guide](REPRODUCE.md) · [Verified rerun](REPRODUCE.md#verification-on-the-rtx-5090) · [Printable report](PriMock57-RTX-5090-Benchmark.pdf)

**Cohere Transcribe 2 had lower overall word error rate than MedASR on all 57 PriMock57 visits.** It also made fewer errors on glossary terms and medication names across the corpus. This is why Naad AI uses Cohere to transcribe mock consultations.

## Speech recognition

Both models heard the same 8.64 hours of English dialogue. Each visit combined the doctor and patient microphone recordings into one 16 kHz mono waveform. SHA-256 checksums identify the 57 mixtures. The reference transcript follows the order of the human-annotated turns. [Waveform checksums](reference/mixture-sha256.json) · [Input preparation](runner/corpus.py)

| Model | Overall WER | Medical WER | Medication-name WER | Total ASR time | Median per visit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2 | **11.5%** | **9.1%** | **26.6%** | 66.1 s | 1.16 s |
| Google MedASR | 61.8% | 42.9% | 59.4% | **16.2 s** | **0.29 s** |

**Overall WER** counts substitutions, deletions, and insertions divided by 85,305 reference words. Cohere made 9,831 word errors. MedASR made 52,761, including 41,272 deletions. The timing includes preprocessing and inference with each model loaded. MedASR used greedy CTC decoding on retained 16-second windows with up to two seconds of context on either side. Cohere used BF16, English verbatim mode, greedy decoding, and word timestamps. MedASR was developed for medical dictation. This comparison tests its performance on mixed two-speaker conversations with the specified decoder. [Per-visit counts](published/Transcription-by-visit.csv) · [MedASR model card](https://huggingface.co/google/medasr)

**Medical WER** measures sequence errors after retaining terms from a fixed glossary built from the reference vocabulary. Synonyms listed in the glossary map to a canonical term. Each visit and vocabulary scope is aligned separately, then errors are pooled. Cohere made 99 errors across 1,086 medical mentions, versus 466 for MedASR. Cohere did better on 53 visits, tied on three, and did worse on one. For the 244 medication-name mentions, the counts were 65 and 145. A correct term can still appear in the wrong clinical context. These scores do not measure the accuracy of doses, negations, or clinical decisions. [Glossary](reference/medical-vocabulary.tsv) · [Medical scores by visit](published/Medical-terms-by-visit.csv) · [Scoring code](runner/medical_terms_cuda.py)

## From recording to SOAP draft

The **original** Nemotron 3 diarizer estimated anonymous speakers. Naad AI assigned each timestamped word to a speaker using temporal overlap. MedGemma 2 26B, quantized to Q4_K_M, produced 57 drafts from the resulting transcripts. On all 57 visits, strict diarization error rate (DER) was **24.3%**.

| Original RTX 5090 run | Measurement |
| --- | ---: |
| Median sum of transcription, diarization, and drafting times per visit | 3.78 s |
| Median drafting time | 2.30 s |
| First note request, including initialization | 62.2 s |
| Mean ROUGE-L F1 against reference notes | 0.178 |

The stages ran in separate batches. The 3.78-second figure excludes queueing, switching models for each visit, and physician review. The single-file command loads the models for that recording. ROUGE-L measures text overlap. No physician scored the drafts, and clinical role identification was not evaluated. The recordings used separate microphones mixed in software. Performance with a single room microphone remains an open question. [Per-visit measurements](published/Pipeline-by-visit.csv) · [Drafting prompt and model digest](reference/note-settings.json)

## Speaker diarization

In a separate experiment, recording days 1–3 supplied 35 training visits, day 4 supplied 10 validation visits, and day 5 supplied 12 test visits. The model learned from human speaker intervals. Both checkpoints below used the same 0.50 detection threshold. DER includes overlapping speech, applies zero boundary collar, and matches speaker IDs within each recording.

| Nemotron 3 on the 12 test visits | Strict DER | Missed speech | False alarm | Speaker confusion |
| --- | ---: | ---: | ---: | ---: |
| Original | 25.67% | 25.25% | 0.08% | 0.34% |
| Fine-tuned, epoch 4 | **6.19%** | 3.15% | 2.57% | 0.48% |

Fine-tuning reduced strict DER by 19.48 percentage points, primarily by detecting more annotated speech. It also increased false alarms. The original model's 25.67% here describes the day-5 subset. Its 24.3% above describes all 57 visits.

Four epochs took 30.4 seconds of training, or 59.6 seconds from data preparation through test scoring with data and weights already on the workstation. Training used 24-second windows, batch size four, and a learning rate of 0.000002. Recording-day separation can still allow a clinician to appear in multiple splits. The original 57 drafts used the pretrained diarizer. [Training script](finetune/train.py) · [Split by visit](published/training/split.json) · [Test error counts](published/diarization.json) · [Results by test visit](published/training/test-by-visit.csv)

A later 16-epoch replay reached its lowest validation DER at epoch 11 (5.39%) at a fixed 0.60 threshold. Epoch 5 already reached 5.41%. These are validation results on ten visits. The external tests used the four-epoch checkpoint and showed that the benefit varied by dataset. [Epoch-by-epoch results](published/epochs/Epoch-comparison.md) · [External evaluation](external/README.md)

## Sources and licenses

Papadopoulos Korfiatis, A., Moramarco, F., Sarac, R., & Savkov, A. (2022). PriMock57: A dataset of primary care mock consultations. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)* (pp. 588–598). Association for Computational Linguistics. [https://doi.org/10.18653/v1/2022.acl-short.65](https://doi.org/10.18653/v1/2022.acl-short.65)

The authors released PriMock57 under Creative Commons Attribution 4.0 International. Naad AI mixed the audio channels, normalized transcripts, aligned glossary terms, and calculated the reported scores. [Dataset at the benchmark revision](https://github.com/babylonhealth/primock57/tree/cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5) · [Dataset license](https://github.com/babylonhealth/primock57/blob/cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5/LICENSE.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The MIT license covers Naad AI code and its documentation. Each model carries its publisher's terms. [MIT license](LICENSE) · [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) · [Google MedASR](https://huggingface.co/google/medasr) · [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) · [MedGemma 2 model used by Ollama](https://ollama.com/library/medgemma2:26b-q4_K_M)
