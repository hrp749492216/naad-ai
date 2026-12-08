"""Download the speech and diarization model revisions used by the benchmark."""

import sys
from pathlib import Path
from huggingface_hub import snapshot_download

MODELS = {
    "CohereLabs/cohere-transcribe-2.0": "48365bd792a8542f8a833ee468c261106a9dc80d",
    "google/medasr": "7383e5e461baa820bdf9060652fe51b333bafba5",
    "nvidia/Nemotron-3-Diarization": "52a432672732425e4c19765b9fec9b5810e6f4ba",
}

for repo, revision in MODELS.items():
    if repo == "google/medasr" and sys.argv[1:] == ["scribe"]:
        continue
    snapshot_download(
        repo,
        revision=revision,
        local_dir=Path("models") / revision,
        allow_patterns=[
            "*.json",
            "*.model",
            "*.jinja",
            "*.safetensors",
            "alignment_tokenizer/*",
            "README.md",
            "LICENSE*",
        ],
    )
