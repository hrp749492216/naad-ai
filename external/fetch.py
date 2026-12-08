"""Prepare external diarization inputs from the original publishers."""

import csv
import hashlib
import os
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import hf_hub_download, snapshot_download

root = Path(os.environ["NAAD_EXTERNAL"]).resolve()
root.mkdir(parents=True, exist_ok=True)


def fetch(url, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(target.suffix + ".partial")
    with urlopen(url, timeout=90) as response, pending.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    pending.replace(target)


ref_url = "https://raw.githubusercontent.com/intron-innovation/AfriSpeech-Dialog/066c2bda5bc274131d526ea19832923648a88165/results/diarization/pyannote_diarization_der_0.2130_30.csv"
fetch(ref_url, root / "afri.csv")


def afri(name, dest):
    path = hf_hub_download(
        "intronhealth/afrispeech-dialog",
        name,
        repo_type="dataset",
        local_dir=root / ".afri-release",
        revision="1beaa0501f76d355da0333de332c75968d67bd9f",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)


afri("metadata.csv", root / "metadata.csv")
with (root / "afri.csv").open() as stream:
    visits = [
        Path(r["path"]).name
        for r in csv.DictReader(stream)
        if r["domain"] == "OSCE-Doctor-Patient"
    ]
if len(set(visits)) != 9:
    raise ValueError("Expected nine medical AfriSpeech recordings.")
for name in visits:
    afri("data/" + name, root / "afri-audio" / name)

for clip in ("LDC2022S12", "LDC2022S14"):
    for suffix in (".flac", ".rttm"):
        name = clip + suffix
        fetch(
            "https://catalog.ldc.upenn.edu/desc/addenda/" + name,
            root / "ldc-samples" / name,
        )

archive = root / "Fareez.zip"
fetch("https://ndownloader.figshare.com/files/30598530", archive)
with archive.open("rb") as stream:
    if (
        hashlib.file_digest(stream, "md5").hexdigest()
        != "9c79f2050dbdaf13fb1c2c5d38587d60"
    ):
        raise ValueError("Fareez archive checksum differs from the source release.")
with ZipFile(archive) as z:
    for member in z.namelist():
        parts = Path(member).parts
        if (
            len(parts) != 3
            or parts[0] != "Data"
            or parts[1] not in ("Audio Recordings", "Clean Transcripts")
        ):
            continue
        if Path(member).suffix.lower() in (".txt", ".mp3"):
            z.extract(member, root / "data")

snapshot_download(
    "facebook/wav2vec2-base-960h",
    revision="22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
    local_dir=root / "anchor-model",
    allow_patterns=["*.json", "model.safetensors"],
)
