import json, re, os
from pathlib import Path
from praatio import textgrid
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference"
MODELS = Path(os.getenv("NAAD_MODELS", ROOT / "models")).resolve()
DATA = Path(os.getenv("NAAD_DATASET", ROOT / "dataset")).resolve()
RUN = Path(os.environ["NAAD_OUTPUT"]).resolve()
WORK = RUN / "visits"
WORK.mkdir(exist_ok=True, parents=True)
INPUT = os.environ.get("NAAD_AUDIO")
IDS = (
    ["recording"] if INPUT else sorted(p.stem for p in (DATA / "notes").glob("*.json"))
)
if not INPUT and len(IDS) != 57:
    raise ValueError(f"Expected 57 PriMock57 visits under {DATA}. Run setup first.")


def store(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def read(key, component):
    return json.loads((WORK / f"{key}.{component}.json").read_text())


def reference(key):
    turns = []
    for role in ("doctor", "patient"):
        tg = textgrid.openTextgrid(
            str(DATA / "transcripts" / f"{key}_{role}.TextGrid"),
            includeEmptyIntervals=False,
            reportingMode="silence",
        )
        for start, end, text in tg.getTier(tg.tierNames[0]).entries:
            spoken = re.sub(r"<[^>]*>", "", text).strip()
            if text.strip():
                turns.append((start, end, role, spoken))
    return sorted(turns)


def mixture(key):
    if INPUT:
        from math import gcd
        from scipy.signal import resample_poly

        waveform, rate = sf.read(INPUT, dtype="float32", always_2d=True)
        waveform = waveform.mean(axis=1)
        if not len(waveform) or not np.isfinite(waveform).all():
            raise ValueError("The audio file must contain finite samples.")
        if rate != 16000:
            divisor = gcd(rate, 16000)
            waveform = resample_poly(waveform, 16000 // divisor, rate // divisor)
        return np.ascontiguousarray(waveform, dtype=np.float32)
    tracks = []
    for role in ("doctor", "patient"):
        x, sr = sf.read(DATA / "audio" / f"{key}_{role}.wav", dtype="float32")
        assert sr == 16000 and x.ndim == 1
        tracks.append(x)
    out = np.zeros(max(map(len, tracks)), np.float32)
    for x in tracks:
        out[: len(x)] += x * 0.5
    return out
