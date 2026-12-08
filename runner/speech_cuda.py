import argparse, time, torch, numpy as np
import os, json, hashlib
from transformers import (
    AutoProcessor,
    AutoModelForCTC,
    AutoModelForAudioFrameClassification,
)
from corpus import INPUT, MODELS, REFERENCE, IDS, DATA, WORK, mixture, store
import soundfile as sf

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "22")))
torch.set_num_interop_threads(1)
args = argparse.ArgumentParser()
args.add_argument("stage", choices=["asr", "diar"])
args.add_argument("--device", default="cuda")
args.add_argument("--limit", type=int, default=57)
args.add_argument("--channel", choices=["doctor", "patient"])
opt = args.parse_args()
is_asr = opt.stage == "asr"
revision = (
    "7383e5e461baa820bdf9060652fe51b333bafba5"
    if is_asr
    else "52a432672732425e4c19765b9fec9b5810e6f4ba"
)
model_dir = MODELS / revision
hashes = json.loads((REFERENCE / "mixture-sha256.json").read_text())
assert torch.cuda.is_available()
proc = AutoProcessor.from_pretrained(str(model_dir))
cls = AutoModelForCTC if is_asr else AutoModelForAudioFrameClassification
model = cls.from_pretrained(str(model_dir), dtype=torch.float32).eval().to(opt.device)


def transcribe(audio):
    # 16 s retained cores, 2 s acoustic context on either side.
    frames = []
    sr = 16000
    cores = list(range(0, len(audio), 16 * sr))
    for b in range(0, len(cores), 6):
        subset = cores[b : b + 6]
        chunks = []
        positions = []
        for core in subset:
            left = max(0, core - 2 * sr)
            right = min(len(audio), core + 18 * sr)
            chunk = audio[left:right]
            if len(chunk) < 3200:
                chunk = np.pad(chunk, (0, 3200 - len(chunk)))
            chunks.append(chunk)
            positions.append((core, left))
        inputs = proc(chunks, sampling_rate=sr, return_tensors="pt", padding=True).to(
            opt.device
        )
        preds = model.generate(**inputs).cpu().numpy()
        for row, (core, left) in zip(preds, positions):
            for j, idx in enumerate(row):
                # Midpoint of the front end's 13 mel-frame receptive field.
                t = left / sr + j * 0.04 + 0.0725
                if core / sr <= t < min((core + 16 * sr) / sr, len(audio) / sr):
                    frames.append((t, int(idx)))
    words = []
    cur = ""
    start = end = 0.0
    prev = -1
    special = set(proc.tokenizer.all_special_ids)
    for t, idx in frames:
        repeat = idx == prev
        prev = idx
        if repeat or idx in special:
            continue
        piece = proc.tokenizer.convert_ids_to_tokens(idx)
        if piece.startswith("▁"):
            if cur:
                words.append([round(start, 3), round(end, 3), cur])
            cur = ""
            start = t
        if not cur:
            start = t
        cur += piece.lstrip("▁")
        end = t + 0.04
    if cur:
        words.append([round(start, 3), round(end, 3), cur])
    return words


def diarize(audio):
    inputs = proc(audio, sampling_rate=16000, return_tensors="pt").to(opt.device)
    logits = model(**inputs).logits
    return proc.extract_speaker_dict(logits.cpu(), inputs.attention_mask.cpu())[0]


for idx, k in enumerate(IDS[: opt.limit], 1):
    component = opt.stage if opt.channel is None else f"{opt.stage}-{opt.channel}"
    target = WORK / f"{k}.{component}.json"
    if target.exists():
        continue
    if opt.channel:
        x, sr = sf.read(DATA / "audio" / f"{k}_{opt.channel}.wav", dtype="float32")
        assert sr == 16000
    else:
        x = mixture(k)
    wave_hash = hashlib.sha256(x.tobytes()).hexdigest()
    if not INPUT and not opt.channel:
        assert wave_hash == hashes[k]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.inference_mode():
        result = transcribe(x) if is_asr else diarize(x)
    torch.cuda.synchronize()
    secs = time.monotonic() - start
    store(
        target,
        {
            "model_revision": model_dir.name,
            "device": opt.device,
            "audio_sha256": wave_hash,
            "max_allocated_bytes": torch.cuda.max_memory_allocated(),
            "max_reserved_bytes": torch.cuda.max_memory_reserved(),
            "audio_s": len(x) / 16000,
            "inference_s": secs,
            "result": result,
        },
    )
    print(
        f"{idx} {k} {opt.stage} {len(x) / 16000:.1f}s audio in {secs:.2f}s; {len(result)} units",
        flush=True,
    )
