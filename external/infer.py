"""Run two frozen full-recording diarizers and persist each visit atomically."""

import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

HERE = Path(os.environ["NAAD_EXTERNAL"]).resolve()
BENCH = Path(__file__).resolve().parents[1]
BASE = (
    Path(os.environ.get("NAAD_MODELS", BENCH / "models"))
    / "52a432672732425e4c19765b9fec9b5810e6f4ba"
)
TUNED = Path(os.environ["NAAD_OUTPUT"]) / "finetune/best-checkpoint"
CHECKSUM = {
    "original": "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6",
    "tuned": "463497b126057a5f4f882ed5074b7fd2d62a0dc3866566beb6b87f0c89495852",
}


def decode(path):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype="<f4").copy()


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    os.replace(tmp, path)


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_num_interop_threads(1)
    inputs = {
        k: sorted(p)
        for k, p in [
            ("afrispeech", (HERE / "afri-audio").glob("*.wav")),
            ("ldc-sample", (HERE / "ldc-samples").glob("*.flac")),
            ("fareez", (HERE / "data/Data/Audio Recordings").glob("*.mp3")),
        ]
    }
    assert [len(v) for v in inputs.values()] == [9, 2, 272], {
        k: len(v) for k, v in inputs.items()
    }
    # Secondary operating points were locked on PriMock57 before external testing.
    pairs = [("original", BASE, 0.02), ("tuned", TUNED, 0.60)]
    proc = AutoProcessor.from_pretrained(BASE)
    for name, source, operating_point in pairs:
        with (source / "model.safetensors").open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
            if name == "original" and digest != CHECKSUM["original"]:
                raise ValueError("Unexpected pretrained checkpoint digest")
        print(f"{name} checkpoint: {digest}", flush=True)
        model = (
            AutoModelForAudioFrameClassification.from_pretrained(
                source, dtype=torch.float32, use_kernels=False
            )
            .to("cuda")
            .eval()
        )
        for dataset, paths in inputs.items():
            folder = HERE / "predictions" / dataset / name
            folder.mkdir(exist_ok=True, parents=True)
            pending = paths
            start = time.monotonic()
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(decode, pending[0]) if pending else None
                for i, path in enumerate(pending):
                    wave = future.result()
                    if i + 1 < len(pending):
                        future = pool.submit(decode, pending[i + 1])
                    assert np.isfinite(wave).all()
                    sha = hashlib.sha256(wave.tobytes()).hexdigest()
                    torch.cuda.reset_peak_memory_stats()
                    t = time.monotonic()
                    with torch.inference_mode():
                        inp = proc(wave, sampling_rate=16000, return_tensors="pt").to(
                            "cuda"
                        )
                        logits = model(**inp).logits.cpu()
                    hyp = {
                        str(v): proc.extract_speaker_dict(
                            logits, inp.attention_mask.cpu(), threshold=v
                        )[0]
                        for v in (0.5, operating_point)
                    }
                    write(
                        folder / (path.stem + ".json"),
                        dict(
                            model=name,
                            revision_sha256=digest,
                            dataset=dataset,
                            visit=path.stem,
                            duration=len(wave) / 16000,
                            sha256=sha,
                            seconds=time.monotonic() - t,
                            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                            thresholds=hyp,
                        ),
                    )
                    if i in (0, len(pending) - 1) or (i + 1) % 50 == 0:
                        print(
                            name,
                            dataset,
                            i + 1,
                            len(pending),
                            "in",
                            round(time.monotonic() - start, 1),
                            "s",
                            flush=True,
                        )
                    del inp, logits, hyp
        del model
        torch.cuda.empty_cache()
    print(
        "Complete",
        torch.__version__,
        transformers.__version__,
        torch.cuda.get_device_name(),
        flush=True,
    )


if __name__ == "__main__":
    main()
