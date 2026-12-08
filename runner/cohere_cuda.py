import hashlib
import json
import os
import time
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from corpus import INPUT, MODELS, REFERENCE, IDS, WORK, mixture, store

revision = "48365bd792a8542f8a833ee468c261106a9dc80d"
checkpoint = MODELS / revision
hashes = json.loads((REFERENCE / "mixture-sha256.json").read_text())
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "22")))
torch.set_num_interop_threads(1)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
model = (
    AutoModelForSpeechSeq2Seq.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    )
    .eval()
    .to("cuda")
)

for i, visit in enumerate(IDS, 1):
    path = WORK / f"{visit}.cohere.json"
    if path.exists():
        continue
    x = mixture(visit)
    hashed = hashlib.sha256(x.tobytes()).hexdigest()
    if not INPUT:
        assert hashed == hashes[visit]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        inputs = processor.apply_transcription_request(
            x, language="en", transcript_mode="verbatim"
        ).to("cuda", dtype=model.dtype)
        generated = model.generate(
            **inputs, return_alignment_logits=True, do_sample=False, num_beams=1
        )
        per_chunk = processor.decode(generated.sequences, skip_special_tokens=True)
        groups = inputs["audio_chunk_index"]
        text = processor.decode(
            generated.sequences, skip_special_tokens=True, audio_chunk_index=groups
        )[0]
        alignment = processor.align_word_timestamps(
            per_chunk,
            generated.alignment_logits,
            inputs["attention_mask"],
            language="en",
            audio_chunk_index=groups,
        )[0]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    words = [
        [w["timestamp"][0], w["timestamp"][1], w["text"]] for w in alignment["chunks"]
    ]
    assert words and text.strip()
    assert alignment["text"].split() == text.split()
    seconds = len(x) / 16000
    assert all(0 <= a <= b <= seconds + 0.75 for a, b, _ in words), (
        visit,
        seconds,
        words[-1],
    )
    store(
        path,
        dict(
            model_revision=revision,
            device="cuda",
            dtype="bfloat16",
            audio_sha256=hashed,
            audio_s=seconds,
            inference_s=elapsed,
            text=text,
            result=words,
            segments=len(groups),
            unaligned_words=alignment["unaligned_words"],
            alignment_error=alignment["alignment_error"],
            max_allocated_bytes=torch.cuda.max_memory_allocated(),
            max_reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )
    print(i, visit, len(words), round(elapsed, 2), flush=True)
    del generated, inputs, alignment
