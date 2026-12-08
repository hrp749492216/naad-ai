import os

"""Reload the selected model and recheck every day-4 validation error count."""
import hashlib
import json
from train import (
    BEST,
    FIXED,
    MODEL,
    ROOT,
    RUN,
    SPLIT,
    AutoProcessor,
    evaluate,
    load_visits,
    model_from,
    store,
    torch,
)

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
torch.set_num_interop_threads(1)
metrics = json.loads((RUN / "metrics.json").read_text())
hashes = json.loads((ROOT / "reference/mixture-sha256.json").read_text())
cache, _ = load_visits(
    SPLIT["validation"], AutoProcessor.from_pretrained(MODEL), hashes
)
out, visits = evaluate(model_from(BEST), cache, (FIXED,))
saved = json.loads(
    (RUN / f"validation-epoch-{metrics['best_epoch']:02d}.json").read_text()
)
assert all(saved[k][str(FIXED)] == visits[k][FIXED] for k in visits)
with (BEST / "model.safetensors").open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
store(
    RUN / "verified.json",
    dict(
        checkpoint_sha256=sha,
        matched_validation_visits=len(visits),
        best_epoch=metrics["best_epoch"],
    ),
)
print("Verified", metrics["best_epoch"], sha)
