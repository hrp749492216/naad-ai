"""Adapt the pinned Nemotron-3 diarizer to publicly available PriMock57 annotations."""

import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import transformers
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ["NAAD_OUTPUT"]) / "finetune"
RUN.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "runner"))
from corpus import MODELS, DATA, IDS, mixture, reference, store
from scoring import der, row_for_visit

REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
MODEL = MODELS / REVISION
BEST = RUN / "best-checkpoint"
GRID = (0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60)
SEED, WINDOW, BATCH, EPOCHS = 611, 2400, 4, 4
FIELDS = ("ref", "miss", "fa", "conf")
SPLIT = {
    name: [k for k in IDS if int(k[3]) in days]
    for name, days in (("train", (1, 2, 3)), ("validation", (4,)), ("test", (5,)))
}


def pause_audit(key, labels):
    """Flag runs of >=300 ms at least 30 dB below median annotated channel RMS."""
    low = total = 0
    for ch, role in enumerate(("doctor", "patient")):
        x, _ = sf.read(DATA / "audio" / f"{key}_{role}.wav", dtype="float32")
        n = min(len(x) // 160, len(labels))
        rms = np.sqrt(np.mean(x[: n * 160].reshape(n, 160) ** 2, axis=1))
        annotated = labels[:n, ch]
        median = np.median(rms[annotated])
        quiet = annotated & (rms < median * 10 ** (-30 / 20))
        edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
        lengths = edges[1::2] - edges[::2]
        low += int(lengths[lengths >= 30].sum())
        total += int(annotated.sum())
    return low, total


def load_visits(keys, processor, hashes, audit=False):
    cache, meta = {}, {}
    for key in keys:
        wav = mixture(key)
        sha = hashlib.sha256(wav.tobytes()).hexdigest()
        assert sha == hashes[key]
        frames = math.ceil(len(wav) / 160)
        ref = np.zeros((frames, 2), dtype=bool)
        collar = np.ones(frames, dtype=bool)
        turns = reference(key)
        for a, b, role, _ in turns:
            i, j = round(100 * a), round(100 * b)
            ref[i:j, int(role == "patient")] = True
            for edge in (i, j):
                collar[max(0, edge - 25) : min(frames, edge + 25)] = False
        feat = processor(wav, sampling_rate=16000, return_tensors="pt")
        valid = int(feat.attention_mask.sum())
        assert abs(valid - frames) <= 1 and feat.attention_mask[0, :valid].all()
        assert not feat.attention_mask[0, valid:].any()
        cache[key] = (feat.input_features[0], ref, collar, feat.attention_mask[0])
        meta[key] = dict(
            audio_s=len(wav) / 16000,
            turns=len(turns),
            sha256=sha,
            reference_speaker_frames=int(ref.sum()),
            overlap_frames=int(ref.all(1).sum()),
        )
        if audit:
            meta[key]["low_energy_frames"], meta[key]["audited_frames"] = pause_audit(
                key, ref
            )
    return cache, meta


def pit_loss(logits, labels, mask):
    logits = logits.float()
    scores = torch.einsum("bts,btr->bsr", logits.detach(), labels * mask[..., None])
    pair = scores[:, :, 0, None] + scores[:, None, :, 1]
    pair.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    selected = pair.flatten(1).argmax(1)
    speakers = logits.shape[2]
    columns = torch.stack((selected // speakers, selected % speakers), dim=-1)
    target = torch.zeros_like(logits).scatter_(
        2, columns[:, None].expand_as(labels), labels
    )
    losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (losses * mask[..., None]).sum() / (mask.sum() * speakers)


def batch_tensors(cache, group):
    features, labels = [], []
    for key, start, end in group:
        feat, ref, _, _ = cache[key]
        features.append(feat[start:end])
        labels.append(torch.from_numpy(ref[start:end]))
    lengths = torch.tensor([len(x) for x in features], device="cuda")
    features = pad_sequence(features, batch_first=True).to("cuda")
    labels = pad_sequence(labels, batch_first=True).to("cuda", dtype=torch.float32)
    mask = torch.arange(features.shape[1], device="cuda")[None] < lengths[:, None]
    return features, labels, mask


def fraction(counts):
    return sum(counts[k] for k in ("miss", "fa", "conf")) / counts["ref"]


@torch.inference_mode()
def evaluate(model, cache, thresholds, check_stock=False):
    model.eval()
    totals = {
        t: {mode: dict.fromkeys(FIELDS, 0) for mode in ("strict_der", "collar_der")}
        for t in thresholds
    }
    visits = {}
    for key, (feat, ref, collar, original_mask) in cache.items():
        x = feat[None].to("cuda")
        mask = original_mask[None].to("cuda")
        logits = model(input_features=x, attention_mask=mask).logits.cpu()
        probs = logits[0].sigmoid().numpy()
        strict = np.ones(len(ref), dtype=bool)
        visits[key] = {}
        historical = row_for_visit(key) if check_stock else None
        for t in thresholds:
            active = np.zeros((len(ref), probs.shape[-1]), dtype=bool)
            n = min(len(ref), int(original_mask.sum()), len(probs))
            active[:n] = probs[:n] > t
            counts = {
                "strict_der": der(ref, active, strict),
                "collar_der": der(ref, active, collar),
            }
            visits[key][t] = counts
            for mode, count in counts.items():
                if historical is not None and t == 0.50:
                    assert count == historical[mode], (
                        key,
                        mode,
                        historical[mode],
                        count,
                    )
                for field in FIELDS:
                    totals[t][mode][field] += count[field]
    return totals, visits


def select(totals):
    return min(
        totals, key=lambda t: (fraction(totals[t]["strict_der"]), abs(t - 0.5), t)
    )


def model_from(path):
    return AutoModelForAudioFrameClassification.from_pretrained(
        path, dtype=torch.float32, use_kernels=False
    ).to("cuda")


def main():
    start = time.monotonic()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    assert [len(x) for x in SPLIT.values()] == [35, 10, 12]
    assert len(set().union(*SPLIT.values())) == 57
    store(RUN / "split.json", SPLIT)
    processor = AutoProcessor.from_pretrained(MODEL)
    hashes = json.loads((ROOT / "reference/mixture-sha256.json").read_text())
    train, meta = load_visits(SPLIT["train"], processor, hashes, audit=True)
    val, vm = load_visits(SPLIT["validation"], processor, hashes)
    meta.update(vm)
    torch.cuda.reset_peak_memory_stats()
    model = model_from(MODEL)
    velocity = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        base_revision=REVISION,
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
    )
    base_val, _ = evaluate(model, val, GRID, check_stock=True)
    base_t = select(base_val)
    print(
        "Baseline validation",
        base_t,
        fraction(base_val[base_t]["strict_der"]),
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-6, fused=True)
    windows = [
        (k, a, min(a + WINDOW, n))
        for k, (feat, ref, _, mask) in train.items()
        for n in [min(int(mask.sum()), len(ref))]
        for a in range(0, n, WINDOW)
    ]
    steps = math.ceil(len(windows) / BATCH)
    best, best_epoch, best_t = float("inf"), None, None
    history = []
    print(
        "Setup seconds",
        round(time.monotonic() - start, 2),
        "optimizer steps per epoch",
        steps,
        flush=True,
    )
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = windows.copy()
        random.Random(SEED + epoch).shuffle(order)
        epoch_start = time.monotonic()
        loss_sum = frame_count = 0
        for step, pos in enumerate(range(0, len(order), BATCH), 1):
            x, y, mask = batch_tensors(train, order[pos : pos + BATCH])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_features=x, attention_mask=mask).logits
            loss = pit_loss(logits, y, mask)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            if epoch == 1 and step == 1:
                assert float(norm) > 0
                print("First-step gradient norm", float(norm), flush=True)
            optimizer.step()
            frame_n = int(mask.sum())
            frame_count += frame_n
            loss_sum += loss.item() * frame_n
            if step in (10, 75, 150):
                torch.cuda.synchronize()
                print(
                    f"epoch {epoch} step {step}/{steps}, {time.monotonic() - epoch_start:.1f} seconds elapsed",
                    flush=True,
                )
        torch.cuda.synchronize()
        fit_s = time.monotonic() - epoch_start
        val_start = time.monotonic()
        val_counts, _ = evaluate(model, val, GRID)
        threshold = select(val_counts)
        score = fraction(val_counts[threshold]["strict_der"])
        if score < best:
            best, best_epoch, best_t = score, epoch, threshold
            model.save_pretrained(BEST)
            processor.save_pretrained(BEST)
        history.append(
            dict(
                epoch=epoch,
                loss=loss_sum / frame_count,
                fit_s=fit_s,
                validation_and_save_s=time.monotonic() - val_start,
                threshold=threshold,
                strict_der=score,
                grid=val_counts,
            )
        )
        store(RUN / "validation.json", {"stock": base_val, "epochs": history})
        print(
            f"Epoch {epoch}, fit {fit_s:.1f}s, best threshold {threshold}, validation DER {score:.4%}",
            flush=True,
        )
    del model, optimizer, x, logits, loss
    torch.cuda.empty_cache()
    selected = dict(
        stock_threshold=base_t,
        best_epoch=best_epoch,
        tuned_threshold=best_t,
        validation_der=best,
        window_frames=WINDOW,
        steps_per_epoch=steps,
    )
    store(RUN / "selection-before-test.json", selected)
    print("Locked settings; opening test fold", selected, flush=True)
    test, tm = load_visits(SPLIT["test"], processor, hashes)
    meta.update(tm)
    store(RUN / "data-audit.json", meta)
    results, rows = {}, []
    for name, source, threshold in (("stock", MODEL, base_t), ("tuned", BEST, best_t)):
        model = model_from(source)
        totals, individual = evaluate(
            model, test, sorted({0.5, threshold}), check_stock=name == "stock"
        )
        for condition, t in (("default", 0.5), ("calibrated", threshold)):
            results[f"{name}_{condition}"] = dict(threshold=t, **totals[t])
            for k, table in individual.items():
                row = dict(visit=k, model=name, condition=condition, threshold=t)
                for mode, counts in table[t].items():
                    row[mode] = fraction(counts)
                    row.update(
                        {f"{mode}_{field}": value for field, value in counts.items()}
                    )
                rows.append(row)
        del model
    with (RUN / "test-by-visit.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    velocity.update(
        fit_s=sum(r["fit_s"] for r in history),
        wall_s=time.monotonic() - start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
    )
    store(
        RUN / "metrics.json", {"selection": selected, "test": results, "run": velocity}
    )
    print("Completed", velocity, results, flush=True)


if __name__ == "__main__":
    main()
