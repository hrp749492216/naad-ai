"""Time one Cohere/Nemotron/MedGemma draft per visit and record the GPU residency."""

import csv, hashlib, json, statistics, time
import requests
from rouge_score import rouge_scorer
from corpus import INPUT, REFERENCE, RUN, IDS, WORK, DATA, read, store
from scoring import labelled_transcript, row_for_visit
from notes import MODEL, HOST, SYSTEM, OPTIONS, get_note

root = WORK.parent
settings = json.loads((REFERENCE / "note-settings.json").read_text())
assert settings["options"] == OPTIONS and settings["system"] == SYSTEM
response = requests.get(HOST + "/api/tags", timeout=10)
response.raise_for_status()
model = next(
    (m for m in response.json()["models"] if m["name"].casefold() == MODEL.casefold()),
    None,
)
if not model or model["digest"] != settings["digest"]:
    raise RuntimeError(f"Ollama requires {MODEL} with digest {settings['digest']}.")
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
rows = []
for i, k in enumerate(IDS, 1):
    transcript = labelled_transcript(k, "cohere")
    h = hashlib.sha256(transcript.encode()).hexdigest()
    dest = WORK / f"{k}.cohere-note.json"
    if not dest.exists():
        t = time.monotonic()
        r = get_note(transcript)
        secs = time.monotonic() - t
        data = {
            "input_sha256": h,
            "note": r["message"]["content"].strip(),
            "wall_s": secs,
            "model_digest": model["digest"],
            **{
                name: r[name]
                for name in (
                    "load_duration",
                    "done_reason",
                    "prompt_eval_count",
                    "eval_count",
                )
            },
        }
        assert (
            data["note"]
            and data["prompt_eval_count"] < OPTIONS["num_ctx"] - OPTIONS["num_predict"]
        )
        store(dest, data)
        if i == 1:
            store(
                root / "results/ollama-residency.json",
                requests.get(HOST + "/api/ps", timeout=10).json(),
            )
    d = read(k, "cohere-note")
    assert d["input_sha256"] == h and d["model_digest"] == settings["digest"]
    if INPUT:
        (RUN / "transcript.txt").write_text(transcript + "\n")
        (RUN / "soap.md").write_text(d["note"] + "\n")
        print("Saved transcript and draft to", RUN, flush=True)
        continue
    audio = read(k, "cohere")
    diar = read(k, "diar")
    der = row_for_visit(k)["strict_der"]
    note_ref = json.loads((DATA / "notes" / f"{k}.json").read_text())["note"]
    rows.append(
        {
            "visit": k,
            "asr_s": audio["inference_s"],
            "diar_s": diar["inference_s"],
            "note_s": d["wall_s"],
            "pipeline_s": audio["inference_s"] + diar["inference_s"] + d["wall_s"],
            "rouge_l_f1": scorer.score(note_ref, d["note"])["rougeL"].fmeasure,
            "done_reason": d["done_reason"],
            "der_num": der["miss"] + der["fa"] + der["conf"],
            "der_den": der["ref"],
        }
    )
    print(i, k, d["done_reason"], round(d["wall_s"], 2), flush=True)
if INPUT:
    raise SystemExit(0)
with (root / "results/Pipeline-by-visit.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
store(
    root / "results/pipeline-summary.json",
    {
        "visits": len(rows),
        "median_pipeline_s": statistics.median(r["pipeline_s"] for r in rows),
        "median_notes_s": statistics.median(r["note_s"] for r in rows),
        "strict_der": sum(r["der_num"] for r in rows) / sum(r["der_den"] for r in rows),
        "mean_rouge_l_f1": statistics.mean(r["rouge_l_f1"] for r in rows),
        "length_limited": sum(r["done_reason"] != "stop" for r in rows),
        "digest": settings["digest"],
    },
)
