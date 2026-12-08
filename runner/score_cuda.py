import csv, json, statistics
from collections import Counter
import jiwer
from corpus import IDS, WORK, reference, read, store
from scoring import tokens


def save_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


from medical_terms_cuda import run

root = WORK.parent
out = root / "results"
totals = {k: Counter() for k in ("cohere", "medasr")}
rows = []
for k in IDS:
    ref = tokens(" ".join(t[3] for t in reference(k)))
    row = {"visit": k, "reference_words": len(ref.split())}
    for name, stage in [("cohere", "cohere"), ("medasr", "asr")]:
        d = read(k, stage)
        text = d["text"] if name == "cohere" else " ".join(x[2] for x in d["result"])
        score = jiwer.process_words(ref, tokens(text))
        data = dict(
            sub=score.substitutions,
            ins=score.insertions,
            dele=score.deletions,
            words=row["reference_words"],
        )
        totals[name].update(data)
        row.update({name + "_" + field: v for field, v in data.items()})
        row.update(
            {
                name + "_wer": score.wer,
                name + "_seconds": d["inference_s"],
                name + "_peak_gib": d["max_allocated_bytes"] / 2**30,
            }
        )
    rows.append(row)
save_rows(out / "Transcription-by-visit.csv", rows)
med, _, _ = run()
summary = {}
for model, stage in [("cohere", "cohere"), ("medasr", "asr")]:
    c = totals[model]
    summary[model] = {
        "overall_wer": (c["sub"] + c["ins"] + c["dele"]) / c["words"],
        **c,
    }
    for label, scope in [
        ("medical", "Medical words"),
        ("medications", "Named medicines"),
    ]:
        grp = med[scope, model]
        summary[model][label + "_wer"] = grp["errors"] / grp["reference_mentions"]
        summary[model][label + "_denominator"] = grp["reference_mentions"]
    summary[model]["inference_s"] = sum(r[model + "_seconds"] for r in rows)
    summary[model]["median_s"] = statistics.median(r[model + "_seconds"] for r in rows)
    summary[model]["peak_allocated_gib"] = max(r[model + "_peak_gib"] for r in rows)
summary["visits"] = len(rows)
summary["cohere_wins"] = sum(r["cohere_wer"] < r["medasr_wer"] for r in rows)
summary["unaligned_words"] = sum(len(read(k, "cohere")["unaligned_words"]) for k in IDS)
store(out / "summary.json", summary)
print(json.dumps(summary, indent=2))
