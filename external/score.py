import os
from collections import Counter
import csv
import json
import warnings
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from refaudit import setup

ROOT = Path(os.environ["NAAD_EXTERNAL"]).resolve()
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
CONDS = {
    "original_default": ("original", "0.5"),
    "tuned_default": ("tuned", "0.5"),
    "original_locked": ("original", "0.02"),
    "tuned_locked": ("tuned", "0.6"),
}


def table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def annotation(rows, offset=0, duration=float("inf"), swap=False, paper=False):
    a = Annotation()
    for s, e, who in rows:
        if swap and e < s:
            s, e = e, s
        s = max(0, s - offset)
        e = min(duration, e - offset)
        if e <= s:
            continue
        if paper:
            a[Segment(s, e)] = who
        else:
            a[Segment(s, e), str(who)] = who
    return a


def read_outputs(dataset, visit):
    outputs = {
        name: json.loads(
            (ROOT / "predictions" / dataset / name / (visit + ".json")).read_text()
        )
        for name in ("original", "tuned")
    }
    a, b = outputs.values()
    assert a["sha256"] == b["sha256"] and a["duration"] == b["duration"]
    return a["duration"], {
        condition: [
            (v["Start"], v["End"], v["Speaker"]) for v in outputs[n]["thresholds"][t]
        ]
        for condition, (n, t) in CONDS.items()
    }


def compare(dataset, visit, condition, ref, hyp, mode="primary", uem=None):
    m = DiarizationErrorRate(collar=0, skip_overlap=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="'uem' was approximated.*")
        c = m(ref, hyp, uem=uem, detailed=True)
    return dict(
        dataset=dataset,
        visit=visit,
        model=condition,
        analysis=mode,
        ref_s=c["total"],
        missed_s=c["missed detection"],
        false_alarm_s=c["false alarm"],
        confusion_s=c["confusion"],
        der=c["diarization error rate"],
    )


def pool(rows):
    out = {}
    for a in rows:
        k = (a["dataset"], a["analysis"], a["model"])
        out.setdefault(k, []).append(a)
    results = []
    for (d, m, k), v in out.items():
        record = dict(
            dataset=d,
            analysis=m,
            model=k,
            n=len(v),
            mean_visit_der=np.mean([x["der"] for x in v]),
        )
        for x in ("ref_s", "missed_s", "false_alarm_s", "confusion_s"):
            record[x] = sum(r[x] for r in v)
        record["der"] = (
            sum(record[x] for x in ("missed_s", "false_alarm_s", "confusion_s"))
            / record["ref_s"]
        )
        results.append(record)
    return results


def diar():
    refs, audits = setup(ROOT)
    table("afrispeech-timing-audit.csv", audits)
    rows = []
    for visit, r in refs.items():
        duration, preds = read_outputs("afrispeech", visit)
        assert abs(duration - r["duration"]) < 0.001
        stored = annotation(r["stored_pred"], r["offset"], duration, paper=True)
        rows.append(
            compare(
                "AfriSpeech",
                visit,
                "archived_pyannote",
                annotation(r["orig"], paper=True),
                annotation(r["stored_pred"], paper=True),
                "paper_complete",
            )
        )
        models = {k: annotation(v, duration=duration) for k, v in preds.items()}
        models["archived_pyannote"] = stored
        for mode, reference, swap in [
            ("primary", r["public"], False),
            ("swapped_negative", r["public"], True),
            ("public_rounded", r["public_rounded"], False),
        ]:
            ref = annotation(reference, duration=duration, swap=swap, paper=True)
            for k, hyp in models.items():
                rows.append(compare("AfriSpeech", visit, k, ref, hyp, mode))
    for p in sorted((ROOT / "ldc-samples").glob("*.rttm")):
        dur, preds = read_outputs("ldc-sample", p.stem)
        all_ref = [l.split() for l in p.read_text().splitlines()]
        ref = annotation(
            [(float(s[3]), float(s[3]) + float(s[4]), s[7]) for s in all_ref],
            duration=dur,
        )
        for k, spans in preds.items():
            rows.append(
                compare(
                    "DIHARD_LDC_samples",
                    p.stem,
                    k,
                    ref,
                    annotation(spans, duration=dur),
                    "public_clip",
                    Timeline([Segment(0, dur)]),
                )
            )
    table("timed-by-recording.csv", rows)
    p = pool(rows)
    table("timed-summary.csv", p)
    assert (
        abs(next(r["der"] for r in p if r["analysis"] == "paper_complete") - 0.3146)
        < 0.00005
    )
    print(
        "Timed scores",
        [
            (r["dataset"], r["model"], round(r["der"], 4))
            for r in p
            if r["analysis"] in ("primary", "public_clip")
        ],
    )


def fareez():
    visits = sorted(p.stem for p in (ROOT / "anchors").glob("*.json"))
    assert len(visits) == 272
    rows = []
    for visit in visits:
        dur, preds = read_outputs("fareez", visit)
        data = json.loads((ROOT / "anchors" / (visit + ".json")).read_text())
        assert data["human_roles"] == ["D", "P"]
        anchors = data["anchors"]
        times = np.array([r[0] for r in anchors])
        target = np.array([int(r[1] == "P") for r in anchors])
        both = len(set(target)) == 2
        for k, hyp in preds.items():
            mask = np.zeros((len(anchors), 8), bool)
            detected = set()
            total_duration = Counter()
            for s, e, sid in hyp:
                detected.add(sid)
                total_duration[sid] += e - s
                mask[np.searchsorted(times, s) : np.searchsorted(times, e), sid] = True
            one = mask.sum(1) == 1
            single = mask & one[:, None]
            counts = np.array([single[target == j].sum(0) for j in (0, 1)])
            ri, hi = linear_sum_assignment(-counts)
            good = int(counts[ri, hi].sum())
            rows.append(
                dict(
                    visit=visit,
                    model=k,
                    duration_s=dur,
                    detected_speakers=len(detected),
                    speakers_active_at_least_1s=sum(
                        v >= 1 for v in total_duration.values()
                    ),
                    observed_candidates=data["observed_word_candidates"],
                    D_points=int((target == 0).sum()),
                    P_points=int((target == 1).sum()),
                    both_roles=int(both),
                    points=len(anchors),
                    correct=good,
                    wrong_single=int(one.sum()) - good,
                    no_speaker=int((mask.sum(1) == 0).sum()),
                    simultaneous=int((mask.sum(1) > 1).sum()),
                )
            )
    table("fareez-by-recording.csv", rows)
    out = []
    for k in CONDS:
        allrows = [r for r in rows if r["model"] == k]
        paired = [r for r in allrows if r["both_roles"]]
        s = {
            f: sum(r[f] for r in paired)
            for f in ("points", "correct", "wrong_single", "no_speaker", "simultaneous")
        }
        assert s["points"] == sum(
            s[f] for f in ("correct", "wrong_single", "no_speaker", "simultaneous")
        )
        out.append(
            dict(
                model=k,
                recordings=len(allrows),
                audio_hours=sum(r["duration_s"] for r in allrows) / 3600,
                exactly_two_speakers=sum(r["detected_speakers"] == 2 for r in allrows),
                exactly_two_at_least_1s=sum(
                    r["speakers_active_at_least_1s"] == 2 for r in allrows
                ),
                both_role_recordings=len(paired),
                all_anchored_words=sum(r["points"] for r in allrows),
                candidates=sum(r["observed_candidates"] for r in allrows),
                **s,
                point_accuracy=s["correct"] / s["points"],
            )
        )
    table("fareez-summary.csv", out)
    print(out)


if __name__ == "__main__":
    diar()
    fareez()
