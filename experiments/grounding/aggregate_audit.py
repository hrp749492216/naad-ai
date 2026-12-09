"""Turn blind audit files into per-visit counts and a summary.

Usage: python3 aggregate_audit.py AUDIT_DIR KEY_JSON OUT_DIR RESULTS_DIR
Writes RESULTS_DIR/all57-audit.csv (one row per visit and arm, counts only) and prints the summary.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ARMS = ("original", "v1", "v2", "selfcheck", "coverage")
ERRORS = ("fabricated", "overstated", "misattributed", "wrong")
PLAN_TYPES = {"medicine", "plan", "recovery", "followup", "warning"}
TUNING = {f"day1_consultation{n:02d}" for n in range(1, 11)}
USED = {f"day1_consultation{n}" for n in range(11, 16)} | {f"day2_consultation{n:02d}" for n in range(1, 8)}


def subset(visit):
    return "tuning10" if visit in TUNING else "used12" if visit in USED else "clean35"


def load(audit_dir, key):
    rows = []
    for visit, letters in sorted(key.items()):
        path = audit_dir / f"{visit}.json"
        if not path.exists():
            continue
        audit = json.loads(path.read_text())
        facts = {str(f["id"]): f for f in audit["key_facts"]}
        for letter, arms in letters.items():
            note = audit["notes"][letter]
            status = note["facts"]
            assert set(status) == set(facts), (visit, letter, "fact ids do not match")
            assert set(status.values()) <= {"correct", "distorted", "missing"}, (visit, letter)
            errors = Counter(e["category"] for e in note["errors"])
            assert set(errors) <= set(ERRORS), (visit, letter, set(errors))
            plan_ids = [i for i, f in facts.items() if f["type"] in PLAN_TYPES]
            for arm in arms:
                rows.append(dict(
                    visit=visit, subset=subset(visit), arm=arm, same_text_as="+".join(a for a in arms if a != arm),
                    key_facts=len(facts), correct=sum(v == "correct" for v in status.values()),
                    distorted=sum(v == "distorted" for v in status.values()),
                    missing=sum(v == "missing" for v in status.values()),
                    plan_facts=len(plan_ids), plan_correct=sum(status[i] == "correct" for i in plan_ids),
                    **{e: errors[e] for e in ERRORS}))
    return rows


def summarize(rows, label):
    print(f"\n{label}: {len({r['visit'] for r in rows})} visits")
    print(f"  {'arm':10s} {'key facts correct':>20s} {'plan facts correct':>20s}  unsupported (fab/over/misattr/wrong)  words")
    for arm in ARMS:
        part = [r for r in rows if r["arm"] == arm]
        if not part:
            continue
        total = lambda k: sum(r[k] for r in part)
        errors = [total(e) for e in ERRORS]
        words = sum(r.get("words", 0) for r in part) / len(part)
        print(f"  {arm:10s} {total('correct'):4d}/{total('key_facts'):4d} = {total('correct') / total('key_facts'):5.1%}"
              f"   {total('plan_correct'):4d}/{total('plan_facts'):4d} = {total('plan_correct') / max(1, total('plan_facts')):5.1%}"
              f"   {sum(errors):3d} ({'/'.join(map(str, errors))})   {words:5.0f}")


def main():
    audit_dir, key_path, out, results = (Path(p) for p in sys.argv[1:5])
    rows = load(audit_dir, json.loads(key_path.read_text()))
    for r in rows:
        r["words"] = json.loads((out / r["arm"] / f"{r['visit']}.json").read_text())["words"]
    results.mkdir(parents=True, exist_ok=True)
    with (results / "all57-audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, "ALL")
    for name in ("clean35", "used12", "tuning10"):
        summarize([r for r in rows if r["subset"] == name], name)


if __name__ == "__main__":
    main()
