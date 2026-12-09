"""Turn blind audit files into per-visit counts and a summary.

Usage: python3 aggregate_audit.py AUDIT_DIR KEY_JSON OUT_DIR RESULTS_DIR
Writes RESULTS_DIR/all57-audit.csv (one row per visit and arm, counts only) and prints the summary.
"""
import csv
import json
import random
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


def interval(values):
    """95% percentile interval of a list of bootstrap values."""
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def paired(rows, label, draws=10000):
    """Each arm against the original note of the same visit. Visits are resampled, not facts,
    because facts inside one visit are not independent."""
    by = {(r["visit"], r["arm"]): r for r in rows}
    visits = sorted({r["visit"] for r in rows})
    rng = random.Random(111)
    samples = [[rng.choice(visits) for _ in visits] for _ in range(draws)]
    print(f"\n{label}: each arm minus original, paired by visit ({len(visits)} visits, 95% bootstrap interval)")
    print(f"  {'arm':10s} {'key facts, points':>26s} {'visits +/=/-':>14s} {'unsupported per note':>28s} {'visits +/=/-':>14s}")
    for arm in ARMS[1:]:
        def rate(sample):
            a, o = [by[v, arm] for v in sample], [by[v, "original"] for v in sample]
            return 100 * (sum(r["correct"] for r in a) - sum(r["correct"] for r in o)) / sum(r["key_facts"] for r in o)

        def errors(sample):
            return sum(sum(by[v, arm][e] - by[v, "original"][e] for e in ERRORS) for v in sample) / len(sample)

        cells = []
        for stat, per_visit in ((rate, lambda v: by[v, arm]["correct"] - by[v, "original"]["correct"]),
                                (errors, lambda v: sum(by[v, arm][e] - by[v, "original"][e] for e in ERRORS))):
            low, high = interval([stat(s) for s in samples])
            signs = [per_visit(v) for v in visits]
            cells.append((f"{stat(visits):+5.2f} ({low:+5.2f} to {high:+5.2f})",
                          f"{sum(s > 0 for s in signs)}/{sum(s == 0 for s in signs)}/{sum(s < 0 for s in signs)}"))
        print(f"  {arm:10s} {cells[0][0]:>26s} {cells[0][1]:>14s} {cells[1][0]:>28s} {cells[1][1]:>14s}")


def squash(text):
    return "".join(c for c in text.lower() if c.isalnum())


def added_lines(audit_dir, key, out):
    """The omission check only appends lines, so two things can be counted exactly:
    how many appended lines a reviewer flagged, and how often a reviewer judged the
    unchanged part of the note differently the second time (a consistency check)."""
    letter_of = lambda visit, arm: next(l for l, arms in key[visit].items() if arm in arms)
    lines = flagged = visits = lost = gained = same_errors = base_errors = 0
    kinds = Counter()
    for visit in sorted(key):
        path = audit_dir / f"{visit}.json"
        if not path.exists() or letter_of(visit, "coverage") == letter_of(visit, "original"):
            continue
        visits += 1
        note = lambda arm: json.loads((out / arm / f"{visit}.json").read_text())["note"].splitlines()
        old = set(note("original"))
        new = [squash(line) for line in note("coverage") if line not in old and line.strip()]
        audit = json.loads(path.read_text())["notes"]
        base, cover = audit[letter_of(visit, "original")], audit[letter_of(visit, "coverage")]
        lines += len(new)
        hit = set()
        for error in cover["errors"]:
            quote = squash(error["quote"])
            where = [i for i, line in enumerate(new) if quote and (quote in line or line in quote)]
            if where:
                hit.update(where)
                kinds[error["category"]] += 1
            else:
                same_errors += 1
        flagged += len(hit)
        base_errors += len(base["errors"])
        lost += sum(base["facts"][i] == "correct" and cover["facts"][i] != "correct" for i in base["facts"])
        gained += sum(base["facts"][i] != "correct" and cover["facts"][i] == "correct" for i in base["facts"])
    print(f"\nOmission check, {visits} visits where it changed the note:")
    print(f"  appended lines {lines}; flagged as unsupported {flagged} ({flagged / max(1, lines):.1%}); "
          f"flags by kind {dict(kinds)}")
    print(f"  key facts that became correct {gained}; key facts marked correct in the original note "
          f"but not in the longer note {lost} (no original line was changed, so these are reviewer inconsistency)")
    print(f"  unsupported statements in the unchanged lines: {base_errors} when read in the original note, "
          f"{same_errors} when read in the longer note")


def main():
    audit_dir, key_path, out, results = (Path(p) for p in sys.argv[1:5])
    key = json.loads(key_path.read_text())
    rows = load(audit_dir, key)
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
    paired(rows, "ALL")
    paired([r for r in rows if r["subset"] == "clean35"], "clean35")
    added_lines(audit_dir, key, out)


if __name__ == "__main__":
    main()
