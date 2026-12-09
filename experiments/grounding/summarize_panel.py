"""Summarize a complete panel count table for all visits and the previous clean35 subset."""
import csv
import random
import sys
from collections import Counter
from pathlib import Path

from aggregate_audit import ERRORS, interval
from panel_packets import ALL_ARMS

MEASURES = ("key facts (points)", "plan facts (points)", "unsupported per visit")
COMPARATORS = ("original", "v1", "coverage")


def delta(sample, pairs):
    x = [pairs[v] for v in sample]
    kept, plan, errors, facts, plans = (sum(col) for col in zip(*x))
    return 100*kept/facts, 100*plan/plans, errors/len(x)


def summarize(rows):
    groups = {arm:{r["visit"]:r for r in rows if r["arm"] == arm} for arm in ALL_ARMS}
    visits = sorted(groups["v1"])
    assert all(set(by) == set(visits) for by in groups.values())
    print("Arm             Correct facts       Correct plan       Unsupported   Mean words")
    for arm, by in groups.items():
        s = Counter()
        for r in by.values():
            s.update({k:int(v) for k,v in r.items() if k not in ("visit","subset","arm")})
        print(f"{arm:15s} {s['correct']:4}/{s['key_facts']:<4} {s['correct']/s['key_facts']:5.1%}"
              f"    {s['plan_correct']:3}/{s['plan_facts']:<3} {s['plan_correct']/s['plan_facts']:5.1%}"
              f"             {sum(s[k] for k in ERRORS):3}       {s['words']/len(by):6.1f}")
    for baseline in COMPARATORS:
        paired={}
        for v in visits:
            a,b=groups["v1_coverage"][v], groups[baseline][v]
            assert a["key_facts"]==b["key_facts"] and a["plan_facts"]==b["plan_facts"]
            paired[v]=(int(a["correct"])-int(b["correct"]),int(a["plan_correct"])-int(b["plan_correct"]),
                       sum(int(a[k])-int(b[k]) for k in ERRORS),int(b["key_facts"]),int(b["plan_facts"]))
        rng=random.Random(111)
        estimates = [delta([rng.choice(visits) for _ in visits],paired) for _ in range(10000)]
        print(f"v1_coverage minus {baseline}, paired visit bootstrap, 95% percentile intervals")
        for label,val,draws in zip(MEASURES,delta(visits,paired),zip(*estimates)):
            lo,hi=interval(draws)
            print(f"  {label:22s} {val:+.2f}  ({lo:+.2f} to {hi:+.2f})")


if __name__=="__main__":
    with Path(sys.argv[1]).open() as f:
        allrows=list(csv.DictReader(f))
    assert len(allrows)==57*len(ALL_ARMS)
    for name,part in (("All 57 visits",allrows),("Previous clean35 subset",[r for r in allrows if r["subset"]=="clean35"])):
        print(name);summarize(part);print()
