"""Resolve direct majorities and export items requiring claim matching or adjudication.

python3 panel_votes.py audit/panel audit results --partial
Omit --partial to require complete reviews and adjudication for all visits.
Private case decisions live under audit/panel/decisions. Each decision contains
a transcript citation, rationale and final label (facts) or claim groups (lines).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from aggregate_audit import ERRORS, PLAN_TYPES, subset
from panel_packets import ALL_ARMS, read, validate
from run_arms import sha as text_sha


def squash(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def claude_line(note_lines, quote):
    target = squash(quote)
    matches = [i for i, line in note_lines.items() if target and target in squash(line)]
    if len(matches) != 1:
        matches = [i for i in matches if target == squash(note_lines[i])]
    assert len(matches) == 1, f"ambiguous old quote: {quote}"
    return int(matches[0])


def majority(labels):
    counts = Counter(labels)
    return next((label for label, n in counts.items() if n >= 2), None)


def explained(decision):
    assert str(decision["source"]).strip() and decision["reason"].strip(), "citation and rationale required"


def case_votes(root, old_root, visit, lookup):
    packets = {r: read(root/r/visit/"packet.json") for r in lookup}
    ballots = {r: validate(root/r/visit) for r in lookup}
    old = read(old_root/"results"/f"{visit}.json")
    choices_path = root/"decisions"/f"{visit}.json"
    choices = read(choices_path) if choices_path.is_file() else {}
    used_choices = set()
    pending = {}; rows = []
    facts = {int(f["id"]): f for f in old["key_facts"]}
    mapping = {r: {info["sha"]: letter for letter, info in letters.items()} for r, letters in lookup.items()}
    for sha, mletter in mapping["mistral"].items():
        info = lookup["mistral"][mletter]
        stem = sha[:16]
        assert sum(other.startswith(stem) for other in mapping["mistral"]) == 1
        note_lines = packets["mistral"]["notes"][mletter]
        votes = defaultdict(dict); flags = defaultdict(list); raters = set()
        for reviewer in lookup:
            l = mapping[reviewer][sha]
            assert packets[reviewer]["notes"][l] == note_lines
            note = ballots[reviewer]["notes"][l]
            raters.add(reviewer)
            for status in ("C","D","M"):
                for i in note[status]:
                    votes[i][reviewer] = status
            for n, err in enumerate(note["errors"], 1):
                flags[int(err["line"])].append(dict(err, id=f"{reviewer}-{n}", rater=reviewer))
        if info["claude_letter"]:
            raters.add("claude")
            note = old["notes"][info["claude_letter"]]
            for i, status in note["facts"].items():
                votes[int(i)]["claude"] = {"correct":"C","distorted":"D","missing":"M"}[status]
            for n, err in enumerate(note["errors"], 1):
                i = claude_line(note_lines, err["quote"])
                flags[i].append(dict(err, line=i, source=err["lines"], id=f"claude-{n}", rater="claude"))
        fc = Counter(); ec = Counter(); vote_counts = Counter()
        for i, ratings in sorted(votes.items()):
            label = majority(ratings.values())
            key = f"{stem}/fact/{i}"
            if label is None:
                if key not in choices:
                    pending[key] = {"fact":facts[i], "letter":mletter, "votes":ratings}
                    continue
                d = choices[key]; explained(d); used_choices.add(key)
                label = d["label"]; assert label in ("C","D","M")
                vote_counts["facts_adjudicated"] += 1
            fc[label] += 1
            if facts[i]["type"] in PLAN_TYPES and label == "C":
                fc["plan_correct"] += 1
        for i, reports in sorted(flags.items()):
            reviewers = {e["rater"] for e in reports}
            if len(raters) == 3 and len(reviewers) == 1:
                continue  # The two complete reviews with no allegation on this line agree.
            key = f"{stem}/line/{i}"
            if key not in choices:
                pending[key] = {"letter":mletter, "line":note_lines[str(i)], "reports":reports,
                                "raters":sorted(raters)}
                continue
            answer = choices[key]; used_choices.add(key)
            report_map = {e["id"]:e for e in reports}
            # One reviewer can explicitly flag two propositions in one quote.
            for report_id, fragments in answer.get("split", {}).items():
                report = report_map.pop(report_id)
                assert len(fragments) > 1 and all(fragments)
                cursor = 0
                for index, fragment in enumerate(fragments, 1):
                    start = report["quote"].index(fragment, cursor)
                    cursor = start + len(fragment)
                    report_map[f"{report_id}/{index}"] = dict(report, quote=fragment)
            ids = []
            for group in answer["groups"]:
                ids.extend(group["ids"])
                members = [report_map[j] for j in group["ids"]]
                assert members
                sources = {x["rater"] for x in members}
                supported = len(raters)-len(sources)
                if supported >= 2:
                    continue
                cats = {r: {x["category"] for x in members if x["rater"] == r} for r in sources}
                cat = majority(next(iter(c)) for c in cats.values() if len(c)==1)
                if len(sources) >= 2 and cat:
                    ec[cat] += 1
                    continue
                explained(group)
                label = group["label"]
                assert label in ((*ERRORS, "supported") if len(sources)<2 else ERRORS)
                vote_counts["claims_adjudicated"] += 1
                if label != "supported":
                    ec[label] += 1
            assert sorted(ids) == sorted(report_map), f"every reported allegation must be accounted for: {key}"
        for arm in info["arms"]:
            rows.append(dict(visit=visit,subset=subset(visit),arm=arm,key_facts=len(facts),
                             correct=fc["C"],distorted=fc["D"],missing=fc["M"],
                             plan_facts=sum(f["type"] in PLAN_TYPES for f in facts.values()),
                             plan_correct=fc["plan_correct"],**{e:ec[e] for e in ERRORS},
                             words=len(" ".join(note_lines.values()).split()),
                             **{k:vote_counts[k] for k in ("facts_adjudicated","claims_adjudicated")}))
    assert set(choices) == used_choices, f"unused decision IDs in {visit}"
    return pending, rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","prior","results"):
        p.add_argument(arg,type=Path)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args(); lookup=read(args.root/"key.json")
    queue=args.root/"adjudication"; queue.mkdir(exist_ok=True)
    rows=[]; complete=reviewed=outstanding=0
    for visit,entry in sorted(lookup.items()):
        if not all((args.root/"receipts"/r/visit/"verified.json").is_file() for r in entry):
            continue
        for reviewer in entry:
            receipt = read(args.root/"receipts"/reviewer/visit/"verified.json")
            for name in ("packet", "votes"):
                content = (args.root/reviewer/visit/f"{name}.json").read_text()
                assert receipt[name + "_sha"] == text_sha(content), f"{reviewer}/{visit}: changed {name}"
        pending, case_rows=case_votes(args.root,args.prior,visit,entry)
        reviewed+=1; outstanding+=len(pending)
        (queue/f"{visit}.json").write_text(json.dumps(pending,indent=1,ensure_ascii=False))
        if not pending:
            assert set(r["arm"] for r in case_rows)==set(ALL_ARMS)
            assert all(r["correct"]+r["distorted"]+r["missing"]==r["key_facts"] for r in case_rows)
            rows.extend(case_rows); complete+=1
    print(f"paired reviewers {reviewed}/{len(lookup)}, fully resolved {complete}, outstanding decision or alignment items {outstanding}")
    if args.partial:
        return
    if complete!=len(lookup):
        raise SystemExit("full output requires all verified ballots and resolutions")
    args.results.mkdir(exist_ok=True)
    dest=args.results/"all57-panel-audit.csv"
    with dest.with_suffix(".tmp").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dest.with_suffix(".tmp").replace(dest)


if __name__=="__main__":
    main()
