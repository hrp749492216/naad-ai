"""Build isolated complete-note review packets or validate a single Vibe ballot."""
import argparse
import json
import random
import re
from pathlib import Path

from aggregate_audit import ARMS, ERRORS
from run_arms import sha

ALL_ARMS = (*ARMS, "v1_coverage")


def read(path):
    return json.loads(path.read_text())


def build(data, out, prior, destination):
    destination.mkdir(parents=True, exist_ok=True)
    prior_key = read(prior / "key.json")
    manifest = {}
    for case in read(data):
        visit = case["visit"]
        assert sha(case["transcript"]) == case["sha"]
        old = read(prior / "results" / f"{visit}.json")
        facts = old["key_facts"]
        notes = {}
        for arm in ALL_ARMS:
            receipt = read(out / arm / f"{visit}.json")
            assert receipt["visit"] == visit and receipt["arm"] == arm
            assert receipt["input_sha"] == case["sha"] and sha(receipt["note"]) == receipt["note_sha"]
            notes.setdefault(receipt["note"], []).append(arm)
        visit_map = {}
        for reviewer in ("mistral", "glm"):
            folder = destination / reviewer / visit
            folder.mkdir(parents=True, exist_ok=True)
            texts = list(notes)
            random.Random(f"naad-panel-20261208/{reviewer}/{visit}").shuffle(texts)
            packet = {"visit": visit, "transcript": {str(i): s for i, s in enumerate(case["transcript"].split("\n"), 1)},
                      "facts": facts, "notes": {}}
            mapping = {}
            for index, note in enumerate(texts):
                letter = chr(ord("A")+index)
                packet["notes"][letter] = {str(i): s for i, s in enumerate(note.splitlines(), 1) if s.strip()}
                arms = notes[note]
                old_letters = [l for l, aa in prior_key[visit].items() if set(aa).intersection(arms)]
                assert len(old_letters) <= 1
                mapping[letter] = {"arms": arms, "sha": sha(note), "claude_letter": next(iter(old_letters), None)}
            encoded = json.dumps(packet, ensure_ascii=False, indent=1)
            packet_path = folder / "packet.json"
            if packet_path.exists() and packet_path.read_text() != encoded:
                raise ValueError(f"packet changed after preparation: {folder}")
            packet_path.write_text(encoded)
            (folder / "rubric.txt").write_text(Path(__file__).with_name("panel-review.txt").read_text())
            visit_map[reviewer] = mapping
        manifest[visit] = visit_map
    (destination / "key.json").write_text(json.dumps(manifest, indent=1))


def validate(folder):
    packet = read(folder / "packet.json")
    ballot = read(folder / "votes.json")
    return validate_ballot(packet, ballot)


def validate_ballot(packet, ballot):
    assert ballot["visit"] == packet["visit"]
    assert set(ballot["notes"]) == set(packet["notes"]), "missing or extra notes"
    ids = sorted(int(f["id"]) for f in packet["facts"])
    for letter, note in ballot["notes"].items():
        votes = note["C"] + note["D"] + note["M"]
        assert all(type(i) is int for i in votes) and sorted(votes) == ids, f"{letter}: each fact must have exactly one status"
        assert isinstance(note["errors"], list), f"{letter}: need errors array"
        for err in note["errors"]:
            line = packet["notes"][letter].get(str(err["line"]), "")
            assert err["quote"].strip() and err["quote"] in line, f"{letter}, line {err['line']}: quote must exactly match text in that line"
            assert err["category"] in ERRORS and str(err["source"]).strip() and err["reason"].strip()
            citations = re.findall(r"\d+", str(err["source"]))
            assert citations and all(str(int(i)) in packet["transcript"] for i in citations), (
                f"{letter}, line {err['line']}: cite transcript line numbers in range")
    return ballot


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    b = subs.add_parser("build")
    for name in ("data", "out", "prior", "destination"):
        b.add_argument(name, type=Path)
    subs.add_parser("validate").add_argument("folder", type=Path)
    args = p.parse_args()
    if args.action == "build":
        build(args.data, args.out, args.prior, args.destination)
    else:
        validate(args.folder)
