"""Count the origin of every fact-level decision across distinct complete notes."""

import sys
from collections import Counter
from pathlib import Path

from panel_packets import read


def counts(root):
    total = Counter()
    for visit, entry in read(root / "key.json").items():
        ballots = {n: read(root / n / visit / "votes.json") for n in entry}
        decisions = read(root / "decisions" / f"{visit}.json")
        old = read(root.parent / "results" / f"{visit}.json")
        glm = {d["sha"]: letter for letter, d in entry["glm"].items()}
        for letter, info in entry["mistral"].items():

            def by_fact(reviewer, note_letter):
                note = ballots[reviewer]["notes"][note_letter]
                return {i: status for status in "CDM" for i in note[status]}

            a = by_fact("mistral", letter)
            b = by_fact("glm", glm[info["sha"]])
            assert set(a) == set(b)
            for i in a:
                total["distinct note-fact combinations"] += 1
                if a[i] == b[i]:
                    total["Mistral and GLM agreed"] += 1
                    continue
                historic = info["claude_letter"]
                if historic:
                    c = {"correct": "C", "distorted": "D", "missing": "M"}[
                        old["notes"][historic]["facts"][str(i)]
                    ]
                    if c in (a[i], b[i]):
                        total[
                            "Claude supplied the majority on a fresh disagreement"
                        ] += 1
                        continue
                    total["three different ratings on an earlier note"] += 1
                else:
                    total["two fresh ratings differed on a changed note"] += 1
                result = decisions[info["sha"][:16] + "/fact/" + str(i)]
                total["fact judgments adjudicated by Codex"] += 1
                if result["label"] not in (a[i], b[i]):
                    total["adjudication differed from both fresh ratings"] += 1
    assert total["distinct note-fact combinations"] == sum(
        total[k]
        for k in (
            "Mistral and GLM agreed",
            "Claude supplied the majority on a fresh disagreement",
            "fact judgments adjudicated by Codex",
        )
    )
    return total


if __name__ == "__main__":
    for name, value in counts(Path(sys.argv[1])).items():
        print(f"{name}: {value}")
