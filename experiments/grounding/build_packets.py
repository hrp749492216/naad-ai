"""Build blind audit packets: numbered transcript plus each distinct note under a shuffled letter.

Usage: python3 build_packets.py VISITS_JSON OUT_DIR PACKET_DIR KEY_JSON
Arms with identical text for a visit share one letter. The key file maps letters to arms.
"""
import json
import random
import sys
from pathlib import Path

ARMS = ("original", "v1", "v2", "selfcheck", "coverage")


def main():
    visits, out, packets, key_path = (Path(p) for p in sys.argv[1:5])
    packets.mkdir(parents=True, exist_ok=True)
    key = {}
    for case in json.loads(visits.read_text()):
        visit = case["visit"]
        notes = {arm: json.loads((out / arm / f"{visit}.json").read_text())["note"].strip() for arm in ARMS}
        distinct = {}
        for arm, text in notes.items():
            distinct.setdefault(text, []).append(arm)
        texts = list(distinct)
        random.Random("audit57-" + visit).shuffle(texts)
        letters = "ABCDE"[:len(texts)]
        key[visit] = {letter: distinct[text] for letter, text in zip(letters, texts)}
        parts = ["TRANSCRIPT (line numbers added for citation)"]
        parts += [f"{n}: {line}" for n, line in enumerate(case["transcript"].split("\n"), 1)]
        parts += [f"\n===== NOTE {letter} =====\n{text}" for letter, text in zip(letters, texts)]
        (packets / f"{visit}.txt").write_text("\n".join(parts))
    key_path.write_text(json.dumps(key, indent=1))
    sizes = [len(v) for v in key.values()]
    print(len(key), "packets;", "distinct notes per visit:", {n: sizes.count(n) for n in sorted(set(sizes))})


if __name__ == "__main__":
    main()
