"""Verify correspondence of published turns and public audio using release metadata."""

import ast, csv, re
from pathlib import Path


def parse(s):
    time = re.compile(r"^(\d{1,3}):(\d{2}):(\d{2,3})\s*$")
    who = re.compile(r"^\[([^\]]+)\]")
    begin = sp = None
    ans = []
    for line in s.splitlines():
        l = line.strip()
        m = time.match(l)
        if m:
            mm, sec, frac = map(int, m.groups())
            stamp = 60 * mm + sec + frac / 100
            if sp is not None and begin is not None:
                ans.append((begin, stamp, sp))
                sp = None
            begin = stamp
        elif who.match(l):
            sp = who.match(l)[1]
    return ans


def setup(directory):
    meta = {
        Path(r["file_name"]).name: r
        for r in csv.DictReader((directory / "metadata.csv").open())
    }
    data = {}
    stats = []
    for row in csv.DictReader((directory / "afri.csv").open()):
        if row["domain"] != "OSCE-Doctor-Patient":
            continue
        p = Path(row["path"])
        dur = float(meta[p.name]["duration"])
        orig = ast.literal_eval(row["ref_segments"])
        offset = round(float(row["audio_duration"]) - dur, 3)
        assert any(abs(e - offset) < 0.001 for s, e, who in orig)
        kept = [
            (s - offset, e - offset, who) for s, e, who in orig if s >= offset - 1e-6
        ]
        public = parse(meta[p.name]["transcript"])
        assert len(kept) == len(public), (p.name, len(kept), len(public))
        assert [sp for _, _, sp in kept] == [sp for _, _, sp in public]
        diffs = [abs(a - b) for x, y in zip(kept, public) for a, b in zip(x[:2], y[:2])]
        exceptions = [i for i, d in enumerate(diffs) if d > 0.011]
        assert exceptions == ([65] if p.name.endswith("PGBUAHJa.wav") else []), (
            p.name,
            exceptions,
        )
        data[p.stem] = dict(
            orig=orig,
            public=kept,
            offset=offset,
            duration=dur,
            stored_pred=ast.literal_eval(row["pred_segments"]),
            public_rounded=public,
        )
        stats.append(
            dict(
                visit=p.stem,
                csv_duration_s=row["audio_duration"],
                released_duration_s=dur,
                opening_trim_s=offset,
                csv_turns=len(orig),
                retained_turns=len(kept),
                max_timestamp_difference_s=round(max(diffs), 6),
            )
        )
    return data, stats


if __name__ == "__main__":
    print(setup(Path.cwd())[1])
