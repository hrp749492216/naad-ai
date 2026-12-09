"""Run the two fresh Vibe reviewers on prepared packets, with at most three concurrent sessions."""
import argparse
import concurrent.futures
import json
import shlex
import subprocess
import sys
from pathlib import Path

from panel_packets import read, validate
from run_arms import sha

HERE = Path(__file__).resolve().parent
MODELS = {"mistral": ("mistral-large-4-0", "high"), "glm": ("zai-glm-5-3", "max")}
BRIEF = """GOAL: Cast an independent evidence-based vote on each fact and unsupported claim in every complete note for this simulated visit.
READ: Read rubric.txt and the complete packet.json in this directory. Read in chunks if needed to see the whole transcript and all notes.
SCOPE: Use only these files as evidence; write only votes.json here. Do not read parent or sibling directories, browse, delegate, or consult other reviews.
DONE WHEN: votes.json is valid JSON following rubric.txt, includes all note letters and every fact ID exactly once in each note, and all error quotes are verbatim substrings of the specified note line.
EVIDENCE: Cite numbered transcript lines and explain every flagged error. Read the three output arrays carefully to avoid duplicate or missing IDs.
"""


def review(root, name, visit, wrapper):
    folder = root / name / visit
    receipt = root / "receipts" / name / visit
    receipt.mkdir(parents=True, exist_ok=True)
    mark = receipt / "verified.json"
    if mark.exists():
        validate(folder)
        captured = read(mark)
        for stem in ("packet", "votes"):
            stamp = sha((folder / f"{stem}.json").read_text())
            assert captured.get(stem + "_sha", stamp) == stamp, f"changed {stem}: {folder}"
            captured[stem + "_sha"] = stamp
        mark.write_text(json.dumps(captured, indent=1))
        return
    check = shlex.join([sys.executable, str(HERE / "panel_packets.py"), "validate", "."])
    cmd = [sys.executable, str(wrapper), "-m", name, "-C", str(folder), "--mode", "edit",
           "--check", check, "--receipts", str(receipt), BRIEF]
    with (receipt / "runner.log").open("w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name}/{visit}: wrapper exit {result.returncode}; see {receipt}/runner.log")
    accept_vibe(root, name, visit)


def accept_vibe(root, name, visit):
    """Accept a completed wrapper session without sending another model request."""
    folder = root / name / visit
    receipt = root / "receipts" / name / visit
    mark = receipt / "verified.json"
    assert "PASS after" in (receipt / "runner.log").read_text(), "Vibe wrapper has no successful check"
    validate(folder)
    exports = sorted(receipt.glob("r*.export/export.json"))
    assert exports, f"{name}/{visit}: missing Vibe export"
    sessions = []
    for path in exports:
        e = read(path)
        c = e["config"]
        tag = c["active_model"]
        aliases = c.get("catalog_model_aliases", {})
        resolved = next((k for k, v in aliases.items() if tag in v), tag)
        model = c["models"].get(resolved) or c["models"][tag]
        assert (resolved, model["thinking"]) == MODELS[name], (tag, resolved, model["thinking"])
        sessions.append({k: e.get(k) for k in ("session_id", "vibe_version", "outcome", "usage", "cost_usd")})
    mark.write_text(json.dumps({"transport": "Vibe", "model": resolved, "thinking": model["thinking"], "sessions": sessions,
                                "packet_sha": sha((folder/"packet.json").read_text()),
                                "votes_sha": sha((folder/"votes.json").read_text())}, indent=1))
    print(f"verified {name} {visit}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--wrapper", type=Path, default=Path.home()/".codex/skills/vibe-delegate/scripts/vibe_run.py")
    p.add_argument("--visits", nargs="+")
    args = p.parse_args()
    root = args.root.resolve()
    visits = sorted(args.visits or read(root/"key.json"))
    jobs = iter((name, visit) for visit in visits for name in MODELS)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        def submit(pair):
            name, visit = pair
            return pool.submit(review, root, name, visit, args.wrapper)
        active = {submit(pair) for pair in [next(jobs, None) for _ in range(3)] if pair}
        while active:
            done, active = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                future.result()
            for _ in done:
                pair = next(jobs, None)
                if pair:
                    active.add(submit(pair))


if __name__ == "__main__":
    main()
