"""Generate SOAP drafts for each experiment arm on a local Ollama server.

Usage: python3 run_arms.py VISITS_JSON OUT_DIR [--arms a,b,...] [--visits v1,v2,...]

VISITS_JSON is a list of {"visit", "sha", "transcript", "note"} records, where
"note" is the historical draft from the original prompt. It is not in this
repository: build the transcripts with the Naad AI pipeline (see REPRODUCE.md).

First-pass arms (one request each)
  original    original system prompt (reference/note-settings.json)
  v1          prompts/v1-grounded.txt
  v2          prompts/v2-final.txt

Second-pass arms (all start from the original draft)
  selfcheck   prompts/selfcheck-revise.txt: audit and rewrite the draft

Omission check (four requests, then a merge without the model)
  items       prompts/extract-items.txt: facts by category from the transcript
  plan_items  prompts/extract-plan.txt: everything the clinician said in the
              closing explanation and plan
  gaps        prompts/gap-check.txt: checklist facts the draft leaves out.
              The checklist is the medicine, regular medicine and allergy
              lines of "items" plus every line of "plan_items".
  additions   prompts/add-missing.txt: the missing facts, checked against the
              transcript, as "SECTION: sentence" lines
  coverage    the original draft with each addition appended to its section.
              Existing lines are never changed. No gaps means no change.
  v1_gaps, v1_additions, v1_coverage
              Same three steps starting from the saved v1 draft. Reuse items
              and plan_items, which depend only on the transcript. Request
              these arms explicitly with --arms.

Every request uses the model digest and decoding options in
reference/note-settings.json. Finished outputs are reused, never overwritten.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"
BASE = "http://127.0.0.1:11434"
ARMS = ("original", "v1", "v2", "selfcheck", "items", "plan_items", "gaps", "additions", "coverage")
V1_OMISSION_ARMS = ("v1_gaps", "v1_additions", "v1_coverage")
SECTIONS = ("subjective", "objective", "assessment", "plan")
HEADING = re.compile(r"^[\W_]*(subjective|objective|assessment|plan)[\W_]*$", re.I)
ADDITION = re.compile(r"^[\W_]*(subjective|objective|assessment|plan)[\W_]*:\s*(.+)$", re.I)
CHECKLIST_CATEGORIES = ("[medicine]", "[regular medicine]", "[allergy]")
MAX_ADDITION_WORDS = 40


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prompt(name):
    return (PROMPTS / name).read_text().strip()


def load_settings():
    for path in (HERE / "note-settings.json", HERE.parent.parent / "reference" / "note-settings.json"):
        if path.exists():
            return json.loads(path.read_text())
    raise SystemExit("note-settings.json not found")


def saved(out, arm, visit):
    return json.loads((out / arm / f"{visit}.json").read_text())["note"]


def checklist(out, visit):
    general = [line for line in saved(out, "items", visit).splitlines()
               if line.strip().lower().startswith(CHECKLIST_CATEGORIES)]
    plan = [line for line in saved(out, "plan_items", visit).splitlines() if line.strip()]
    return "\n".join(general + plan)


NOT_IN_DRAFT = re.compile(r"\|\s*draft says:\s*\W*(none|nothing|not mentioned|not stated|n/a|missing)?\W*$", re.I)


def missing_lines(gaps):
    """Facts the gap check reports as absent from the draft.

    The model sometimes writes an absent fact as "DIFFERENT: fact | draft says: (Not mentioned)".
    Those count as missing. A DIFFERENT line that quotes the draft is a proposed correction and is
    not used: this check only adds, it never rewrites.
    """
    found = []
    for line in gaps.splitlines():
        line = line.lstrip("-* ").strip()
        upper = line.upper()
        if upper.startswith("MISSING"):
            found.append(line)
        elif upper.startswith("DIFFERENT") and NOT_IN_DRAFT.search(line):
            fact = NOT_IN_DRAFT.sub("", line.split(":", 1)[1]).strip()
            found.append("MISSING: " + fact)
    return found


def merge(draft, additions):
    """Append each "SECTION: sentence" addition to the end of its section."""
    lines = draft.split("\n")
    extra = {name: [] for name in SECTIONS}
    current = None
    for line in additions.splitlines():
        line = line.strip()
        heading, inline = HEADING.match(line.rstrip(":")), ADDITION.match(line)
        if heading:  # the model sometimes writes the section name on its own line
            current = heading.group(1).lower()
            continue
        if inline:
            current, sentence = inline.group(1).lower(), inline.group(2).strip()
        else:
            sentence = line.lstrip("-* ").strip()
        # Skip empty markers, repeats, and long passages (a rewritten note instead of single facts).
        if (current and sentence and sentence.upper().strip(". ") != "NONE" and sentence not in draft
                and len(sentence.split()) <= MAX_ADDITION_WORDS and sentence not in extra[current]):
            extra[current].append(sentence)
    starts = {HEADING.match(line).group(1).lower(): i for i, line in enumerate(lines) if HEADING.match(line)}
    if set(starts) != set(SECTIONS) or not any(extra.values()):
        return draft
    for name in reversed(SECTIONS):  # bottom up so earlier indexes stay valid
        if not extra[name]:
            continue
        later = [i for i in starts.values() if i > starts[name]]
        end = min(later) if later else len(lines)
        while end > starts[name] + 1 and not lines[end - 1].strip():
            end -= 1
        lines[end:end] = ["- " + sentence for sentence in extra[name]]
    return "\n".join(lines)


def request_for(arm, case, settings, out):
    """Return (system prompt, user message), or (None, note) when no request is needed."""
    visit = case["visit"]
    transcript = "Transcript of the visit:\n" + case["transcript"]
    first_pass = {"original": settings["system"], "v1": prompt("v1-grounded.txt"), "v2": prompt("v2-final.txt"),
                  "items": prompt("extract-items.txt"), "plan_items": prompt("extract-plan.txt")}
    if arm in first_pass:
        return first_pass[arm], transcript
    prefix = "v1_" if arm in V1_OMISSION_ARMS else ""
    step = arm[len(prefix):]
    draft = saved(out, "v1" if prefix else "original", visit)
    if step == "selfcheck":
        return prompt("selfcheck-revise.txt"), transcript + "\n\nDraft to verify:\n" + draft
    if step == "gaps":
        return prompt("gap-check.txt"), (
            "Draft note:\n" + draft + "\n\nChecklist from the transcript:\n" + checklist(out, visit))
    if step == "additions":
        missing = missing_lines(saved(out, prefix + "gaps", visit))
        if not missing:
            return None, "NONE"
        return prompt("add-missing.txt"), (
            transcript + "\n\nDraft note:\n" + draft + "\n\nFacts the review found missing:\n" + "\n".join(missing))
    if step == "coverage":
        return None, merge(draft, saved(out, prefix + "additions", visit))
    raise ValueError(arm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("visits_json")
    parser.add_argument("out_dir")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--visits", default="")
    args = parser.parse_args()
    settings = load_settings()
    out = Path(args.out_dir)
    cases = json.loads(Path(args.visits_json).read_text())
    wanted = set(filter(None, args.visits.split(",")))
    if wanted:
        cases = [c for c in cases if c["visit"] in wanted]
    available = ARMS + V1_OMISSION_ARMS
    requested = set(args.arms.split(","))
    if requested.difference(available):
        parser.error("unknown arms: " + ", ".join(sorted(requested.difference(available))))
    arms = [a for a in available if a in requested]
    models = requests.get(BASE + "/api/tags", timeout=10).json()["models"]
    assert any(m["name"] == settings["model"] and m["digest"] == settings["digest"]
               for m in models), "requested model tag does not match the pinned digest"
    limit = settings["options"]["num_ctx"] - settings["options"]["num_predict"]
    for arm in arms:
        for case in cases:
            assert sha(case["transcript"]) == case["sha"], case["visit"]
            path = out / arm / f"{case['visit']}.json"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            system, message = request_for(arm, case, settings, out)
            record = dict(visit=case["visit"], arm=arm, input_sha=case["sha"], digest=settings["digest"])
            if system is None:  # no model request: nothing to add, or the merge step
                record.update(system_sha=None, request_hash=None, note=message, seconds=0.0,
                              done_reason="no-request", prompt_eval_count=0, eval_count=0)
            else:
                params = dict(model=settings["model"], options=settings["options"], think=False, stream=False,
                              keep_alive="5m", messages=[dict(role="system", content=system),
                                                         dict(role="user", content=message)])
                start = time.monotonic()
                reply = requests.post(BASE + "/api/chat", json=params, timeout=(10, 900))
                reply.raise_for_status()
                reply = reply.json()
                note = reply["message"]["content"].strip()
                assert note and reply["prompt_eval_count"] < limit, (arm, case["visit"])
                record.update(system_sha=sha(system), request_hash=sha(json.dumps(params, sort_keys=True)),
                              note=note, seconds=round(time.monotonic() - start, 2),
                              **{k: reply.get(k) for k in ("done_reason", "prompt_eval_count", "eval_count")})
            record.update(note_sha=sha(record["note"]), words=len(record["note"].split()))
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
            temp.replace(path)
            print(arm, case["visit"], record["done_reason"], record["eval_count"], record["words"],
                  record["seconds"], flush=True)
    # Free the GPU for the next job.
    requests.post(BASE + "/api/generate", json=dict(model=settings["model"], keep_alive=0), timeout=60)


if __name__ == "__main__":
    main()
