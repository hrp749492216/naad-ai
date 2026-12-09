"""Complete a Mistral note review using one claim check and parallel fact checks."""

from pathlib import Path
import argparse
import concurrent.futures as cf
import json
import time

import requests
from run_panel_api import BASE, Budget, BILLION, RATES, sha, write, rate_delay
from run_panel import MODELS
from panel_packets import read, ERRORS
from recover_panel_notes import verified_part, recover

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("visit")
parser.add_argument("letter")
parser.add_argument("--credential", type=Path, required=True)
parser.add_argument("--cap-dollars", type=int, required=True)
parser.add_argument(
    "--provider-hard-stop",
    action="store_true",
    help="Use an existing provider-enforced spending limit for parallel admission.",
)
parser.add_argument("--part-only", action="store_true")
args = parser.parse_args()
r = args.root.resolve()
visit, letter = args.visit, args.letter
reviewer = "mistral"
slot = read(r / "key-routing.json")[reviewer][visit]
b = Budget(
    r / "api-cost.sqlite", args.cap_dollars * BILLION, args.provider_hard_stop, slot
)
if b.db.execute("SELECT name FROM sqlite_master WHERE name='fast_ballots'").fetchone():
    if b.db.execute(
        "SELECT 1 FROM fast_ballots WHERE reviewer=? AND visit=?", (reviewer, visit)
    ).fetchone():
        b.dispatcher = "fast"
token = read(args.credential)["api_key"]
packet = read(r / reviewer / visit / "packet.json")
model, effort = MODELS[reviewer]
rates = RATES[reviewer]
folder = r / "receipts" / reviewer / visit
rubric = (r / reviewer / visit / "rubric.txt").read_text()


def obj(fields):
    return dict(
        type="object",
        properties=fields,
        required=list(fields),
        additionalProperties=False,
    )


text = {"type": "string"}
intfield = {"type": "integer"}


def fetch(part, subset):
    path = folder / f"part-{letter}-{part}.json"
    if path.is_file():
        return read(path)
    packet_part = {
        "visit": visit,
        "transcript": packet["transcript"],
        "note": packet["notes"][letter],
    }
    if part == "claims":
        task = "Review every line of the one complete note against the complete transcript for unsupported claims. Return only the errors array. If none, return an empty array. Use direct note quotes and numbered transcript citations. The earlier rubric provides the error definitions."
        err = obj(
            {
                "line": intfield,
                "quote": text,
                "category": {"type": "string", "enum": list(ERRORS)},
                "source": text,
                "reason": text,
            }
        )
        form = obj({"errors": {"type": "array", "items": err}})
    else:
        packet_part["facts"] = subset
        task = "Review ONLY the supplied subset of fact IDs against the complete note and full transcript. For each, return its status C, D, or M and the specific numbered note line supporting that vote, or 0 if missing. The earlier rubric provides the fact definitions. Only the JSON in the response schema is required."
        unit = obj(
            {"status": {"type": "string", "enum": list("CDM")}, "note_line": intfield}
        )
        form = obj({str(f["id"]): unit for f in subset})
    fix = ""
    for attempt in range(8):
        idx = b.reserve(reviewer, visit, 1048576 * max(rates))
        if idx is None:
            raise RuntimeError("Provider spending boundary")
        payload = {
            "model": model,
            "reasoning_effort": effort,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "audit_part", "strict": True, "schema": form},
            },
            "messages": [
                {
                    "role": "system",
                    "content": rubric
                    + "\nThe following task specifies the response format for this part. "
                    + task
                    + fix,
                },
                {
                    "role": "user",
                    "content": json.dumps(packet_part, ensure_ascii=False),
                },
            ],
        }
        try:
            resp = requests.post(
                BASE,
                headers={"Authorization": "Bearer " + token},
                json=payload,
                timeout=(15, None),
            )
        except requests.RequestException:
            b.record(idx, 0)
            continue
        if resp.status_code != 200:
            if resp.status_code in (400, 401, 402, 403, 404, 422, 429):
                b.record(idx, resp.status_code, (0, 0), rates)
            else:
                b.record(idx, resp.status_code)
            if resp.status_code in (401, 402, 403):
                raise RuntimeError(f"provider HTTP {resp.status_code}")
            time.sleep(rate_delay(resp, attempt))
            continue
        d = resp.json()
        u = d["usage"]
        b.record(idx, 200, (u["prompt_tokens"], u["completion_tokens"]), rates)
        assert d["model"] == model
        choice = d["choices"][0]
        x = choice["message"]["content"]
        ans = (
            x
            if isinstance(x, str)
            else "".join(
                z.get("text", "") for z in (x or []) if z.get("type") == "text"
            )
        )
        evidence = {
            "ledger_id": idx,
            "model": model,
            "thinking": effort,
            "request_id": d.get("id"),
            "usage": u,
            "finish": choice["finish_reason"],
            "answer": ans,
            "request_sha": sha(json.dumps(payload, sort_keys=True)),
        }
        write(folder / f"part-attempt-{letter}-{part}-{idx}.json", evidence)
        try:
            assert choice["finish_reason"] == "stop", "incomplete provider response"
            data = json.loads(ans)
            if part == "claims":
                # Reuse the exact error-evidence checks in the common validator.
                empty = {
                    "C": [],
                    "M": [f["id"] for f in packet["facts"]],
                    "D": [],
                    "errors": data["errors"],
                }
                checked = verified_part(packet, letter, empty)
                data = {"errors": checked["errors"]}
            else:
                assert set(data) == {str(f["id"]) for f in subset}, (
                    "include every requested fact ID"
                )
                for i, cell in data.items():
                    assert cell["status"] in ("C", "D", "M")
                    if cell["status"] == "M":
                        assert cell["note_line"] == 0, "missing uses note line zero"
                    else:
                        line = (
                            packet["notes"][letter]
                            .get(str(cell["note_line"]), "")
                            .strip()
                        )
                        assert line and line.lower().strip("*:# ") not in (
                            "subjective",
                            "objective",
                            "assessment",
                            "plan",
                        ), "cite a substantive note line"
            result = {"ledger_id": idx, "data": data}
            write(path, result)
            return result
        except (AssertionError, TypeError, KeyError, ValueError) as exc:
            fix = "\nPrior response failed: " + str(exc)[:180]
    raise RuntimeError(f"could not validate part {part}")


facts = packet["facts"]
chunks = [(f"facts{i // 8 + 1}", facts[i : i + 8]) for i in range(0, len(facts), 8)] + [
    ("claims", [])
]
with cf.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
    results = {part: pool.submit(fetch, part, subset) for part, subset in chunks}
    out = {k: [] for k in "CDM"}
    out["errors"] = results["claims"].result()["data"]["errors"]
    for p, f in results.items():
        if p == "claims":
            continue
        for i, cell in f.result()["data"].items():
            out[cell["status"]].append(int(i))
note = verified_part(packet, letter, out)
manifest = f"parts-{letter}-manifest.json"
write(
    folder / manifest,
    {
        "model": model,
        "thinking": effort,
        "parts": {part: f.result()["ledger_id"] for part, f in results.items()},
    },
)
write(
    folder / f"accepted-note-{letter}.json",
    {"letter": letter, "note": note, "source": manifest},
)
if args.part_only:
    print("accepted all requested parts", visit, letter, flush=True)
else:
    recover(r, reviewer, visit, token, b)
