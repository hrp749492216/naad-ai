"""Recover a failed whole-visit API ballot, with the same reviewer and exact note texts.

Use only after the original reviewer job for this visit has ended. Keep the
earliest valid completed response per distinct note. Re-review remaining
notes individually with the full numbered transcript and frozen fact list.
"""
import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import requests

from aggregate_audit import ERRORS
from panel_packets import read, validate, validate_ballot
from run_panel import MODELS
from run_panel_api import BASE, BILLION, Budget, RATES, rate_delay, sha, write


def alone(packet, letter):
    return dict(packet,notes={letter:packet["notes"][letter]})


def check_note(packet, letter, candidate):
    return validate_ballot(alone(packet,letter),{"visit":packet["visit"],"notes":{letter:candidate}})


def normalize_quotes(lines, errors):
    """Map a verbatim quote to its unique note line, allowing whitespace only."""
    output=[]
    for e in errors:
        cp=dict(e);quote=e["quote"]
        if quote and quote not in lines.get(str(e.get("line","")),""):
            matches=[i for i,s in lines.items() if quote in s]
            if len(matches)==1:cp["line"]=int(matches[0])
        output.append(cp)
    return output


def verified_part(packet, letter, candidate):
    if not isinstance(candidate, dict):
        raise ValueError("missing note")
    note=dict(candidate)
    for k in "CDM":
        assert isinstance(note[k],list)
        note[k]=list(dict.fromkeys(note[k]))
    note["errors"]=normalize_quotes(packet["notes"][letter],note["errors"])
    check_note(packet,letter,note)
    return note


def decode_note(packet, letter, answer):
    data=json.loads(answer)
    ids={str(f["id"]) for f in packet["facts"]}
    assert set(data["fact_votes"])==ids,"fact IDs missing or extra"
    candidate={"errors":data["errors"],**{k:[int(i) for i,x in data["fact_votes"].items() if x==k] for k in "CDM"}}
    return verified_part(packet,letter,candidate)


def obtain_one(folder, packet, letter, reviewer, token, budget, receipt):
    model,effort=MODELS[reviewer];rates=RATES[reviewer]
    def obj(props):
        return {"type":"object","properties":props,"required":list(props),"additionalProperties":False}
    text={"type":"string"}
    error=obj({"line":{"type":"integer"},"quote":text,"category":{"type":"string","enum":list(ERRORS)},"source":text,"reason":text})
    votes=obj({str(f["id"]):{"type":"string","enum":["C","D","M"]} for f in packet["facts"]})
    schema=obj({"fact_votes":votes,"errors":{"type":"array","items":error}})
    system=(folder/"rubric.txt").read_text()+"\nReview ONLY the one complete note supplied. Return fact_votes as a dictionary keyed by the supplied fact IDs; the value is C, D, or M. Return the errors array for this note. The response schema replaces the earlier output-format example. Judge the entire note and the full transcript."
    message=json.dumps(alone(packet,letter),ensure_ascii=False)
    fix=""
    for attempt in range(8):
        num=budget.reserve(reviewer,packet["visit"],1048576*max(rates))
        if num is None:raise RuntimeError("current key budget reached")
        payload={"model":model,"reasoning_effort":effort,"response_format":{"type":"json_schema","json_schema":{"name":"one_note","strict":True,"schema":schema}},
                 "messages":[{"role":"system","content":system+fix},{"role":"user","content":message}]}
        try:
            response=requests.post(BASE,headers={"Authorization":"Bearer "+token},json=payload,timeout=(15,None))
        except requests.RequestException:
            budget.record(num,0);time.sleep(2);continue
        if response.status_code!=200:
            status=response.status_code
            if status in (400,401,402,403,404,422,429):
                budget.record(num,status,(0,0),rates)
            else:budget.record(num,status)
            if status in (401,402,403):raise RuntimeError(f"provider HTTP {status}")
            time.sleep(rate_delay(response,attempt));continue
        d=response.json();u=d["usage"];budget.record(num,200,(u["prompt_tokens"],u["completion_tokens"]),rates)
        assert d["model"]==model
        choice=d["choices"][0];chunks=choice["message"]["content"]
        out=chunks if isinstance(chunks,str) else "".join(c.get("text","") for c in (chunks or []) if c.get("type")=="text")
        write(receipt/f"note-{letter}-{num}.json",{"model":d["model"],"thinking":effort,"ledger_id":num,
              "request_id":d.get("id"),"request_sha":sha(json.dumps(payload,sort_keys=True)),
              "finish":choice["finish_reason"],"answer":out,"usage":u})
        try:
            assert choice["finish_reason"]=="stop","incomplete provider response"
            note=decode_note(packet,letter,out)
            source=f"note-{letter}-{num}.json"
            write(receipt/f"accepted-note-{letter}.json",dict(letter=letter,note=note,source=source))
            return note,source
        except (ValueError,TypeError,AssertionError,KeyError) as exc:
            fix="\nCorrect the following specific validation failure in the last response: "+str(exc)[:250]
    raise RuntimeError(f"single-note retry allowance reached for {reviewer}/{packet['visit']}/{letter}")


def recover(root, reviewer, visit, token, budget):
    folder=root/reviewer/visit;receipt=root/"receipts"/reviewer/visit
    if (receipt/"verified.json").exists():
        validate(folder);return
    packet=read(folder/"packet.json"); model,effort=MODELS[reviewer]; notes={};sources={}
    for path in sorted(receipt.glob("api-*.json"),key=lambda p:int(p.stem.split("-")[-1])):
        d=read(path)
        if (d.get("model"),d.get("thinking"),d.get("finish"))!=(model,effort,"stop"):continue
        try:ballot=json.loads(d["answer"])
        except ValueError:continue
        if not isinstance(ballot,dict) or ballot.get("visit")!=visit or not isinstance(ballot.get("notes"),dict):continue
        for l in packet["notes"]:
            if l in notes:continue
            try:note=verified_part(packet,l,ballot["notes"].get(l))
            except (ValueError,TypeError,AssertionError,KeyError):continue
            notes[l]=note;sources[l]=path.name
    for path in sorted(receipt.glob("note-*-*.json"),key=lambda p:int(p.stem.split("-")[-1])):
        d=read(path);l=path.name.split("-")[1]
        if l in notes or (d.get("model"),d.get("thinking"),d.get("finish"))!=(model,effort,"stop"):continue
        try:note=decode_note(packet,l,d["answer"])
        except (ValueError,TypeError,AssertionError,KeyError):continue
        notes[l]=note;sources[l]=path.name
    # Preserve accepted single-note responses across interrupted repairs.
    for path in sorted(receipt.glob("accepted-note-*.json")):
        d=read(path);l=d["letter"];notes[l]=verified_part(packet,l,d["note"]);sources[l]=d["source"]
    wanted=[l for l in packet["notes"] if l not in notes]
    if wanted:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(wanted)) as pool:
            futures={pool.submit(obtain_one,folder,packet,l,reviewer,token,budget,receipt):l for l in wanted}
            for f in concurrent.futures.as_completed(futures):
                l=futures[f];notes[l],sources[l]=f.result()
                write(receipt/f"accepted-note-{l}.json",dict(letter=l,note=notes[l],source=sources[l]))
    ballot={"visit":visit,"notes":notes};validate_ballot(packet,ballot);write(folder/"votes.json",ballot);validate(folder)
    write(receipt/"verified.json",{"transport":"Mistral direct API","mode":"validated per note",
         "model":model,"thinking":effort,"key_slot":budget.key_slot,"packet_sha":sha((folder/"packet.json").read_text()),
         "votes_sha":sha((folder/"votes.json").read_text()),"note_sources":sources})
    print("recovered",reviewer,visit,"new single-note reviews",len(wanted),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    p.add_argument("reviewer",choices=tuple(MODELS));p.add_argument("visit")
    p.add_argument("--credential",required=True,type=Path);p.add_argument("--cap-dollars",required=True,type=int)
    args=p.parse_args();root=args.root.resolve()
    slot=read(root/"key-routing.json")[args.reviewer][args.visit]
    db=Budget(root/"api-cost.sqlite",args.cap_dollars*BILLION,True,slot)
    fast=db.db.execute("SELECT 1 FROM sqlite_master WHERE name='fast_ballots'").fetchone()
    if fast and db.db.execute("SELECT 1 FROM fast_ballots WHERE reviewer=? AND visit=?",(args.reviewer,args.visit)).fetchone():
        db.dispatcher="fast"
    recover(root,args.reviewer,args.visit,read(args.credential)["api_key"],db)
