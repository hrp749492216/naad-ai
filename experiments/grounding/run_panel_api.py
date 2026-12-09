"""Send reserved, unstarted panel ballots to Mistral's API with a hard local cost ceiling.

The routing JSON maps reviewer -> visit -> "api", "vibe-inflight", or "vibe-complete".
Use a dedicated ledger and one dispatcher per audit. Record estimates in nanodollars
using the published uncached rates, even if the provider discounts cached input.
"""
import argparse
import concurrent.futures
import fcntl
import json
import math
import os
import sqlite3
import threading
import time
from pathlib import Path

import requests

from panel_packets import ERRORS, read, validate
from run_arms import sha
from run_panel import MODELS

BASE = "https://api.mistral.ai/v1/chat/completions"
# Nanodollars per token. $0.70 / $2.10 and $1.40 / $4.40 per million.
RATES = {"mistral": (700, 2100), "glm": (1400, 4400)}
BILLION = 1_000_000_000
TEST_NANODOLLARS = 26*700 + 19*2100 + 22*1400 + 38*4400


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


class Budget:
    def __init__(self, path, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS calls
                (id INTEGER PRIMARY KEY, reviewer TEXT, visit TEXT, state TEXT,
                 reserve INTEGER, cost INTEGER, tokens_in INTEGER, tokens_out INTEGER, status INTEGER)""")
            self.db.execute("""INSERT OR IGNORE INTO calls VALUES
                (0, 'both', 'synthetic-tests', 'finished', ?, ?, 48, 57, 200)""",(TEST_NANODOLLARS,TEST_NANODOLLARS))

    def reserve(self, reviewer, visit, maximum):
        with self.lock, self.db:
            total=self.db.execute("SELECT COALESCE(SUM(COALESCE(cost,reserve)),0) FROM calls").fetchone()[0]
            if total+maximum>self.cap:
                return None
            return self.db.execute("INSERT INTO calls(reviewer,visit,state,reserve) VALUES(?,?,?,?)",
                                   (reviewer,visit,"reserved",maximum)).lastrowid

    def record(self, number, status, used=None, rates=None):
        cost=used[0]*rates[0]+used[1]*rates[1] if used is not None else None
        with self.lock, self.db:
            self.db.execute("UPDATE calls SET state=?,cost=?,tokens_in=?,tokens_out=?,status=? WHERE id=?",
                            ("finished" if used is not None else "uncertain",cost,*(used or (None,None)),status,number))
            if cost is not None:
                bound=self.db.execute("SELECT reserve FROM calls WHERE id=?",(number,)).fetchone()[0]
                assert cost<=bound,"API usage exceeded its conservative per-request reservation"


class BudgetLimit(RuntimeError):
    pass


def response_format(packet):
    def obj(properties):
        return {"type":"object","properties":properties,"required":list(properties),"additionalProperties":False}
    text={"type":"string"}
    error=obj({"line":{"type":"integer"},"category":{"type":"string","enum":list(ERRORS)},
               "quote":text,"source":text,"reason":text})
    ids={"type":"array","items":{"type":"integer"}}
    note=obj({"C":ids,"D":ids,"M":ids,"errors":{"type":"array","items":error}})
    schema=obj({"visit":{"type":"string","enum":[packet["visit"]]},
                "notes":obj({letter:note for letter in packet["notes"]})})
    return {"type":"json_schema","json_schema":{"name":"visit_ballot","strict":True,"schema":schema}}


def rate_delay(response, attempt):
    try:
        return min(60, max(3, float(response.headers.get("Retry-After",""))))
    except ValueError:
        return min(60, 5 * 2**min(attempt,4))


def review(root, reviewer, visit, token, budget):
    folder=root/reviewer/visit
    receipt=root/"receipts"/reviewer/visit
    receipt.mkdir(parents=True,exist_ok=True)
    mark=receipt/"verified.json"
    if mark.exists():
        validate(folder)
        return
    assert not (receipt/"r0.prompt.md").exists(), "Vibe already owns this ballot"
    packet_text=(folder/"packet.json").read_text()
    rubric=(folder/"rubric.txt").read_text()
    instruction=(rubric+"\nReturn the votes.json object directly in this response. "
                 "The complete packet is supplied in the user message. Use only this source. "
                 "Check shared text once, then verify the differences in each complete note. "
                 "Only flagged claims need a written explanation.")
    model,effort=MODELS[reviewer]; rates=RATES[reviewer]
    packet=json.loads(packet_text)
    structure=response_format(packet)
    note_count=len(packet["notes"])
    initial_limit=8192 + note_count*(10500 if reviewer=="glm" else 6000)
    quality_attempts=transient=0; correction=""
    while quality_attempts<4 and transient<10:
        system=instruction+correction
        max_out=min(initial_limit + quality_attempts*8192, 98304)
        # UTF-8 byte lengths bound the byte-fallback tokenizer. Add 1024 tokens
        # for the role/message framing. max_tokens covers reasoning and output.
        max_in=len(system.encode())+len(packet_text.encode())+len(json.dumps(structure).encode())+1024
        maximum=max_in*rates[0]+max_out*rates[1]
        num=budget.reserve(reviewer,visit,maximum)
        if num is None: raise BudgetLimit(f"budget guard at {reviewer}/{visit}")
        req={"model":model,"reasoning_effort":effort,"response_format":structure,
             "max_tokens":max_out,"messages":[{"role":"system","content":system},{"role":"user","content":packet_text}]}
        try:
            response=requests.post(BASE,headers={"Authorization":"Bearer "+token},
                                   json=req,timeout=(15,600))
        except requests.RequestException as exc:
            budget.record(num,0)
            print(f"uncertain transport for {reviewer}/{visit}: {type(exc).__name__}; full reserve retained",flush=True)
            transient+=1; time.sleep(min(30,3*transient));continue
        if response.status_code==429:
            # The server explicitly rejected the request before generation.
            budget.record(num,429,(0,0),rates); transient+=1
            time.sleep(rate_delay(response,transient));continue
        if response.status_code!=200:
            budget.record(num,response.status_code)
            if response.status_code>=500:
                transient+=1;time.sleep(rate_delay(response,transient));continue
            raise RuntimeError(f"{reviewer}/{visit}: provider HTTP {response.status_code}")
        result=response.json()
        usage=result["usage"]; used=(int(usage["prompt_tokens"]),int(usage["completion_tokens"]))
        budget.record(num,200,used,rates)
        assert used[0]<=max_in and used[1]<=max_out, "token bound exceeded"
        assert result["model"]==model, f"unexpected served model {result['model']}"
        choice=result["choices"][0]; content=choice["message"]["content"]
        answer=content if isinstance(content,str) else "".join(c.get("text","") for c in (content or []) if c.get("type")=="text")
        artifact={"model":result["model"],"thinking":effort,"finish":choice["finish_reason"],
                  "request_id":result.get("id"),"usage":usage,"answer":answer,
                  "request_sha":sha(json.dumps(req,sort_keys=True)),"ledger_id":num}
        write(receipt/f"api-{num}.json",artifact)
        try:
            if choice["finish_reason"]!="stop":raise ValueError("completion truncated or incomplete")
            candidate=json.loads(answer)
            # Atomic publication of the accepted receipt follows validation.
            write(folder/"votes.json",candidate)
            validate(folder)
        except (ValueError,AssertionError,TypeError,KeyError) as exc:
            quality_attempts+=1
            correction="\nThe previous answer failed validation: "+str(exc)[:500]+". Return a complete corrected ballot. Check the exact line text and all fact IDs."
            if choice["finish_reason"] == "stop" and len(answer) < 32000:
                correction+="\nPreserve the other judgments. Previous ballot for correction:\n"+answer
            print(f"format retry {reviewer}/{visit}: {str(exc)[:110]}",flush=True)
            continue
        write(mark,{"transport":"Mistral direct API","model":model,"thinking":effort,
                    "packet_sha":sha(packet_text),"votes_sha":sha((folder/"votes.json").read_text()),
                    "accepted_request":result.get("id"),"ledger_id":num})
        print(f"verified api {reviewer} {visit} ({used[0]} input, {used[1]} output tokens)",flush=True)
        return
    raise RuntimeError(f"{reviewer}/{visit}: retry allowance reached; receipts retained")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("--credential",required=True,type=Path)
    p.add_argument("--cap-dollars",required=True,type=int);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--visits",nargs="+")
    args=p.parse_args();root=args.root.resolve()
    assert args.workers>=1 and args.cap_dollars>0
    lock=(root/"api-dispatch.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    credential=read(args.credential);assert credential["provider"]=="Mistral AI"
    routes=read(root/"routing.json");budget=Budget(root/"api-cost.sqlite",args.cap_dollars*BILLION)
    visits=sorted(set().union(*(set(v) for v in routes.values())))
    jobs=iter((name,v) for v in visits for name in MODELS
              if routes[name][v]=="api" and (not args.visits or v in args.visits)
              and not (root/"receipts"/name/v/"verified.json").exists())
    errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        def submit(job):
            n,v=job;return pool.submit(review,root,n,v,credential["api_key"],budget)
        active={submit(job) for job in [next(jobs,None) for _ in range(args.workers)] if job}
        stop=False
        while active:
            done,active=concurrent.futures.wait(active,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                try:f.result()
                except Exception as exc:
                    errors.append(str(exc));print("dispatch issue",type(exc).__name__,str(exc),flush=True)
                    if isinstance(exc,BudgetLimit) or "provider HTTP" in str(exc) or isinstance(exc,AssertionError):stop=True
            if not stop:
                for _ in done:
                    job=next(jobs,None)
                    if job:active.add(submit(job))
    if errors: raise SystemExit("See logged dispatch issues. No invalid ballot counted.")


if __name__=="__main__":
    main()
