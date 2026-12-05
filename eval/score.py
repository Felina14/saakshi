"""Score test calls against labelled scenarios.

After each test call, add a line to eval/results/runs.jsonl:
  {"scenario": "S01", "call_id": "call-..."}
Then run from the repo root:  python eval/score.py http://localhost:8080 holdout
Or score a run of backend/scripts/run_eval.py from its saved store (runs.jsonl next to it):
  python eval/score.py eval/results/synthetic-holdout/store.json holdout
Prints per-item outcomes, false confirmations, proposed-action accuracy and reply latency.
"""
import json
import sys
import urllib.request
from collections import Counter

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
SET = sys.argv[2] if len(sys.argv) > 2 else "holdout"   # dev | holdout | all
scen = {s["id"]: s for s in json.load(open("eval/scenarios.json"))["scenarios"]}
SNAP = json.load(open(BASE)) if BASE.endswith(".json") else None
RUNS = BASE.rsplit("/", 1)[0] + "/runs.jsonl" if SNAP else "eval/results/runs.jsonl"
try:
    runs = [json.loads(l) for l in open(RUNS) if l.strip()]
except FileNotFoundError:
    sys.exit('No eval/results/runs.jsonl yet. After each test call add a line like {"scenario": "S03", "call_id": "call-..."}')


def get(path):
    if SNAP:  # /api/calls/<id> from the saved store
        return SNAP["calls"][path.rsplit("/", 1)[1]]
    return json.load(urllib.request.urlopen(BASE + path))


reviews = ({r["call_id"]: r for r in SNAP["reviews"].values()} if SNAP
           else {r["call_id"]: r for r in get("/api/reviews?status=all")})
handoff_ok = handoff_n = corr_ok = corr_n = 0
feat = {k: [0, 0] for k in ("contact", "safety", "outage", "callback")}  # [correct, labelled]
labels, quality = [0, 0], []
invented = []
labelled_false_cuts = labelled_n = auto_false_cuts = 0
conf, false_conf, ok, n, lat, barge, failed = Counter(), 0, 0, 0, [], [], 0
for run in runs:
    s = scen[run["scenario"]]
    if SET != "all" and s["set"] != SET:
        continue
    call = get(f"/api/calls/{run['call_id']}")
    for key, want in s["expected"].items():
        got = call.get("evidence", {}).get(key, {}).get("outcome", "missing")
        conf[(want, got)] += 1
        false_conf += int(got == "confirmed" and want != "confirmed")
    action = reviews.get(call["id"], {}).get("proposal", {}).get("action")
    ok += int(action == s["expected_action"])
    n += 1
    lat += call.get("latency_ms", [])
    barge += call.get("bargein_ms", [])
    failed += int(bool(call.get("error")))
    auto_false_cuts += call.get("false_cutoffs", 0)
    if "expected_interruptions" in s:
        interrupted = sum(1 for t in call.get("turns", []) if t.get("interrupted"))
        labelled_false_cuts += max(0, interrupted - s["expected_interruptions"])
        labelled_n += 1
    if "expected_handoff" in s:
        handoff_ok += int(bool(call.get("handoff")) == s["expected_handoff"])
        handoff_n += 1
    got_feat = {"contact": bool(call.get("contacts_given")),
                "safety": any(l.get("need") == "safety" for l in call.get("lookups", [])),
                "outage": any(l.get("need") == "outage" for l in call.get("lookups", [])),
                "callback": bool(call.get("callback_time"))}
    for k in feat:
        if f"expected_{k}" in s:
            feat[k][1] += 1
            feat[k][0] += int(got_feat[k] == s[f"expected_{k}"])
    invented += reviews.get(call["id"], {}).get("proposal", {}).get("unknown_numbers") or []
    if "expected_label" in s:
        labels[1] += 1
        labels[0] += int((call.get("call_label") or {}).get("label") == s["expected_label"])
    if call.get("eval_quality"):
        quality.append((s["id"], call["eval_quality"]))
    if "expected_correction" in s:
        corr_ok += int(bool(call.get("corrections")) == s["expected_correction"])
        corr_n += 1

print(f"Scenarios scored ({SET}): {n}")
print("Item outcomes, expected -> got:")
for (w, g), c in sorted(conf.items()):
    print(f"  {w:>9} -> {g:<9} {c}")
print(f"False confirmations: {false_conf}")
print(f"Proposed action correct: {ok}/{n}")
if handoff_n:
    print(f"Handoff to a human correct: {handoff_ok}/{handoff_n}")
if corr_n:
    print(f"Correction recorded when expected: {corr_ok}/{corr_n}")
names = {"contact": "Contact number given when expected", "safety": "Safety steps read on danger",
         "outage": "Planned outage looked up", "callback": "Callback time recorded"}
for k, (good, total) in feat.items():
    if total:
        print(f"{names[k]}: {good}/{total}")
print(f"Phone numbers SAAKSHI said that are not in the contacts document: {len(invented)}{' ' + str(invented) if invented else ''}")
if labels[1]:
    print(f"Call label as expected (e.g. not attended): {labels[0]}/{labels[1]}")
if quality:
    dims = ("listened", "mood", "answered", "natural", "closing")
    print("Conversation quality, judged 1-5 (mean): " + ", ".join(
        f"{d} {sum(q.get(d, 0) for _, q in quality) / len(quality):.1f}" for d in dims))
    low = [(sid, d, q.get(d)) for sid, q in quality for d in dims if (q.get(d) or 5) <= 2]
    if low:
        print("  low scores: " + "; ".join(f"{sid} {d}={v}" for sid, d, v in low))
print(f"Failed calls: {failed}")
if labelled_n:
    print(f"False cut-offs in labelled scenarios: {labelled_false_cuts} over {labelled_n} calls")
print(f"False cut-offs, automatic estimate (interrupted, no consumer words): {auto_false_cuts} over {n} calls")


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


for name, values in (("Reply latency (end of speech -> first agent audio)", lat),
                     ("Barge-in (consumer starts talking -> agent audio stopped)", barge)):
    if values:
        print(f"{name}: p50 {pct(values, 0.5)} ms, p95 {pct(values, 0.95)} ms over {len(values)} samples")
    else:
        print(f"{name}: no samples")
