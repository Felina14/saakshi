"""Score test calls against labelled scenarios.

After each test call, add a line to eval/results/runs.jsonl:
  {"scenario": "S01", "call_id": "call-..."}
Then run from the repo root:  python eval/score.py http://localhost:8080 holdout
Prints per-item outcomes, false confirmations, proposed-action accuracy and reply latency.
"""
import json
import sys
import urllib.request
from collections import Counter

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
SET = sys.argv[2] if len(sys.argv) > 2 else "holdout"   # dev | holdout | all
scen = {s["id"]: s for s in json.load(open("eval/scenarios.json"))["scenarios"]}
runs = [json.loads(l) for l in open("eval/results/runs.jsonl") if l.strip()]


def get(path):
    return json.load(urllib.request.urlopen(BASE + path))


reviews = {r["call_id"]: r for r in get("/api/reviews?status=all")}
conf, false_conf, ok, n, lat = Counter(), 0, 0, 0, []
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

print(f"Scenarios scored ({SET}): {n}")
print("Item outcomes, expected -> got:")
for (w, g), c in sorted(conf.items()):
    print(f"  {w:>9} -> {g:<9} {c}")
print(f"False confirmations: {false_conf}")
print(f"Proposed action correct: {ok}/{n}")
if lat:
    s = sorted(lat)
    p = lambda q: s[min(len(s) - 1, int(round(q * (len(s) - 1))))]
    print(f"Reply latency: p50 {p(0.5)} ms, p95 {p(0.95)} ms over {len(s)} turns")
