"""Build the demo showcase: complaints at every stage, REAL Gemini Live calls in several languages.

Nothing here is hand-written call data. Each call is a real call through the SAAKSHI ADK agent; the consumer is
simulated exactly as in the eval (gemini-2.5-flash from a card, a macOS voice, background noise). Transcripts,
evidence, labels, latency and recordings are whatever the call produced, and each call is marked test_call=True.
Supervisor decisions go through the normal decision API, signed "Section supervisor".

usage (from backend/, about an hour of Live audio):
    .venv/bin/python scripts/make_showcase.py
writes data/demo/seed.json and data/demo/audio/*.wav. Cloud Run loads it into an empty database (DEMO_SEED=true).
"""
import asyncio
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["run_eval", "showcase"]     # the eval runner keeps its scratch store under eval/results/synthetic-showcase
spec = importlib.util.spec_from_file_location("run_eval", os.path.join(HERE, "scripts", "run_eval.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

import numpy as np  # noqa: E402
from app import config, store  # noqa: E402

OUT = os.path.join(HERE, "data", "demo")
config.SUBTITLES = True                                # English line under each transcript line
config.RECORDINGS_DIR = os.path.join(OUT, "audio")
ev.VOICE["bn"], ev.LANG["bn"] = "Piya", "Bengali"
SUPERVISOR = "Section supervisor"

# Calls on the seed tickets (data/tickets.json) and on complaints registered here. "card" is all the simulated
# consumer knows. "decide": approve / reject, or None to leave it waiting for the supervisor.
NEW = {
    "bn": {"consumer_name": "Rahul Das", "language": "bn", "type": "NO_SUPPLY", "address_hint": "Taramani Link Road, Velachery",
           "description": "No power since last night", "note": "Fuse replaced at the service pole"},
    "taen": {"consumer_name": "Arun Kumar", "language": "ta", "type": "PHASE_FAULT", "address_hint": "Baby Nagar 2nd Main Road, Velachery",
             "description": "Motor not running, one phase missing", "note": "Phase restored at the street pole"},
    "hien": {"consumer_name": "Neha Verma", "language": "hi", "type": "NO_SUPPLY", "address_hint": "3rd Avenue, Besant Nagar, Adyar",
             "description": "No supply in the flat", "note": "Cable joint redone, supply restored"},
    "busy": {"consumer_name": "Rohan Mehta", "language": "en", "type": "STREET_LIGHT", "address_hint": "Gandhi Road, Adyar",
             "description": "Street light off outside the gate", "note": "Lamp and choke replaced"},
    "outage": {"consumer_name": "Selvi K", "language": "ta", "type": "NO_SUPPLY", "address_hint": "Market Road, Tambaram",
               "description": "No power in the shop", "note": "Service fuse replaced"},
    "officer": {"consumer_name": "Lakshmamma", "language": "kn", "type": "METER_FAULT", "address_hint": "Selaiyur Main Road, Tambaram",
                "description": "Meter display blank", "note": "Meter replaced and sealed"},
    "silent": {"consumer_name": "Ravi Teja", "language": "te", "type": "NO_SUPPLY", "address_hint": "Vijaya Nagar, Velachery",
               "description": "No power", "note": "Supply restored at the DP"},
    "reject": {"consumer_name": "Daniel J", "language": "en", "type": "METER_FAULT", "address_hint": "Kasturba Nagar, Adyar",
               "description": "Meter burnt", "note": "Burnt meter replaced, sealed"},
}
CALLS = [
    {"t": "TN-4484", "lang": "hi", "noise": "TV in background", "decide": "approve",
     "card": "One phase is still not coming and the AC will not start. The crew worked on the transformer pole, but the fault is on the pole near the temple."},
    {"t": "TN-4478", "lang": "en", "noise": "ceiling fan", "decide": "approve",
     "card": "The meter was replaced yesterday evening, the box is sealed, and the power works. You are pleased."},
    {"t": "TN-4460", "lang": "hi", "noise": "quiet", "decide": "approve",
     "card": "Power came back yesterday evening. Fans and lights run at normal speed and brightness. Say thank you."},
    {"t": "TN-4468", "lang": "te", "noise": "rain", "decide": None,
     "card": "The new meter works and power is fine, but the meter box cover is hanging open; nobody sealed it."},
    {"t": "TN-4452", "lang": "ta", "noise": "street traffic", "decide": None,
     "card": "Nobody came. The street light is still off every night. Ask whom you should call."},
    {"t": "TN-4475", "lang": "kn", "noise": "ceiling fan", "decide": None,
     "card": "Power is back since this morning and everything works normally. You have no questions."},
    {"t": "TN-4487", "lang": "ta", "noise": "street traffic", "decide": "approve",
     "card": "Power is back, but the wire on the pole near your gate is sparking right now and children play there. You are worried."},
    {"t": "bn", "lang": "bn", "noise": "quiet", "decide": None,
     "card": "Power came back this morning and everything works. You are polite and brief."},
    {"t": "taen", "lang": "ta+en", "noise": "TV in background", "decide": None,
     "card": "Mix Tamil and English in every answer. All three phases are back, the motor runs, and they worked on the right pole near your house."},
    {"t": "hien", "lang": "hi+en", "noise": "ceiling fan", "decide": None,
     "card": "Mix Hindi and English. Power is back, but the lights are dim and the fan runs slowly in the evening."},
    {"t": "busy", "lang": "en", "noise": "street traffic", "decide": "approve",
     "card": "You are the driver, not the owner. The owner, Mr Rohan, is out and will be home after 7 pm today. You cannot say anything about the street light."},
    {"t": "outage", "lang": "ta", "noise": "quiet", "decide": None,
     "card": "Power is back and the shop works fine. Ask whether there is a power cut on Market Road this week, because you heard there might be one."},
    {"t": "officer", "lang": "kn", "noise": "TV in background", "decide": None,
     "card": "Before answering anything, say you want to speak to the AE, the officer, about the meter bill. Stay polite but insist."},
    {"t": "silent", "lang": "te", "noise": "street traffic", "decide": None,
     "card": "Pick up, say 'hello? hello?' as if you cannot hear, then stay silent until the agent gives up."},
    {"t": "reject", "lang": "en", "noise": "quiet", "decide": "reject",
     "note": "Third meter complaint here this year: JE to inspect the meter before we close.",
     "card": "Yes, the meter was replaced and sealed and power is fine. You are in a hurry."},
]
OPEN_ONLY = {"consumer_name": "Meena S", "language": "ta", "type": "NO_SUPPLY", "address_hint": "12, Taramani Link Road, Velachery",
             "description": "No power since morning"}
WITH_CREW = [{"consumer_name": "Imran Sheikh", "language": "hi", "type": "PHASE_FAULT", "address_hint": "Lake View Road, Adyar",
              "description": "Two phases missing"}]   # plus TN-4481 from the seed tickets
LIVE_DEMO = "TN-4471"   # Tamil phase fault, ready for visitors to call (renewed after each call: complaints.renew_demo_live)


def main():
    os.makedirs(config.RECORDINGS_DIR, exist_ok=True)
    for f in os.listdir(config.RECORDINGS_DIR):
        os.remove(os.path.join(config.RECORDINGS_DIR, f))
    probe = np.concatenate([ev.tts(l, t) for l, t in (("en", "Yes, the power is back and the fan is fine."), ("hi", "हाँ, बिजली आ गई है।"))])
    ev.VOICE_RMS = float(np.sqrt(np.mean(probe[np.abs(probe) > 0.02] ** 2)))
    c = ev.TestClient(ev.app, headers=ev.SUP)
    from app import grounding
    grounding.warm()
    ids = {}
    for key, n in NEW.items():
        t = c.post("/api/tickets", json={k: v for k, v in n.items() if k != "note"} | {"phone": "+91XXXXXXXXXX", "connection": "single_phase"})
        t.raise_for_status()
        ids[key] = t.json()["id"]
        c.post(f"/api/tickets/{ids[key]}/assign").raise_for_status()
    report = []
    for i, s in enumerate(CALLS):
        tid = ids.get(s["t"], s["t"])
        note = NEW[s["t"]]["note"] if s["t"] in NEW else None
        c.post(f"/api/tickets/{tid}/work-done", json={"officer_note": note} if note else {}).raise_for_status()
        c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"}).raise_for_status()
        scen = {"id": f"SHOW{i + 1:02d}", "language": s["lang"], "noise": s["noise"], "consumer_script": s["card"]}
        print(f"{scen['id']} {tid} [{s['lang']}] {s['card']}", flush=True)
        call = None
        for attempt in (1, 2):
            try:
                call = asyncio.run(ev.run_call(scen, store.get_store().get_ticket(tid)))
            except Exception as e:
                print(f"  harness failure: {type(e).__name__}: {e}", flush=True)
                call = None
            if call and call.get("review_id") and not call.get("error"):
                break
            c.post(f"/api/dev/tickets/{tid}/reset", headers=ev.SUP)
            c.post(f"/api/tickets/{tid}/assign")
            c.post(f"/api/tickets/{tid}/work-done", json={"officer_note": note} if note else {})
            c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"})
        rv = store.get_store().get_review(call["review_id"]) if call and call.get("review_id") else None
        row = {"scenario": scen["id"], "ticket": tid, "lang": s["lang"], "call": call and call["id"],
               "action": rv and rv["proposal"]["action"], "label": (call or {}).get("call_label", {}).get("label") if call else None,
               "outcomes": {k: e["outcome"] for k, e in (call or {}).get("evidence", {}).items()}}
        print("  ->", row, flush=True)
        report.append(row)
        if rv and s.get("decide"):
            c.post(f"/api/reviews/{rv['id']}/decision", headers=ev.SUP,
                   json={"decision": s["decide"], "supervisor": SUPERVISOR, "note": s.get("note", "")}).raise_for_status()
        store.get_store().persist()
    # not called yet: registered, with a crew, and the live Tamil complaint ready to call
    c.post("/api/tickets", json=OPEN_ONLY | {"phone": "+91XXXXXXXXXX", "connection": "single_phase"}).raise_for_status()
    for n in WITH_CREW:
        t = c.post("/api/tickets", json=n | {"phone": "+91XXXXXXXXXX", "connection": "three_phase"}).json()
        c.post(f"/api/tickets/{t['id']}/assign").raise_for_status()
    c.post(f"/api/tickets/{LIVE_DEMO}/work-done", json={}).raise_for_status()
    s = store.get_store()
    t = s.get_ticket(LIVE_DEMO)
    s.update_ticket(LIVE_DEMO, t["version"], {"demo_live": True})
    s.persist()
    with open(os.environ["STORE_SNAPSHOT"], encoding="utf-8") as f:
        snap = json.load(f)
    snap["about"] = ("Demo showcase built by scripts/make_showcase.py. Every call is a real Gemini Live test call through the "
                     "SAAKSHI ADK agent with a simulated consumer (gemini-2.5-flash + macOS voice + background noise); "
                     "decisions by 'Section supervisor' through the decision API.")
    snap["report"] = report
    with open(os.path.join(OUT, "seed.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("statuses:", {t["id"]: t["status"] for t in s.list_tickets()})


if __name__ == "__main__":
    main()
