"""Redo some showcase calls on the existing showcase store, replacing their old calls, then rewrite the seed.

usage (from backend/): .venv/bin/python scripts/redo_showcase.py
The tickets and cards are below. Old calls, reviews and their audit lines for these tickets are removed first, so
each ticket shows only its new real call.
"""
import asyncio
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("make_showcase", os.path.join(HERE, "scripts", "make_showcase.py"))
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)          # loads the eval runner and the showcase store snapshot
ev, store, config = ms.ev, ms.store, ms.config
import numpy as np  # noqa: E402

REDO = [
    {"t": "TN-4452", "lang": "ta", "noise": "street traffic", "decide": None,
     "card": "Nobody came. The street light is still off every night. Ask once whom you should call. When the agent "
             "gives you the number, thank them and say you have no more questions."},
    {"t": "TN-4475", "lang": "kn", "noise": "ceiling fan", "decide": None,
     "card": "Power is back since this morning. All three phases are fine, the motor and fans run normally, and the "
             "lights are bright. You have no questions."},
]


def main():
    s = store.get_store()
    probe = np.concatenate([ev.tts(l, t) for l, t in (("en", "Yes, the power is back and the fan is fine."), ("hi", "हाँ, बिजली आ गई है।"))])
    ev.VOICE_RMS = float(np.sqrt(np.mean(probe[np.abs(probe) > 0.02] ** 2)))
    from app import grounding
    grounding.warm()
    c = ev.TestClient(ev.app, headers=ev.SUP)
    for r in REDO:
        tid = r["t"]
        old_calls = {cid for cid, call in s.calls.items() if call["ticket_id"] == tid}
        old_reviews = {rid for rid, rv in s.reviews.items() if rv["ticket_id"] == tid}
        for cid in old_calls:
            s.calls.pop(cid)
            wav = os.path.join(config.RECORDINGS_DIR, f"{cid}.wav")
            if os.path.exists(wav):
                os.remove(wav)
        for rid in old_reviews:
            s.reviews.pop(rid)
        s.audit = [e for e in s.audit if not (e.get("ticket_id") == tid and (e.get("call_id") in old_calls or e.get("review_id") in old_reviews
                                                                               or e.get("kind") in ("call_requested", "resolved", "notified", "reset")))]
        t = s.get_ticket(tid)
        s.update_ticket(tid, t["version"], {"status": "ASSIGNED"})
        c.post(f"/api/tickets/{tid}/work-done", json={}).raise_for_status()
        c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"}).raise_for_status()
        scen = {"id": f"REDO-{tid}", "language": r["lang"], "noise": r["noise"], "consumer_script": r["card"]}
        call = asyncio.run(ev.run_call(scen, s.get_ticket(tid)))
        rv = s.get_review(call["review_id"]) if call.get("review_id") else None
        print(tid, r["lang"], "->", rv and rv["proposal"]["action"], {k: e["outcome"] for k, e in call.get("evidence", {}).items()},
              "label:", (call.get("call_label") or {}).get("label"), "end:", call.get("ended_because"), flush=True)
        s.persist()
    with open(os.environ["STORE_SNAPSHOT"], encoding="utf-8") as f:
        snap = json.load(f)
    old = json.load(open(os.path.join(ms.OUT, "seed.json"), encoding="utf-8"))
    snap["about"], snap["report"] = old.get("about"), old.get("report")
    with open(os.path.join(ms.OUT, "seed.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=1)
    print("statuses:", {t["id"]: t["status"] for t in s.list_tickets()})


if __name__ == "__main__":
    main()
