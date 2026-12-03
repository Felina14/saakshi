"""Build the demo seed: a mid-day state with complaints at every stage and REAL test calls.

Nothing here is hand-written call data. Every call is a real Gemini Live call through the SAAKSHI ADK
agent; the consumer's side is a synthetic voice (macOS `say`: Vani ta-IN, Geeta te-IN, Lekha hi-IN,
Rishi en-IN) speaking the answers below. Transcripts, evidence, latency and recordings are whatever the
call produced. Each call is marked test_call=True with the voice used, and the console labels it.
Supervisor decisions go through the normal decision API, signed "Section supervisor".

usage (from backend/, costs a few minutes of Live audio):
    .venv/bin/python scripts/make_demo_seed.py
writes data/demo/seed.json and data/demo/audio/*.wav. Load it with DEMO_SEED=true.
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import wave

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "demo")
WORK = tempfile.mkdtemp(prefix="saakshi-seed-")
os.environ.update(STORE_BACKEND="memory", STORE_SNAPSHOT=os.path.join(WORK, "store.json"),
                  RECORDINGS_DIR=os.path.join(OUT, "audio"), LIVE_ENGINE="adk", LIVE_SCRIPTED="false",
                  SUPERVISOR_PASSCODE="seed-only", DEMO_SEED="false", DEV_TOOLS="true")
sys.path.insert(0, HERE)

from fastapi.testclient import TestClient  # noqa: E402

from app import live_session, store, subtitles  # noqa: E402
from app.main import app  # noqa: E402

VOICE = {"ta": "Vani", "te": "Geeta", "hi": "Lekha", "en": "Rishi"}
SUP = {"X-Supervisor-Passcode": "seed-only"}
SUPERVISOR = "Section supervisor"

# What the consumer says, in order, one line per agent question. "want" is what we expect SAAKSHI
# to record; the script reports any difference instead of hiding it.
CALLS = [
    {"ticket": "TN-4471", "lang": "ta", "want": "disputed", "decide": "approve", "answers": [
        "ஆமா, பேசலாம்.",
        "இல்ல, மோட்டார் இன்னும் ஓடல. ஒரு phase வரல.",
        "இல்ல, அவங்க கேட் கம்பத்துல வேலை பார்த்தாங்க. பிரச்சனை கோயில் பக்கத்து கம்பத்துல தான்.",
        "சரி, நன்றி."]},
    {"ticket": "TN-4478", "lang": "en", "want": "confirmed", "decide": "approve", "answers": [
        "Yes, I have a minute.",
        "Yes, they replaced the meter yesterday evening.",
        "Yes, the meter box is sealed.",
        "Yes, the power is back and everything works. Thank you."]},
    {"ticket": "TN-4460", "lang": "hi", "want": "confirmed", "decide": "approve", "answers": [
        "हाँ, बोलिए।",
        "हाँ, बिजली आ गई है। सब ठीक चल रहा है।",
        "हाँ, कल शाम से कोई दिक्कत नहीं है।",
        "धन्यवाद।"]},
    {"ticket": "TN-4452", "lang": "ta", "want": "disputed", "decide": None, "answers": [
        "ஆமா, சொல்லுங்க.",
        "இல்ல, தெரு விளக்கு இன்னும் எரியல.",
        "இல்ல, ராத்திரி முழுக்க இருட்டா தான் இருக்கு.",
        "சரி, நன்றி."]},
    {"ticket": "TN-4468", "lang": "te", "want": "confirmed", "decide": None, "answers": [
        "అవును, చెప్పండి.",
        "అవును, మీటర్ మార్చారు.",
        "అవును, మీటర్ బాక్స్ సీల్ చేశారు.",
        "అవును, కరెంట్ వస్తోంది. ధన్యవాదాలు."]},
    {"ticket": "TN-4484", "lang": "hi", "want": "disputed", "decide": None, "answers": [
        "हाँ, बोलिए।",
        "नहीं, अभी भी एक फेज़ नहीं आ रहा। मोटर नहीं चल रही।",
        "नहीं, उन्होंने गलत खंभे पर काम किया। खराबी मंदिर वाले खंभे पर है।",
        "ठीक है, धन्यवाद।"]},
]
WORK_NOTES = {"TN-4471": "Phase restored at gate pole", "TN-4478": "Burnt meter replaced, sealed",
              "TN-4460": "Fuse replaced at the DP, supply restored", "TN-4452": "Street light lamp replaced",
              "TN-4468": "Meter replaced and sealed", "TN-4484": "Jumper replaced at the transformer pole",
              "TN-4487": "Service wire reconnected at the pole", "TN-4475": "Supply restored after cable joint"}
READY_TO_CALL = ["TN-4487", "TN-4475"]   # work done, SAAKSHI has not called yet (the live demo call)
NEW = [  # registered this morning; one still waiting for a crew
    {"consumer_name": "Meena S", "language": "ta", "type": "NO_SUPPLY", "address_hint": "12, Taramani Link Road, Velachery",
     "description": "No power since morning", "assign": False},
    {"consumer_name": "Joseph D", "language": "en", "type": "STREET_LIGHT", "address_hint": "Lattice Bridge Road, Adyar",
     "description": "Street light off for three days", "assign": True},
    {"consumer_name": "Kavitha R", "language": "ta", "type": "METER_FAULT", "address_hint": "Bharathi Nagar, Tambaram",
     "description": "Meter display blank", "assign": True},
]


def clip(lang, text, name):
    aiff, wav = os.path.join(WORK, f"{name}.aiff"), os.path.join(WORK, f"{name}.wav")
    subprocess.run(["say", "-v", VOICE[lang], "-r", "165", "-o", aiff, text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True)
    with wave.open(wav) as w:
        pcm = w.readframes(w.getnframes())
    return [pcm[i:i + 3200] for i in range(0, len(pcm), 3200)]


class Sink(live_session.AudioSink):
    async def play(self, pcm):
        pass


async def run_call(spec):
    clips = [clip(spec["lang"], a, f"{spec['ticket']}-{i}") for i, a in enumerate(spec["answers"])]
    silence = b"\x00\x00" * 1600
    live = live_session.LiveCall(spec["ticket"], "browser", Sink())
    live.call.update(test_call=True, voice=f"synthetic voice: macOS {VOICE[spec['lang']]} ({spec['lang']})")
    task = asyncio.create_task(live.run())
    t0, answered, quiet = time.monotonic(), 0, None
    while not task.done() and time.monotonic() - t0 < 150:
        agent_lines = sum(1 for t in live.call["transcript"] if t["role"] == "agent")
        idle = (not live._turn_open) and time.monotonic() > live._play_until + 0.3
        if idle and answered < len(clips) and agent_lines > answered:
            quiet = quiet or time.monotonic()
            if time.monotonic() - quiet > 0.9:            # agent finished its question: answer it
                for f in clips[answered]:
                    await live.push_audio(f)
                    await asyncio.sleep(0.1)
                answered, quiet = answered + 1, None
                continue
        else:
            quiet = None
        await live.push_audio(silence)
        await asyncio.sleep(0.1)
    if not task.done():
        await live.hangup()
    await asyncio.wait_for(task, 40)
    return live.call


def main():
    os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)
    for f in os.listdir(os.path.join(OUT, "audio")):
        os.remove(os.path.join(OUT, "audio", f))
    c = TestClient(app, headers=SUP)
    report = []
    for spec in CALLS:
        tid = spec["ticket"]
        c.post(f"/api/tickets/{tid}/work-done", json={"officer_note": WORK_NOTES[tid]}).raise_for_status()
        c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"}).raise_for_status()
        for attempt in (1, 2):
            subtitles._client = None  # its HTTP session belongs to the previous call's event loop
            call = asyncio.run(run_call(spec))
            outcomes = {k: e["outcome"] for k, e in call.get("evidence", {}).items()}
            ok = not call.get("error") and call.get("review_id")
            print(f"{tid} [{spec['lang']}] attempt {attempt}: error={call.get('error')} outcomes={outcomes} "
                  f"reply_ms={call.get('latency_ms')}", flush=True)
            if ok:
                break
            c.post(f"/api/dev/tickets/{tid}/reset", headers=SUP)  # failed call: back to ready, try once more
            c.post(f"/api/tickets/{tid}/work-done", json={"officer_note": WORK_NOTES[tid]})
            c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"})
        got = set(outcomes.values())
        matched = got == {"confirmed"} if spec["want"] == "confirmed" else "disputed" in got
        report.append({"ticket": tid, "lang": spec["lang"], "want": spec["want"], "got": outcomes,
                       "as_expected": matched, "call": call["id"]})
        if spec["decide"] and call.get("review_id"):
            c.post(f"/api/reviews/{call['review_id']}/decision", headers=SUP,
                   json={"decision": spec["decide"], "supervisor": SUPERVISOR,
                         "note": ""}).raise_for_status()
    for tid in READY_TO_CALL:
        c.post(f"/api/tickets/{tid}/work-done", json={"officer_note": WORK_NOTES[tid]}).raise_for_status()
    for n in NEW:
        t = c.post("/api/tickets", json={k: v for k, v in n.items() if k != "assign"}).json()
        if n["assign"]:
            c.post(f"/api/tickets/{t['id']}/assign").raise_for_status()
    s = store.get_store()
    s.persist()
    with open(os.environ["STORE_SNAPSHOT"], encoding="utf-8") as f:
        snap = json.load(f)
    snap["about"] = ("Demo seed built by scripts/make_demo_seed.py. Calls are real Gemini Live test calls through "
                     "the SAAKSHI ADK agent with a synthetic consumer voice; decisions by 'Section supervisor' through the decision API.")
    snap["report"] = report
    with open(os.path.join(OUT, "seed.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("statuses:", {t["id"]: t["status"] for t in s.list_tickets()})


if __name__ == "__main__":
    main()
