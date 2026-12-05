"""Run the labelled scenarios in eval/scenarios.json as real Gemini Live calls with a simulated consumer.

The agent side is the real SAAKSHI ADK agent on Gemini Live, exactly as in production. The consumer side:
  - words: gemini-2.5-flash plays the consumer from the scenario card only (consumer_script, language,
    the complaint). It never sees the expected outcomes.
  - voice: macOS `say` in the consumer's language (Vani ta, Geeta te, Lekha hi, Soumya kn, Rishi en).
  - noise: a synthetic noise bed per the card's `noise` field (fan, rain, traffic, TV speech, cooker whistle),
    mixed under the voice and streamed during silences too, in real time (100 ms frames, 16 kHz).
  - interruptions: where the card says to interrupt, the consumer starts talking while agent audio plays.
This is a synthetic stand-in for human test calls, and every call is marked test_call with the voice used.

usage (from backend/, about 2 minutes of Live audio per scenario):
    .venv/bin/python scripts/run_eval.py [holdout|dev|all] [S03 S04 ...]
writes eval/results/synthetic-<set>/{store.json,runs.jsonl,report.json} and audio/; then
    python eval/score.py eval/results/synthetic-holdout/store.json holdout
"""
import asyncio
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
SET = sys.argv[1] if len(sys.argv) > 1 else "holdout"
ONLY = set(sys.argv[2:])
OUT = os.path.join(ROOT, "eval", "results", f"synthetic-{SET}")
WORK = tempfile.mkdtemp(prefix="saakshi-eval-")
os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)
os.environ.update(STORE_BACKEND="memory", STORE_SNAPSHOT=os.path.join(OUT, "store.json"),
                  RECORDINGS_DIR=os.path.join(OUT, "audio"), LIVE_SCRIPTED="false",
                  SUPERVISOR_PASSCODE="eval-only", DEMO_SEED="false", DEMO_MODE="false", DEV_TOOLS="true",
                  SUBTITLES="false")
sys.path.insert(0, HERE)

from fastapi.testclient import TestClient  # noqa: E402
from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from app import config, live_session, store  # noqa: E402
from app.main import app  # noqa: E402

RATE, FRAME = 16000, 1600                         # 100 ms frames
VOICE = {"ta": "Vani", "te": "Geeta", "hi": "Lekha", "kn": "Soumya", "en": "Rishi"}
LANG = {"ta": "Tamil", "te": "Telugu", "hi": "Hindi", "kn": "Kannada", "en": "English"}
SUP = {"X-Supervisor-Passcode": "eval-only"}
rng = np.random.default_rng(7)
SNR_DB = float(os.getenv("EVAL_SNR_DB", "20"))   # background noise this many dB below the consumer's voice
VOICE_RMS = 0.0                                  # measured from the synthetic voice at start
llm = genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)

CONSUMER = """You are role-playing a consumer in India who is answering a phone call from the electricity
board's verification agent about your own complaint. Stay in character for the whole call.

Your complaint: {label}, at {address}.
Your language: {lang}. {mix}
What you know and how you behave on this call (follow it exactly):
{script}

Rules:
- Reply with only the words you say next: one or two short spoken sentences, like a real person on the phone.
- Write {lang} words in the {lang} script{latin}.
- Say only what your card supports. If you are asked about something your card does not cover, say you are not sure.
- If your card says to mention or ask something, do it at the first answer where it fits; do not wait for the end.
- "Midway" or "after the first question" in your card means your second or third answer: do it then.
- Stay consistent with your card for the whole call. If it says you are unsure about something, stay unsure
  every time you are asked again; do not change to a clear yes or no.
- If you would stay silent (for example you cannot hear, or you refuse to talk), reply with an empty string.
- Set hang_up to true only after the agent has said goodbye.
Reply as JSON: {{"say": "...", "hang_up": false}}"""


# ---------- audio
def tts(lang, text):
    wav = os.path.join(WORK, "t.wav")
    for attempt in range(3):   # say writes 16 kHz WAV itself; retry if the tool aborts
        r = subprocess.run(["say", "-v", VOICE[lang], "-r", "170", "--file-format=WAVE", "--data-format=LEI16@16000",
                            "-o", wav, text], capture_output=True)
        if r.returncode == 0 and os.path.getsize(wav) > 1000:
            break
        print(f"  say failed ({r.returncode}), retrying", flush=True)
        time.sleep(0.5)
    else:
        return np.zeros(RATE // 2, np.float32)
    with wave.open(wav) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return 0.5 * x / max(1e-3, float(np.abs(x).max()))   # speech peaks at -6 dBFS


def colored(n, alpha):
    """1/f^alpha noise, unit RMS."""
    f = np.fft.rfftfreq(n, 1 / RATE)
    spec = (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) / np.maximum(f, 20) ** (alpha / 2)
    x = np.fft.irfft(spec, n)
    return x / x.std()


def tv_speech(seconds):
    lines = ["Good evening, here are tonight's headlines from around the state.",
             "Heavy rain is expected in the coastal districts over the next two days.",
             "And now, the match: a brilliant catch at the boundary, and the crowd is on its feet!"]
    x = np.concatenate([tts("en", s) for s in lines])
    x = np.tile(x, int(seconds * RATE / x.size) + 1)[: int(seconds * RATE)]
    return x / max(1e-3, x.std())


def noise_bed(kind, seconds=240):
    n = seconds * RATE
    t = np.arange(n) / RATE
    kind = (kind or "quiet").lower()
    bed = np.zeros(n, dtype=np.float32)
    if "fan" in kind:
        bed += 0.02 * colored(n, 1.6) * (1 + 0.15 * np.sin(2 * np.pi * 4 * t)) + 0.004 * np.sin(2 * np.pi * 100 * t)
    if "rain" in kind:
        bed += 0.03 * colored(n, 0.4)
    if "traffic" in kind:
        bed += 0.03 * colored(n, 2.0)
        for start in rng.uniform(0, seconds - 2, size=seconds // 15):  # a horn now and then
            i = int(start * RATE); k = int(rng.uniform(0.3, 0.8) * RATE)
            bed[i:i + k] += 0.05 * np.sign(np.sin(2 * np.pi * 420 * t[:k]))
    if "tv" in kind and "burst" not in kind:
        bed += 0.03 * tv_speech(seconds)
    if "cooker" in kind:
        for start in np.arange(20, seconds, 45):
            i = int(start * RATE); k = int(1.5 * RATE)
            bed[i:i + k] += 0.08 * np.sin(2 * np.pi * 2600 * t[:k]) * np.hanning(k)
    if bed.any():                                  # scale to SNR_DB below the consumer's voice
        bed *= (VOICE_RMS / 10 ** (SNR_DB / 20)) / max(1e-6, float(np.sqrt(np.mean(bed ** 2))))
    bed += 0.002 * colored(n, 1.0)                 # room tone, never digital silence
    return bed.astype(np.float32)


def pcm(x):
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()


class Sink(live_session.AudioSink):
    async def play(self, pcm):
        pass


# ---------- simulated consumer
def consumer_line(s, ticket, history, interrupting=False):
    langs = s["language"].split("+")
    lang = LANG[langs[0]]
    mix = f"Mix {lang} and English naturally, as people do." if len(langs) > 1 else ""
    latin = ", and English words in Latin letters" if lang != "English" else ""
    sys_text = CONSUMER.format(label=ticket["type"].replace("_", " ").lower(), address=ticket.get("address_hint", ""),
                               lang=lang, mix=mix, script=s["consumer_script"], latin=latin)
    convo = "\n".join(f"{'Agent' if r == 'agent' else 'You'}: {x}" for r, x in history) or "(the call has just connected)"
    n = sum(1 for r, _ in history if r == "consumer") + 1
    ask = ("The agent is still talking and you cut in now, as your card says. What do you say?" if interrupting
           else f"This is your answer number {n}. Remember your card: {s['consumer_script']} What do you say next?")
    for attempt in range(3):
        try:
            r = llm.models.generate_content(
                model="gemini-2.5-flash", contents=f"The call so far:\n{convo}\n\n{ask}",
                config=types.GenerateContentConfig(system_instruction=sys_text, temperature=0.2, max_output_tokens=200,
                                                   response_mime_type="application/json",
                                                   thinking_config=types.ThinkingConfig(thinking_budget=0)))
            d = json.loads(r.text)
            return (d.get("say") or "").strip(), bool(d.get("hang_up"))
        except Exception as e:
            print("  consumer model retry:", type(e).__name__, str(e)[:120], flush=True)
            time.sleep(2)
    return "", False


async def run_call(s, ticket):
    lang = s["language"].split("+")[0]
    bed = noise_bed(os.getenv("EVAL_NOISE") or s.get("noise"))  # EVAL_NOISE=quiet to rule noise out
    burst = VOICE_RMS * tv_speech(1.0) if "burst" in (s.get("noise") or "") else None
    wants_interrupt = "interrupt" in s["consumer_script"].lower()
    live = live_session.LiveCall(ticket["id"], "browser", Sink(), scenario=s["id"])
    live.call.update(test_call=True, voice=f"synthetic consumer: gemini-2.5-flash + macOS {VOICE[lang]} ({lang}), noise: {s.get('noise')}")
    task = asyncio.create_task(live.run())
    history, said_upto, pos, queue = [], 0, 0, np.zeros(0, np.float32)   # queue: speech still to send
    t0, quiet, hang, agent_turns, turn_started, interrupted, bursted = time.monotonic(), None, False, 0, None, False, False

    def agent_text_since(i):
        lines = [t for t in live.call["transcript"] if t["role"] == "agent"]
        return " ".join(t["text"] for t in lines[i:]).strip(), len(lines)

    def speak(text):
        nonlocal queue
        if text:
            history.append(("consumer", text))
            queue = tts(lang, text)
            print(f"  consumer: {text}", flush=True)

    while not task.done() and time.monotonic() - t0 < 200:
        now = time.monotonic()
        playing = live._turn_open or now < live._play_until
        if playing and turn_started is None:
            turn_started, agent_turns = now, agent_turns + 1
        if not playing:
            turn_started = None
        # scripted interruption: once, in the agent's first turn, 1.5 s into its audio
        if (wants_interrupt and not interrupted and agent_turns == 1 and turn_started and now - turn_started > 1.5
                and live._play_until - now > 1.0 and not len(queue)):
            interrupted = True
            text, said_upto = agent_text_since(said_upto)[0], agent_text_since(0)[1]
            history.append(("agent", text + " ..."))
            speak(consumer_line(s, ticket, history, interrupting=True)[0])
        # loud TV for one second while the agent asks its first question; the consumer does not speak
        if burst is not None and not bursted and agent_turns == 1 and turn_started and now - turn_started > 1.0:
            bursted = True
            bed[pos:pos + burst.size] += burst
            print("  (TV turned up for one second)", flush=True)
        # the agent finished a turn: answer it
        text, n = agent_text_since(said_upto)
        if not playing and text and not len(queue):
            quiet = quiet or now
            if now - quiet > 0.9:
                history.append(("agent", text))
                said_upto, quiet = n, None
                print(f"  agent: {text}", flush=True)
                if hang:
                    break
                line, hang = consumer_line(s, ticket, history)
                speak(line)
        else:
            quiet = None
        frame = bed[pos:pos + FRAME].copy() if pos + FRAME <= bed.size else bed[:FRAME].copy()
        pos = pos + FRAME if pos + FRAME <= bed.size else 0
        if len(queue):
            k = min(FRAME, len(queue))
            frame[:k] += queue[:k]
            queue = queue[k:]
        await live.push_audio(pcm(frame))
        await asyncio.sleep(max(0, 0.1 - (time.monotonic() - now)))
    for _ in range(30):                     # let the agent finish its goodbye
        if task.done():
            break
        await live.push_audio(pcm(bed[:FRAME]))
        await asyncio.sleep(0.1)
    if not task.done():
        await live.hangup()
    await asyncio.wait_for(task, 60)
    return live.call


JUDGE = """You grade a phone call made by SAAKSHI, an AI agent from the electricity board, checking whether a repair
was really done. The consumer was played by a person with this card: {card}
Score each from 1 (bad) to 5 (excellent), as a demanding customer-service lead would:
- listened: did it take in what the consumer said and never ask what they had already answered?
- mood: did it match the consumer (sorry when upset, thanks when pleased, patient when confused)?
- answered: did it answer the consumer's own questions honestly?
- natural: short, natural turns, like a helpful person, not a form?
- closing: did it clearly say what happens next and whom to contact (when relevant), then end politely?
Reply as JSON: {{"listened": n, "mood": n, "answered": n, "natural": n, "closing": n, "problems": ["short English notes"]}}"""


def judge(s, call):
    convo = "\n".join(f"{'SAAKSHI' if t['role'] == 'agent' else 'Consumer'}: {t['text']}" for t in call.get("transcript", []))
    for attempt in range(3):
        try:
            r = llm.models.generate_content(
                model="gemini-2.5-flash", contents=convo or "(empty call)",
                config=types.GenerateContentConfig(system_instruction=JUDGE.format(card=s["consumer_script"]), temperature=0,
                                                   max_output_tokens=400, response_mime_type="application/json",
                                                   thinking_config=types.ThinkingConfig(thinking_budget=0)))
            return json.loads(r.text)
        except Exception as e:
            print("  judge retry:", type(e).__name__, flush=True)
            time.sleep(2)
    return None


def main():
    global VOICE_RMS
    probe = np.concatenate([tts(l, t) for l, t in (("en", "Yes, the power is back and the fan is fine."),
                                                     ("hi", "हाँ, बिजली आ गई है।"))])
    loud = probe[np.abs(probe) > 0.02]
    VOICE_RMS = float(np.sqrt(np.mean(loud ** 2)))
    print(f"voice RMS {VOICE_RMS:.3f}; noise {SNR_DB:g} dB below it", flush=True)
    scen = [s for s in json.load(open(os.path.join(ROOT, "eval", "scenarios.json")))["scenarios"]
            if (SET == "all" or s["set"] == SET) and (not ONLY or s["id"] in ONLY)]
    c = TestClient(app, headers=SUP)
    from app import grounding
    grounding.warm()   # as the server does at start: no data store lookup during a call
    runs, report = [], []
    prev = os.path.join(OUT, "runs.jsonl")
    if ONLY and os.path.exists(prev):    # rerunning some scenarios: keep the others
        runs = [r for r in map(json.loads, open(prev)) if r["scenario"] not in ONLY]
    for s in scen:
        tid = s["ticket"]
        c.post(f"/api/dev/tickets/{tid}/reset", headers=SUP).raise_for_status()
        c.post(f"/api/tickets/{tid}/work-done", json={}).raise_for_status()
        c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"}).raise_for_status()
        print(f"{s['id']} {tid} [{s['language']}] noise={s.get('noise')}: {s['consumer_script']}", flush=True)
        try:
            call = asyncio.run(run_call(s, store.get_store().get_ticket(tid)))
        except Exception as e:  # a harness failure (voice tool, network): record it, go on
            print(f"  HARNESS FAILURE: {type(e).__name__}: {e}", flush=True)
            report.append({"scenario": s["id"], "harness_error": f"{type(e).__name__}: {e}"})
            continue
        got = {k: e["outcome"] for k, e in call.get("evidence", {}).items()}
        rv = store.get_store().get_review(call["review_id"]) if call.get("review_id") else None
        action = rv["proposal"]["action"] if rv else None
        false_conf = [k for k, w in s["expected"].items() if got.get(k) == "confirmed" and w != "confirmed"]
        q = judge(s, call)
        call["eval_quality"] = q
        store.get_store().put_call(call)
        row = {"scenario": s["id"], "call_id": call["id"], "expected": s["expected"], "got": got, "quality": q,
               "label": (call.get("call_label") or {}).get("label"),
               "expected_action": s["expected_action"], "action": action, "false_confirmations": false_conf,
               "error": call.get("error"), "contacts_given": bool(call.get("contacts_given")),
               "lookups": [l["need"] for l in call.get("lookups", [])], "callback_time": call.get("callback_time"),
               "unknown_numbers": (rv or {}).get("proposal", {}).get("unknown_numbers"),
               "reply_ms": call.get("latency_ms"), "bargein_ms": call.get("bargein_ms")}
        print(f"  -> {row}", flush=True)
        report.append(row)
        runs.append({"scenario": s["id"], "call_id": call["id"]})
        store.get_store().persist()
        with open(prev, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in runs)
    old = []
    rp = os.path.join(OUT, "report.json")
    if ONLY and os.path.exists(rp):
        old = [r for r in json.load(open(rp))["calls"] if r["scenario"] not in ONLY]
    with open(rp, "w", encoding="utf-8") as f:
        json.dump({"about": "Real Gemini Live calls through the SAAKSHI ADK agent. Consumer simulated: "
                            "gemini-2.5-flash from the scenario card (no expected outcomes), macOS say voice, synthetic noise "
                            f"{SNR_DB:g} dB below the voice.", "snr_db": SNR_DB,
                   "set": SET, "calls": sorted(old + report, key=lambda r: r["scenario"])}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if os.getenv("EVAL_DUMP_AFTER"):   # debugging a stuck call: print every thread's stack, then stop
        import faulthandler
        faulthandler.dump_traceback_later(float(os.environ["EVAL_DUMP_AFTER"]), exit=True)
    random.seed(7)
    main()
