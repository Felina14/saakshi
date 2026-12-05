"""SAAKSHI API: tickets, verification calls, supervisor review, metrics."""
import asyncio
import json
import os
import threading
import statistics

import logging
from contextlib import asynccontextmanager


from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import assistant, audit, auth, commit, complaints, history, config, discom, exotel, grounding, monitor
from .recording import recording_path
from .live_session import AudioSink, LiveCall
from .store import AlreadyDecided, VersionConflict, get_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("saakshi")


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=grounding.warm, daemon=True).start()  # data store lookups off the first call
    threading.Thread(target=get_store, daemon=True).start()       # open the store now (DEMO_SEED loads into an empty database)
    yield
    persist = getattr(get_store(), "persist", None)  # save the memory store snapshot on shutdown
    if persist:
        persist()


app = FastAPI(title="SAAKSHI", lifespan=lifespan)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(ROOT, "frontend")
SCENARIOS = os.path.join(ROOT, "eval", "scenarios.json")
RUNS = os.path.join(ROOT, "eval", "results", "runs.jsonl")


def load_scenarios() -> dict:
    try:
        with open(SCENARIOS, encoding="utf-8") as f:
            return {s["id"]: s for s in json.load(f)["scenarios"]}
    except (OSError, ValueError, KeyError):
        return {}


def labelled_runs() -> dict:
    """call_id -> scenario id, from calls tagged in the console and from eval/results/runs.jsonl."""
    out = {c["id"]: c["scenario"] for c in get_store().list_calls() if c.get("scenario")}
    try:
        with open(RUNS, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out.setdefault(r["call_id"], r["scenario"])
    except (OSError, ValueError, KeyError):
        pass
    return out


class Resolve(BaseModel):
    officer_note: str = ""
    channel: str = "browser"  # browser | phone


class Decision(BaseModel):
    decision: str  # approve | reject
    supervisor: str = ""  # ignored for signed-in users: the decider is the account (dev scripts may label it)
    note: str = ""


@app.get("/api/health")
def health():
    return {"ok": True, "model": config.LIVE_MODEL, "store": config.STORE_BACKEND,
            "exotel": config.exotel_configured(), "sms": config.sms_configured(), "dev_tools": config.DEV_TOOLS,
            "live": "scripted" if (config.DEV_TOOLS and config.LIVE_SCRIPTED) else "gemini",
            "grounding": "gemini-enterprise" if config.SEARCH_SERVING_CONFIG else "local",
            "demo_mode": config.DEMO_MODE, "demo_seed": config.DEMO_SEED,
            "demo_phone": config.DEMO_PHONE[-4:] if config.DEMO_PHONE else "",
            "discom": discom.get(), "signin": _signin()}


def _signin() -> dict:
    """What the sign-in page needs: the public browser key and, when SHOW_LOGINS is on, the two test logins."""
    logins = []
    if config.SHOW_LOGINS:
        pw = {"l1": config.L1_PASSWORD, "supervisor": config.SUPERVISOR_PASSWORD}
        logins = [{"role": u["role"], "role_label": auth.ROLES[u["role"]], "email": u["email"], "password": pw[u["role"]]}
                  for u in auth.users().values() if pw.get(u["role"])]
    return {"api_key": config.IDP_API_KEY, "logins": logins}


@app.get("/api/me")
def me(user: dict = Depends(auth.current_user)):
    return user


@app.get("/api/tickets", dependencies=[Depends(auth.current_user)])
def tickets():
    return sorted(get_store().list_tickets(), key=lambda t: t["opened_at"], reverse=True)


@app.get("/api/tickets/{tid}/checklist", dependencies=[Depends(auth.current_user)])
def ticket_checklist(tid: str):
    t = get_store().get_ticket(tid)
    if not t:
        raise HTTPException(404, "Ticket not found")
    return grounding.get_checklist(t["type"], t["connection"])


class NewComplaint(BaseModel):
    consumer_name: str
    phone: str = ""
    language: str = Field(default_factory=lambda: discom.get()["default_language"])
    type: str
    connection: str = "single_phase"
    address_hint: str
    description: str = ""


class WorkDone(BaseModel):
    officer_note: str = ""


class StartCall(BaseModel):
    channel: str = "browser"  # browser | phone


def _lifecycle(fn, *a):
    try:
        return fn(*a)
    except KeyError:
        raise HTTPException(404, "Ticket not found")
    except complaints.LifecycleError as e:
        raise HTTPException(409, str(e))


# ---- simulated complaint system: register, assign, work done (none of these closes or reopens a ticket)
# In TNPDCL these happen in Minnagam, not in SAAKSHI. Here they only feed the demo: register and assign
# need DEV_TOOLS (local); "work done" is also open in DEMO_MODE, to show a job arriving for the L1 to call.
def _simulator(allow_demo: bool = False):
    if not (config.DEV_TOOLS or (allow_demo and config.DEMO_MODE)):
        raise HTTPException(403, f"Complaints come from the complaint system ({discom.get()['complaint_system']}), not from SAAKSHI.")


@app.post("/api/tickets", dependencies=[Depends(auth.current_user)])
def new_complaint(body: NewComplaint):
    _simulator()
    try:
        return complaints.register(**body.model_dump())
    except complaints.LifecycleError as e:
        raise HTTPException(400, str(e))


@app.post("/api/tickets/{tid}/assign", dependencies=[Depends(auth.current_user)])
def assign(tid: str):
    _simulator()
    return _lifecycle(complaints.assign, tid)


@app.post("/api/tickets/{tid}/work-done", dependencies=[Depends(auth.require("l1"))])
def work_done(tid: str, body: WorkDone):
    _simulator(allow_demo=True)
    return _lifecycle(complaints.work_done, tid, body.officer_note)


@app.post("/api/tickets/{tid}/call")
async def start_call(tid: str, body: StartCall, user: dict = Depends(auth.require("l1"))):
    """SAAKSHI calls the consumer: in this browser (the tester answers), or on the phone through Exotel."""
    if body.channel == "phone" and not config.exotel_configured():
        raise HTTPException(400, "Exotel is not configured. Use channel=browser or set the EXOTEL_* variables.")
    t = _lifecycle(complaints.ready_to_call, tid)
    audit.record(tid, "call_requested", "Asked SAAKSHI to call the consumer"
                 + (" on the phone." if body.channel == "phone" else " (browser test call)."), auth.actor(user))
    if body.channel == "phone":
        return {"ticket": t, **(await exotel.place_call(t))}
    return {"ticket": t, "ws": f"/ws/browser?ticket={tid}"}


@app.post("/api/tickets/{tid}/resolve")
async def resolve(tid: str, body: Resolve, user: dict = Depends(auth.require("l1"))):
    """Shortcut for evals: work done, then call."""
    if body.channel == "phone" and not config.exotel_configured():
        raise HTTPException(400, "Exotel is not configured. Use channel=browser or set the EXOTEL_* variables.")
    _lifecycle(complaints.work_done, tid, body.officer_note)
    return await start_call(tid, StartCall(channel=body.channel), user)


@app.get("/api/crews", dependencies=[Depends(auth.current_user)])
def crews():
    return complaints._crews()


@app.get("/api/reviews", dependencies=[Depends(auth.current_user)])
def reviews(status: str | None = "PENDING"):
    store = get_store()
    out = []
    status = None if status in (None, "", "all") else status
    for r in sorted(store.list_reviews(status), key=lambda r: r["created_at"], reverse=True):
        r["call"] = store.get_call(r["call_id"])
        r["ticket"] = store.get_ticket(r["ticket_id"])
        _with_history(r)
        out.append(r)
    return out


def _with_history(review: dict | None) -> dict | None:
    """Proposals made before the repeat-complaint check existed get it at read time (display only)."""
    if review and "history" not in review["proposal"]:
        review["proposal"]["history"] = history.for_ticket(review.get("ticket") or get_store().get_ticket(review["ticket_id"]) or {})
    return review


@app.post("/api/reviews/{rid}/decision")
def decision(rid: str, body: Decision, user: dict = Depends(auth.require("supervisor"))):
    if body.decision not in ("approve", "reject"):
        raise HTTPException(400, "decision must be approve or reject")
    try:
        return commit.decide(rid, body.decision, auth.actor(user, body.supervisor), body.note)
    except KeyError:
        raise HTTPException(404, "Review not found")
    except (VersionConflict, AlreadyDecided) as e:
        raise HTTPException(409, str(e))


class Message(BaseModel):
    text: str = ""
    supervisor: str = ""


@app.post("/api/reviews/{rid}/message")
async def send_message(rid: str, body: Message, user: dict = Depends(auth.require("supervisor"))):
    who = auth.actor(user, body.supervisor)
    """Send the drafted SMS to the consumer. Only after a decision, only by a supervisor, at most once."""
    store = get_store()
    r = store.get_review(rid)
    if not r:
        raise HTTPException(404, "Review not found")
    msg = r.get("message")
    if r["status"] not in ("APPROVED", "REJECTED") or not msg:
        raise HTTPException(409, "Decide the review before messaging the consumer")
    if msg["status"] == "SENT":
        raise HTTPException(409, "This message was already sent")
    text = body.text.strip() or msg["text"]
    if len(text) > 1000:
        raise HTTPException(400, "Message is too long")
    if not config.sms_configured():
        raise HTTPException(400, "SMS is not set up: add EXOTEL_SMS_SENDER and the EXOTEL_ keys")
    t = store.get_ticket(r["ticket_id"])
    try:
        sid = await exotel.send_sms(t["phone"], text)
    except Exception as e:
        log.exception("review %s: SMS failed", rid)
        msg.update({"status": "FAILED", "error": f"{type(e).__name__}: {e}"[:240], "text": text})
        store.update_review(rid, {"message": msg})
        audit.record(t["id"], "message_failed", "SMS to the consumer failed.", who, review_id=rid,
                     error=msg["error"])
        raise HTTPException(502, "The SMS provider refused the message. Check the server log.")
    msg.update({"status": "SENT", "text": text, "sent_at": audit.now_iso(), "sent_by": who, "sid": sid})
    r = store.update_review(rid, {"message": msg})
    audit.record(t["id"], "message_sent", f"SMS sent to the consumer: \"{text}\"", who, review_id=rid,
                 language=msg["language"])
    commit._persist(store)
    return r


@app.get("/api/audit", dependencies=[Depends(auth.current_user)])
def audit_log(ticket_id: str | None = None):
    return get_store().list_audit(ticket_id or None)


@app.get("/api/live", dependencies=[Depends(auth.current_user)])
def live_calls():
    return monitor.active()


@app.post("/api/reviews/bulk-approve-clean")
def bulk(body: Decision, user: dict = Depends(auth.require("supervisor"))):
    return commit.bulk_approve_clean(auth.actor(user, body.supervisor))


@app.post("/api/dev/tickets/{tid}/reset", dependencies=[Depends(auth.require("supervisor"))])
def dev_reset(tid: str):
    if not config.DEV_TOOLS:
        raise HTTPException(404, "Not found")
    try:
        return commit.reset_ticket(tid)
    except KeyError:
        raise HTTPException(404, "Ticket not found")


@app.get("/api/scenarios", dependencies=[Depends(auth.current_user)])
def scenarios():
    return list(load_scenarios().values())


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/api/assistant", dependencies=[Depends(auth.current_user)])
async def ask_assistant(body: Question):
    """Read-only questions over complaints, calls and documents (app/assistant.py)."""
    store = get_store()
    ids = {c["id"] for c in store.list_calls() if not c.get("scripted")}
    try:
        return await assistant.ask(body.question.strip(), store, crew_scorecard(store, ids))
    except Exception as e:
        log.warning("assistant failed: %s: %s", type(e).__name__, str(e)[:200])
        raise HTTPException(503, "The assistant is not available right now.")


@app.get("/api/tickets/{tid}/calls", dependencies=[Depends(auth.current_user)])
def ticket_calls(tid: str):
    """Read-only: every finished SAAKSHI call on this ticket, newest first, with its review (proposal,
    decision, message). For the complaint view; both roles may read it, neither can change anything here."""
    store = get_store()
    if not store.get_ticket(tid):
        raise HTTPException(404, "Ticket not found")
    done = [c for c in store.list_calls() if c["ticket_id"] == tid and c.get("ended_at")]
    return [{"call": c, "review": _with_history(store.get_review(c["review_id"])) if c.get("review_id") else None}
            for c in sorted(done, key=lambda c: c["started_at"], reverse=True)]


@app.get("/api/calls", dependencies=[Depends(auth.current_user)])
def calls():
    keep = ("id", "ticket_id", "channel", "started_at", "ended_at", "scenario", "scripted", "error",
            "language_used", "language_detected", "review_id", "callback_time")
    return [{k: c.get(k) for k in keep} for c in sorted(get_store().list_calls(), key=lambda c: c["started_at"])]


@app.get("/api/calls/{cid}/audio", dependencies=[Depends(auth.current_user)])
def call_audio(cid: str):
    path = recording_path(cid)
    if not path:
        raise HTTPException(404, "No recording for this call")
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/calls/{cid}", dependencies=[Depends(auth.current_user)])
def call(cid: str):
    c = get_store().get_call(cid)
    if not c:
        raise HTTPException(404, "Call not found")
    return c


def percentile(values, p):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


@app.get("/api/metrics", dependencies=[Depends(auth.current_user)])
def metrics(include_scripted: bool = False):
    """Measured numbers for the Results screen. Scripted dev calls are excluded unless asked for."""
    store = get_store()
    calls = [c for c in store.list_calls() if include_scripted or not c.get("scripted")]
    ids = {c["id"] for c in calls}
    lat = [ms for c in calls for ms in c.get("latency_ms", [])]
    barge = [ms for c in calls for ms in c.get("bargein_ms", [])]
    # the judges' ask is speed on a live phone line: real Exotel calls, kept apart from simulated test calls
    phone = [c for c in calls if c.get("channel") == "phone"]
    plat = [ms for c in phone for ms in c.get("latency_ms", [])]
    pbarge = [ms for c in phone for ms in c.get("bargein_ms", [])]
    try:
        with open(os.path.join(config.DATA_DIR, "eval_summary.json"), encoding="utf-8") as f:
            eval_summary = json.load(f)
    except (OSError, ValueError):
        eval_summary = None
    by_action, by_lang = {}, {}
    for r in store.list_reviews(None):
        if r["status"] != "SUPERSEDED" and r["call_id"] in ids:
            a = r["proposal"]["action"]
            by_action[a] = by_action.get(a, 0) + 1
    by_day = {}
    for c in calls:
        by_day[c["started_at"][:10]] = by_day.get(c["started_at"][:10], 0) + 1
    for c in calls:
        lang = c.get("language_used") or (store.get_ticket(c["ticket_id"]) or {}).get("language", "unknown")
        by_lang[lang] = by_lang.get(lang, 0) + 1
    # false confirmations: agent said "confirmed" where the labelled scenario expects something else
    scen, runs = load_scenarios(), labelled_runs()
    labelled = {"calls": 0, "items": 0, "false_confirmations": 0, "holdout_calls": 0, "holdout_false_confirmations": 0}
    for c in calls:
        s = scen.get(runs.get(c["id"], ""))
        if not s:
            continue
        fc = sum(1 for k, want in s["expected"].items()
                 if c.get("evidence", {}).get(k, {}).get("outcome") == "confirmed" and want != "confirmed")
        labelled["calls"] += 1
        labelled["items"] += len(s["expected"])
        labelled["false_confirmations"] += fc
        if s["set"] == "holdout":
            labelled["holdout_calls"] += 1
            labelled["holdout_false_confirmations"] += fc
    return {"calls": len(calls), "failed_calls": sum(1 for c in calls if c.get("error")),
            "includes_scripted": include_scripted, "scripted_calls": sum(1 for c in calls if c.get("scripted")),
            "false_cutoffs": sum(c.get("false_cutoffs", 0) for c in calls),
            "latency_samples": len(lat), "latency_p50_ms": percentile(lat, 50), "latency_p95_ms": percentile(lat, 95),
            "latency_mean_ms": round(statistics.mean(lat)) if lat else None,
            "bargein_samples": len(barge), "bargein_p50_ms": percentile(barge, 50),
            "bargein_p95_ms": percentile(barge, 95), "labelled": labelled,
            "latency_all_ms": sorted(lat), "bargein_all_ms": sorted(barge),
            "phone_calls": len(phone), "phone_latency_samples": len(plat), "phone_latency_p50_ms": percentile(plat, 50),
            "phone_latency_p95_ms": percentile(plat, 95), "phone_latency_all_ms": sorted(plat),
            "phone_bargein_samples": len(pbarge), "phone_bargein_p95_ms": percentile(pbarge, 95), "eval": eval_summary,
            "outcomes": by_action, "languages": by_lang, "by_day": dict(sorted(by_day.items())),
            "crews": crew_scorecard(store, ids)}


def crew_scorecard(store, call_ids: set) -> list[dict]:
    """Per lineman: jobs marked done that SAAKSHI checked, and how many the consumer said were not fixed.
    A high 'not fixed' share means 'work done' from that crew is often not done."""
    rows = {}
    for r in store.list_reviews(None):
        if r["status"] == "SUPERSEDED" or r["call_id"] not in call_ids:
            continue
        t = store.get_ticket(r["ticket_id"]) or {}
        key = (t.get("section") or "-", t.get("lineman") or "Unassigned")
        row = rows.setdefault(key, {"section": key[0], "lineman": key[1], "checked": 0, "fixed": 0, "not_fixed": 0,
                                     "unclear": 0, "not_attended": 0, "tickets_not_fixed": []})
        if (r["proposal"].get("call_label") or {}).get("label") == "not_attended":
            row["not_attended"] += 1
        row["checked"] += 1
        p = r["proposal"]
        if p["action"] == "CLOSE":
            row["fixed"] += 1
        elif "disputed" in p.get("items", {}).values():
            row["not_fixed"] += 1
            row["tickets_not_fixed"].append(r["ticket_id"])
        else:
            row["unclear"] += 1
    return sorted(rows.values(), key=lambda x: (-x["not_attended"], -x["not_fixed"], x["section"], x["lineman"]))


# ---- browser test calls: mic audio as 16 kHz PCM16 binary frames, agent audio back as 24 kHz PCM16
class BrowserSink(AudioSink):
    def __init__(self, ws: WebSocket):
        self.ws = ws

    async def play(self, pcm24k: bytes):
        await self.ws.send_bytes(pcm24k)

    async def clear(self):
        await self.ws.send_text(json.dumps({"type": "clear"}))

    async def event(self, payload: dict):
        try:
            await self.ws.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception:
            pass


@app.websocket("/ws/browser")
async def ws_browser(ws: WebSocket, ticket: str, scenario: str | None = None,
                     user: dict | None = Depends(auth.ws_user)):
    await ws.accept()
    if not user or user["role"] not in ("l1", "dev"):
        await ws.close(code=4403, reason="Sign in as L1 support to start a call")
        return
    live = LiveCall(ticket, "browser", BrowserSink(ws), scenario=scenario or None)
    task = asyncio.create_task(live.run())
    try:
        while not task.done():
            msg = await ws.receive()
            if msg.get("bytes"):
                await live.push_audio(msg["bytes"])
            elif msg.get("text") and json.loads(msg["text"]).get("type") == "hangup":
                break
            elif msg.get("type") == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    finally:
        await live.hangup()
        await task


def _shape(v, depth=0):
    """Keys and value types of an Exotel message; short strings kept, audio payloads reduced to a length."""
    if isinstance(v, dict) and depth < 3:
        return {k: (f"<{len(x)} chars>" if k == "payload" and isinstance(x, str) else _shape(x, depth + 1))
                for k, x in v.items()}
    if isinstance(v, str):
        if sum(c.isdigit() for c in v) >= 8 and len(v) <= 16:
            return "<number>"  # phone numbers stay out of the logs
        return v if len(v) <= 40 else f"<{len(v)} chars>"
    return v


@app.websocket("/ws/exotel")
async def ws_exotel(ws: WebSocket):
    await ws.accept()
    sink = exotel.ExotelSink(ws)
    live, task, seen_media = None, None, False
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            ev = msg.get("event")
            if ev != "media" or not seen_media:
                # message shape only (never audio), to check field names against a real Exotel call
                log.info("exotel event %s: %s", ev, _shape(msg))
                seen_media = seen_media or ev == "media"
            if ev == "start":
                sink.stream_sid = msg.get("stream_sid") or msg.get("streamSid")
                tid = exotel.ticket_from_start(msg)
                if not tid:
                    log.warning("exotel stream %s: no ticket in start message; closing", sink.stream_sid)
                    await ws.close()
                    return
                live = LiveCall(tid, "phone", sink)
                task = asyncio.create_task(live.run())
            elif ev == "media" and live:
                await live.push_audio(exotel.decode_media(msg))
            elif ev == "stop":
                break
    except (WebSocketDisconnect, RuntimeError):
        pass  # Exotel hung up, or we closed the stream after the goodbye
    finally:
        sink.closed = True
        if live:
            await live.hangup()
            await task


@app.websocket("/ws/watch")
async def ws_watch(ws: WebSocket, ticket: str, user: dict | None = Depends(auth.ws_user)):
    """Read-only live view of whatever call is running for this ticket (phone calls included)."""
    await ws.accept()
    if not user:
        await ws.close(code=4401, reason="Sign in first")
        return
    q = monitor.watch(ticket)
    try:
        await ws.send_text(json.dumps({"type": "snapshot", "call": monitor.snapshot(ticket)}, ensure_ascii=False))
        while True:
            await ws.send_text(json.dumps(await q.get(), ensure_ascii=False))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        monitor.unwatch(ticket, q)


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND, "index.html"))


if os.path.isdir(FRONTEND):
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
