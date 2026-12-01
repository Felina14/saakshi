"""SAAKSHI API: tickets, verification calls, supervisor review, metrics."""
import asyncio
import json
import os
import statistics

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import commit, config, exotel
from .live_session import AudioSink, LiveCall
from .store import AlreadyDecided, VersionConflict, get_store

app = FastAPI(title="SAAKSHI")
FRONTEND = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "frontend")


class Resolve(BaseModel):
    officer_note: str = ""
    channel: str = "browser"  # browser | phone


class Decision(BaseModel):
    decision: str  # approve | reject
    supervisor: str
    note: str = ""


@app.get("/api/health")
def health():
    return {"ok": True, "model": config.LIVE_MODEL, "store": config.STORE_BACKEND,
            "exotel": config.exotel_configured(), "grounding": "gemini-enterprise" if config.SEARCH_SERVING_CONFIG else "local"}


@app.get("/api/tickets")
def tickets():
    return sorted(get_store().list_tickets(), key=lambda t: t["opened_at"], reverse=True)


@app.post("/api/tickets/{tid}/resolve")
async def resolve(tid: str, body: Resolve):
    store = get_store()
    t = store.get_ticket(tid)
    if not t:
        raise HTTPException(404, "Ticket not found")
    changes = {"status": "AWAITING_VERIFICATION"}
    if body.officer_note:
        changes["officer_note"] = body.officer_note
    t = store.update_ticket(tid, t["version"], changes)
    if body.channel == "phone":
        if not config.exotel_configured():
            raise HTTPException(400, "Exotel is not configured. Use channel=browser or set the EXOTEL_* variables.")
        return {"ticket": t, **(await exotel.place_call(t))}
    return {"ticket": t, "ws": f"/ws/browser?ticket={tid}"}


@app.get("/api/reviews")
def reviews(status: str | None = "PENDING"):
    store = get_store()
    out = []
    status = None if status in (None, "", "all") else status
    for r in sorted(store.list_reviews(status), key=lambda r: r["created_at"], reverse=True):
        r["call"] = store.get_call(r["call_id"])
        r["ticket"] = store.get_ticket(r["ticket_id"])
        out.append(r)
    return out


@app.post("/api/reviews/{rid}/decision")
def decision(rid: str, body: Decision):
    if body.decision not in ("approve", "reject"):
        raise HTTPException(400, "decision must be approve or reject")
    try:
        return commit.decide(rid, body.decision, body.supervisor, body.note)
    except KeyError:
        raise HTTPException(404, "Review not found")
    except (VersionConflict, AlreadyDecided) as e:
        raise HTTPException(409, str(e))


@app.post("/api/reviews/bulk-approve-clean")
def bulk(body: Decision):
    return {"approved": commit.bulk_approve_clean(body.supervisor)}


@app.get("/api/calls/{cid}")
def call(cid: str):
    c = get_store().get_call(cid)
    if not c:
        raise HTTPException(404, "Call not found")
    return c


@app.get("/api/metrics")
def metrics():
    store = get_store()
    calls = store.list_calls()
    lat = [ms for c in calls for ms in c.get("latency_ms", [])]
    by_action, by_lang = {}, {}
    for r in store.list_reviews(None):
        a = r["proposal"]["action"]
        by_action[a] = by_action.get(a, 0) + 1
        c = store.get_call(r["call_id"]) or {}
        lang = c.get("language_used", "unknown")
        by_lang[lang] = by_lang.get(lang, 0) + 1

    def pct(p):
        if not lat:
            return None
        s = sorted(lat)
        return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]

    return {"calls": len(calls), "latency_samples": len(lat), "latency_p50_ms": pct(50), "latency_p95_ms": pct(95),
            "latency_mean_ms": round(statistics.mean(lat)) if lat else None, "outcomes": by_action, "languages": by_lang}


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
async def ws_browser(ws: WebSocket, ticket: str):
    await ws.accept()
    live = LiveCall(ticket, "browser", BrowserSink(ws))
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


@app.websocket("/ws/exotel")
async def ws_exotel(ws: WebSocket):
    await ws.accept()
    sink = exotel.ExotelSink(ws)
    live, task = None, None
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            ev = msg.get("event")
            if ev == "start":
                sink.stream_sid = msg.get("stream_sid") or msg.get("streamSid")
                tid = exotel.ticket_from_start(msg)
                if not tid:
                    await ws.close()
                    return
                live = LiveCall(tid, "phone", sink)
                task = asyncio.create_task(live.run())
            elif ev == "media" and live:
                await live.push_audio(exotel.decode_media(msg))
            elif ev == "stop":
                break
    except WebSocketDisconnect:
        pass
    finally:
        if live:
            await live.hangup()
            await task


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND, "index.html"))


if os.path.isdir(FRONTEND):
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
