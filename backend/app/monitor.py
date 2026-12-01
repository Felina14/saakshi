"""Live events for consoles watching a call they did not start, such as a phone call over Exotel.

A browser test call already gets its events on its own WebSocket. Every call also publishes them
here, keyed by ticket, so /ws/watch can show the same live view for phone calls.
"""
import asyncio

WATCHERS: dict[str, set] = {}
ACTIVE: dict[str, dict] = {}  # ticket id -> the live call dict (transcript and evidence so far)


def watch(ticket_id: str) -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=1000)
    WATCHERS.setdefault(ticket_id, set()).add(q)
    return q


def unwatch(ticket_id: str, q: asyncio.Queue):
    WATCHERS.get(ticket_id, set()).discard(q)


def publish(ticket_id: str, payload: dict):
    for q in list(WATCHERS.get(ticket_id, ())):
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass  # a stalled console misses events; the review card still has everything


def started(ticket_id: str, call: dict):
    ACTIVE[ticket_id] = call


def stopped(ticket_id: str):
    ACTIVE.pop(ticket_id, None)


def snapshot(ticket_id: str) -> dict | None:
    c = ACTIVE.get(ticket_id)
    if c is None:
        return None
    keep = ("id", "ticket_id", "channel", "started_at", "transcript", "evidence", "corrections",
            "followups", "handoff", "language_detected", "scripted", "latency_ms", "bargein_ms")
    return {k: c.get(k) for k in keep}


def active() -> list[dict]:
    return [{"ticket_id": t, "call_id": c["id"], "channel": c["channel"], "started_at": c["started_at"]}
            for t, c in ACTIVE.items()]
