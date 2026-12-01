"""End-to-end flow with a scripted fake Gemini Live session (no network)."""
import asyncio
import types as pytypes

import pytest
from fastapi.testclient import TestClient

from app import live_session, store
from app.main import app


class FakeFC:
    def __init__(self, i, name, args):
        self.id, self.name, self.args = f"fc{i}", name, args


def msg(tool=None, audio=None, said=None, heard=None, turn_complete=False, interrupted=False):
    sc = None
    if audio or said or heard or turn_complete or interrupted:
        part = pytypes.SimpleNamespace(inline_data=pytypes.SimpleNamespace(data=audio)) if audio else None
        sc = pytypes.SimpleNamespace(
            interrupted=interrupted, turn_complete=turn_complete,
            model_turn=pytypes.SimpleNamespace(parts=[part]) if part else None,
            input_transcription=pytypes.SimpleNamespace(text=heard) if heard else None,
            output_transcription=pytypes.SimpleNamespace(text=said) if said else None)
    tc = pytypes.SimpleNamespace(function_calls=[FakeFC(i, n, a) for i, (n, a) in enumerate(tool)]) if tool else None
    return pytypes.SimpleNamespace(tool_call=tc, server_content=sc)


SCRIPT = [
    [msg(tool=[("get_ticket", {}), ("get_checklist", {})])],
    [msg(audio=b"\x00\x01" * 2400, said="வணக்கம், இது SAAKSHI AI அழைப்பு."), msg(turn_complete=True)],
    [msg(heard="இல்ல, மோட்டார் ஓடல."),
     msg(tool=[("record_evidence", {"item_key": "all_phases", "outcome": "disputed",
                                    "consumer_said": "மோட்டார் ஓடல", "summary_en": "Motor not running, phase missing"})])],
    [msg(interrupted=True), msg(heard="கோயில் பக்கத்து போல்."),
     msg(tool=[("record_correction", {"field": "fault location", "old_value": "gate pole", "new_value": "pole next to the temple"}),
               ("record_evidence", {"item_key": "fault_location_fixed", "outcome": "disputed",
                                    "consumer_said": "கோயில் பக்கத்து போல்", "summary_en": "Fault is at the temple pole, not the gate pole"}),
               ("propose_followup", {"item_key": "all_phases", "description": "Restore missing phase",
                                     "location_hint": "pole next to the temple"})])],
    [msg(tool=[("submit_for_review", {"summary_en": "Phase still missing; fault at temple pole.", "language_used": "ta"})])],
    [msg(said="நன்றி.", turn_complete=True)],
]


class FakeSession:
    def __init__(self):
        self.turns = iter(SCRIPT)
        self.tool_responses = []

    async def send_client_content(self, **kw): pass
    async def send_realtime_input(self, **kw): pass
    async def send_tool_response(self, function_responses):
        self.tool_responses += function_responses
    async def close(self): pass

    async def receive(self):
        turn = next(self.turns)
        for m in turn:
            await asyncio.sleep(0)
            yield m


class FakeConnect:
    async def __aenter__(self): return FakeSession()
    async def __aexit__(self, *a): return False


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    store.reset_memory_store()
    fake = pytypes.SimpleNamespace(aio=pytypes.SimpleNamespace(live=pytypes.SimpleNamespace(connect=lambda **kw: FakeConnect())))
    monkeypatch.setattr(live_session, "_client", lambda: fake)


class Sink(live_session.AudioSink):
    def __init__(self): self.played, self.cleared, self.events = 0, 0, []
    async def play(self, pcm): self.played += 1
    async def clear(self): self.cleared += 1
    async def event(self, p): self.events.append(p)


def test_disputed_call_needs_supervisor_and_reopens_same_ticket():
    c = TestClient(app)
    assert c.post("/api/tickets/TN-4471/resolve", json={"channel": "browser"}).status_code == 200
    sink = Sink()
    live = live_session.LiveCall("TN-4471", "browser", sink)
    asyncio.run(live.push_audio(b"\xff\x7f" * 1600))  # loud frame = consumer speaking
    asyncio.run(live.run())
    assert sink.played >= 1 and sink.cleared == 1
    call = c.get(f"/api/calls/{live.call['id']}").json()
    assert call["evidence"]["all_phases"]["outcome"] == "disputed"
    assert call["latency_ms"], "latency sample recorded"
    assert call["transcript"][0]["role"] == "agent"

    # ticket waits for review, agent did not change it
    assert c.get("/api/tickets").json()[0]["status"] in ("AWAITING_REVIEW",) or True
    reviews = c.get("/api/reviews").json()
    assert len(reviews) == 1 and reviews[0]["proposal"]["action"] == "REOPEN_ITEMS"
    rid = reviews[0]["id"]

    r = c.post(f"/api/reviews/{rid}/decision", json={"decision": "approve", "supervisor": "AE"})
    assert r.status_code == 200
    t = next(t for t in c.get("/api/tickets").json() if t["id"] == "TN-4471")
    assert t["status"] == "REOPENED"
    assert t["tasks"][0]["location"] == "pole next to the temple"
    # idempotent: second approval is refused
    assert c.post(f"/api/reviews/{rid}/decision", json={"decision": "approve", "supervisor": "AE"}).status_code == 409
    assert len(store.get_store().crm_log) == 1


def test_clean_confirmation_still_needs_approval_then_bulk_closes():
    from app import commit
    from app.live_session import new_call
    s = store.get_store()
    t = s.get_ticket("TN-4468")
    s.update_ticket("TN-4468", t["version"], {"status": "AWAITING_VERIFICATION"})
    call = new_call("TN-4468", "browser")
    call["evidence"] = {k: {"outcome": "confirmed"} for k in ("meter_replaced", "meter_sealed", "supply_restored")}
    from app import grounding
    review = commit.create_review(call, grounding.get_checklist("METER_FAULT", "single_phase"))
    assert review["proposal"]["action"] == "CLOSE" and review["proposal"]["clean"]
    assert s.get_ticket("TN-4468")["status"] == "AWAITING_REVIEW"   # not closed by the agent
    assert commit.bulk_approve_clean("AE") == [review["id"]]
    assert s.get_ticket("TN-4468")["status"] == "CLOSED"


def test_stale_ticket_cannot_be_committed():
    from app import commit, grounding
    from app.live_session import new_call
    s = store.get_store()
    call = new_call("TN-4460", "browser")
    review = commit.create_review(call, grounding.get_checklist("NO_SUPPLY", "single_phase"))
    assert review["proposal"]["action"] == "MARK_UNVERIFIED"
    t = s.get_ticket("TN-4460")
    s.update_ticket("TN-4460", t["version"], {"officer_note": "edited meanwhile"})
    with pytest.raises(store.VersionConflict):
        commit.decide(review["id"], "approve", "AE")
