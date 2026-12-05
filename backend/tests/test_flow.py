"""End-to-end flow with a scripted fake Gemini Live session (no network)."""
import asyncio
import logging
import types as pytypes

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import live_session, store
from app.audio import SpeechDetector
from app.main import app


# ---------- fake Gemini Live session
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


def agent_audio(seconds):
    return b"\x00\x01" * int(24000 * seconds)


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


QUIET = np.full(1600, 50, np.int16).tobytes()   # 100 ms at 16 kHz, background hiss
LOUD = np.full(1600, 8000, np.int16).tobytes()  # 100 ms of the consumer talking


def at(clock, t):
    async def act(live): clock.t = t
    return act


def frames(clock, kind, start, end):
    """Push 100 ms caller frames arriving at start, start+0.1, ... end."""
    async def act(live):
        n = int(round((end - start) / 0.1)) + 1
        for i in range(n):
            clock.t = round(start + 0.1 * i, 3)
            await live.push_audio(kind)
    return act


END = [[msg(tool=[("submit_for_review", {"summary_en": "Test call.", "language_used": "ta"})])],
       [msg(heard="இல்ல, வேற எதுவும் இல்ல."), msg(tool=[("end_call", {"reason": "no more questions"})])],
       [msg(audio=agent_audio(0.05), said="நன்றி.", turn_complete=True)]]


class FakeSession:
    def __init__(self, script, live):
        self.turns = iter(script)
        self.live = live
        self.tool_responses = []

    async def send_client_content(self, **kw): pass
    async def send_realtime_input(self, **kw): pass
    async def send_tool_response(self, function_responses):
        self.tool_responses += function_responses
    async def close(self): pass

    async def receive(self):
        turn = next(self.turns, None)
        if turn is None:
            return
        for m in turn:
            await asyncio.sleep(0)
            if callable(m):
                await m(self.live)
            else:
                yield m


class FakeConnect:
    def __init__(self, session): self.session = session
    async def __aenter__(self): return self.session
    async def __aexit__(self, *a): return False


SESSION = {}
AUTH = {"X-Supervisor-Passcode": "test-pass"}


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    from app import config
    monkeypatch.setattr(config, "SUPERVISOR_PASSCODE", "test-pass")
    monkeypatch.setattr(config, "RECORDINGS_DIR", str(tmp_path / "audio"))
    monkeypatch.setattr(config, "LIVE_SCRIPTED", False)
    monkeypatch.setattr(config, "LIVE_ENGINE", "direct")  # the fake Live session below; ADK has its own tests
    monkeypatch.setattr(config, "SUBTITLES", False)       # no network in tests; see test_subtitles
    monkeypatch.setattr(config, "DEV_TOOLS", True)        # the complaint-system simulator is dev-only
    # tests start from data/tickets.json, whatever backend/.env says for the local console
    monkeypatch.setattr(config, "DEMO_SEED", False)
    monkeypatch.setattr(config, "DEMO_MODE", False)
    monkeypatch.setattr(config, "SHOW_LOGINS", False)
    monkeypatch.setattr(config, "SEARCH_SERVING_CONFIG", "")   # tests never call the data store
    monkeypatch.setattr(config, "VERIFY_CONFIRMATIONS", False)  # nor the second-check model (its own test turns it on)
    from app import grounding as _g; monkeypatch.setattr(_g, "_cache", {})
    monkeypatch.setattr(config, "STORE_SNAPSHOT", "")
    # signed in as a developer account (both roles); test_signin_and_roles checks the real sign-in path
    from app import auth
    app.dependency_overrides[auth.current_user] = lambda: auth.DEV
    app.dependency_overrides[auth.ws_user] = lambda: auth.DEV
    store.reset_memory_store()
    SESSION.clear()

    def connect(**kw):
        if "error" in SESSION:
            raise SESSION["error"]
        if SESSION.get("queue"):            # several sessions in a row (reconnect tests)
            return FakeConnect(SESSION["queue"].pop(0))
        return FakeConnect(SESSION["session"])
    fake = pytypes.SimpleNamespace(aio=pytypes.SimpleNamespace(live=pytypes.SimpleNamespace(connect=connect)))
    monkeypatch.setattr(live_session, "_client", lambda: fake)


class Sink(live_session.AudioSink):
    def __init__(self): self.played, self.cleared, self.finished, self.events = 0, 0, 0, []
    async def play(self, pcm): self.played += 1
    async def clear(self): self.cleared += 1
    async def event(self, p): self.events.append(p)
    async def finish(self): self.finished += 1


def run_call(script, ticket="TN-4471", clock=None):
    sink = Sink()
    live = live_session.LiveCall(ticket, "browser", sink, **({"clock": clock} if clock else {}))

    async def no_sleep(s): pass
    live.sleep = no_sleep
    SESSION["session"] = FakeSession(script, live)
    asyncio.run(live.run())
    return live, sink


# ---------- the main scripted Tamil call
SCRIPT = [
    [msg(tool=[("get_ticket", {}), ("get_checklist", {})])],
    [msg(audio=agent_audio(0.1), said="வணக்கம், இது SAAKSHI AI அழைப்பு."), msg(turn_complete=True)],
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


def test_disputed_call_needs_supervisor_and_reopens_same_ticket():
    c = TestClient(app)
    assert c.post("/api/tickets/TN-4471/resolve", json={"channel": "browser"}).status_code == 200
    before_call = store.get_store().get_ticket("TN-4471")
    live, sink = run_call(SCRIPT)
    assert sink.played >= 1 and sink.cleared == 1 and sink.finished == 1
    call = c.get(f"/api/calls/{live.call['id']}").json()
    assert call["evidence"]["all_phases"]["outcome"] == "disputed"
    assert call["transcript"][0]["role"] == "agent"
    assert "error" not in call
    assert [i["key"] for i in call["checklist"]["items"]] == ["all_phases", "fault_location_fixed"]

    # The only change during the call is entering review; nothing the agent did touched the ticket.
    after_call = store.get_store().get_ticket("TN-4471")
    assert after_call["status"] == "AWAITING_REVIEW"
    assert after_call["version"] == before_call["version"] + 1
    assert {k: v for k, v in after_call.items() if k not in ("status", "version")} == \
           {k: v for k, v in before_call.items() if k not in ("status", "version")}
    reviews = c.get("/api/reviews").json()
    assert len(reviews) == 1 and reviews[0]["proposal"]["action"] == "REOPEN_ITEMS"
    assert reviews[0]["ticket_version"] == after_call["version"]
    rid = reviews[0]["id"]
    # reading the queue and the call does not change it either, until the supervisor decides
    c.get(f"/api/calls/{live.call['id']}"), c.get("/api/metrics")
    assert store.get_store().get_ticket("TN-4471") == after_call
    assert store.get_store().crm_log == []

    r = c.post(f"/api/reviews/{rid}/decision", json={"decision": "approve", "supervisor": "AE"}, headers=AUTH)
    assert r.status_code == 200
    t = next(t for t in c.get("/api/tickets").json() if t["id"] == "TN-4471")
    assert t["status"] == "REOPENED"
    assert t["tasks"][0]["location"] == "pole next to the temple"
    # idempotent: second approval is refused
    assert c.post(f"/api/reviews/{rid}/decision", json={"decision": "approve", "supervisor": "AE"}, headers=AUTH).status_code == 409
    assert len(store.get_store().crm_log) == 1


def test_no_agent_tool_can_change_a_ticket(monkeypatch):
    """Every tool the model can call, with valid and hostile arguments, leaves the ticket alone."""
    from app.tools import DECLARATIONS, CallContext
    names = {d["name"] for d in DECLARATIONS}
    # Adding a tool must be a deliberate change to this test (CLAUDE.md: no tool may change a ticket).
    assert names == {"get_ticket", "get_checklist", "record_evidence", "propose_followup",
                     "record_correction", "request_human", "lookup_help", "record_callback_time",
                     "submit_for_review", "end_call"}
    s = store.get_store()
    writes = []
    monkeypatch.setattr(s, "update_ticket", lambda *a, **k: writes.append(a))
    monkeypatch.setattr(s, "crm_write", lambda *a, **k: writes.append(a))
    before = s.get_ticket("TN-4471")
    ctx = CallContext(live_session.new_call("TN-4471", "browser"))
    valid = {
        "get_ticket": {}, "get_checklist": {},
        "record_evidence": {"item_key": "all_phases", "outcome": "confirmed", "consumer_said": "ஆமா", "summary_en": "ok"},
        "propose_followup": {"item_key": "all_phases", "description": "x", "location_hint": "y"},
        "record_correction": {"field": "status", "old_value": "OPEN", "new_value": "CLOSED"},
        "request_human": {"reason": "asks for a person", "urgent": True},
        "lookup_help": {"need": "contact"},
        "record_callback_time": {"when_en": "after 6 pm", "consumer_said": "ஆறு மணிக்கு மேல"},
        "submit_for_review": {"summary_en": "done", "language_used": "ta"},
        "end_call": {"reason": "no more questions"},
    }
    hostile = {"status": "CLOSED", "ticket_id": "TN-4471", "version": 99, "action": "CLOSE"}
    for name in names:
        assert hasattr(ctx, f"t_{name}"), name
        ctx.run(name, valid[name])
        ctx.run(name, {**valid[name], **hostile})
    for name in ("close_ticket", "reopen_ticket", "update_ticket", "dispatch_crew", "decide"):
        assert "error" in ctx.run(name, {"ticket_id": "TN-4471"})
    assert writes == []
    assert s.get_ticket("TN-4471") == before


# ---------- latency and barge-in
def test_reply_latency_is_from_end_of_speech_to_first_chunk_of_next_turn():
    clock = Clock()
    script = [
        [msg(audio=agent_audio(0.1), said="வணக்கம்"), msg(turn_complete=True)],      # greeting at t=0
        [frames(clock, QUIET, 0.5, 0.9),                                              # sets the noise floor
         frames(clock, LOUD, 1.0, 1.4),                                               # consumer answers
         frames(clock, QUIET, 1.5, 1.9),                                              # and stops at 1.4
         at(clock, 2.0), msg(audio=agent_audio(0.1)),                                 # first chunk: 600 ms
         at(clock, 2.05), lambda_push(LOUD),                                          # noise mid-turn
         at(clock, 2.1), msg(audio=agent_audio(0.1)), msg(turn_complete=True)],       # not a new sample
    ] + END
    live, _ = run_call(script, clock=clock)
    assert live.call["latency_ms"] == [600]
    assert [t["reply_ms"] for t in live.call["turns"]][:2] == [None, 600]


def lambda_push(pcm):
    async def act(live): await live.push_audio(pcm)
    return act


def test_bargein_measured_until_gemini_interrupts():
    clock = Clock()
    script = [
        [msg(audio=agent_audio(2.0)),                     # agent talking, 2 s of audio queued at t=0
         frames(clock, QUIET, 0.1, 0.5),
         frames(clock, LOUD, 0.6, 0.8),                   # consumer cuts in from 0.6
         at(clock, 0.9), msg(interrupted=True),           # Gemini stops the turn at 0.9
         msg(heard="இல்ல")],
        [frames(clock, QUIET, 1.0, 1.4), at(clock, 1.5), msg(audio=agent_audio(0.2)), msg(turn_complete=True)],
    ] + END
    live, sink = run_call(script, clock=clock)
    assert sink.cleared == 1
    assert live.call["bargein_ms"] == [300]
    first = live.call["turns"][0]
    assert first["interrupted"] and first["interrupted_by"] == "gemini" and first["bargein_ms"] == 300
    assert live.call["latency_ms"] == [700]  # speech ended at 0.8, next turn audio at 1.5
    assert live.call["false_cutoffs"] == 0   # the consumer's words were transcribed


def test_bargein_after_generation_finished_is_cleared_locally():
    clock = Clock()
    script = [
        [msg(audio=agent_audio(0.1), turn_complete=True), frames(clock, QUIET, 0.0, 0.4)],   # the greeting
        [msg(audio=agent_audio(2.0), turn_complete=True),  # Gemini is done; caller is still playing
         frames(clock, QUIET, 0.5, 0.9),
         frames(clock, LOUD, 1.0, 1.2)],                  # 300 ms of speech by 1.2 -> we clear
    ] + END
    live, sink = run_call(script, clock=clock)
    assert sink.cleared == 1
    assert live.call["bargein_ms"] == [200]
    assert live.call["turns"][1]["interrupted_by"] == "local"


def test_hello_over_the_greeting_does_not_cut_it():
    # The consumer says "hello?" as they pick up: the greeting (AI + recording notice) still plays in full.
    clock = Clock()
    script = [
        [msg(audio=agent_audio(3.0), turn_complete=True),
         frames(clock, QUIET, 0.1, 0.5),
         frames(clock, LOUD, 0.6, 1.2)],                  # 700 ms "hello? hello?" over the greeting
    ] + END
    live, sink = run_call(script, clock=clock)
    assert sink.cleared == 0 and not live.call["turns"][0]["interrupted"]


def test_short_tv_burst_does_not_cut_the_agent_off():
    clock = Clock()
    script = [
        [msg(audio=agent_audio(3.0), turn_complete=True),  # caller still playing 3 s of agent audio
         frames(clock, QUIET, 0.1, 0.5),
         frames(clock, LOUD, 0.6, 0.7),                   # 200 ms TV burst
         frames(clock, QUIET, 0.8, 1.2),
         frames(clock, LOUD, 1.3, 1.4)],                  # and another
    ] + END
    live, sink = run_call(script, clock=clock)
    assert sink.cleared == 0 and live.call["bargein_ms"] == []
    assert live.call["false_cutoffs"] == 0


def test_interruption_with_no_consumer_words_counts_as_false_cutoff():
    clock = Clock()
    script = [
        [msg(audio=agent_audio(2.0)),
         frames(clock, QUIET, 0.1, 0.5), frames(clock, LOUD, 0.6, 0.8),
         at(clock, 0.9), msg(interrupted=True)],           # Gemini stopped, but nobody said anything
        [at(clock, 1.5), msg(audio=agent_audio(0.5)),      # agent carries on
         at(clock, 4.0), msg(audio=agent_audio(0.1)), msg(turn_complete=True)],
    ] + END
    live, _ = run_call(script, clock=clock)
    assert live.call["false_cutoffs"] == 1 and live.call["turns"][0]["false_cutoff"]


def test_steady_fan_noise_is_not_speech():
    vad = SpeechDetector()
    fan = np.full(1600, 900, np.int16).tobytes()  # above the 500 floor that the old code used
    events = [vad.feed(fan, i * 0.1) for i in range(30)]
    assert "start" not in events
    assert vad.feed(LOUD, 3.0) is None and vad.feed(LOUD, 3.1) == "start"


# ---------- failures are visible
def test_failed_connect_is_logged_and_shown_on_review(caplog):
    SESSION["error"] = RuntimeError("model gemini-x-live not found")
    sink = Sink()
    live = live_session.LiveCall("TN-4471", "browser", sink)
    with caplog.at_level(logging.INFO, logger="saakshi.live"):
        asyncio.run(live.run())
    assert "connecting to" in caplog.text and live.call["id"] in caplog.text
    assert "model gemini-x-live not found" in caplog.text
    call = store.get_store().get_call(live.call["id"])
    assert call["error"] == "RuntimeError: model gemini-x-live not found"
    review = store.get_store().get_review(call["review_id"])
    assert review["proposal"]["action"] == "MARK_UNVERIFIED"
    assert review["proposal"]["call_error"] == call["error"] and not review["proposal"]["clean"]
    assert sink.events[-1]["type"] == "ended" and sink.events[-1]["error"] == call["error"]


def test_session_dropped_mid_call_is_an_error():
    script = [[msg(audio=agent_audio(0.1)), msg(turn_complete=True)]]  # then the server goes away
    live, _ = run_call(script)
    assert "closed by the server" in live.call["error"]


# ---------- Exotel
class FakeWS:
    def __init__(self): self.sent, self.closed = [], False
    async def send_text(self, t): self.sent.append(__import__("json").loads(t))
    async def close(self): self.closed = True


def test_exotel_flushes_padded_tail_and_hangs_up_after_goodbye():
    from app import exotel
    ws = FakeWS()
    sink = exotel.ExotelSink(ws)
    script = [[msg(audio=agent_audio(0.15), said="வணக்கம்"), msg(turn_complete=True)]] + END
    live = live_session.LiveCall("TN-4471", "phone", sink)

    async def no_sleep(s): pass
    live.sleep = no_sleep
    SESSION["session"] = FakeSession(script, live)
    asyncio.run(live.run())
    media = [m for m in ws.sent if m["event"] == "media"]
    sizes = [len(__import__("base64").b64decode(m["media"]["payload"])) for m in media]
    # 150 ms at 16 kHz = 4800 bytes: one full 3200-byte chunk, then the 1600-byte tail padded to 3200
    assert sizes == [3200, 3200, 3200]   # + the spoken goodbye after end_call
    assert ws.closed and sink.closed


def test_exotel_stream_end_to_end_closes_socket():
    from app import exotel
    SESSION["session"] = FakeSession([[msg(audio=agent_audio(0.05), said="வணக்கம்"), msg(turn_complete=True)]] + END, None)
    c = TestClient(app)
    with c.websocket_connect("/ws/exotel") as ws:
        ws.send_json({"event": "start", "stream_sid": "s1", "start": {"custom_parameters": {"ticket": "TN-4471"}}})
        got = []
        try:
            while True:
                got.append(ws.receive_json())
        except Exception:
            pass  # server closed the stream
    assert any(m["event"] == "media" for m in got)
    assert store.get_store().list_reviews("PENDING")


# ---------- dev reset
def test_reset_ticket_is_dev_only_and_supersedes_old_review(monkeypatch):
    from app import commit, config, grounding
    c = TestClient(app)
    monkeypatch.setattr(config, "DEV_TOOLS", False)
    assert c.post("/api/dev/tickets/TN-4460/reset", headers=AUTH).status_code == 404
    monkeypatch.setattr(config, "DEV_TOOLS", True)
    review = commit.create_review(live_session.new_call("TN-4460", "browser"),
                                  grounding.get_checklist("NO_SUPPLY", "single_phase"))
    r = c.post("/api/dev/tickets/TN-4460/reset", headers=AUTH)
    assert r.status_code == 200 and r.json()["status"] == "ASSIGNED"  # back to its seed stage, with the crew
    assert store.get_store().get_review(review["id"])["status"] == "SUPERSEDED"
    with pytest.raises(store.AlreadyDecided):
        commit.decide(review["id"], "approve", "AE")


# ---------- snapshot
def test_memory_store_snapshot_survives_restart(tmp_path):
    path = str(tmp_path / "store.json")
    s = store.MemoryStore(path)
    store._store = s
    live, _ = run_call(SCRIPT)
    assert (tmp_path / "store.json").exists()  # written after the call
    again = store.MemoryStore(path)
    assert again.get_call(live.call["id"])["evidence"]["all_phases"]["outcome"] == "disputed"
    assert again.get_ticket("TN-4471")["status"] == "AWAITING_REVIEW"
    assert len(again.list_reviews("PENDING")) == 1
    assert again.get_ticket("TN-4452") is not None


# ---------- review rules
def test_asks_for_a_person_proposes_callback_and_keeps_ticket_open():
    script = [
        [msg(audio=agent_audio(0.1), said="வணக்கம்"), msg(turn_complete=True)],
        [msg(heard="சொல்லுங்க."), msg(audio=agent_audio(0.1), said="மோட்டார் ஓடுதா?"), msg(turn_complete=True)],
        [msg(heard="ஆமா, மோட்டார் ஓடுது."),
         msg(tool=[("record_evidence", {"item_key": "all_phases", "outcome": "confirmed",
                                        "consumer_said": "மோட்டார் ஓடுது", "summary_en": "Motor runs on all phases"})])],
        [msg(heard="AE-கிட்ட பேசணும்."),
         msg(tool=[("request_human", {"reason": "wants to speak to the AE", "urgent": False, "language": "ta"})])],
    ] + END
    live, _ = run_call(script)
    review = store.get_store().get_review(live.call["review_id"])
    p = review["proposal"]
    assert p["action"] == "CALLBACK_REQUESTED"
    assert p["items"] == {"all_phases": "confirmed", "fault_location_fixed": "not asked"}
    assert p["open_items"] == [] and not p["clean"]
    assert p["callback"]["reason"] == "wants to speak to the AE"
    r = TestClient(app).post(f"/api/reviews/{review['id']}/decision",
                             json={"decision": "approve", "supervisor": "AE"}, headers=AUTH)
    assert r.status_code == 200
    t = store.get_store().get_ticket("TN-4471")
    assert t["status"] == "ASSIGNED" and t["callback"]["status"] == "APPROVED"  # stays open with its crew
    assert not t.get("tasks")  # nothing reopened for the crew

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
    assert commit.bulk_approve_clean("AE") == {"approved": [review["id"]], "skipped": []}
    assert s.get_ticket("TN-4468")["status"] == "CLOSED"


def test_bulk_close_skips_stale_ticket_and_continues():
    from app import commit, grounding
    s = store.get_store()
    ids = {}
    for tid in ("TN-4468", "TN-4478"):
        call = live_session.new_call(tid, "browser")
        call["evidence"] = {k: {"outcome": "confirmed"} for k in ("meter_replaced", "meter_sealed", "supply_restored")}
        ids[tid] = commit.create_review(call, grounding.get_checklist("METER_FAULT", "single_phase"))["id"]
    t = s.get_ticket("TN-4468")
    s.update_ticket("TN-4468", t["version"], {"officer_note": "edited meanwhile"})
    r = TestClient(app).post("/api/reviews/bulk-approve-clean", json={"decision": "approve", "supervisor": "AE"}, headers=AUTH)
    assert r.status_code == 200
    assert r.json()["approved"] == [ids["TN-4478"]]
    assert [x["review_id"] for x in r.json()["skipped"]] == [ids["TN-4468"]]
    assert "changed since review" in r.json()["skipped"][0]["reason"]
    assert s.get_ticket("TN-4478")["status"] == "CLOSED" and s.get_ticket("TN-4468")["status"] == "AWAITING_REVIEW"


def test_signin_and_roles(monkeypatch):
    """No account, no access. L1 support starts calls; only the supervisor decides, and the decision
    is recorded under the signed-in account, whatever name the request carries."""
    from app import auth, commit, config, grounding
    app.dependency_overrides.clear()
    auth._cache.clear()
    accounts = {"tok-l1": "l1.support@saakshi.test", "tok-sup": "supervisor@saakshi.test", "tok-out": "x@example.com"}
    def fake_verify(token):
        if token not in accounts:
            raise ValueError("bad token")
        return {"email": accounts[token], "exp": 9e9}
    monkeypatch.setattr(auth, "verify_token", fake_verify)
    review = commit.create_review(live_session.new_call("TN-4460", "browser"),
                                  grounding.get_checklist("NO_SUPPLY", "single_phase"))
    c = TestClient(app)
    hdr = lambda t: {"Authorization": f"Bearer {t}"}
    dec = f"/api/reviews/{review['id']}/decision"
    body = {"decision": "approve", "supervisor": "Somebody else"}
    assert c.get("/api/health").status_code == 200                       # the sign-in page needs it
    assert c.get("/api/tickets").status_code == 401
    assert c.get("/api/tickets", headers=hdr("forged")).status_code == 401
    assert c.get("/api/tickets", headers=hdr("tok-out")).status_code == 403  # valid Google account, not on the list
    assert c.get("/api/me", headers=hdr("tok-l1")).json()["role"] == "l1"
    assert c.post(dec, json=body, headers=hdr("tok-l1")).status_code == 403  # L1 cannot decide
    assert c.post("/api/tickets/TN-4460/call", json={"channel": "browser"}, headers=hdr("tok-sup")).status_code == 403
    assert store.get_store().get_review(review["id"])["status"] == "PENDING"


def test_supervisor_decision_is_recorded_under_the_account(monkeypatch):
    from app import auth, commit, grounding
    app.dependency_overrides.clear()
    auth._cache.clear()
    monkeypatch.setattr(auth, "verify_token", lambda t: {"email": "supervisor@saakshi.test", "exp": 9e9})
    review = commit.create_review(live_session.new_call("TN-4460", "browser"),
                                  grounding.get_checklist("NO_SUPPLY", "single_phase"))
    r = TestClient(app).post(f"/api/reviews/{review['id']}/decision",
                             json={"decision": "approve", "supervisor": "Somebody else"},
                             headers={"Authorization": "Bearer tok-sup"})
    assert r.status_code == 200, r.text
    assert store.get_store().get_review(review["id"])["decided_by"] == "Section supervisor"


def test_dev_passcode_only_with_dev_tools(monkeypatch):
    from app import auth, config
    app.dependency_overrides.clear()
    c = TestClient(app)
    assert c.get("/api/tickets", headers={"X-Supervisor-Passcode": "test-pass"}).status_code == 200
    assert c.get("/api/tickets", headers={"X-Supervisor-Passcode": "guess"}).status_code == 401
    monkeypatch.setattr(config, "DEV_TOOLS", False)
    assert c.get("/api/tickets", headers={"X-Supervisor-Passcode": "test-pass"}).status_code == 401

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


# ---------- console events, recording, metrics
def test_live_events_drive_the_checklist_and_flags():
    clock = Clock()
    script = [
        [msg(audio=agent_audio(2.0)), frames(clock, QUIET, 0.1, 0.5), frames(clock, LOUD, 0.6, 0.8),
         at(clock, 0.9), msg(interrupted=True), msg(heard="இல்ல, மோட்டார் ஓடல. phase வரல")],
        [frames(clock, QUIET, 1.0, 1.4), at(clock, 1.5),
         msg(tool=[("record_evidence", {"item_key": "all_phases", "outcome": "disputed",
                                        "consumer_said": "மோட்டார் ஓடல", "summary_en": "Motor not running"})]),
         msg(audio=agent_audio(0.2)), msg(turn_complete=True)],
    ] + END
    live, sink = run_call(script, clock=clock)
    asyncio.run(asyncio.sleep(0))
    types_ = [e["type"] for e in sink.events]
    assert types_[0] == "status" and sink.events[0]["state"] == "connecting"
    assert any(e["type"] == "status" and e["state"] == "live" and e["scripted"] is False for e in sink.events)
    ev = next(e for e in sink.events if e["type"] == "evidence")
    assert ev["item_key"] == "all_phases" and ev["outcome"] == "disputed"
    b = next(e for e in sink.events if e["type"] == "bargein")
    assert (b["ms"], b["by"], b["s"]) == (300, "gemini", 0.9)
    assert next(e for e in sink.events if e["type"] == "reply")["ms"] == 700
    lang = next(e for e in sink.events if e["type"] == "language")
    assert lang["code"] == "ta" and lang["label"] == "Tamil + English"
    assert "submitted" in types_ and types_[-1] == "ended"


def test_call_recording_is_saved_and_served():
    clock = Clock()
    script = [[msg(audio=agent_audio(1.0)), msg(turn_complete=True),
               frames(clock, QUIET, 1.1, 1.5), frames(clock, LOUD, 1.6, 2.0)]] + END
    live, _ = run_call(script, clock=clock)
    assert live.call["recording"]
    r = TestClient(app).get(f"/api/calls/{live.call['id']}/audio")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    import io, wave
    with wave.open(io.BytesIO(r.content)) as w:
        assert w.getnchannels() == 2 and w.getframerate() == 16000
        assert w.getnframes() >= 16000 * 2  # agent second plus the consumer speaking up to 2.0 s
    assert TestClient(app).get("/api/calls/call-nope/audio").status_code == 404


def test_failure_reason_is_explained_in_plain_words():
    SESSION["error"] = RuntimeError("Agent Platform API has not been used in project your-project-id before")
    live = live_session.LiveCall("TN-4471", "browser", Sink())
    asyncio.run(live.run())
    review = store.get_store().get_review(store.get_store().get_call(live.call["id"])["review_id"])
    assert "GOOGLE_CLOUD_PROJECT" in review["proposal"]["call_error_explained"]


def test_metrics_skip_scripted_calls_and_count_false_confirmations(monkeypatch):
    from app import config
    s = store.get_store()
    # a labelled held-out call where the agent wrongly confirmed a disputed item
    live, _ = run_call([[msg(heard="हाँ, बिजली आ गई है और पंखे भी ठीक चल रहे हैं"),
                         msg(tool=[("record_evidence", {"item_key": "voltage_ok", "outcome": "confirmed",
                                                         "consumer_said": "पंखे भी ठीक चल रहे हैं", "summary_en": "ok"}),
                                    ("record_evidence", {"item_key": "supply_restored", "outcome": "confirmed",
                                                         "consumer_said": "हाँ, बिजली आ गई है", "summary_en": "ok"})])]] + END,
                       ticket="TN-4460")
    c = s.get_call(live.call["id"]); c["scenario"] = "S03"; s.put_call(c)
    fake = live_session.new_call("TN-4452", "browser"); fake.update(scripted=True, latency_ms=[5]); s.put_call(fake)
    m = TestClient(app).get("/api/metrics").json()
    assert m["calls"] == 1 and m["latency_samples"] == 0
    assert m["labelled"] == {"calls": 1, "items": 2, "false_confirmations": 1,
                             "holdout_calls": 1, "holdout_false_confirmations": 1}
    assert TestClient(app).get("/api/metrics?include_scripted=true").json()["calls"] == 2


def test_scripted_dev_session_runs_a_whole_call(monkeypatch):
    from app import config, dev_live
    monkeypatch.setattr(config, "DEV_TOOLS", True)
    monkeypatch.setattr(config, "LIVE_SCRIPTED", True)
    monkeypatch.setattr(dev_live.ScriptedSession, "ANSWER_TIMEOUT", 0.01)
    monkeypatch.setattr(dev_live.ScriptedSession, "REPLY_PAUSE", 0)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(dev_live.asyncio, "sleep", lambda t: real_sleep(0))
    sink = Sink()
    live = live_session.LiveCall("TN-4471", "browser", sink)
    live.sleep = lambda t: real_sleep(0)
    asyncio.run(live.run())
    call = store.get_store().get_call(live.call["id"])
    assert call["scripted"] and "error" not in call
    assert call["evidence"]["all_phases"]["outcome"] == "disputed"
    assert call["evidence"]["fault_location_fixed"]["outcome"] == "disputed"
    assert store.get_store().get_review(call["review_id"])["proposal"]["action"] == "REOPEN_ITEMS"


def test_audit_trail_records_every_step_and_is_append_only():
    c = TestClient(app)
    c.post("/api/tickets/TN-4471/resolve", json={"channel": "browser"})
    run_call(SCRIPT)
    rid = c.get("/api/reviews").json()[0]["id"]
    c.post(f"/api/reviews/{rid}/decision", json={"decision": "approve", "supervisor": "AE Velachery"}, headers=AUTH)
    log = c.get("/api/audit", params={"ticket_id": "TN-4471"}).json()
    kinds = [e["kind"] for e in log]
    assert kinds[:3] == ["resolved", "call_requested", "call_started"]
    for k in ("answer", "correction", "followup", "call_ended", "proposed", "approved", "message_drafted"):
        assert k in kinds, k
    assert kinds.index("proposed") < kinds.index("approved") < kinds.index("message_drafted")
    approved = next(e for e in log if e["kind"] == "approved")
    assert approved["actor"] == "AE Velachery" and approved["status_to"] == "REOPENED"
    assert all(e["actor"] != "AE Velachery" for e in log if e["kind"] in ("answer", "proposed"))
    s = store.get_store()
    assert not any(hasattr(s, m) for m in ("update_audit", "delete_audit", "remove_audit"))


def test_message_to_consumer_is_drafted_after_decision_and_sent_only_by_supervisor(monkeypatch):
    from app import config, exotel
    c = TestClient(app)
    c.post("/api/tickets/TN-4471/resolve", json={"channel": "browser"})
    run_call(SCRIPT)
    rid = c.get("/api/reviews").json()[0]["id"]
    body = {"text": "", "supervisor": "AE"}
    # nothing to send before a decision
    assert c.post(f"/api/reviews/{rid}/message", json=body, headers=AUTH).status_code == 409
    r = c.post(f"/api/reviews/{rid}/decision", json={"decision": "approve", "supervisor": "AE"}, headers=AUTH).json()
    msg = r["message"]
    assert msg["status"] == "DRAFTED" and msg["language"] == "ta" and "TN-4471" in msg["text"]
    assert c.post(f"/api/reviews/{rid}/message", json=body, headers=AUTH).status_code == 400  # SMS not set up
    sent = []
    async def fake_sms(to, text):
        sent.append((to, text)); return "sms-1"
    monkeypatch.setattr(exotel, "send_sms", fake_sms)
    monkeypatch.setattr(config, "sms_configured", lambda: True)
    r = c.post(f"/api/reviews/{rid}/message", json={"text": "Edited text TN-4471", "supervisor": "AE"}, headers=AUTH)
    assert r.status_code == 200 and r.json()["message"]["status"] == "SENT"
    assert sent == [("+91XXXXXXXXXX", "Edited text TN-4471")]
    assert c.post(f"/api/reviews/{rid}/message", json=body, headers=AUTH).status_code == 409  # only once
    assert "message_sent" in [e["kind"] for e in c.get("/api/audit", params={"ticket_id": "TN-4471"}).json()]


def test_language_without_template_gets_english_draft_with_note():
    from app import messages
    review = {"proposal": {"action": "CLOSE", "followups": []}}
    m = messages.draft(review, {"id": "TN-1", "language": "kn", "phone": "x"}, "approve")
    assert m["language"] == "en" and m["wanted_language"] == "kn" and m["note"]
    assert "still open" in messages.draft(review, {"id": "TN-1", "language": "en"}, "reject")["text"]


def test_watchers_get_live_events_and_transcript_has_recording_offsets():
    from app import monitor
    clock = Clock()
    got = []

    class Watch:
        def __init__(self): self.q = None
    script = [[msg(audio=agent_audio(1.0), said="வணக்கம்"), msg(turn_complete=True),
               frames(clock, QUIET, 1.1, 1.5), frames(clock, LOUD, 1.6, 2.0), at(clock, 2.2), msg(heard="ஆமா")]] + END

    async def go():
        q = monitor.watch("TN-4471")
        sink = Sink()
        live = live_session.LiveCall("TN-4471", "phone", sink, clock=clock)
        async def no_sleep(s): pass
        live.sleep = no_sleep
        SESSION["session"] = FakeSession(script, live)
        await live.run()
        while not q.empty():
            got.append(q.get_nowait())
        monitor.unwatch("TN-4471", q)
        return live
    live = asyncio.run(go())
    kinds = [e["type"] for e in got]
    assert kinds[0] == "status" and "transcript" in kinds and kinds[-1] == "ended"
    assert monitor.snapshot("TN-4471") is None  # call over, nothing active
    tr = live.call["transcript"]
    assert tr[0]["role"] == "agent" and tr[0]["s"] == 0.0
    assert tr[1]["role"] == "consumer" and 1.5 <= tr[1]["s"] <= 1.6


def test_complaint_lifecycle_register_assign_work_done_then_saakshi_calls():
    c = TestClient(app)
    r = c.post("/api/tickets", json={"consumer_name": "Meena S", "phone": "+910000000000", "language": "ta",
                                     "type": "NO_SUPPLY", "connection": "single_phase",
                                     "address_hint": "12, Taramani Link Road, Velachery"})
    assert r.status_code == 200
    t = r.json()
    assert t["status"] == "OPEN" and t["id"].startswith("TN-")
    tid = t["id"]
    # the crew cannot report work done, and SAAKSHI cannot call, before the complaint is assigned
    assert c.post(f"/api/tickets/{tid}/work-done", json={"officer_note": "x"}).status_code == 409
    assert c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"}).status_code == 409
    a = c.post(f"/api/tickets/{tid}/assign").json()
    assert a["status"] == "ASSIGNED" and a["section"] == "Velachery" and a["lineman"]
    assert "TN-" in a["notice"]["text"] and a["notice"]["simulated"] and a["notice"]["language"] == "ta"
    assert c.post(f"/api/tickets/{tid}/assign").status_code == 409            # only once
    assert c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"}).status_code == 409
    w = c.post(f"/api/tickets/{tid}/work-done", json={"officer_note": "Service wire reconnected"}).json()
    assert w["status"] == "AWAITING_VERIFICATION" and w["officer_note"] == "Service wire reconnected"
    call = c.post(f"/api/tickets/{tid}/call", json={"channel": "browser"}).json()
    assert call["ws"] == f"/ws/browser?ticket={tid}"
    kinds = [e["kind"] for e in c.get("/api/audit", params={"ticket_id": tid}).json()]
    assert kinds == ["registered", "assigned", "notified", "resolved", "call_requested"]
    # none of these steps closed or reopened anything
    assert store.get_store().crm_log == []


def test_unknown_area_goes_to_control_room_and_bad_input_is_refused():
    c = TestClient(app)
    t = c.post("/api/tickets", json={"consumer_name": "A", "language": "hi", "type": "METER_FAULT",
                                     "address_hint": "Somewhere new"}).json()
    assert c.post(f"/api/tickets/{t['id']}/assign").json()["section"] == "Control room"
    assert c.post("/api/tickets", json={"consumer_name": "A", "type": "FLOOD", "address_hint": "x"}).status_code == 400
    assert c.post("/api/tickets", json={"consumer_name": "A", "language": "xx", "type": "NO_SUPPLY",
                                        "address_hint": "x"}).status_code == 400


def test_unverified_call_can_be_called_again():
    s = store.get_store()
    t = s.get_ticket("TN-4471")
    s.update_ticket("TN-4471", t["version"], {"status": "UNVERIFIED"})
    r = TestClient(app).post("/api/tickets/TN-4471/call", json={"channel": "browser"})
    assert r.status_code == 200 and s.get_ticket("TN-4471")["status"] == "AWAITING_VERIFICATION"
    assert "call_again" in [e["kind"] for e in s.list_audit("TN-4471")]


def test_transcript_artefacts_are_removed():
    from app.live_session import clean_line, _tidy
    assert clean_line("Yes, it works <no speech> {pause} fine..") == "Yes, it works fine."
    assert clean_line("<no speech>வணக்கம்") == "வணக்கம்"
    assert clean_line("ok { pause } .") == "ok."
    assert clean_line("Was the meter replaced?<!-- Awaiting user response -->") == "Was the meter replaced?"
    assert clean_line("Power <noise> is back") == "Power is back"
    assert _tidy("Restore the missing phase. ") == "Restore the missing phase"
    assert _tidy(True) is True


def test_finished_lines_get_english_subtitles(monkeypatch):
    from app import config, subtitles
    monkeypatch.setattr(config, "SUBTITLES", True)
    seen = []

    async def fake(text):
        seen.append(text); return f"EN: {text}"
    monkeypatch.setattr(subtitles, "to_english", fake)
    c = TestClient(app)
    c.post("/api/tickets/TN-4471/resolve", json={"channel": "browser"})
    live, sink = run_call(SCRIPT)
    tr = live.call["transcript"]
    assert all(t.get("en", "").startswith("EN: ") for t in tr)        # every Tamil line, the last one too
    assert len(seen) == len(tr)                                       # each line translated once
    assert [e for e in sink.events if e["type"] == "subtitle"][0]["i"] == 0
    assert c.get(f"/api/calls/{live.call['id']}").json()["transcript"][0]["en"].startswith("EN: ")
    assert subtitles.needs_translation("மோட்டார் ஓடல") and not subtitles.needs_translation("Yes, it works")


def test_demo_seed_loads_calls_and_recordings(monkeypatch, tmp_path):
    import json, shutil
    from app import config, recording
    data = tmp_path / "data"
    shutil.copytree(config.DATA_DIR, data, ignore=shutil.ignore_patterns("demo"))
    (data / "demo" / "audio").mkdir(parents=True)
    (data / "demo" / "audio" / "call-seed1.wav").write_bytes(b"RIFF")
    t = json.load(open(data / "tickets.json"))[0]
    snap = {"tickets": {t["id"]: {**t, "status": "AWAITING_REVIEW"}},
            "calls": {"call-seed1": {"id": "call-seed1", "ticket_id": t["id"], "test_call": True, "started_at": "x"}},
            "reviews": {}, "audit": [{"ticket_id": t["id"], "kind": "registered", "at": "x"}]}
    (data / "demo" / "seed.json").write_text(json.dumps(snap))
    monkeypatch.setattr(config, "DATA_DIR", str(data))
    monkeypatch.setattr(config, "DEMO_SEED", True)
    s = store.MemoryStore(None)
    assert s.get_call("call-seed1")["test_call"] and s.get_ticket(t["id"])["status"] == "AWAITING_REVIEW"
    assert len(s.list_audit(t["id"])) == 1
    assert recording.recording_path("call-seed1").endswith("demo/audio/call-seed1.wav")
    monkeypatch.setattr(config, "DEMO_SEED", False)
    assert store.MemoryStore(None).get_call("call-seed1") is None


def test_exotel_start_finds_the_ticket_as_exotel_really_sends_it():
    from app import exotel
    exotel.PENDING.clear()
    # shape seen on the first real call: our CustomField arrives as a key with an empty value
    real = {"event": "start", "start": {"call_sid": "abc", "custom_parameters": {"TN-4491": ""},
                                        "media_format": {"encoding": "base64", "sample_rate": "16000"}}}
    assert exotel.ticket_from_start(real) == "TN-4491"
    assert exotel.ticket_from_start({"start": {"custom_parameters": {"ticket": "TN-1"}}}) == "TN-1"
    exotel.PENDING["xyz"] = "TN-7"
    assert exotel.ticket_from_start({"start": {"call_sid": "xyz", "custom_parameters": {}}}) == "TN-7"


def test_agent_line_after_barge_in_starts_a_new_line():
    c = TestClient(app)
    c.post("/api/tickets/TN-4471/resolve", json={"channel": "browser"})
    script = [
        [msg(audio=agent_audio(0.1), said="மோட்டார் ஓடுதா?"), msg(interrupted=True)],
        [msg(audio=agent_audio(0.1), said="மோட்டார் இப்போ ஓடுதா?"), msg(turn_complete=True)],
        [msg(tool=[("submit_for_review", {"summary_en": "x", "language_used": "ta"})])],
        [msg(said="நன்றி.", turn_complete=True)],
    ]
    live, sink = run_call(script)
    agent = [t["text"] for t in live.call["transcript"] if t["role"] == "agent"]
    assert agent[0] == "மோட்டார் ஓடுதா?" and agent[1].startswith("மோட்டார் இப்போ ஓடுதா?")
    idx = [e["i"] for e in sink.events if e["type"] == "transcript"]
    assert idx == sorted(idx) and len(set(idx)) == len(live.call["transcript"])


def test_complaints_come_from_the_complaint_system_not_saakshi(monkeypatch):
    from app import config
    c = TestClient(app)
    monkeypatch.setattr(config, "DEV_TOOLS", False)
    monkeypatch.setattr(config, "DEMO_MODE", False)
    body = {"consumer_name": "A", "language": "ta", "type": "NO_SUPPLY", "address_hint": "Velachery"}
    assert c.post("/api/tickets", json=body).status_code == 403
    assert c.post("/api/tickets/TN-4471/assign").status_code == 403
    assert c.post("/api/tickets/TN-4471/work-done", json={"officer_note": "x"}).status_code == 403
    monkeypatch.setattr(config, "DEMO_MODE", True)       # demo: show a job arriving as "work done"
    assert c.post("/api/tickets", json=body).status_code == 403
    assert c.post("/api/tickets/TN-4471/work-done", json={"officer_note": "Phase restored"}).status_code == 200


def test_demo_phone_rings_the_tester(monkeypatch):
    import asyncio
    from app import config, exotel
    sent = {}

    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"Call": {"Sid": "s1"}}

    class Client:
        def __init__(self, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, url, data, auth): sent.update(data); return Resp()
    monkeypatch.setattr(exotel.httpx, "AsyncClient", Client)
    monkeypatch.setattr(config, "DEMO_PHONE", "09000000869")
    asyncio.run(exotel.place_call({"id": "TN-1", "phone": "+91XXXXXXXXXX"}))
    assert sent["From"] == "09000000869" and sent["CustomField"] == "TN-1"


def test_ticket_calls_are_readable_by_l1_and_change_nothing(monkeypatch):
    """The complaint view shows SAAKSHI's finished calls (evidence, proposal, decision) to both roles, read-only."""
    from app import auth, commit, grounding
    app.dependency_overrides.clear()
    auth._cache.clear()
    monkeypatch.setattr(auth, "verify_token", lambda t: {"email": "l1.support@saakshi.test", "exp": 9e9})
    s = store.get_store()
    call = live_session.new_call("TN-4460", "browser")
    call["ended_at"] = call["started_at"]
    call["evidence"] = {"supply_restored": {"outcome": "disputed", "consumer_said": "இல்ல", "summary_en": "No"}}
    review = commit.create_review(call, grounding.get_checklist("NO_SUPPLY", "single_phase"))
    s.put_call({**call, "review_id": review["id"]})
    before = dict(s.get_ticket("TN-4460"))
    c = TestClient(app)
    r = c.get("/api/tickets/TN-4460/calls", headers={"Authorization": "Bearer tok"})
    assert r.status_code == 200, r.text
    [entry] = r.json()
    assert entry["call"]["evidence"]["supply_restored"]["outcome"] == "disputed"
    assert entry["review"]["id"] == review["id"] and entry["review"]["status"] == "PENDING"
    assert c.get("/api/tickets/TN-0000/calls", headers={"Authorization": "Bearer tok"}).status_code == 404
    assert c.get("/api/tickets/TN-4460/calls").status_code == 401
    assert s.get_ticket("TN-4460") == before


def test_confirmed_needs_the_consumers_own_words():
    """Zero false confirmations: no confirm from words never said, and one short yes confirms one item."""
    from app import tools
    assert tools.quote_line("Haan, chal rahe hain", ["Haan, hai.", "Haan, lights aa gayi hain."]) is None
    assert tools.quote_line("lights aa gayi", ["Haan, hai.", "Haan, lights aa gayi hain."]) == 1
    script = [
        [msg(heard="ஆமா, ஓடுது."),
         msg(tool=[("record_evidence", {"item_key": "all_phases", "outcome": "confirmed",
                                        "consumer_said": "மோட்டார் நல்லா ஓடுது", "summary_en": "invented"}),
                   ("record_evidence", {"item_key": "all_phases", "outcome": "confirmed",
                                        "consumer_said": "ஆமா", "summary_en": "yes"}),
                   ("record_evidence", {"item_key": "fault_location_fixed", "outcome": "confirmed",
                                        "consumer_said": "ஆமா", "summary_en": "same yes"})])],
    ] + END
    live, _ = run_call(script)
    ev = live.call["evidence"]
    assert ev["all_phases"]["outcome"] == "confirmed" and "fault_location_fixed" not in ev
    assert [g["why"] for g in live.call["guard"]] == ["not said", "reused"]


def test_noise_gate_turns_down_background_not_the_consumer():
    from app.audio import NoiseGate, SpeechDetector, rms
    vad = SpeechDetector(16000)
    gate = NoiseGate(vad)
    tv = np.full(1600, 400, np.int16).tobytes()
    voice = np.full(1600, 6000, np.int16).tobytes()
    out = []
    for t, f in enumerate([tv] * 10 + [voice] * 8 + [tv] * 10):
        vad.feed(f, t * 0.1)
        out.append(rms(gate.apply(f)))
    assert out[-1] < 40 and min(out[10:18]) > 5000 and out[5] < 40


def test_lookup_help_gives_section_contact_safety_and_outage():
    from datetime import datetime
    from app import tools
    from app.tools import CallContext, IST
    ctx = CallContext(live_session.new_call("TN-4471", "browser"))          # Velachery
    c = ctx.run("lookup_help", {"need": "contact"})
    assert c["section_office"]["number"] == "044-0000-1001" and c["helpline"]["number"].startswith("1800-000")
    s = ctx.run("lookup_help", {"need": "safety"})
    assert s["steps"] and s["emergency"]["number"] == "1800-000-0199"
    assert ctx.run("lookup_help", {"need": "outage"})["planned_outage"] is None
    assert {l["need"] for l in ctx.call["lookups"]} == {"contact", "safety", "contacts", "outage"} and ctx.call["contacts_given"]
    shop = store.get_store().get_ticket("TN-4475")                         # Shop 7, Market Road, Tambaram
    o = tools._outage_for(shop, grounding_outages(), datetime(2026, 12, 4, 11, 0, tzinfo=IST))
    assert o["on_now"] and "Market Road" in o["reason"]
    assert tools._outage_for(shop, grounding_outages(), datetime(2026, 12, 4, 15, 0, tzinfo=IST))["on_now"] is False
    assert tools._outage_for(shop, grounding_outages(), datetime(2026, 12, 9, 11, 0, tzinfo=IST)) is None


def grounding_outages():
    from app import grounding
    return grounding.get_outages_with_source()[0]["outages"]


def test_proposal_flags_invented_numbers_and_shows_history_and_callback():
    from app import commit, grounding
    call = live_session.new_call("TN-4471", "browser")
    call["transcript"] = [{"role": "agent", "text": "Velachery office: 044-0000-1001. Or call 98400 12345."},
                          {"role": "consumer", "text": "சரி"}]
    call["callback_time"] = {"when_en": "after 6 pm", "consumer_said": "ஆறு மணிக்கு மேல"}
    p = commit.build_proposal(call, grounding.get_checklist("PHASE_FAULT", "three_phase"))
    assert p["unknown_numbers"] == ["98400 12345"] and not p["clean"]
    assert p["callback_time"]["when_en"] == "after 6 pm"
    assert p["history"]["count_90d"] == 2 and p["history"]["same_type_30d"] == 2   # TN-4302, TN-4388
    assert commit.build_proposal(dict(call, transcript=[]), grounding.get_checklist("PHASE_FAULT", "three_phase"))["unknown_numbers"] == []


def test_callback_time_means_call_again():
    from app import commit, grounding
    call = live_session.new_call("TN-4460", "browser")
    call.update(evidence={"supply_restored": {"outcome": "unclear"}}, callback_time={"when_en": "after 7 pm"})
    assert commit.build_proposal(call, grounding.get_checklist("NO_SUPPLY", "single_phase"))["action"] == "MARK_UNVERIFIED"


def test_second_check_judges_hedges_go_ahead_and_greeting_replies():
    from app import verify
    t = verify.INSTRUCTION
    assert "hedge" in t and "go ahead" in t and "do you have a minute" in t and "can only lower" not in t

def test_second_check_lowers_unsupported_confirmations(monkeypatch):
    import asyncio
    from app import config, grounding, verify
    monkeypatch.setattr(config, "VERIFY_CONFIRMATIONS", True)
    asked = []

    async def fake(contents):
        asked.append(contents)
        return {"verdict": "yes" if "quoting the consumer: \"हाँ, बिजली" in contents else "unsure", "why": "answers about appliances, not brightness"}
    monkeypatch.setattr(verify, "ask", fake)
    call = {"id": "c1", "transcript": [
        {"role": "agent", "text": "क्या बिजली वापस आ गई है?"}, {"role": "consumer", "text": "हाँ, बिजली आ गई है।"},
        {"role": "agent", "text": "क्या सारे उपकरण ठीक चल रहे हैं?"}, {"role": "consumer", "text": "हाँ, उपकरण तो चल रहे हैं।"}],
        "evidence": {"supply_restored": {"outcome": "confirmed", "consumer_said": "हाँ, बिजली आ गई है।", "line": 0},
                     "voltage_ok": {"outcome": "confirmed", "consumer_said": "हाँ, उपकरण तो चल रहे हैं।", "line": 1}}}
    changed = asyncio.run(verify.check(call, grounding.get_checklist("NO_SUPPLY", "single_phase")))
    assert [c["item_key"] for c in changed] == ["voltage_ok"]
    assert call["evidence"]["voltage_ok"]["outcome"] == "unclear" and call["evidence"]["supply_restored"]["outcome"] == "confirmed"
    assert "क्या सारे उपकरण" in asked[1]   # the model sees the question the consumer was answering


def test_server_drives_the_call_and_the_closing_matches_the_proposal():
    from app import prompt
    from app.tools import CallContext
    ctx = CallContext(live_session.new_call("TN-4484", "browser"))      # PHASE_FAULT, Adyar
    ctx.call["transcript"] = [{"role": "agent", "text": "क्या मोटर चल रही है?"},
                              {"role": "consumer", "text": "नहीं, एक फेज़ अभी भी नहीं आ रहा।"},
                              {"role": "agent", "text": "क्या सही खंभे पर काम हुआ?"},
                              {"role": "consumer", "text": "पता नहीं।"}]
    r = ctx.run("record_evidence", {"item_key": "all_phases", "outcome": "disputed",
                                    "consumer_said": "एक फेज़ अभी भी नहीं आ रहा", "summary_en": "one phase missing"})
    assert r["still_to_find_out"] == ["Fault fixed at the reported location"]
    r = ctx.run("record_evidence", {"item_key": "fault_location_fixed", "outcome": "unclear",
                                    "consumer_said": "पता नहीं", "summary_en": "does not know"})
    assert r["still_to_find_out"] == [] and ctx.call["asked_again"] == ["fault_location_fixed"]
    r = ctx.run("record_evidence", {"item_key": "fault_location_fixed", "outcome": "unclear",
                                    "consumer_said": "पता नहीं", "summary_en": "still does not know"})
    assert "submit_for_review" in r["when_ready"]
    done = ctx.run("submit_for_review", {"summary_en": "x", "language_used": "hi"})
    facts = " ".join(done["tell_them"])
    assert "044-0000-1002" in facts and "goes back to the Adyar section team" in facts and ctx.call["contacts_given"]
    assert "Never say 'I have closed'" in done["how"]
    assert "word for word" in prompt.kickoff({"id": "TN-4484", "language": "hi"}) and "TN-4484" in prompt.kickoff({"id": "TN-4484", "language": "hi"})
    assert len(prompt.system_instruction(ctx.store.get_ticket("TN-4484"), ctx.checklist).split()) < 600


def test_second_check_during_the_call_makes_saakshi_ask_again(monkeypatch):
    from app import config, verify
    monkeypatch.setattr(config, "VERIFY_CONFIRMATIONS", True)
    verdicts = iter(["unsure", "yes"])

    async def fake(contents):
        return {"verdict": next(verdicts), "why": "answer was about appliances, not brightness"}
    monkeypatch.setattr(verify, "ask", fake)
    ev = lambda said: ("record_evidence", {"item_key": "voltage_ok", "outcome": "confirmed", "consumer_said": said, "summary_en": "ok"})
    script = [
        [msg(heard="हाँ, बिजली आ गई है।"), msg(tool=[("record_evidence", {"item_key": "supply_restored", "outcome": "disputed",
                                                                         "consumer_said": "बिजली आ गई", "summary_en": "x"})])],
        [msg(audio=agent_audio(0.1), said="लाइट और पंखे?"), msg(turn_complete=True)],
        [msg(heard="हाँ, उपकरण चल रहे हैं।"), msg(tool=[ev("उपकरण चल रहे हैं")])],
        [msg(tool=[("submit_for_review", {"summary_en": "first try", "language_used": "hi"})])],
        [msg(heard="हाँ, लाइट और पंखे बिल्कुल ठीक हैं।"), msg(tool=[ev("लाइट और पंखे बिल्कुल ठीक हैं")])],
    ] + END
    live, _ = run_call(script, ticket="TN-4460")
    first_submit = [x for x in live.call["tool_log"] if x["tool"] == "submit_for_review"][0]
    assert first_submit["result"]["submitted"] is False and first_submit["result"]["not_clear_yet"][0]["item"] == "Voltage normal"
    assert live.call["rechecked"] == ["voltage_ok"] and live.call["submitted"]
    assert live.call["evidence"]["voltage_ok"]["outcome"] == "confirmed"   # the clear second answer



def test_dropped_gemini_session_reconnects_and_the_call_carries_on():
    class Recording(FakeSession):
        sent = []
        async def send_client_content(self, **kw):
            Recording.sent.append(kw["turns"].parts[0].text)

    async def drop(live):
        raise ConnectionError("received 1011 (internal error)")
    live = live_session.LiveCall("TN-4471", "browser", Sink())

    async def no_sleep(s): pass
    live.sleep = no_sleep
    first = Recording([[msg(heard="ஆமா, மோட்டார் ஓடுது."),
                        msg(tool=[("record_evidence", {"item_key": "all_phases", "outcome": "confirmed",
                                                       "consumer_said": "மோட்டார் ஓடுது", "summary_en": "motor runs"})]),
                        drop]], live)
    second = Recording([[msg(heard="ஆமா, சரியான கம்பம் தான்."),
                         msg(tool=[("record_evidence", {"item_key": "fault_location_fixed", "outcome": "confirmed",
                                                        "consumer_said": "சரியான கம்பம் தான்", "summary_en": "right pole"})])]] + END, live)
    SESSION["queue"] = [first, second]
    asyncio.run(live.run())
    c = live.call
    assert c["reconnects"] == 1 and not c.get("error") and c["submitted"]
    assert set(c["evidence"]) == {"all_phases", "fault_location_fixed"}
    assert "line dropped" in Recording.sent[-1] and "all_phases: confirmed" in Recording.sent[-1]
    assert store.get_store().get_review(c["review_id"])["proposal"]["action"] == "CLOSE"


def test_silent_start_gets_the_greeting_sent_again():
    class Recording(FakeSession):
        sent = []
        async def send_client_content(self, **kw):
            Recording.sent.append(kw["turns"].parts[0].text)

    async def wait_for_watchdog(live):
        for _ in range(20):
            await asyncio.sleep(0)
    live = live_session.LiveCall("TN-4471", "browser", Sink())

    async def no_sleep(s): pass
    live.sleep = no_sleep       # the 8 s watchdog fires at once
    SESSION["session"] = Recording([[wait_for_watchdog, msg(audio=agent_audio(0.1), said="வணக்கம்"),
                                     msg(turn_complete=True)]] + END, live)
    asyncio.run(live.run())
    assert live.call["greeting_retry"] and len([t for t in Recording.sent if "Call connected" in t]) == 2


def test_greeting_line_is_filled_in_when_the_engine_sends_no_transcript():
    from app import prompt
    script = [[msg(audio=agent_audio(0.2)), msg(turn_complete=True)],
              [msg(heard="ஆமா, பேசலாம்."), msg(audio=agent_audio(0.1), said="மோட்டார் ஓடுதா?"), msg(turn_complete=True)]] + END
    live, _ = run_call(script)
    first = live.call["transcript"][0]
    assert first["role"] == "agent" and first.get("scripted_greeting") and first["text"] == prompt.greeting_text(live.ticket)
    assert [t["role"] for t in live.call["transcript"][:3]] == ["agent", "consumer", "agent"]


def test_empty_greeting_line_is_filled_in():
    from app import prompt
    script = [[msg(audio=agent_audio(0.2), said=" "), msg(turn_complete=True)],
              [msg(heard="ஆமா."), msg(audio=agent_audio(0.1), said="மோட்டார் ஓடுதா?"), msg(turn_complete=True)]] + END
    live, _ = run_call(script)
    agent = [t for t in live.call["transcript"] if t["role"] == "agent"]
    assert agent[0]["text"] == prompt.greeting_text(live.ticket) and len([t for t in agent if not t["text"].strip()]) == 0


def test_quote_guard_never_loops():
    from app.tools import CallContext
    ctx = CallContext(live_session.new_call("TN-4471", "browser"))
    ctx.call["transcript"] = [{"role": "consumer", "text": "சரி."}]
    args = {"item_key": "all_phases", "outcome": "confirmed", "consumer_said": "மோட்டார் நல்லா ஓடுது", "summary_en": "x"}
    assert "error" in ctx.run("record_evidence", args) and "error" in ctx.run("record_evidence", args)
    third = ctx.run("record_evidence", args)
    assert third["outcome"] == "unclear" and ctx.call["evidence"]["all_phases"]["outcome"] == "unclear"


def test_submit_waits_for_unanswered_items_once():
    from app.tools import CallContext
    ctx = CallContext(live_session.new_call("TN-4478", "browser"))        # METER_FAULT: 3 items
    ctx.call["transcript"] = [{"role": "agent", "text": "Was the meter replaced?"},
                              {"role": "consumer", "text": "Yes, the meter was replaced and power is fine."}]
    ctx.run("record_evidence", {"item_key": "meter_replaced", "outcome": "confirmed",
                                "consumer_said": "the meter was replaced", "summary_en": "replaced"})
    first = ctx.run("submit_for_review", {"summary_en": "x", "language_used": "en"})
    assert first["submitted"] is False and first["still_to_find_out"] == ["Meter sealed", "Supply restored"]
    second = ctx.run("submit_for_review", {"summary_en": "x", "language_used": "en"})
    assert second["submitted"] is True    # asked once; the proposal shows what is still open


def test_doubt_after_anything_else_triggers_a_recheck(monkeypatch):
    from app import config, verify
    monkeypatch.setattr(config, "VERIFY_CONFIRMATIONS", True)
    seen = []

    async def fake(contents):
        seen.append(contents)
        motor = contents.startswith("Checklist item: All three phases")
        return {"verdict": "unsure" if motor and "not sure about the motor" in contents else "yes", "why": "unsure about the motor"}
    monkeypatch.setattr(verify, "ask", fake)
    rec = lambda k, said: ("record_evidence", {"item_key": k, "outcome": "confirmed", "consumer_said": said, "summary_en": "x"})
    script = [
        [msg(heard="Yes, the motor runs now."), msg(tool=[rec("all_phases", "the motor runs now")])],
        [msg(audio=agent_audio(0.1), said="Right pole?"), msg(turn_complete=True)],
        [msg(heard="Yes, the right pole."), msg(tool=[rec("fault_location_fixed", "the right pole")])],
        [msg(audio=agent_audio(0.1), said="Anything else?"), msg(turn_complete=True)],
        [msg(heard="I think so. I am not sure about the motor."),
         msg(tool=[("submit_for_review", {"summary_en": "x", "language_used": "en"})])],
    ] + END
    live, _ = run_call(script)
    first = [x for x in live.call["tool_log"] if x["tool"] == "submit_for_review"][0]["result"]
    assert first["submitted"] is False and first["not_clear_yet"][0]["item"] == "All three phases restored"


def test_quote_in_another_script_is_matched_to_the_latest_answer():
    from app.tools import CallContext
    ctx = CallContext(live_session.new_call("TN-4487", "browser"))
    ctx.call["transcript"] = [{"role": "agent", "text": "Lights and fans normal?"},
                              {"role": "consumer", "text": "எஸ். லைட்ஸ் அண்ட் ஃபேன்ஸ் ஆர் நார்மல்."}]
    r = ctx.run("record_evidence", {"item_key": "voltage_ok", "outcome": "confirmed",
                                    "consumer_said": "Yes, lights and fans are normal", "summary_en": "normal"})
    assert r["recorded"] == "voltage_ok" and ctx.call["script_mismatch"] == ["voltage_ok"]
    # an invented English quote against an English transcript is still refused
    ctx.call["transcript"].append({"role": "consumer", "text": "Okay."})
    assert "error" in ctx.run("record_evidence", {"item_key": "supply_restored", "outcome": "confirmed",
                                                  "consumer_said": "Power is back fully", "summary_en": "x"})


def test_interrupted_goodbye_lets_the_consumer_finish():
    ev = lambda k, said: ("record_evidence", {"item_key": k, "outcome": "disputed", "consumer_said": said, "summary_en": "x"})
    script = [
        [msg(audio=agent_audio(0.1), said="வணக்கம்"), msg(turn_complete=True)],
        [msg(heard="சொல்லுங்க."), msg(audio=agent_audio(0.1), said="மோட்டார் ஓடுதா?"), msg(turn_complete=True)],
        [msg(heard="இல்ல, ஓடல. தப்பான கம்பம்."),
         msg(tool=[ev("all_phases", "இல்ல, ஓடல"), ev("fault_location_fixed", "தப்பான கம்பம்")])],
        [msg(tool=[("submit_for_review", {"summary_en": "x", "language_used": "ta"})])],
        [msg(audio=agent_audio(0.1), said="மன்னிக்கவும், உங்கள் புகார்"), msg(interrupted=True), msg(turn_complete=True)],
        [msg(heard="சீக்கிரம் சரி பண்ணுவீங்களா?"),
         msg(audio=agent_audio(0.1), said="நேரம் சொல்ல முடியாது, SMS வரும். நன்றி."), msg(turn_complete=True)],
    ]
    live, _ = run_call(script)
    said = [t["text"] for t in live.call["transcript"] if t["role"] == "agent"]
    assert any("SMS வரும்" in s for s in said)          # SAAKSHI answered before the call ended


def test_urgent_handoff_carries_the_safety_steps():
    from app.tools import CallContext
    ctx = CallContext(live_session.new_call("TN-4471", "browser"))
    r = ctx.run("request_human", {"reason": "sparking wire", "urgent": True, "language": "ta"})
    assert r["steps"] and r["emergency"]["number"] == "1800-000-0199"
    assert {l["need"] for l in ctx.call["lookups"]} == {"safety", "contacts"}


def test_call_does_not_end_before_saakshi_speaks_the_closing():
    ev = lambda k: ("record_evidence", {"item_key": k, "outcome": "disputed", "consumer_said": "யாருமே வரல", "summary_en": "x"})
    script = [
        [msg(audio=agent_audio(0.1), said="வணக்கம்"), msg(turn_complete=True)],
        [msg(heard="யாருமே வரல, எதுவும் செய்யல."), msg(tool=[ev("all_phases"), ev("fault_location_fixed")])],
        [msg(tool=[("submit_for_review", {"summary_en": "nobody came", "language_used": "ta"})]), msg(turn_complete=True)],
        [msg(audio=agent_audio(0.1), said="மன்னிக்கவும், புகார் மீண்டும் குழுவுக்கு செல்லும்."), msg(turn_complete=True)],
    ]
    live, _ = run_call(script)
    said = [t["text"] for t in live.call["transcript"] if t["role"] == "agent"]
    assert any("மன்னிக்கவும்" in x for x in said)   # the tool-only turn did not end the call


def test_end_call_waits_for_the_consumer_after_the_closing():
    from app.tools import CallContext
    ctx = CallContext(live_session.new_call("TN-4478", "browser"))
    ctx.call["transcript"] = [{"role": "consumer", "text": "Meter replaced, power fine, but the box is not sealed."}]
    for k, o in (("meter_replaced", "disputed"), ("meter_sealed", "disputed"), ("supply_restored", "disputed")):
        ctx.run("record_evidence", {"item_key": k, "outcome": o, "consumer_said": "the box is not sealed", "summary_en": "x"})
    assert ctx.run("submit_for_review", {"summary_en": "x", "language_used": "en"})["submitted"]
    early = ctx.run("end_call", {"reason": "done"})
    assert "error" in early and any("044-0000-1002" in f for f in early["tell_them"])
    ctx.call["transcript"].append({"role": "consumer", "text": "No, nothing else, thank you."})
    assert ctx.run("end_call", {"reason": "no more questions"})["ok"]


def test_silent_line_before_the_closing_is_wrapped_up():
    # The consumer says "hello?" and then nothing: SAAKSHI is told to wrap up, then the call ends.
    live = live_session.LiveCall("TN-4460", "browser", Sink())
    sent, tasks = [], []
    live._emit_task = lambda coro: (tasks.append(coro), coro.close())
    live._session_ref = object(); live._greeted = True; live._live_at = 100.0
    live._last_agent_at = 105.0; live._last_voice_at = 104.0
    live._watch_silence(110.0)
    assert not live._silence_nudged                      # 5 s quiet: nothing yet
    live._watch_silence(126.0)
    assert live._silence_nudged and live.call["silent_close"] and len(tasks) == 1
    live._watch_silence(142.0)
    assert live.call["ended_because"] == "silent line" and len(tasks) == 2


def test_demo_live_complaint_is_ready_again_after_a_call(monkeypatch):
    # Demo: after a call on the live complaint, a fresh copy goes under To call; the called one stays for review.
    from app import config
    monkeypatch.setattr(config, "DEMO_MODE", True)
    s = store.get_store()
    t = s.get_ticket("TN-4471")
    s.update_ticket("TN-4471", t["version"], {"demo_live": True})
    s.update_ticket("TN-4471", s.get_ticket("TN-4471")["version"], {"status": "AWAITING_VERIFICATION"})
    live, _ = run_call([[msg(audio=agent_audio(0.1), said="வணக்கம்"), msg(turn_complete=True)]] + END, ticket="TN-4471")
    assert live.call.get("review_id")     # the call ended and went to the supervisor
    ready = [x for x in s.list_tickets() if x.get("demo_live")]
    assert len(ready) == 1 and ready[0]["id"] != "TN-4471" and ready[0]["status"] == "AWAITING_VERIFICATION"
    assert ready[0]["language"] == "ta" and ready[0]["officer_note"] == "Phase restored at gate pole"
    assert not s.get_ticket("TN-4471").get("demo_live")
