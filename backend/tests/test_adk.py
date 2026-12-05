"""The SAAKSHI ADK agent, run live through real ADK machinery against a fake Gemini Live model."""
import asyncio
import contextlib

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.base_llm_connection import BaseLlmConnection
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app import agent as saakshi_agent
from app import config, live_session, store
from app.tools import DECLARATIONS

AUDIO = b"\x00\x01" * 2400  # 100 ms at 24 kHz
SCRIPT = {}


def audio_turn(said):
    return [LlmResponse(content=types.Content(role="model", parts=[
                types.Part(inline_data=types.Blob(data=AUDIO, mime_type="audio/pcm;rate=24000"))])),
            LlmResponse(output_transcription=types.Transcription(text=said, finished=False), partial=True),
            LlmResponse(output_transcription=types.Transcription(text=said, finished=True)),  # ADK's repeat
            LlmResponse(turn_complete=True)]


def tool_call(name, args, i):
    return [LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(id=f"fc{i}", name=name, args=args))]))]


class FakeConnection(BaseLlmConnection):
    """Plays one scripted step each time the agent sends something (the greeting cue or a tool result)."""

    def __init__(self, steps):
        self.steps, self.q, self.sent = list(steps), asyncio.Queue(), []

    async def send_history(self, history): pass
    async def send_realtime(self, blob): pass
    async def send_context_update(self, **kw): pass
    async def close(self): await self.q.put(None)

    async def send_content(self, content):
        self.sent.append(content)
        if self.steps:
            for r in self.steps.pop(0):
                await self.q.put(r)

    async def receive(self):
        while True:
            r = await self.q.get()
            if r is None:
                return
            yield r


class FakeLiveModel(BaseLlm):
    model: str = "fake-live"

    async def generate_content_async(self, llm_request, stream=False):
        yield LlmResponse()

    @contextlib.asynccontextmanager
    async def connect(self, llm_request):
        SCRIPT["request"] = llm_request
        conn = FakeConnection(SCRIPT["steps"])
        SCRIPT["conn"] = conn
        yield conn


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RECORDINGS_DIR", str(tmp_path / "audio"))
    monkeypatch.setattr(config, "LIVE_SCRIPTED", False)
    monkeypatch.setattr(config, "LIVE_ENGINE", "adk")
    monkeypatch.setattr(config, "SUBTITLES", False)
    store.reset_memory_store()
    SCRIPT.clear()


class Sink(live_session.AudioSink):
    def __init__(self): self.played, self.events = 0, []
    async def play(self, pcm): self.played += 1
    async def event(self, p): self.events.append(p)


def run(steps):
    SCRIPT["steps"] = steps
    sink = Sink()
    live = live_session.LiveCall("TN-4471", "browser", sink)
    live.adk_model = FakeLiveModel()

    async def no_sleep(s): pass
    live.sleep = no_sleep
    asyncio.run(asyncio.wait_for(live.run(), 20))
    return live, sink


STEPS = [
    audio_turn("வணக்கம், இது SAAKSHI. "),                      # after the "call connected" cue
    tool_call("record_evidence", {"item_key": "all_phases", "outcome": "disputed",
                                  "consumer_said": "மோட்டார் ஓடல", "summary_en": "Motor not running"}, 1),
    tool_call("record_evidence", {"item_key": "fault_location_fixed", "outcome": "unclear",
                                  "consumer_said": "தெரியல", "summary_en": "Does not know"}, 3),
    tool_call("submit_for_review", {"summary_en": "Phase still missing.", "language_used": "ta"}, 2),
    [LlmResponse(input_transcription=types.Transcription(text="இல்ல, வேற எதுவும் இல்ல.", finished=True))]
    + tool_call("end_call", {"reason": "no more questions"}, 4),
    audio_turn("நன்றி. "),
]


def test_adk_agent_runs_a_live_call_and_its_tools_record_evidence():
    live, sink = run([STEPS[0] + STEPS[1] + STEPS[2], STEPS[3], STEPS[4], STEPS[5]])
    c = store.get_store().get_call(live.call["id"])
    assert c["engine"] == "adk" and "error" not in c, c.get("error")
    assert c["evidence"]["all_phases"]["outcome"] == "disputed"   # ADK ran our tool
    assert c["submitted"] and c["review_id"]
    assert sink.played >= 2
    # ADK repeats each line as one "finished" transcript; the call keeps each line once
    assert [(t["role"], t["text"]) for t in c["transcript"]] == [
        ("agent", "வணக்கம், இது SAAKSHI."), ("consumer", "இல்ல, வேற எதுவும் இல்ல."), ("agent", "நன்றி.")]
    kinds = [e["kind"] for e in store.get_store().list_audit("TN-4471")]
    assert "answer" in kinds and "proposed" in kinds
    assert any(e["type"] == "evidence" for e in sink.events)
    # the ticket itself is untouched until a supervisor decides
    assert store.get_store().get_ticket("TN-4471")["status"] == "AWAITING_REVIEW"
    # tool results went back to the model as function responses
    resp = [p.function_response for ct in SCRIPT["conn"].sent for p in (ct.parts or []) if p.function_response]
    assert [r.name for r in resp] == ["record_evidence", "record_evidence", "submit_for_review", "end_call"]
    assert live.call["id"] not in saakshi_agent.CALLS  # unregistered after the call


def test_adk_agent_gets_the_ticket_prompt_and_only_the_safe_tools():
    run([STEPS[0] + STEPS[3], STEPS[4], STEPS[5]])
    req = SCRIPT["request"]
    text = str(req.config.system_instruction)
    assert "TN-4471" in text and "all_phases" in text and "never closes or reopens" in text and "a supervisor" in text
    names = set(req.tools_dict)
    assert names == {d["name"] for d in DECLARATIONS}   # same tools as the direct path
    assert not any(w in n for n in names for w in ("close", "reopen", "dispatch", "update", "approve"))


def test_adk_failure_is_shown_as_a_failed_call():
    class Broken(FakeLiveModel):
        @contextlib.asynccontextmanager
        async def connect(self, llm_request):
            raise RuntimeError("Publisher model not found: gemini-3.8-live")
            yield
    SCRIPT["steps"] = []
    live = live_session.LiveCall("TN-4471", "browser", Sink())
    live.adk_model = Broken()
    asyncio.run(asyncio.wait_for(live.run(), 20))
    c = store.get_store().get_call(live.call["id"])
    assert "not found" in c["error"] and "LIVE_MODEL" in c["error_explained"]


def test_record_tools_do_not_block_the_agent():
    from google.genai import types
    from app import agent
    decl = {t.name: t._get_declaration() for t in agent.TOOLS}
    by = {t.name: t for t in agent.TOOLS}
    assert by["record_evidence"].response_scheduling == types.FunctionResponseScheduling.WHEN_IDLE
    assert by["record_correction"].behavior == types.Behavior.NON_BLOCKING
    assert by["get_checklist"].behavior is None and by["submit_for_review"].behavior is None
    assert decl["record_evidence"].name == "record_evidence"
