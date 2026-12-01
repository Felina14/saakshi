"""Bridges one phone or browser call to a Gemini Live session.

The caller-side transport (browser WebSocket or Exotel AgentStream) gives us 16 kHz PCM16 audio
and an AudioSink to play the agent's 24 kHz audio back. This class handles tools, transcripts,
barge-in and latency measurement.
"""
import asyncio
import time
import uuid

from google import genai
from google.genai import types

from . import commit, config, prompt
from .audio import rms
from .store import get_store, now_iso
from .tools import DECLARATIONS, CallContext

SPEECH_RMS = 500.0  # energy threshold that counts as the consumer speaking


class AudioSink:
    async def play(self, pcm24k: bytes): ...
    async def clear(self): ...
    async def event(self, payload: dict): ...  # optional UI events (transcripts, tool calls)


def new_call(ticket_id: str, channel: str) -> dict:
    call = {"id": f"call-{uuid.uuid4().hex[:10]}", "ticket_id": ticket_id, "channel": channel,
            "started_at": now_iso(), "transcript": [], "evidence": {}, "latency_ms": []}
    get_store().put_call(call)
    return call


def _client():
    return genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)


def _config(ticket: dict) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(parts=[types.Part(text=prompt.system_instruction(ticket))]),
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in DECLARATIONS])],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )


class LiveCall:
    def __init__(self, ticket_id: str, channel: str, sink: AudioSink):
        self.store = get_store()
        self.ticket = self.store.get_ticket(ticket_id)
        self.call = new_call(ticket_id, channel)
        self.ctx = CallContext(self.call)
        self.sink = sink
        self.in_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._last_voice = None      # when the consumer last spoke
        self._awaiting_reply = False  # consumer spoke, agent has not answered yet
        self._hung_up = False

    async def push_audio(self, pcm16k: bytes):
        if rms(pcm16k) > SPEECH_RMS:
            self._last_voice = time.monotonic()
            self._awaiting_reply = True
        await self.in_q.put(pcm16k)

    async def hangup(self):
        await self.in_q.put(None)

    async def run(self):
        try:
            async with _client().aio.live.connect(model=config.LIVE_MODEL, config=_config(self.ticket)) as session:
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text="[Call connected. Begin.]")]),
                    turn_complete=True)
                sender = asyncio.create_task(self._send(session))
                try:
                    await self._receive(session)
                finally:
                    sender.cancel()
        finally:
            self._finish()
            await self.sink.event({"type": "ended", "call_id": self.call["id"], "review_id": self.call.get("review_id")})

    async def _send(self, session):
        while True:
            chunk = await self.in_q.get()
            if chunk is None:
                self._hung_up = True
                await session.close()
                return
            await session.send_realtime_input(
                audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={config.LIVE_INPUT_RATE}"))

    async def _receive(self, session):
        while not (self.ctx.submitted_and_said_bye() or self._hung_up):
            try:
                await self._receive_turn(session)
            except Exception:  # session closed by hang-up or network drop
                break

    async def _receive_turn(self, session):
            async for msg in session.receive():
                if msg.tool_call:
                    await self._tools(session, msg.tool_call)
                sc = msg.server_content
                if not sc:
                    continue
                if sc.interrupted:
                    await self.sink.clear()  # barge-in: stop playing the agent's audio now
                if sc.model_turn:
                    for part in sc.model_turn.parts or []:
                        if part.inline_data and part.inline_data.data:
                            self._mark_latency()
                            await self.sink.play(part.inline_data.data)
                if sc.input_transcription and sc.input_transcription.text:
                    self._transcript("consumer", sc.input_transcription.text)
                if sc.output_transcription and sc.output_transcription.text:
                    self._transcript("agent", sc.output_transcription.text)
                if sc.turn_complete and self.ctx.submitted:
                    self.ctx.turns_after_submit += 1

    async def _tools(self, session, tool_call):
        responses = []
        for fc in tool_call.function_calls:
            result = self.ctx.run(fc.name, dict(fc.args or {}))
            await self.sink.event({"type": "tool", "name": fc.name, "args": dict(fc.args or {}), "result": result})
            responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response={"result": result}))
        await session.send_tool_response(function_responses=responses)

    def _mark_latency(self):
        if self._awaiting_reply and self._last_voice is not None:
            ms = (time.monotonic() - self._last_voice) * 1000
            self.call.setdefault("latency_ms", []).append(round(ms))
            self._awaiting_reply = False

    def _transcript(self, role, text):
        tr = self.call.setdefault("transcript", [])
        if tr and tr[-1]["role"] == role:
            tr[-1]["text"] += text  # transcription arrives in fragments
        else:
            tr.append({"role": role, "text": text, "t": now_iso()})
        asyncio.create_task(self.sink.event({"type": "transcript", "role": role, "text": text}))

    def _finish(self):
        self.call["ended_at"] = now_iso()
        self.ctx.save()
        review = commit.create_review(self.call, self.ctx.checklist)
        self.call["review_id"] = review["id"]
        self.ctx.save()
