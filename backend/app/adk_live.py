"""Runs the SAAKSHI ADK agent live on Gemini, behind the session interface LiveCall already uses.

LiveCall keeps everything that has to be measured or enforced at our server: the energy VAD, the
local barge-in guard, reply and barge-in timing, the two-track recording and the playback estimate.
ADK runs the agent: the Gemini Live connection, the system instruction and the tools. This module
turns ADK's event stream back into the message shape LiveCall reads (server_content with audio,
transcriptions, interrupted, turn_complete), so both paths share one tested call handler.

ADK runs the tools itself; each one calls LiveCall.run_tool through app.agent.CALLS.
"""
import asyncio
import contextlib
import logging
import types as pytypes

from google.adk.agents import LiveRequestQueue
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from . import agent as saakshi_agent
from . import config, live_config

log = logging.getLogger("saakshi.adk")
NS = pytypes.SimpleNamespace
APP = "saakshi"
_sessions = InMemorySessionService()


def _msg(audio=None, heard=None, said=None, interrupted=False, turn_complete=False):
    return NS(tool_call=None, server_content=NS(
        interrupted=interrupted, turn_complete=turn_complete,
        model_turn=NS(parts=[NS(inline_data=NS(data=audio))]) if audio else None,
        input_transcription=NS(text=heard) if heard else None,
        output_transcription=NS(text=said) if said else None))


class AdkSession:
    """What LiveCall calls a session: send audio and text in, receive one agent turn at a time."""

    def __init__(self, runner: Runner, session, run_config: RunConfig):
        self.queue = LiveRequestQueue()
        self.out: asyncio.Queue = asyncio.Queue()
        self.runner, self.session, self.run_config = runner, session, run_config
        self.error: BaseException | None = None
        self._partial_seen = {"in": False, "out": False}
        self.pump = asyncio.create_task(self._pump())

    # ---- the interface LiveCall uses
    async def send_client_content(self, turns, turn_complete=True):
        self.queue.send_content(turns)

    async def send_realtime_input(self, audio):
        self.queue.send_realtime(audio)

    async def send_tool_response(self, function_responses):
        pass  # ADK answers tool calls itself

    async def close(self):
        self.queue.close()

    async def receive(self):
        """Messages of one agent turn, ending after turn_complete. Ends early if the run stops."""
        while True:
            m = await self.out.get()
            if m is None:
                await self.out.put(None)  # every later receive() ends at once too
                if self.error:
                    raise self.error
                return
            yield m
            if m.server_content.turn_complete:
                return

    # ---- ADK events -> LiveCall messages
    def _transcript(self, kind: str, tr) -> str | None:
        """ADK sends fragments (finished=False) and then the whole line again (finished=True).
        Keep the fragments; use a finished line only when no fragments came (Gemini 3.x input)."""
        if not tr or not tr.text:
            return None
        if not tr.finished:
            self._partial_seen[kind] = True
            return tr.text
        had = self._partial_seen[kind]
        self._partial_seen[kind] = False
        return None if had else tr.text

    async def _pump(self):
        try:
            async for ev in self.runner.run_live(user_id=self.session.user_id, session_id=self.session.id,
                                                 live_request_queue=self.queue,
                                                 run_config=self.run_config):
                if ev.error_code:
                    raise RuntimeError(f"{ev.error_code}: {ev.error_message}")
                if ev.interrupted:
                    await self.out.put(_msg(interrupted=True))
                if ev.content and ev.content.parts:
                    for part in ev.content.parts:
                        if part.inline_data and part.inline_data.data and \
                                (part.inline_data.mime_type or "").startswith("audio"):
                            await self.out.put(_msg(audio=part.inline_data.data))
                heard = self._transcript("in", ev.input_transcription)
                said = self._transcript("out", ev.output_transcription)
                if heard or said:
                    await self.out.put(_msg(heard=heard, said=said))
                if ev.turn_complete:
                    await self.out.put(_msg(turn_complete=True))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.error("ADK live run failed: %s: %s", type(e).__name__, e)
            self.error = e
        finally:
            await self.out.put(None)


class _Connect:
    def __init__(self, live_call, model=None):
        self.live_call, self.model = live_call, model

    async def __aenter__(self):
        call = self.live_call.call
        saakshi_agent.CALLS[call["id"]] = self.live_call
        agent = saakshi_agent.build_agent(self.model)
        runner = Runner(app_name=APP, agent=agent, session_service=_sessions)
        session = await _sessions.create_session(
            app_name=APP, user_id=call["ticket_id"], session_id=call["id"],
            state={"call_id": call["id"], "ticket": self.live_call.ticket, "checklist": self.live_call.ctx.checklist})
        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI, response_modalities=["AUDIO"],
            input_audio_transcription=live_config.input_transcription(self.live_call.ticket),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            realtime_input_config=live_config.realtime_input(),
            proactivity=live_config.proactivity(),
            speech_config=live_config.speech(),
            # Gemini's own resumption: after a drop the session carries on with its context (ADK reconnects)
            session_resumption=types.SessionResumptionConfig() if config.LIVE_RESUMPTION else None)
        self.session = AdkSession(runner, session, run_config)
        return self.session

    async def __aexit__(self, *exc):
        self.session.queue.close()
        self.session.pump.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self.session.pump
        saakshi_agent.CALLS.pop(self.live_call.call["id"], None)
        with contextlib.suppress(Exception):
            await _sessions.delete_session(app_name=APP, user_id=self.live_call.call["ticket_id"],
                                           session_id=self.live_call.call["id"])
        return False


def connect(live_call, model=None):
    return _Connect(live_call, model)
