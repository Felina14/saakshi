"""Bridges one phone or browser call to a Gemini Live session.

The caller-side transport (browser WebSocket or Exotel AgentStream) gives us 16 kHz PCM16 audio
and an AudioSink to play the agent's 24 kHz audio back. This class handles tools, transcripts,
barge-in and latency measurement.

Two timings are stored per agent turn (call["turns"]) and as flat lists for the Results screen:
- reply_ms: end of the consumer's speech -> first audio chunk of the agent's next turn.
- bargein_ms: consumer starts speaking while agent audio is playing -> the server tells the caller
  to stop playback (Gemini's `interrupted`, or our own clear when Gemini has already finished the turn).
- false cut-offs: an interruption (by Gemini or by us) after which no consumer words are transcribed
  within CUTOFF_GRACE seconds of the agent's next turn starting. TV or noise stopped the agent. This is
  an automatic estimate; labelled scenarios (expected_interruptions) give the exact count in score.py.
Both timings use the arrival time of audio frames at this server, so network time to and from the caller is
not included. Say so when quoting the numbers.
"""
import asyncio
import collections
import logging
import re
import time
import uuid

from google import genai
from google.genai import types

from . import adk_live, audit, commit, config, dev_live, errors, live_config, monitor, prompt, subtitles, verify
from .audio import NoiseGate, SpeechDetector, rms
from .langdetect import LanguageTracker
from .recording import CallRecorder
from .store import get_store, now_iso
from .tools import DECLARATIONS, CallContext

log = logging.getLogger("saakshi.live")


# transcription artefacts: <no speech>, <noise>, {pause}, and HTML comments like <!-- Awaiting user response -->
_NOISE = re.compile(r"<!--.*?-->|<\s*[a-z][a-z _:-]{1,30}\s*>|\{\s*pause\s*\}", re.I | re.S)  # also <speaker:audio>


def clean_line(text: str) -> str:
    """Drop transcription artefacts (<no speech>, {pause}) and the doubled spaces or stops they leave."""
    t = _NOISE.sub(" ", text).replace("«", "").replace("»", "")
    t = re.sub(r"\s+([.,?!।])", r"\1", t)
    t = re.sub(r"([.?!।])\1+", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def _tidy(v):
    """Tool text joins into sentences later ("..., at the pole."), so drop a trailing stop."""
    return v.strip().rstrip(".;, ") if isinstance(v, str) else v


class AudioSink:
    async def play(self, pcm24k: bytes): ...
    async def clear(self): ...
    async def event(self, payload: dict): ...  # optional UI events (transcripts, tool calls)
    async def flush(self): ...                 # agent turn ended: send any buffered audio
    async def finish(self): ...                # call is over: hang up


def new_call(ticket_id: str, channel: str) -> dict:
    call = {"id": f"call-{uuid.uuid4().hex[:10]}", "ticket_id": ticket_id, "channel": channel,
            "started_at": now_iso(), "model": config.LIVE_MODEL, "transcript": [], "evidence": {},
            "turns": [], "latency_ms": [], "bargein_ms": []}
    get_store().put_call(call)
    return call


def _client():
    return genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)


def _config(ticket: dict, checklist: dict) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(parts=[types.Part(text=prompt.system_instruction(ticket, checklist))]),
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in DECLARATIONS])],
        input_audio_transcription=live_config.input_transcription(ticket),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=live_config.realtime_input(),
        proactivity=live_config.proactivity(),
        speech_config=live_config.speech(),
    )


class _Dropped(Exception):
    """The Live session ended before the call did; the caller may reconnect."""
    def __init__(self, error):
        super().__init__(str(error))
        self.error = error


class LiveCall:
    PLAYOUT_MAX_WAIT = 8.0  # seconds to wait for the goodbye to finish playing before hanging up
    LOCAL_BARGEIN_MS = 250  # continuous consumer speech above the adaptive floor before we stop playback
    CUTOFF_GRACE = 2.0      # seconds after the next agent turn starts for the consumer's words to show up

    def __init__(self, ticket_id: str, channel: str, sink: AudioSink, clock=time.monotonic,
                 scenario: str | None = None):
        self.store = get_store()
        self.ticket = self.store.get_ticket(ticket_id)
        self.call = new_call(ticket_id, channel)
        self.scripted = config.DEV_TOOLS and config.LIVE_SCRIPTED
        if self.scripted:
            self.call["scripted"] = True  # dev stand-in for Gemini: excluded from every metric
        if scenario:
            self.call["scenario"] = scenario
        self.ctx = CallContext(self.call)
        self.call["checklist"] = self.ctx.t_get_checklist()
        self.sink = sink
        self.clock = clock
        self.sleep = asyncio.sleep
        self.in_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.vad = SpeechDetector(config.LIVE_INPUT_RATE)
        self.gate = NoiseGate(self.vad) if config.LIVE_NOISE_GATE else None
        self._hung_up = False
        self._play_until = 0.0         # estimated time the caller finishes playing queued agent audio
        self._turn_open = False        # agent is generating a turn
        self._turn = None              # metrics dict of the current/last agent turn
        self._pending_reply = False    # consumer spoke since the agent's last turn started
        self._barge_start = None       # consumer started speaking over agent audio at this time
        self._cut = None               # interrupted turn still waiting for consumer words
        self._cut_deadline = None      # ... until this time (set when the next agent turn starts)
        self._tasks = set()
        self.call["false_cutoffs"] = 0
        self.recorder = CallRecorder(clock())
        self.lang = LanguageTracker(self.ticket.get("language", "en"))
        self._lang_label = None
        self._turn_plays_at = None     # where the current agent turn starts in the recording
        self._labels = {i["key"]: i["label"] for i in self.call["checklist"]["items"]}
        self.adk_model = None          # tests pass a fake ADK model here
        self.translate = subtitles.to_english  # tests swap in a fake
        self._subtitled: set = set()
        self._split_agent = False
        self._subs: set = set()
        self._greeted = False          # first agent audio arrived (caller audio held until then)
        self._checks: dict = {}        # item key -> running second check of its "confirmed"
        self._final_checks: list = []  # whole-call re-checks started when every item is answered
        self._final_check_at = 0       # transcript length when they started
        self._late_checks: list = []   # re-checks after "anything else?" that the goodbye did not wait for
        self._session_ref = None       # the open Live session (for server nudges)
        self._last_voice_at = None     # last frame at the consumer's voice level (reply time)
        self._submit_turns = None      # number of agent turns when end_call succeeded
        self._submitted_at = None      # when submit_for_review succeeded (silence after it ends the call)
        self._silence_nudged = False
        self._long_nudged = False
        self._loud = collections.deque()  # (time, line busy) over the last NOISE_NUDGE_S
        self._last_agent_at = 0.0      # when SAAKSHI last produced audio
        self._live_at = None

    # ---------- caller audio in
    async def push_audio(self, pcm16k: bytes):
        now = self.clock()
        self._check_cut(now)
        self.recorder.consumer(pcm16k, now)
        # The end of the consumer's speech, for reply time: the last frame at their own voice level while SAAKSHI
        # is silent. Phone-line noise and SAAKSHI's echo stay below it, so they no longer hide the real end.
        r = rms(pcm16k)
        peak = self.gate.peak if self.gate else None
        if (r >= max(self.vad.threshold(), 0.3 * peak if peak else 0.0) and not self._turn_open
                and now >= self._play_until):
            self._last_voice_at = now
        if self.vad.feed(pcm16k, now) == "start":
            self._pending_reply = True
            if now < self._play_until:
                self._barge_start = self.vad.speech_started_at
        if (self._barge_start is not None and not self._turn_open and now < self._play_until
                and self.vad.speaking and self.vad.loud_ms >= self.LOCAL_BARGEIN_MS and not self._in_greeting(now)):
            # Gemini already finished generating this turn, so it will not send `interrupted`, but the
            # caller is still playing it. Stop it here, only after LOCAL_BARGEIN_MS of steady speech
            # so a short TV or traffic burst does not cut the agent off.
            await self._interrupt("local")
        talking = self._turn_open or now < self._play_until
        if self._in_greeting(now):
            # The greeting carries the AI and recording notice: a "hello?" said over it must not cut it short.
            # Gemini hears silence until it ends (the recording keeps the consumer's real audio).
            pcm16k = bytes(len(pcm16k))
        await self.in_q.put(self.gate.apply(pcm16k, agent_talking=talking) if self.gate else pcm16k)
        self._watch_noise(now, r, peak)
        self._watch_silence(now)

    def _in_greeting(self, now) -> bool:
        """SAAKSHI's first turn (the fixed greeting) is still being generated or played."""
        return (self._turn is not None and self._turn["n"] == 1 and not self.scripted
                and (self._turn_open or now < self._play_until))

    LONG_CALL_S = 300             # a call this long: SAAKSHI sums up what happens next and closes politely
    SILENT_AFTER_CLOSING_S = 20   # consumer says nothing after the closing: SAAKSHI says goodbye
    HANGUP_AFTER_NUDGE_S = 15     # and if the call still has not ended, hang up

    def _watch_silence(self, now):
        """The call ends when the consumer has no more questions; this only covers a silent or dropped line."""
        if (not self._long_nudged and self._live_at and now - self._live_at >= self.LONG_CALL_S
                and self._session_ref is not None and not self.ctx.end_requested):
            self._long_nudged = True
            session = self._session_ref

            async def wrap_up():
                try:
                    await session.send_client_content(turns=types.Content(role="user", parts=[types.Part(
                        text="[The call has gone on for five minutes. Record what you know, call submit_for_review, tell "
                             "them what happens next and whom to contact, and close politely with end_call.]")]),
                        turn_complete=True)
                except Exception as e:
                    log.warning("call %s: wrap-up nudge failed: %s", self.call["id"], e)
            self._emit_task(wrap_up())
        if self.ctx.end_requested or self._session_ref is None or not self._greeted or not self._live_at:
            return
        # A silent line, before or after the closing: SAAKSHI says goodbye, then the call ends.
        last = max(self._last_voice_at or 0, self._last_agent_at, self._submitted_at or 0, self._live_at)
        if self._turn_open or now < self._play_until:
            return
        if not self._silence_nudged and now - last >= self.SILENT_AFTER_CLOSING_S:
            self._silence_nudged = True
            self.call["silent_close"] = True   # end_call may go ahead without an answer
            self._silence_nudged_at = now
            session = self._session_ref
            submitted = self._submitted_at is not None

            async def nudge():
                try:
                    await session.send_client_content(turns=types.Content(role="user", parts=[types.Part(
                        text=("[The consumer has been silent for a while. Say a short, polite goodbye and call end_call.]"
                              if submitted else
                              "[The consumer has been silent for a while. Say the team will call back later, call "
                              "submit_for_review with what you know, then say a short goodbye and call end_call.]"))]),
                        turn_complete=True)
                except Exception as e:
                    log.warning("call %s: silence nudge failed: %s", self.call["id"], e)
            self._emit_task(nudge())
        elif self._silence_nudged and now - self._silence_nudged_at >= self.HANGUP_AFTER_NUDGE_S:
            self.call["ended_because"] = "silent line"
            self._emit_task(self.hangup())

    def _watch_noise(self, now, r=0.0, peak=None):
        """A TV or other voices can keep Gemini waiting for the 'speaker' to finish. If SAAKSHI has said nothing
        for NOISE_NUDGE_S while the line was busy with sound most of that time, tell it to ask the consumer to
        turn the TV down or move somewhere quieter, as a person on the phone would."""
        if not config.NOISE_NUDGE_S or self._session_ref is None or not self._greeted:
            return
        # busy with NOISE: sound on the line that is quieter than the consumer's own voice (a long talker is not noise)
        noisy = (self.vad.speaking or self.vad.loud_ms > 0) and (peak is None or r < 0.3 * peak)
        self._loud.append((now, noisy))
        while self._loud and self._loud[0][0] < now - config.NOISE_NUDGE_S:
            self._loud.popleft()
        quiet_agent = not self._turn_open and now >= self._play_until and now - self._last_agent_at >= config.NOISE_NUDGE_S
        busy = len(self._loud) >= 10 and sum(1 for _, x in self._loud if x) / len(self._loud) >= 0.6
        if quiet_agent and busy and self.call.get("noise_nudges", 0) < 2 and not self.ctx.submitted:
            self.call["noise_nudges"] = self.call.get("noise_nudges", 0) + 1
            self._last_agent_at = now   # one nudge per stall
            lang = prompt.LANG_NAMES.get(self.ticket.get("language", "en"), "English")
            log.info("call %s: busy line and no reply for %ss; asking SAAKSHI to mention the noise", self.call["id"], config.NOISE_NUDGE_S)
            session = self._session_ref

            async def nudge():
                try:
                    await session.send_client_content(turns=types.Content(role="user", parts=[types.Part(
                        text=f"[The line is noisy: it sounds like a TV or other people talking. In {lang} or the language "
                             "they are using, politely ask them to turn the TV down or move somewhere quieter, then repeat "
                             "your last question.]")]), turn_complete=True)
                except Exception as e:
                    log.warning("call %s: noise nudge failed: %s", self.call["id"], e)
            self._emit_task(nudge())

    def _emit_task(self, coro):
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def hangup(self):
        await self.in_q.put(None)

    # ---------- session
    async def run(self):
        log.info("call %s ticket %s via %s: connecting to %s in %s", self.call["id"], self.ticket["id"],
                 self.call["channel"], config.LIVE_MODEL, config.LOCATION)
        monitor.started(self.ticket["id"], self.call)
        if not self.scripted:
            self._emit_task(verify.warm())
        audit.record(self.ticket["id"], "call_started", f"Verification call started ({'phone, Exotel' if self.call['channel'] == 'phone' else 'browser test call'}).",
                     audit.AGENT, call_id=self.call["id"], scripted=self.scripted or None)
        await self._event({"type": "status", "state": "connecting", "scripted": self.scripted,
                           "call_id": self.call["id"], "channel": self.call["channel"]})
        try:
            for attempt in range(1 + config.LIVE_RECONNECTS):
                try:
                    await self._session(resume=attempt > 0)
                    break
                except _Dropped as d:
                    if attempt >= config.LIVE_RECONNECTS:
                        raise d.error
                    # The line to Gemini dropped (seen: 1011 internal error). The consumer is still on the
                    # phone: open a new session and carry on from what is recorded.
                    self.call["reconnects"] = self.call.get("reconnects", 0) + 1
                    log.warning("call %s: Live session dropped (%s); reconnecting", self.call["id"], d.error)
                    audit.record(self.ticket["id"], "reconnected", "The line to Gemini dropped; SAAKSHI reconnected "
                                 "and carried on.", "System", call_id=self.call["id"], error=str(d.error)[:200])
                    self._turn_open = False
                    while not self.in_q.empty():   # audio queued during the drop is stale
                        self.in_q.get_nowait()
        except Exception as e:
            self._fail(e)
        finally:
            if not self._hung_up and not self.call.get("error"):
                await self._wait_for_playout()
            try:
                await self.sink.finish()
            except Exception:
                log.exception("call %s: sink finish failed", self.call["id"])
            await self._finish_subtitles()  # stored on the call, so they reach the review
            await self._second_check()      # before the proposal: may lower "confirmed" to "unclear"
            self._finish()
            if self._tasks:  # let queued transcript events reach the caller before "ended"
                await asyncio.gather(*self._tasks, return_exceptions=True)
            await self._event({"type": "ended", "call_id": self.call["id"],
                               "review_id": self.call.get("review_id"), "error": self.call.get("error"),
                               "error_explained": self.call.get("error_explained")})
            monitor.stopped(self.ticket["id"])

    def _fill_greeting(self):
        """ADK does not deliver the transcript of the first (greeting) turn. The greeting is fixed text
        (prompt.GREETING), so when the first turn has played and no agent line came, write it in, marked."""
        tr = self.call.setdefault("transcript", [])
        if (self._greeted and not self.call.get("greeting_filled")
                and not any(t["role"] == "agent" and (t.get("text") or "").strip() for t in tr)):
            text = prompt.greeting_text(self.ticket)
            if text:
                self.call["greeting_filled"] = True
                empty = next((t for t in tr if t["role"] == "agent"), None)   # ADK sometimes sends an empty line
                if empty is not None:
                    empty.update(text=text, scripted_greeting=True)
                    i = tr.index(empty)
                else:
                    tr.insert(0, {"role": "agent", "text": text, "t": self.call.get("started_at"), "scripted_greeting": True})
                    i = 0
                self._emit({"type": "transcript", "role": "agent", "text": text, "line": text, "i": i})

    async def _greeting_watchdog(self, session):
        """If SAAKSHI has not started its greeting GREETING_RETRY_S after connecting, send the start once more.
        Seen in eval runs: a Live session that never begins its first turn, leaving the consumer in silence."""
        if not config.GREETING_RETRY_S:
            return
        log.info("call %s: greeting watchdog armed (%ss)", self.call["id"], config.GREETING_RETRY_S)
        await self.sleep(config.GREETING_RETRY_S)
        if not self._greeted and not self._hung_up:
            log.warning("call %s: no greeting after %ss, sending the start again", self.call["id"], config.GREETING_RETRY_S)
            self.call["greeting_retry"] = True
            await session.send_client_content(
                turns=types.Content(role="user", parts=[types.Part(text=prompt.kickoff(self.ticket))]), turn_complete=True)

    async def _session(self, resume=False):
        if self.scripted:
            log.warning("call %s: using the DEV scripted session, not Gemini", self.call["id"])
            connection = dev_live.connect(self.ticket, self.ctx.checklist)
        elif config.LIVE_ENGINE == "adk":
            self.call["engine"] = "adk"
            connection = adk_live.connect(self, self.adk_model)
        else:
            cfg = _config(self.ticket, self.ctx.checklist)
            connection = _client().aio.live.connect(model=config.LIVE_MODEL, config=cfg)
        async with connection as session:
            log.info("call %s: Live session open (model %s)%s", self.call["id"], config.LIVE_MODEL, " [resumed]" if resume else "")
            await self._event({"type": "status", "state": "live", "scripted": self.scripted,
                               "call_id": self.call["id"], "channel": self.call["channel"]})
            start = prompt.resume(self.ticket, self.call) if resume else prompt.kickoff(self.ticket)
            await session.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=start)]),
                                              turn_complete=True)
            self._session_ref = session
            sender = asyncio.create_task(self._send(session))
            watchdog = asyncio.create_task(self._greeting_watchdog(session)) if not resume else None
            try:
                await self._receive(session)
            finally:
                self._session_ref = None
                sender.cancel()
                if watchdog:
                    watchdog.cancel()

    async def _send(self, session):
        self._live_at = self.clock()
        while True:
            chunk = await self.in_q.get()
            if chunk is None:
                self._hung_up = True
                await session.close()
                return
            if (not self._greeted and config.LIVE_HOLD_UNTIL_GREETING_S
                    and self.clock() - self._live_at < config.LIVE_HOLD_UNTIL_GREETING_S):
                continue  # TV or "hello?" before the greeting would make Gemini wait instead of speaking first
            step = int(config.LIVE_INPUT_RATE * 2 * 0.04)   # Google: send 20-40 ms chunks, do not buffer
            for k in range(0, len(chunk), step):
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk[k:k + step], mime_type=f"audio/pcm;rate={config.LIVE_INPUT_RATE}"))

    async def _receive(self, session):
        while not (self.ctx.submitted_and_said_bye() or self._hung_up):
            try:
                got = await self._receive_turn(session)
                self._fill_greeting()
            except Exception as e:
                if not self._hung_up:
                    if self.ctx.submitted:
                        break   # the goodbye was cut short; everything is recorded
                    raise _Dropped(e)
                break
            if not got:
                if not (self._hung_up or self.ctx.submitted):
                    raise _Dropped(RuntimeError("Live session closed by the server before the call finished"))
                break

    async def _receive_turn(self, session) -> int:
        n = 0
        async for msg in session.receive():
            n += 1
            if msg.tool_call:
                await self._tools(session, msg.tool_call)
            sc = msg.server_content
            if not sc:
                continue
            if sc.interrupted:
                await self._interrupt("gemini")
            if sc.model_turn:
                for part in sc.model_turn.parts or []:
                    if part and part.inline_data and part.inline_data.data:
                        await self._agent_audio(part.inline_data.data)
            if sc.input_transcription and sc.input_transcription.text:
                self._transcript("consumer", sc.input_transcription.text)
                if sc.input_transcription.text.strip():
                    self._cut, self._cut_deadline = None, None  # the interruption was the consumer talking
            if sc.output_transcription and sc.output_transcription.text:
                self._transcript("agent", sc.output_transcription.text)
            if sc.turn_complete:
                await self._turn_complete()
        return n

    async def run_tool(self, name: str, args: dict) -> dict:
        """Run one agent tool for this call. Used by the direct path below and by the ADK agent."""
        args = {k: _tidy(v) for k, v in args.items()}
        if name == "submit_for_review":
            again = await self._recheck_before_closing()
            if again:
                self.call.setdefault("tool_log", []).append({"t": now_iso(), "tool": name, "args": args, "result": again})
                return again
        if name == "record_evidence" and args.get("outcome") == "confirmed":
            await self._wait_for_words(args.get("consumer_said", ""))
        result = self.ctx.run(name, args)
        if name == "submit_for_review" and result.get("submitted") and self._submitted_at is None:
            self._submitted_at = self.clock()
        if name == "end_call" and result.get("ok") and self._submit_turns is None:
            self._submit_turns = len(self.call.get("turns", []))   # the goodbye is the next spoken turn
        if name == "record_evidence" and result.get("recorded") and args.get("outcome") == "confirmed" and not self.scripted:
            key = args["item_key"]
            self._checks[key] = asyncio.create_task(verify.check_item(self.call, self.ctx.checklist, key))
        if (name == "record_evidence" and result.get("recorded") and result.get("still_to_find_out") == []
                and not self._final_checks and not self.scripted):
            # every item answered: re-check the confirmed ones against the whole call now, while the consumer
            # answers "anything else?", so the goodbye does not wait for it
            self._final_check_at = len(self.call.get("transcript", []))
            self._final_checks = [asyncio.create_task(verify.check_item(self.call, self.ctx.checklist, k))
                                  for k, e in self.call["evidence"].items() if e.get("outcome") == "confirmed"]
        await self._event({"type": "tool", "name": name, "args": args, "result": result})
        await self._tool_event(name, args, result)
        return result

    async def _tools(self, session, tool_call):
        responses = []
        for fc in tool_call.function_calls:
            result = await self.run_tool(fc.name, dict(fc.args or {}))
            responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response={"result": result}))
        await session.send_tool_response(function_responses=responses)

    async def _tool_event(self, name, args, result):
        """Typed events so the console can update the live checklist as the agent records things."""
        if "error" in (result or {}):
            return
        tid, cid = self.ticket["id"], self.call["id"]
        if name == "record_evidence":
            s = round(max(0.0, self.clock() - self.recorder.t0), 2)
            self.call["evidence"][args["item_key"]]["s"] = s  # where in the recording the answer was recorded
            await self._event({"type": "evidence", "s": s, **{k: args.get(k) for k in
                               ("item_key", "outcome", "consumer_said", "summary_en")}})
            audit.record(tid, "answer", f"Recorded {args.get('outcome')}: {self._labels.get(args['item_key'], args['item_key'])}.",
                         audit.AGENT, call_id=cid, item_key=args["item_key"], outcome=args.get("outcome"),
                         consumer_said=args.get("consumer_said"), summary_en=args.get("summary_en"))
        elif name == "record_correction":
            await self._event({"type": "correction", "field": args.get("field"),
                               "old": args.get("old_value", ""), "new": args.get("new_value")})
            audit.record(tid, "correction", f"Consumer corrected {args.get('field')}: "
                         + (f"{args.get('old_value')} to " if args.get("old_value") else "") + f"{args.get('new_value')}.",
                         audit.AGENT, call_id=cid)
        elif name == "propose_followup":
            await self._event({"type": "followup", "item_key": args.get("item_key"),
                               "description": args.get("description"), "location_hint": args.get("location_hint", "")})
            audit.record(tid, "followup", f"Drafted follow-up: {args.get('description')}"
                         + (f", at {args.get('location_hint')}" if args.get("location_hint") else "") + ".",
                         audit.AGENT, call_id=cid, item_key=args.get("item_key"))
        elif name == "request_human":
            await self._event({"type": "handoff", "reason": args.get("reason"), "urgent": bool(args.get("urgent"))})
            audit.record(tid, "handoff", ("Danger reported, staff alerted: " if args.get("urgent") else
                         "Consumer asked for a person: ") + f"{args.get('reason')}.", audit.AGENT, call_id=cid)
        elif name == "submit_for_review":
            await self._event({"type": "submitted"})

    # ---------- turn timing
    async def _agent_audio(self, pcm24k: bytes):
        now = self.clock()
        self._check_cut(now)
        self._greeted = True
        self._last_agent_at = now
        if not self._turn_open:
            if self._cut is not None and self._cut_deadline is None:
                self._cut_deadline = now + self.CUTOFF_GRACE
            self._turn_open = True
            self._barge_start = None
            self._turn = {"n": len(self.call["turns"]) + 1, "t": now_iso(), "reply_ms": None,
                          "bargein_ms": None, "interrupted": False}
            self.call["turns"].append(self._turn)
            if self._pending_reply and self._turn["n"] == 1:
                self._pending_reply = False  # the greeting answers our "call connected" cue, not the consumer
            if self._pending_reply:
                ended = self._last_voice_at or (self.vad.last_loud if self.vad.speaking else self.vad.speech_ended_at)
                if ended is not None:
                    ms = round((now - ended) * 1000)
                    self._turn["reply_ms"] = ms
                    self.call["latency_ms"].append(ms)
                    await self._event({"type": "reply", "ms": ms})
                self._pending_reply = False
        plays_at = max(self._play_until, now)
        if self._turn_plays_at is None:
            self._turn_plays_at = plays_at
        self.recorder.agent(pcm24k, plays_at)
        self._play_until = plays_at + len(pcm24k) / 2 / config.LIVE_OUTPUT_RATE
        await self.sink.play(pcm24k)

    async def _interrupt(self, by: str):
        now = self.clock()
        await self.sink.clear()  # barge-in: stop playing the agent's audio now
        self.recorder.cut_agent(now)
        self._split_agent = True  # what the agent says after being cut off starts a new line
        start = self._barge_start if self._barge_start is not None else self.vad.run_start
        if self._turn is not None and not self._turn["interrupted"]:
            self._turn["interrupted"] = True
            self._turn["interrupted_by"] = by
            if start is not None:
                ms = round((now - start) * 1000)
                self._turn["bargein_ms"] = ms
                self.call["bargein_ms"].append(ms)
            self._turn["cut_s"] = round(max(0.0, now - self.recorder.t0), 2)  # where in the recording
            await self._event({"type": "bargein", "ms": self._turn["bargein_ms"], "by": by, "s": self._turn["cut_s"]})
            self._mark_cut(final=True)  # an earlier cut still unresolved counts now
            self._cut, self._cut_deadline = self._turn, None
        self._play_until = now
        self._barge_start = None
        self._turn_open = False
        self._turn_plays_at = None

    def _check_cut(self, now):
        if self._cut_deadline is not None and now > self._cut_deadline:
            self._mark_cut(final=True)

    def _mark_cut(self, final: bool):
        if self._cut is not None and final:
            self._cut["false_cutoff"] = True
            self.call["false_cutoffs"] += 1
            log.info("call %s: turn %s cut off with no consumer words (noise?)", self.call["id"], self._cut["n"])
        self._cut, self._cut_deadline = None, None

    async def _turn_complete(self):
        self._check_cut(self.clock())
        self._turn_open = False
        self._turn_plays_at = None
        await self.sink.flush()
        if self.ctx.end_requested:
            # An interrupted goodbye is not a goodbye: the consumer is still talking, so SAAKSHI answers first.
            # After three turns past the goodbye the call ends anyway.
            # Only a turn in which SAAKSHI spoke after submitting is the goodbye; a tool-only turn is not.
            spoke = self._submit_turns is not None and self._turn is not None and self._turn["n"] > self._submit_turns
            self.ctx.turns_after_closing = getattr(self.ctx, "turns_after_closing", 0) + 1
            if (spoke and not self._turn.get("interrupted")) or self.ctx.turns_after_closing >= 4:
                self.ctx.turns_after_submit += 1
        if (self._barge_start is not None and self.clock() < self._play_until
                and self.vad.speaking and self.vad.loud_ms >= self.LOCAL_BARGEIN_MS):
            await self._interrupt("local")  # consumer is talking over audio Gemini did not cut
        elif not (self._barge_start is not None and self.vad.speaking):
            self._barge_start = None  # keep it while speech continues, so push_audio can still stop playback

    async def _wait_for_playout(self):
        remaining = min(self.PLAYOUT_MAX_WAIT, self._play_until - self.clock())
        if remaining > 0:
            await self.sleep(remaining + 0.3)

    # ---------- records
    def _transcript(self, role, text):
        tr = self.call.setdefault("transcript", [])
        if tr and tr[-1]["role"] == role and not (role == "agent" and self._split_agent):
            tr[-1]["raw"] = tr[-1].get("raw", tr[-1]["text"]) + text  # transcription arrives in fragments
            tr[-1]["text"] = clean_line(tr[-1]["raw"])
        else:
            if tr:
                self._subtitle(len(tr) - 1)  # the other side spoke (or the agent was cut off): line finished
            if role == "agent":
                self._split_agent = False
            # where the line starts in the recording, so the console can play from it
            if role == "agent":
                at = self._turn_plays_at if self._turn_plays_at is not None else self.clock()
            else:
                at = self.vad.speech_started_at if self.vad.speech_started_at is not None else self.clock()
            tr.append({"role": role, "raw": text, "text": clean_line(text), "t": now_iso(),
                       "s": round(max(0.0, at - self.recorder.t0), 2)})
        # "line" is the whole cleaned line so far; the console shows it instead of joining fragments
        self._emit({"type": "transcript", "role": role, "text": text, "line": tr[-1]["text"], "i": len(tr) - 1})
        if role == "consumer":
            self.lang.add(text)
            cur = self.lang.current()
            if cur and cur["label"] != self._lang_label:
                self._lang_label = cur["label"]
                self.call["language_detected"] = cur["label"]
                self._emit({"type": "language", **cur})

    async def _event(self, payload):
        """To the caller's own connection (browser test call) and to any console watching this ticket."""
        monitor.publish(self.ticket["id"], payload)
        await self.sink.event(payload)

    def _subtitle(self, i):
        tr = self.call["transcript"]
        if not (config.SUBTITLES and self.translate) or i in self._subtitled:
            return
        self._subtitled.add(i)
        if not subtitles.needs_translation(tr[i]["text"]):
            return

        async def go():
            en = await self.translate(tr[i]["text"])
            if en:
                tr[i]["en"] = en
                await self._event({"type": "subtitle", "i": i, "role": tr[i]["role"], "en": en})
        task = asyncio.create_task(go())
        self._subs.add(task)
        task.add_done_callback(self._subs.discard)

    async def _finish_subtitles(self):
        if self.call.get("transcript"):
            self._subtitle(len(self.call["transcript"]) - 1)
        if self._subs:
            await asyncio.wait(list(self._subs), timeout=6)

    async def _wait_for_words(self, quote: str, timeout: float = 1.5):
        """The consumer's transcript can arrive just after the tool call (seen on ADK). Give it a moment
        before the quote guard decides the words were never said."""
        from .tools import quote_line
        for _ in range(int(timeout / 0.1)):
            lines = [t["text"] for t in self.call.get("transcript", []) if t["role"] == "consumer"]
            if quote_line(quote, lines) is not None:
                return
            await asyncio.sleep(0.1)

    async def _recheck_before_closing(self) -> dict | None:
        """Before the closing: wait for the second checks; any confirmed item they lowered is asked once more."""
        t0 = self.clock()
        pending = [t for t in [*self._checks.values(), *self._final_checks] if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=4)
        # The answer to "anything else?" came after those checks. If they said more than a short "no", check the
        # confirmed items again against the whole call before the goodbye ("not sure about the motor").
        from .tools import _words
        later = " ".join(t["text"] for t in self.call.get("transcript", [])[self._final_check_at:] if t["role"] == "consumer")
        if len(_words(later)) > 3 and not self.scripted:   # they said more than "no, nothing else"
            keys = [k for k, e in self.call.get("evidence", {}).items() if e.get("outcome") == "confirmed"]
            if keys:
                # wait a moment only; a slower result still lands in the proposal (_second_check waits for it)
                self._late_checks = [asyncio.create_task(verify.check_item(self.call, self.ctx.checklist, k)) for k in keys]
                await asyncio.wait(self._late_checks, timeout=1.0)
        self.call["closing_wait_ms"] = round((self.clock() - t0) * 1000)
        asked = self.call.setdefault("rechecked", [])
        already = set(asked) | set(self.call.get("asked_again", []))   # one re-ask per item, never a third
        lowered = [x["item_key"] for x in self.call.get("second_check_lowered", [])
                   if x["item_key"] not in already and self.call["evidence"].get(x["item_key"], {}).get("outcome") == "unclear"]
        if not lowered:
            return None
        asked.extend(lowered)
        items = [next(i for i in self.ctx.checklist["items"] if i["key"] == k) for k in lowered]
        for k in lowered:
            audit.record(self.ticket["id"], "second_check", f"Second check: {self._labels.get(k, k)} was not clearly "
                         "confirmed; SAAKSHI asks again.", "System", call_id=self.call["id"])
        why = {x["item_key"]: x.get("why", "") for x in self.call.get("second_check_lowered", [])}
        return {"submitted": False, "not_clear_yet": [{"item": i["label"], "missing": why.get(i["key"], "")} for i in items],
                "note": "Their answer on these was not a clear yes. Ask once more about what is missing, naturally, "
                        "record it, then call submit_for_review again."}

    async def _second_check(self):
        if self.scripted or not self.call.get("evidence"):
            return
        pending = [t for t in [*self._late_checks, *self._final_checks, *self._checks.values()] if not t.done()]
        if pending:   # the proposal must include every check, even ones the goodbye did not wait for
            await asyncio.wait(pending, timeout=10)
        try:
            lowered, _ = await asyncio.wait_for(asyncio.gather(verify.check(self.call, self.ctx.checklist),
                                                               verify.label_call(self.call)), timeout=40)
        except Exception as e:  # never lose the call over the check; the proposal notes it was not run
            log.warning("call %s: second check did not finish: %s", self.call["id"], e)
            self.call["second_check_error"] = f"{type(e).__name__}"
            return
        for x in lowered:
            audit.record(self.ticket["id"], "second_check", f"Second check lowered {self._labels.get(x['item_key'], x['item_key'])} "
                         f"from confirmed to unclear: {x['why']}", "System", call_id=self.call["id"])

    def _emit(self, payload):
        task = asyncio.create_task(self._event(payload))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _fail(self, e: Exception):
        reason = f"{type(e).__name__}: {e}"[:500]
        log.error("call %s ticket %s: call failed: %s", self.call["id"], self.ticket["id"], reason, exc_info=e)
        if "error" not in self.call:
            self.call["error"] = reason
            self.call["error_explained"] = errors.explain(reason)

    def _finish(self):
        if self._cut_deadline is not None:
            self._mark_cut(final=True)  # next turn started and no consumer words ever came
        self.call["ended_at"] = now_iso()
        n_int = sum(1 for t in self.call["turns"] if t.get("interrupted"))
        if self.call.get("error"):
            audit.record(self.ticket["id"], "call_failed", f"Call failed. {self.call.get('error_explained', '')}",
                         "System", call_id=self.call["id"], error=self.call["error"][:240])
        else:
            audit.record(self.ticket["id"], "call_ended", f"Call ended. {len(self.call.get('evidence', {}))} answers recorded, "
                         f"{n_int} {'interruption' if n_int == 1 else 'interruptions'}.", audit.AGENT, call_id=self.call["id"])
        try:
            self.call["recording"] = bool(self.recorder.save(self.call["id"]))
        except Exception:
            log.exception("call %s: could not save the recording", self.call["id"])
        self.ctx.save()
        review = commit.create_review(self.call, self.ctx.checklist)
        self.call["review_id"] = review["id"]
        self.ctx.save()
        if config.DEMO_MODE:
            try:   # demo: the live complaint is ready again for the next visitor
                from . import complaints
                complaints.renew_demo_live(self.ticket["id"])
            except Exception:
                log.exception("call %s: could not renew the demo complaint", self.call["id"])
        persist = getattr(self.store, "persist", None)
        if persist:
            persist()
