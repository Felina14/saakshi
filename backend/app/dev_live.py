"""DEV ONLY: a scripted stand-in for a Gemini Live session, for clicking through the console.

It is used only when DEV_TOOLS=true and LIVE_SCRIPTED=true. It is not Gemini: the agent's voice is a
synthetic hum, the consumer's words are scripted, and the timings are made up. Calls made with it are
flagged `scripted`, shown with a banner in the console, and left out of every metric. Never record the
demo video with it.

It does listen to the real microphone audio: it waits for you to finish speaking before it replies,
and it stops talking (sends `interrupted`) when you talk over it, the same way Gemini does.
"""
import asyncio
import contextlib
import math
import types as pytypes

import numpy as np

from .audio import SpeechDetector

RATE = 24000
NS = pytypes.SimpleNamespace


def _hum(seconds: float) -> bytes:
    t = np.arange(int(RATE * seconds)) / RATE
    syllables = 0.55 + 0.45 * np.sin(2 * math.pi * 3.2 * t) ** 2
    voice = np.sin(2 * math.pi * 150 * t) + 0.4 * np.sin(2 * math.pi * 300 * t) + 0.2 * np.sin(2 * math.pi * 450 * t)
    fade = np.minimum(1, np.minimum(t, seconds - t) / 0.05)
    return (2200 * voice * syllables * fade).astype(np.int16).tobytes()


def _msg(**sc):
    return NS(tool_call=None, server_content=NS(
        interrupted=sc.get("interrupted", False), turn_complete=sc.get("turn_complete", False),
        model_turn=NS(parts=[NS(inline_data=NS(data=sc["audio"]))]) if sc.get("audio") else None,
        input_transcription=NS(text=sc["heard"]) if sc.get("heard") else None,
        output_transcription=NS(text=sc["said"]) if sc.get("said") else None))


def _tools(*calls):
    return NS(server_content=None, tool_call=NS(function_calls=[
        NS(id=f"s{i}", name=n, args=a) for i, (n, a) in enumerate(calls)]))


def _script(ticket: dict, checklist: dict) -> list:
    """List of steps: ("say", text, interruptible) / ("hear", text) / ("tools", [(name, args)])."""
    tid = ticket["id"]
    if ticket.get("language") == "ta" and ticket.get("type") == "PHASE_FAULT":
        return [
            ("say", f"வணக்கம், நான் சாக்ஷி, மின்சார வாரியத்தின் AI அழைப்பு. இந்த அழைப்பு பதிவு செய்யப்படுகிறது. "
                    f"புகார் {tid} பற்றி ஒரு நிமிடம் பேசலாமா?", False),
            ("hear", "ஆமா, பேசலாம்."),
            ("say", "மோட்டார் இப்போ ஓடுதா? மூணு phase-உம் வருதா?", False),
            ("hear", "இல்ல, மோட்டார் ஓடல. ஒரு phase வரல."),
            ("tools", [("record_evidence", {"item_key": "all_phases", "outcome": "disputed",
                                            "consumer_said": "மோட்டார் ஓடல, ஒரு phase வரல",
                                            "summary_en": "Motor not running; one phase still missing"})]),
            ("say", "சரி, புரியுது. லைன்மேன் கேட் பக்கத்து கம்பத்தில் வேலை செஞ்சாரு. "
                    "அந்த கம்பம்தான் சரியான இடமா? நீங்க சொன்ன கம்பம் அதுதானா?", True),
            ("hear", "இல்ல, கேட் இல்ல. கோயில் பக்கத்து போல்."),
            ("tools", [("record_correction", {"field": "fault location", "old_value": "gate pole",
                                              "new_value": "pole next to the Murugan temple"}),
                       ("record_evidence", {"item_key": "fault_location_fixed", "outcome": "disputed",
                                            "consumer_said": "கேட் இல்ல, கோயில் பக்கத்து போல்",
                                            "summary_en": "Work was done at the gate pole; the fault is at the temple pole"}),
                       ("propose_followup", {"item_key": "all_phases", "description": "Restore the missing phase",
                                             "location_hint": "pole next to the Murugan temple"})]),
            ("say", f"சரி, கோயில் பக்கத்து கம்பம். ஒரு சூப்பர்வைசர் உங்கள் பதில்களைப் பார்ப்பார். "
                    f"உங்கள் புகார் எண் {tid}.", False),
            ("tools", [("submit_for_review", {"summary_en": "Phase still missing; the fault is at the temple pole, "
                                                            "not the gate pole where the crew worked.",
                                              "language_used": "ta"})]),
            ("say", "வேறு ஏதாவது கேட்க வேண்டுமா?", True), ("hear", "இல்ல, நன்றி."),
            ("tools", [("end_call", {"reason": "no more questions"})]),
            ("say", "நன்றி, வணக்கம்.", False),
        ]
    steps = [("say", f"Hello, this is SAAKSHI, an AI call from the electricity board. This call is recorded. "
                     f"Do you have one minute about complaint {tid}?", False),
             ("hear", "Yes, go ahead.")]
    for item in checklist["items"]:
        steps += [("say", item["question_hint"], True), ("hear", "Yes, that is working now."),
                  ("tools", [("record_evidence", {"item_key": item["key"], "outcome": "confirmed",
                                                  "consumer_said": "Yes, that is working now.",
                                                  "summary_en": f"Consumer confirms: {item['label']}"})])]
    steps += [("say", f"Thank you. A supervisor will review your answers. Your complaint number is {tid}.", False),
              ("tools", [("submit_for_review", {"summary_en": "Consumer confirmed every item.", "language_used": "en"})]),
              ("say", "Do you have any other questions?", True), ("hear", "No, thank you."),
              ("tools", [("end_call", {"reason": "no more questions"})]),
              ("say", "Goodbye.", False)]
    return steps


class ScriptedSession:
    REPLY_PAUSE = 0.4     # seconds between the consumer finishing and the agent starting
    ANSWER_TIMEOUT = 12   # carry on with the scripted answer if nobody speaks

    def __init__(self, ticket, checklist):
        self.steps = _script(ticket, checklist)
        self.out: asyncio.Queue = asyncio.Queue()
        self.vad = SpeechDetector()
        self.clock = asyncio.get_event_loop().time
        self.speaking = False
        self.barged = False
        self.answered = asyncio.Event()
        self.tool_done = asyncio.Event()
        self.director = None

    # --- the Live session interface LiveCall uses
    async def send_client_content(self, **kw):
        if self.director is None:
            self.director = asyncio.create_task(self._direct())

    async def send_realtime_input(self, audio):
        ev = self.vad.feed(audio.data, self.clock())
        if ev == "start" and self.speaking:
            self.barged = True
        elif ev == "end":
            self.answered.set()

    async def send_tool_response(self, function_responses):
        self.tool_done.set()

    async def close(self):
        if self.director:
            self.director.cancel()
        await self.out.put(None)

    async def receive(self):
        while True:
            m = await self.out.get()
            if m is None:
                return
            yield m
            if m.server_content and m.server_content.turn_complete:
                return

    # --- the script
    async def _say(self, text, interruptible):
        audio = _hum(min(6.0, max(1.6, 0.06 * len(text))))
        chunk = RATE // 10 * 2  # 100 ms
        parts = [audio[i:i + chunk] for i in range(0, len(audio), chunk)]
        words = text.split(" ")
        cut = [round(i * len(words) / len(parts)) for i in range(len(parts) + 1)]  # spread text over the audio
        self.speaking, self.barged = True, False
        self.answered.clear()
        for i, part in enumerate(parts):
            if self.barged and interruptible:
                self.speaking = False
                await self.out.put(_msg(interrupted=True))
                return True
            said = " ".join(words[cut[i]:cut[i + 1]])
            await self.out.put(_msg(audio=part, said=(said + " ") if said else None))
            await asyncio.sleep(0.09)  # a little faster than real time, like Gemini
        self.speaking = False
        await self.out.put(_msg(turn_complete=True))
        return False

    async def _hear(self, text):
        # `answered` is cleared when the agent starts a line, so speech during that line counts
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.answered.wait(), self.ANSWER_TIMEOUT)
        self.answered.clear()
        await self.out.put(_msg(heard=text))
        await asyncio.sleep(self.REPLY_PAUSE)

    async def _direct(self):
        for step in self.steps:
            if step[0] == "say":
                await self._say(step[1], step[2])
            elif step[0] == "hear":
                await self._hear(step[1])
            elif step[0] == "tools":
                self.tool_done.clear()
                await self.out.put(_tools(*step[1]))
                await self.tool_done.wait()


class _Connect:
    def __init__(self, ticket, checklist):
        self.args = (ticket, checklist)

    async def __aenter__(self):
        self.session = ScriptedSession(*self.args)
        return self.session

    async def __aexit__(self, *a):
        if self.session.director:
            self.session.director.cancel()
        return False


def connect(ticket: dict, checklist: dict):
    return _Connect(ticket, checklist)
