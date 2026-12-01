"""Exotel telephony: place the outbound call and bridge AgentStream audio.

Message shapes follow Exotel's AgentStream (Voicebot applet) bidirectional WebSocket:
inbound events connected / start / media / stop; outbound media and clear.
Check field names and chunk sizes against your Exotel account's AgentStream docs on day one;
they are isolated in this file so a mismatch is a small fix.
"""
import base64
import json

import httpx

from . import config
from .audio import resample
from .live_session import AudioSink

CHUNK_BYTES = 3200  # 100 ms at 16 kHz PCM16; Exotel expects multiples of 320 bytes

# Exotel Call Sid -> ticket id, filled when we place the call
PENDING: dict[str, str] = {}


async def place_call(ticket: dict) -> dict:
    url = f"https://{config.EXOTEL_SUBDOMAIN}/v1/Accounts/{config.EXOTEL_SID}/Calls/connect.json"
    data = {"From": ticket["phone"], "CallerId": config.EXOTEL_CALLER_ID,
            "Url": config.EXOTEL_FLOW_URL, "CustomField": ticket["id"]}
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.post(url, data=data, auth=(config.EXOTEL_API_KEY, config.EXOTEL_API_TOKEN))
    r.raise_for_status()
    sid = r.json().get("Call", {}).get("Sid", "")
    if sid:
        PENDING[sid] = ticket["id"]
    return {"call_sid": sid}


class ExotelSink(AudioSink):
    def __init__(self, ws):
        self.ws = ws
        self.stream_sid = None
        self._buf = b""

    async def play(self, pcm24k: bytes):
        self._buf += resample(pcm24k, config.LIVE_OUTPUT_RATE, config.EXOTEL_SAMPLE_RATE)
        size = CHUNK_BYTES * config.EXOTEL_SAMPLE_RATE // 16000
        while len(self._buf) >= size:
            chunk, self._buf = self._buf[:size], self._buf[size:]
            await self.ws.send_text(json.dumps({"event": "media", "stream_sid": self.stream_sid,
                                                "media": {"payload": base64.b64encode(chunk).decode()}}))

    async def clear(self):
        self._buf = b""
        await self.ws.send_text(json.dumps({"event": "clear", "stream_sid": self.stream_sid}))

    async def event(self, payload: dict):
        pass


def ticket_from_start(msg: dict) -> str | None:
    start = msg.get("start", {})
    custom = start.get("custom_parameters") or start.get("customParameters") or {}
    return (custom.get("ticket") or custom.get("CustomField")
            or PENDING.get(start.get("call_sid") or start.get("callSid", "")))


def decode_media(msg: dict) -> bytes:
    pcm = base64.b64decode(msg["media"]["payload"])
    return resample(pcm, config.EXOTEL_SAMPLE_RATE, config.LIVE_INPUT_RATE)
