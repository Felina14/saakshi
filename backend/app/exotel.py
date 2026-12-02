"""Exotel telephony: place the outbound call and bridge AgentStream audio.

Message shapes follow Exotel's AgentStream (Voicebot applet) bidirectional WebSocket:
inbound events connected / start / media / stop; outbound media and clear.
Check field names and chunk sizes against your Exotel account's AgentStream docs on day one;
they are isolated in this file so a mismatch is a small fix.
"""
import base64
import json
import re

import httpx

from . import config
from .audio import resample
from .live_session import AudioSink

CHUNK_BYTES = 3200  # 100 ms at 16 kHz PCM16; Exotel expects multiples of 320 bytes

TICKET_ID = re.compile(r"TN-\d+")

# Exotel Call Sid -> ticket id, filled when we place the call
PENDING: dict[str, str] = {}


async def place_call(ticket: dict) -> dict:
    url = f"https://{config.EXOTEL_SUBDOMAIN}/v1/Accounts/{config.EXOTEL_SID}/Calls/connect.json"
    # demo consumers are fictional, so with DEMO_PHONE set every call rings the tester's phone
    data = {"From": config.DEMO_PHONE or ticket["phone"], "CallerId": config.EXOTEL_CALLER_ID,
            "Url": config.EXOTEL_FLOW_URL, "CustomField": ticket["id"]}
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.post(url, data=data, auth=(config.EXOTEL_API_KEY, config.EXOTEL_API_TOKEN))
    r.raise_for_status()
    sid = r.json().get("Call", {}).get("Sid", "")
    if sid:
        PENDING[sid] = ticket["id"]
    return {"call_sid": sid}


async def send_sms(to: str, body: str) -> str:
    """Send one SMS through Exotel. Check the field names against your account's SMS API docs:
    Indian SMS also needs the DLT entity id and a registered template that matches the text."""
    url = f"https://{config.EXOTEL_SUBDOMAIN}/v1/Accounts/{config.EXOTEL_SID}/Sms/send.json"
    data = {"From": config.EXOTEL_SMS_SENDER, "To": to, "Body": body,
            "EncodingType": "plain" if body.isascii() else "unicode"}
    if config.EXOTEL_DLT_ENTITY_ID:
        data["DltEntityId"] = config.EXOTEL_DLT_ENTITY_ID
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.post(url, data=data, auth=(config.EXOTEL_API_KEY, config.EXOTEL_API_TOKEN))
    r.raise_for_status()
    return r.json().get("SMSMessage", {}).get("Sid", "")


class ExotelSink(AudioSink):
    def __init__(self, ws):
        self.ws = ws
        self.stream_sid = None
        self.closed = False
        self._buf = b""

    @staticmethod
    def chunk_size() -> int:
        return CHUNK_BYTES * config.EXOTEL_SAMPLE_RATE // 16000

    async def _send_media(self, chunk: bytes):
        await self.ws.send_text(json.dumps({"event": "media", "stream_sid": self.stream_sid,
                                            "media": {"payload": base64.b64encode(chunk).decode()}}))

    async def play(self, pcm24k: bytes):
        if self.closed:
            return
        self._buf += resample(pcm24k, config.LIVE_OUTPUT_RATE, config.EXOTEL_SAMPLE_RATE)
        size = self.chunk_size()
        while len(self._buf) >= size:
            chunk, self._buf = self._buf[:size], self._buf[size:]
            await self._send_media(chunk)

    async def flush(self):
        """Send what is left of the agent's turn, padded with silence to a whole chunk."""
        if self.closed or not self._buf:
            return
        size = self.chunk_size()
        chunk, self._buf = self._buf + b"\x00" * ((-len(self._buf)) % size), b""
        await self._send_media(chunk)

    async def clear(self):
        self._buf = b""
        if not self.closed:
            await self.ws.send_text(json.dumps({"event": "clear", "stream_sid": self.stream_sid}))

    async def finish(self):
        """Goodbye has played: closing the stream ends the Voicebot applet, and the call hangs up."""
        if self.closed:
            return
        await self.flush()
        self.closed = True
        await self.ws.close()


def ticket_from_start(msg: dict) -> str | None:
    start = msg.get("start", {})
    custom = start.get("custom_parameters") or start.get("customParameters") or {}
    # Exotel passes the CustomField we set as a key with an empty value: {"TN-4491": ""}
    as_key = next((k for k, v in custom.items() if not v and TICKET_ID.fullmatch(k)), None)
    return (custom.get("ticket") or custom.get("CustomField") or as_key
            or PENDING.get(start.get("call_sid") or start.get("callSid", "")))


def decode_media(msg: dict) -> bytes:
    pcm = base64.b64decode(msg["media"]["payload"])
    return resample(pcm, config.EXOTEL_SAMPLE_RATE, config.LIVE_INPUT_RATE)
