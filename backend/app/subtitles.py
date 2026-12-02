"""English subtitles for finished transcript lines, so a supervisor (or a judge) who does not speak
the consumer's language can follow the call.

A line is translated once it is finished (the other side starts speaking, or the call ends). This
runs off the call path: it never delays the agent's reply. It is display only. Evidence, outcomes and
the supervisor's decision come from record_evidence, never from these subtitles.
"""
import logging

from google import genai
from google.genai import types

from . import config

log = logging.getLogger("saakshi.subtitles")
_client = None

INSTRUCTION = ("Translate this line from a phone call between an electricity board agent and a consumer "
               "in India into plain English. It may mix languages. Reply with the translation only. "
               "Keep numbers and complaint IDs exactly as they are.")


def needs_translation(text: str) -> bool:
    """English lines need no subtitle. Lines in Indian scripts do."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if ord(c) > 0x024F) / len(letters) > 0.3


async def to_english(text: str) -> str | None:
    global _client
    try:
        if _client is None:
            _client = genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION)
        r = await _client.aio.models.generate_content(
            model=config.SUBTITLE_MODEL, contents=text,
            config=types.GenerateContentConfig(system_instruction=INSTRUCTION, temperature=0,
                                               max_output_tokens=200,
                                               thinking_config=types.ThinkingConfig(thinking_budget=0)))
        return (r.text or "").strip() or None
    except Exception as e:  # subtitles are optional: the call goes on without them
        log.warning("subtitle failed: %s: %s", type(e).__name__, str(e)[:200])
        return None
