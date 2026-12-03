"""Second check on every "confirmed" item, after the call and before the proposal is built.

The quote guard (tools.quote_line) proves the consumer said the quoted words. It cannot tell whether those
words answer this item: "yes, the appliances run" was once taken as "lights at normal brightness". Here a
separate model reads the item, the agent's question just before the answer, and the consumer's words, and
says whether the consumer clearly says this item works. Anything but a clear yes turns the item into
"unclear", with the reason kept for the supervisor. It can only lower an outcome, never raise one, and it
runs after the call, so it adds nothing to reply time. If the check itself fails, the item is left as it is
and the failure is noted.
"""
import asyncio
import json
import logging

from google import genai
from google.genai import types

from . import config
from .tools import quote_line

log = logging.getLogger("saakshi.verify")
_client = None

INSTRUCTION = """You check one checklist item from a phone call where an electricity board agent asked a consumer in
India whether a repair worked. Judge against the CHECKLIST ITEM, not against the agent's wording: if the agent
asked something broader or different (for example "are your appliances working?" for "lights and fans at normal
brightness and speed"), a yes to that does not confirm the item. Read the whole call.
- yes: the consumer clearly says this item works now. A short yes counts only if the question just before it
  asked about this item itself.
- no: they say it does not work, or works with a problem.
- unsure: anywhere in the call they said they are not sure or have not checked this item and never clearly said
  it works, or their words do not cover this item.
Reply as JSON: {"verdict": "yes|no|unsure", "why": "<one short English sentence>"}."""


def _question_before(transcript: list[dict], consumer_index: int) -> str:
    """The agent's line just before the consumer line the quote came from."""
    seen = -1
    last_agent = ""
    for t in transcript:
        if t["role"] == "agent":
            last_agent = t["text"]
        elif t["role"] == "consumer":
            seen += 1
            if seen == consumer_index:
                return last_agent
    return last_agent


async def ask(contents: str) -> dict:
    """One verdict from the checking model (tests replace this)."""
    global _client
    loop = asyncio.get_running_loop()
    if _client is None or _client[1] is not loop:   # the client's HTTP session belongs to one event loop
        _client = (genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION), loop)
    r = await _client[0].aio.models.generate_content(
        model=config.VERIFY_MODEL, contents=contents,
        config=types.GenerateContentConfig(system_instruction=INSTRUCTION, temperature=0, max_output_tokens=120,
                                           response_mime_type="application/json",
                                           thinking_config=types.ThinkingConfig(thinking_budget=0)))
    return json.loads(r.text)


async def _ask_twice(contents: str) -> dict:
    try:
        return await ask(contents)
    except Exception:
        await asyncio.sleep(0.5)
        return await ask(contents)


async def check(call: dict, checklist: dict) -> list[dict]:
    """Lower unsupported "confirmed" items to "unclear" in call["evidence"]. Returns what changed."""
    if not config.VERIFY_CONFIRMATIONS:
        return []
    labels = {i["key"]: i for i in checklist["items"]}
    lines = [t["text"] for t in call.get("transcript", []) if t["role"] == "consumer"]
    convo = "\n".join(f"{'Agent' if t['role'] == 'agent' else 'Consumer'}: {t['text']}" for t in call.get("transcript", []))[-6000:]
    changed = []
    for key, e in call.get("evidence", {}).items():
        if e.get("outcome") != "confirmed" or key not in labels:
            continue
        i = e.get("line")
        if i is None:
            i = quote_line(e.get("consumer_said", ""), lines)
        question = _question_before(call.get("transcript", []), i) if i is not None else ""
        heard = lines[i] if i is not None and i < len(lines) else e.get("consumer_said", "")
        item = labels[key]
        try:
            v = await _ask_twice(f"Checklist item: {item['label']} (the agent was to ask: \"{item['question_hint']}\")\n"
                          f"Whole call:\n{convo}\n\n"
                          f"The agent recorded this item as confirmed, quoting the consumer: \"{heard}\", "
                          f"answering the question: \"{question}\"")
        except Exception as ex:
            log.warning("call %s: second check failed for %s: %s", call.get("id"), key, ex)
            e["second_check"] = {"verdict": "error", "why": f"check failed: {type(ex).__name__}"}
            continue
        verdict = str(v.get("verdict", "unsure")).lower()
        e["second_check"] = {"verdict": verdict, "why": str(v.get("why", ""))[:300], "model": config.VERIFY_MODEL}
        if verdict != "yes":
            e["outcome"] = "unclear"
            e["lowered_from"] = "confirmed"
            changed.append({"item_key": key, "why": e["second_check"]["why"], "verdict": verdict})
    if changed:
        call["second_check_lowered"] = changed
    return changed
