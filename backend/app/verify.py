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
- Never yes: a "go ahead" ("sollunga", "boliye", "hello"), or their reply to "do you have a minute?" ("yes, all fine"),
  unless they also said something about this item.
- yes: the consumer clearly says this item works now. A short yes counts only if the question just before it
  asked about this item itself. The example question shows what counts: a clear answer to it confirms the item
  (for "all three phases restored", "the motor runs" is enough).
- no: they say it does not work, or works with a problem.
- unsure: anywhere in the call they said they are not sure or have not checked this item and never clearly said
  it works, or their words do not cover this item.
A hedge ("I think so", "maybe", "probably", "शायद", "நினைக்கிறேன்") about any part of the item (for example the
motor, when the item is about all phases and the motor) makes it unsure, never yes.
If earlier in the call the consumer said they had not noticed, had not checked or did not know about this item, a
later short yes without new detail ("yes, running") is unsure.
The consumer's lines can include words from a TV or radio in the background (news, sports, ads), often in another
language. Ignore those words and judge what the consumer said.
Judge the item, not only the quote: if the agent's quote does not show it but elsewhere in the call the consumer
clearly said this item works, answer yes.
Judge only this item: a problem with a different item (for example low voltage, when this item is "power is back")
does not make this item no or unsure.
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
    return await _model(contents)


async def _model(contents: str) -> dict:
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


async def warm():
    """One tiny request at call start, so the first real check does not pay the cold start (~3 s)."""
    if not config.VERIFY_CONFIRMATIONS:
        return
    try:
        await _model("Checklist item: Supply restored\nWhole call:\nAgent: Is power back?\nConsumer: Yes.\n\n"
                  "The agent recorded this item as confirmed, quoting the consumer: \"Yes.\"")
    except Exception as e:
        log.info("second check warm-up failed: %s", e)


async def _ask_twice(contents: str) -> dict:
    for attempt in range(3):   # includes 429 (quota) under load
        try:
            return await ask(contents)
        except Exception:
            if attempt == 2:
                raise
            await asyncio.sleep(1.0 * (attempt + 1))


async def check_item(call: dict, checklist: dict, key: str) -> dict | None:
    """Check one confirmed item. Lowers it to unclear unless the consumer clearly supports it.
    Returns {"item_key", "why", "verdict"} if it was lowered. Safe to run while the call goes on: if the
    item is recorded again meanwhile, this result is dropped."""
    if not config.VERIFY_CONFIRMATIONS:
        return None
    e = call.get("evidence", {}).get(key)
    item = next((x for x in checklist["items"] if x["key"] == key), None)
    if not e or not item or e.get("outcome") != "confirmed":
        return None
    quote = e.get("consumer_said", "")
    lines = [t["text"] for t in call.get("transcript", []) if t["role"] == "consumer"]
    convo = "\n".join(f"{'Agent' if t['role'] == 'agent' else 'Consumer'}: {t['text']}" for t in call.get("transcript", []))[-3000:]
    i = e.get("line")
    if i is None:
        i = quote_line(quote, lines)
    question = _question_before(call.get("transcript", []), i) if i is not None else ""
    heard = lines[i] if i is not None and i < len(lines) else quote
    try:
        v = await _ask_twice(f"Checklist item: {item['label']} (the agent was to ask: \"{item['question_hint']}\")"
                             + (f"\nNot confirmed if: {item['not_confirmed_if']}" if item.get("not_confirmed_if") else "") + "\n"
                             f"Whole call so far:\n{convo}\n\n"
                             f"The agent recorded this item as confirmed, quoting the consumer: \"{heard}\", "
                             f"answering the question: \"{question}\"")
    except Exception as ex:
        log.warning("call %s: second check failed for %s: %s", call.get("id"), key, ex)
        if call.get("evidence", {}).get(key) is e:
            e["second_check"] = {"verdict": "error", "why": f"check failed: {type(ex).__name__}", "quote": quote}
        return None
    if call.get("evidence", {}).get(key) is not e or e.get("consumer_said") != quote:
        return None  # recorded again while we were checking; that answer gets its own check
    verdict = str(v.get("verdict", "unsure")).lower()
    e["second_check"] = {"verdict": verdict, "why": str(v.get("why", ""))[:300], "model": config.VERIFY_MODEL, "quote": quote,
                         "seen_lines": len(call.get("transcript", []))}
    if verdict == "yes":
        return None
    e["outcome"] = "unclear"
    e["lowered_from"] = "confirmed"
    low = {"item_key": key, "why": e["second_check"]["why"], "verdict": verdict}
    call.setdefault("second_check_lowered", []).append(low)
    return low


async def check(call: dict, checklist: dict) -> list[dict]:
    """End-of-call net: check every confirmed item that has no check for its current answer yet."""
    changed = []
    for key, e in list(call.get("evidence", {}).items()):
        done = e.get("second_check") or {}
        if e.get("outcome") == "confirmed" and not (done.get("quote") == e.get("consumer_said") and done.get("verdict") == "yes"):
            low = await check_item(call, checklist, key)
            if low:
                changed.append(low)
    return changed


LABELS = ("fixed", "partly_fixed", "not_attended", "not_verified", "danger", "wants_person")
LABEL_INSTRUCTION = """You read a phone call where an electricity board agent checked with a consumer whether a repair
that the lineman marked done was really done. Choose one label for the call:
- fixed: the consumer says everything is working.
- partly_fixed: some work was done but something is still wrong.
- not_attended: the consumer says nobody came or no work was done at all.
- not_verified: the consumer could not or would not say (someone else answered, no answer, unsure).
- danger: the consumer reported danger (fallen or sparking wire, shock, fire).
- wants_person: the consumer asked to speak to a person or officer.
Reply as JSON: {"label": "<one label>", "why": "<one short English sentence, with the consumer's key words>"}."""


async def label_call(call: dict) -> dict | None:
    """One label for the whole call, for the supervisor and the crew scorecard (not_attended = marked done, no visit)."""
    if not config.VERIFY_CONFIRMATIONS or not call.get("transcript"):
        return None
    convo = "\n".join(f"{'Agent' if t['role'] == 'agent' else 'Consumer'}: {t['text']}" for t in call["transcript"])[-4000:]
    global _client
    loop = asyncio.get_running_loop()
    if _client is None or _client[1] is not loop:
        _client = (genai.Client(vertexai=True, project=config.PROJECT, location=config.LOCATION), loop)
    v = None
    for attempt in range(3):   # 429 (quota) happens under load: back off and try again
        try:
            r = await _client[0].aio.models.generate_content(
                model=config.VERIFY_MODEL, contents=convo,
                config=types.GenerateContentConfig(system_instruction=LABEL_INSTRUCTION, temperature=0, max_output_tokens=120,
                                                   response_mime_type="application/json",
                                                   thinking_config=types.ThinkingConfig(thinking_budget=0)))
            v = json.loads(r.text)
            break
        except Exception as e:
            log.warning("call %s: call label attempt %d failed: %s", call.get("id"), attempt + 1, str(e)[:120])
            await asyncio.sleep(1.5 * (attempt + 1))
    if v is None:
        return None
    label = v.get("label") if v.get("label") in LABELS else "not_verified"
    call["call_label"] = {"label": label, "why": str(v.get("why", ""))[:300], "model": config.VERIFY_MODEL}
    return call["call_label"]
