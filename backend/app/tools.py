"""Tools the SAAKSHI agent can call during a verification call.

Every tool is bound to one call (CallContext). None of them can close a ticket or send a crew:
they only read the ticket, record evidence, and draft a proposal for supervisor review.
"""
import logging
from datetime import datetime, timedelta, timezone
import re

from . import grounding
from .store import get_store, now_iso

log = logging.getLogger("saakshi.tools")

OUTCOMES = ("confirmed", "disputed", "unclear")
IST = timezone(timedelta(hours=5, minutes=30))
_PUNCT = re.compile(r"[\s\.,!?;:'\"()\[\]{}\-\u0964\u0965\u2026\u201c\u201d\u2018\u2019]+")


# "Go ahead" and greetings answer "do you have a minute?", never a checklist question.
GO_AHEAD = {"बोलिए", "बोलो", "बताइए", "बताओ", "सुनिए", "हैलो", "हेलो", "नमस्ते", "नमस्कार",
            "boliye", "bolo", "batao", "hello", "helo", "namaste", "namaskar", "vanakkam",
            "சொல்லுங்க", "சொல்லுங்கள்", "சொல்லு", "வணக்கம்", "ஹலோ", "சொல்லுங்கோ",
            "చెప్పండి", "చెప్పు", "హలో", "నమస్కారం", "నమస్తే",
            "ಹೇಳಿ", "ಹೇಳು", "ಹಲೋ", "ನಮಸ್ಕಾರ",
            "go", "ahead", "tell", "me", "speak", "who", "is", "this"}


# A hedge is not a yes: "I think so", "maybe", "probably", in the languages SAAKSHI calls in most.
HEDGES = ["i think", "i guess", "maybe", "probably", "not sure", "i suppose", "should be", "might be", "may be",
          "seems", "seem to", "looks like", "didn't notice", "did not notice", "haven't checked", "not checked",
          "ध्यान नहीं", "नहीं पता", "नहीं मालूम", "मालूम होता", "जैसे", "மாதிரி", "అనిపిస్తుంది", "అనిపిస్తోంది",
          "शायद", "लगता है", "पता नहीं", "मुझे लगता", "shayad", "lagta hai", "pata nahi",
          "நினைக்கிறேன்", "நினைக்கிறன்", "தெரியல", "தெரியவில்லை", "இருக்கலாம்",
          "అనుకుంటా", "అనుకుంటున్నా", "తెలియదు", "ఉండొచ్చు",
          "ಅನ್ಸುತ್ತೆ", "ಅನಿಸುತ್ತೆ", "ಗೊತ್ತಿಲ್ಲ", "ಇರಬಹುದು"]


def hedged(text: str) -> str | None:
    t = (text or "").lower()
    return next((h for h in HEDGES if h in t), None)


def is_go_ahead(line: str) -> bool:
    """A short line made only of greeting / "go ahead" words, plus at most a bare yes."""
    w = _words(line)
    rest = [x for x in w if x not in GO_AHEAD]
    return 0 < len(w) <= 4 and len(rest) <= 1 and len(rest) < len(w)


def _words(text: str) -> list[str]:
    return [w for w in _PUNCT.split((text or "").lower()) if w]


def _latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if c.isascii()) / len(letters) > 0.5


def quote_line(quote: str, consumer_lines: list[str]) -> int | None:
    """Index of the consumer line the quote comes from, or None if the consumer never said it.
    A quote counts when most of its words (70%) appear in one line, or in that line plus the next."""
    q = _words(quote)
    if not q:
        return None
    for i in range(len(consumer_lines) - 1, -1, -1):
        for heard in (_words(consumer_lines[i]), _words(" ".join(consumer_lines[i:i + 2]))):
            if sum(1 for w in q if w in heard) >= max(1, round(0.7 * len(q))):
                return i
    return None

DECLARATIONS = [
    {"name": "get_ticket",
     "description": "Read the complaint being verified: type, section, address hint, what the field officer reported.",
     "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "get_checklist",
     "description": "Get the completion checklist for this complaint. Ask the consumer one question per item.",
     "parameters": {"type": "OBJECT", "properties": {}}},
    {"name": "record_evidence",
     "description": "Record the consumer's answer for one checklist item.",
     "parameters": {"type": "OBJECT", "properties": {
         "item_key": {"type": "STRING", "description": "Checklist item key"},
         "outcome": {"type": "STRING", "enum": list(OUTCOMES)},
         "consumer_said": {"type": "STRING", "description": "The consumer's own words about this item, copied from what they said, in their language"},
         "summary_en": {"type": "STRING", "description": "One-line English summary for the supervisor"}},
         "required": ["item_key", "outcome", "consumer_said", "summary_en"]}},
    {"name": "propose_followup",
     "description": "Draft follow-up work for a disputed item. The supervisor decides whether it happens.",
     "parameters": {"type": "OBJECT", "properties": {
         "item_key": {"type": "STRING"},
         "description": {"type": "STRING", "description": "What still needs to be done, in English"},
         "location_hint": {"type": "STRING", "description": "Location as the consumer described it, e.g. pole next to the temple"}},
         "required": ["item_key", "description"]}},
    {"name": "record_correction",
     "description": "Record that the consumer corrected a detail (location, name, what was done).",
     "parameters": {"type": "OBJECT", "properties": {
         "field": {"type": "STRING"}, "old_value": {"type": "STRING"}, "new_value": {"type": "STRING"}},
         "required": ["field", "new_value"]}},
    {"name": "request_human",
     "description": "Transfer to staff. Use when the consumer asks for a person or reports danger (fallen wire, sparking, shock).",
     "parameters": {"type": "OBJECT", "properties": {
         "reason": {"type": "STRING"}, "urgent": {"type": "BOOLEAN"}, "language": {"type": "STRING"}},
         "required": ["reason", "urgent"]}},
    {"name": "lookup_help",
     "description": "Look up what you may tell the consumer, from the board's documents: contact (helpline and their "
                    "section office numbers), safety (steps after a fallen wire, sparking or shock, plus the emergency "
                    "number), outage (planned shutdown in their area). Say numbers only from this result.",
     "parameters": {"type": "OBJECT", "properties": {
         "need": {"type": "STRING", "enum": ["contact", "safety", "outage"]}}, "required": ["need"]}},
    {"name": "record_callback_time",
     "description": "Record when the consumer, or the person who answered, wants to be called back.",
     "parameters": {"type": "OBJECT", "properties": {
         "when_en": {"type": "STRING", "description": "When, in English, e.g. after 6 pm today"},
         "consumer_said": {"type": "STRING", "description": "Their own words"}}, "required": ["when_en"]}},
    {"name": "submit_for_review",
     "description": "Call this once at the end of the call, after telling the consumer the ticket number.",
     "parameters": {"type": "OBJECT", "properties": {
         "summary_en": {"type": "STRING", "description": "Two-line English summary of the call"},
         "language_used": {"type": "STRING", "description": "Main language of the conversation, e.g. ta, te, hi, en"}},
         "required": ["summary_en", "language_used"]}},
]


def _outage_for(ticket: dict, outages: list[dict], now: datetime | None = None) -> dict | None:
    """The planned shutdown covering this complaint's section and address, if any, and whether it is on now."""
    now = now or datetime.now(IST)
    addr = (ticket.get("address_hint", "") or "").lower()
    for o in outages:
        if o["section"] != ticket.get("section") or not any(a in addr for a in o["areas"]):
            continue
        if not (o["from"] <= now.date().isoformat() <= o["to"]):
            continue
        d = o.get("daily", {})
        on = d.get("start", "00:00") <= now.strftime("%H:%M") < d.get("end", "24:00")
        return {"reason": o["reason"], "days": f"{o['from']} to {o['to']}",
                "hours": f"{d.get('start', '')} to {d.get('end', '')}", "on_now": on}
    return None


class CallContext:
    def __init__(self, call: dict):
        self.call = call
        self.store = get_store()
        t = self.store.get_ticket(call["ticket_id"])
        self.checklist = grounding.get_checklist(t["type"], t["connection"])
        self.submitted = False
        self.turns_after_submit = 0

    def submitted_and_said_bye(self):
        # end the session after the agent finishes the goodbye turn that follows submit_for_review
        return self.submitted and self.turns_after_submit >= 1

    def save(self):
        self.store.put_call(self.call)

    def run(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            result = fn(**(args or {}))
        except TypeError as e:
            result = {"error": f"bad arguments: {e}"}
        except Exception as e:  # a tool bug must not end the call; the model gets the error instead
            log.exception("call %s: tool %s failed", self.call["id"], name)
            result = {"error": f"tool failed: {type(e).__name__}"}
        self.call.setdefault("tool_log", []).append({"t": now_iso(), "tool": name, "args": args, "result": result})
        self.save()
        return result

    def t_get_ticket(self):
        t = self.store.get_ticket(self.call["ticket_id"])
        return {k: t[k] for k in ("id", "type", "section", "address_hint", "officer_note", "language", "connection")}

    def t_get_checklist(self):
        return {"label": self.checklist["label"], "items": self.checklist["items"],
                "source": self.checklist["source"]}

    def t_record_evidence(self, item_key, outcome, consumer_said, summary_en):
        valid = {i["key"] for i in self.checklist["items"]}
        if item_key not in valid:
            return {"error": f"unknown item_key; use one of {sorted(valid)}"}
        if outcome not in OUTCOMES:
            return {"error": f"outcome must be one of {OUTCOMES}"}
        if outcome == "confirmed" and sum(1 for g in self.call.get("guard", []) if g["item_key"] == item_key) >= 3:
            # never loop on refusals: after three for this item, it is unclear and the call moves on
            self.call.setdefault("evidence", {})[item_key] = {
                "outcome": "unclear", "consumer_said": consumer_said, "summary_en": summary_en, "t": now_iso(),
                "line": None, "refused_three_times": True}
            return {"recorded": item_key, "outcome": "unclear", "note": "Recorded as unclear. Do not ask it again.",
                    "next": self.next_step()}
        if outcome == "confirmed":
            # Zero false confirmations: "confirmed" must rest on words the consumer said on this call,
            # and one short "yes" cannot confirm two items.
            lines = [t["text"] for t in self.call.get("transcript", []) if t["role"] == "consumer"]
            i = quote_line(consumer_said, lines)
            heard = lines[-3:]
            if i is None and lines and _latin(consumer_said) != _latin(lines[-1]):
                # Same words, other script: speech recognition often writes English in Tamil or Hindi letters
                # ("எஸ். லைட்ஸ் ஆர் நார்மல்"). Words cannot be compared, so the quote stands for their latest
                # answer, and the second check (verify.py), which reads the transcript itself, must confirm it.
                i = len(lines) - 1
                self.call.setdefault("script_mismatch", []).append(item_key)
            if i is None:
                refused = sum(1 for g in self.call.get("guard", []) if g["item_key"] == item_key and g["why"] == "not said")
                self.call.setdefault("guard", []).append({"item_key": item_key, "quote": consumer_said, "why": "not said"})
                if refused >= 2:   # never loop: the third time, record it as unclear and move on
                    self.call.setdefault("evidence", {})[item_key] = {
                        "outcome": "unclear", "consumer_said": consumer_said, "summary_en": summary_en, "t": now_iso(),
                        "line": None, "quote_not_found": True}
                    return {"recorded": item_key, "outcome": "unclear",
                            "note": "Recorded as unclear: their words could not be matched. Do not ask again.",
                            "next": self.next_step()}
                return {"error": "Not recorded: the consumer did not say these words on this call. Quote their exact "
                                 "words from what they said about this item. If they have not answered this item, ask it now.",
                        "consumer_said_so_far": heard}
            h = hedged(consumer_said) or hedged(lines[i])   # a hedge anywhere in their answer: ask again
            if h:
                tries = sum(1 for g in self.call.get("guard", []) if g["item_key"] == item_key and g["why"] == "hedge")
                self.call.setdefault("guard", []).append({"item_key": item_key, "quote": consumer_said, "why": "hedge"})
                if tries:
                    return {"error": f"Not recorded: \"{h}\" again. Record this item as unclear now and move on; "
                                     "do not ask it again."}
                return {"error": f"Not recorded: \"{h}\" is not a clear yes. Ask once more in simpler words and record "
                                 "their answer; if they are still unsure, record it as unclear."}
            tr = self.call.get("transcript", [])
            if i == 0 and len(_words(lines[0])) <= 5 and tr and tr[0]["role"] == "agent":
                # their first short reply answers "do you have a minute?", not this item
                self.call.setdefault("guard", []).append({"item_key": item_key, "quote": consumer_said, "why": "greeting reply"})
                return {"error": f"Not recorded: \"{lines[0]}\" answered 'do you have a minute?'. Ask about this item now."}
            if is_go_ahead(lines[i]):
                self.call.setdefault("guard", []).append({"item_key": item_key, "quote": consumer_said, "why": "go ahead"})
                return {"error": f"Not recorded: \"{lines[i]}\" means 'go ahead', it does not answer this item. "
                                 "Ask the item's question now and record their answer."}
            used = [k for k, e in self.call.get("evidence", {}).items()
                    if e.get("line") == i and e["outcome"] == "confirmed" and k != item_key]
            if used and len(_words(lines[i])) <= 4:
                self.call.setdefault("guard", []).append({"item_key": item_key, "quote": consumer_said, "why": "reused"})
                return {"error": f"Not recorded: that short answer already confirmed {used[0]}. Ask about this item on "
                                 "its own and record their answer to that question."}
        else:
            lines = [t["text"] for t in self.call.get("transcript", []) if t["role"] == "consumer"]
            i = quote_line(consumer_said, lines)
        self.call.setdefault("evidence", {})[item_key] = {
            "outcome": outcome, "consumer_said": consumer_said, "summary_en": summary_en, "t": now_iso(), "line": i}
        if outcome == "unclear" and item_key not in self.call.setdefault("asked_again", []):
            self.call["asked_again"].append(item_key)
            item = self._item(item_key)
            return {"recorded": item_key, "next": f"Ask once more about {item['label'].lower()}, in simpler words, "
                                                  f"e.g. \"{item['question_hint']}\". Then record their answer."}
        return {"recorded": item_key, "next": self.next_step()}

    def t_propose_followup(self, item_key, description, location_hint=""):
        self.call.setdefault("followups", []).append(
            {"item_key": item_key, "description": description, "location_hint": location_hint})
        return {"drafted": True, "note": "Supervisor will review. Do not promise a time to the consumer."}

    def t_record_correction(self, field, new_value, old_value=""):
        self.call.setdefault("corrections", []).append({"field": field, "old": old_value, "new": new_value})
        return {"recorded": True, "read_back": f"Confirm with the consumer: {field} is {new_value}"}

    def t_request_human(self, reason, urgent, language=""):
        self.call["handoff"] = {"reason": reason, "urgent": bool(urgent), "language": language, "t": now_iso()}
        return {"transfer": "queued", "say": "Tell the consumer a staff member will call them back now in their language."}

    def t_lookup_help(self, need):
        t = self.store.get_ticket(self.call["ticket_id"])
        if need == "contact":
            doc, src = grounding.get_contacts_with_source()
            sec = doc["sections"].get(t.get("section", ""))
            out = {"section_office": sec, "helpline": doc["helpline"],
                   "say": "Give the section office number slowly, in groups, once. Say it will also come by SMS."}
        elif need == "safety":
            doc, src = grounding.get_policy_with_source()
            contacts, csrc = grounding.get_contacts_with_source()
            out = {"steps": doc.get("safety", {}).get("steps", []), "emergency": contacts["emergency"],
                   "say": "Read the steps in short sentences, give the emergency number, then call request_human with urgent true."}
            self._note_lookup("contacts", csrc)
        elif need == "outage":
            doc, src = grounding.get_outages_with_source()
            out = {"planned_outage": _outage_for(t, doc["outages"])}
            out["say"] = ("There is a planned shutdown in their area: tell them the times and reason. If power is off "
                          "only inside that window, record supply items as unclear, not disputed."
                          if out["planned_outage"] else "No planned shutdown in their area.")
        else:
            return {"error": "need must be contact, safety or outage"}
        self._note_lookup(need, src)
        if need == "contact":
            self.call["contacts_given"] = True
        return out

    def _note_lookup(self, need, src):
        self.call.setdefault("lookups", []).append({"need": need, "t": now_iso(), **src})

    def t_record_callback_time(self, when_en, consumer_said=""):
        self.call["callback_time"] = {"when_en": when_en, "consumer_said": consumer_said, "t": now_iso()}
        return {"recorded": True, "next": "Do not ask the checklist. Call submit_for_review now."}

    def t_submit_for_review(self, summary_en, language_used):
        ev = self.call.get("evidence", {})
        todo = [i for i in self.checklist["items"] if i["key"] not in ev]
        blocked = self.call.setdefault("submit_blocked", [])
        ask = [i for i in todo if i["key"] not in blocked]
        if ask and not self.call.get("handoff") and not self.call.get("callback_time") and ev:
            blocked.extend(i["key"] for i in ask)   # once per item: never a loop
            return {"submitted": False, "next": "Not yet: " + "; ".join(
                f"ask about {i['label'].lower()}, e.g. \"{i['question_hint']}\"" for i in ask)
                + ". Record the answer, then call submit_for_review again."}
        self.call["summary_en"] = summary_en
        self.call["language_used"] = language_used
        self.call["submitted"] = True
        self.submitted = True
        return {"submitted": True, "ticket": self.call["ticket_id"], "say": self.closing(), "next": "Say that, then goodbye."}

    # ---------- the call's order, decided here so the prompt can stay short
    def _item(self, key):
        return next(i for i in self.checklist["items"] if i["key"] == key)

    def next_step(self) -> str:
        ev = self.call.get("evidence", {})
        todo = [i for i in self.checklist["items"] if i["key"] not in ev]
        if todo:
            i = todo[0]
            return f"Ask about {i['label'].lower()}, e.g. \"{i['question_hint']}\"."
        if not self.call.get("asked_anything_else"):
            self.call["asked_anything_else"] = True
            return ("Every item is answered. Ask if there is anything else about this complaint and deal with it "
                    "(lookup_help for numbers, danger or power cuts). Then call submit_for_review.")
        return "Call submit_for_review."

    def closing(self) -> str:
        """What SAAKSHI tells the consumer at the end, from the same rules the supervisor's proposal uses."""
        from . import commit
        tid = self.call["ticket_id"]
        p = commit.build_proposal(self.call, self.checklist)
        a = p["action"]
        never = " Say 'will be', never 'I have closed'. Do not promise a time."
        if a == "CLOSE":
            return (f"Thank them. You have noted that it is fixed, and complaint {tid} will now be closed. If the problem "
                    f"comes back they can raise a new complaint and quote {tid}. The helpline number will come by SMS." + never)
        if a == "URGENT_HUMAN":
            contacts, src = grounding.get_contacts_with_source()
            self._note_lookup("contacts", src)
            return (f"Tell them staff have been alerted now. Repeat: stay away from the wire or pole. Emergency line: "
                    f"{contacts['emergency']['number']}. Complaint {tid}.")
        if a == "CALLBACK_REQUESTED":
            return f"A staff member will call them back about complaint {tid}." + never
        if a == "MARK_UNVERIFIED":
            when = (self.call.get("callback_time") or {}).get("when_en")
            return (f"Thank them. The team will call back {when}. Complaint {tid}." if when else
                    f"Thank them. A staff member will follow up about complaint {tid}.") + never
        # REOPEN_ITEMS: what is not fixed, and whom to contact
        t = self.store.get_ticket(tid)
        contacts, src = grounding.get_contacts_with_source()
        self._note_lookup("contact", src)
        self.call["contacts_given"] = True
        sec = contacts["sections"].get(t.get("section", "")) or contacts["helpline"]
        ev = self.call.get("evidence", {})
        bad = [self._item(k)["label"].lower() for k in p["open_items"] if ev.get(k, {}).get("outcome") == "disputed"]
        unsure = [self._item(k)["label"].lower() for k in p["open_items"] if ev.get(k, {}).get("outcome") != "disputed"]
        what = "; ".join(x for x in (f"they are telling you {', '.join(bad)} is not right" if bad else "",
                                     f"{', '.join(unsure)} could not be confirmed on this call" if unsure else "") if x)
        return (f"Say sorry. The lineman marked it done, but {what}; you have recorded that, and complaint {tid} will "
                f"go back to the team to check. Their contact: {sec['office']}, "
                f"{sec['number']}; say the number slowly, once, and that it will also come by SMS." + never)
