"""The SMS drafted for the consumer after a supervisor decides.

Drafted only after a supervisor's decision, never by the agent, and sent only when a supervisor
clicks Send. Templates exist for Tamil, Hindi and English; other languages get the English text
with a note, so the supervisor can edit it before sending. Never promise a time.
"""
from . import discom
from .store import now_iso

TEXT = {
    "en": {
        "CLOSE": "{org}: Thank you. Your complaint {id} is now closed, based on what you told us on the call. "
                 "If the problem comes back, raise a new complaint and quote {id}.",
        "REOPEN_ITEMS": "{org}: Your complaint {id} has been reopened. A crew will come back to fix what is "
                        "still wrong{detail}.",
        "CALLBACK_REQUESTED": "{org}: You asked to speak to a person about complaint {id}. "
                              "A staff member will call you back.",
        "URGENT_HUMAN": "{org}: Our staff have been alerted about the danger you reported (complaint {id}). "
                        "Please stay away from the wire or pole.",
        "MARK_UNVERIFIED": "{org}: We could not finish checking complaint {id}. It stays on record and our "
                           "staff will follow up.",
        "REJECTED": "{org}: Your complaint {id} is still open. Our staff are reviewing it.",
    },
    "ta": {
        "CLOSE": "{org}: நன்றி. அழைப்பில் நீங்கள் சொன்னதன் அடிப்படையில் உங்கள் புகார் {id} முடிக்கப்பட்டது. "
                 "பிரச்சனை மீண்டும் வந்தால், {id} எண்ணைக் குறிப்பிட்டு புதிய புகார் அளிக்கவும்.",
        "REOPEN_ITEMS": "{org}: உங்கள் புகார் {id} மீண்டும் திறக்கப்பட்டது. மீதமுள்ள வேலையைச் சரிசெய்ய "
                        "எங்கள் பணியாளர்கள் மீண்டும் வருவார்கள்.",
        "CALLBACK_REQUESTED": "{org}: புகார் {id} பற்றி ஒரு அலுவலரிடம் பேச விரும்பினீர்கள். "
                              "எங்கள் பணியாளர் உங்களைத் திரும்ப அழைப்பார்.",
        "URGENT_HUMAN": "{org}: நீங்கள் தெரிவித்த ஆபத்து பற்றி (புகார் {id}) எங்கள் பணியாளர்களுக்குத் "
                        "தகவல் தரப்பட்டுள்ளது. கம்பி அல்லது கம்பத்தின் அருகே செல்ல வேண்டாம்.",
        "MARK_UNVERIFIED": "{org}: புகார் {id} பற்றிய சரிபார்ப்பை முடிக்க முடியவில்லை. உங்கள் புகார் "
                           "பதிவில் உள்ளது; எங்கள் பணியாளர்கள் தொடர்புகொள்வார்கள்.",
        "REJECTED": "{org}: உங்கள் புகார் {id} இன்னும் திறந்த நிலையில் உள்ளது. எங்கள் பணியாளர்கள் "
                    "அதைப் பரிசீலித்து வருகின்றனர்.",
    },
    "hi": {
        "CLOSE": "{org}: धन्यवाद। कॉल पर आपने जो बताया, उसके आधार पर आपकी शिकायत {id} बंद कर दी गई है। "
                 "समस्या फिर आए तो {id} बताकर नई शिकायत दर्ज करें।",
        "REOPEN_ITEMS": "{org}: आपकी शिकायत {id} फिर से खोली गई है। बचा हुआ काम ठीक करने के लिए हमारी टीम "
                        "दोबारा आएगी।",
        "CALLBACK_REQUESTED": "{org}: आपने शिकायत {id} के बारे में किसी कर्मचारी से बात करनी चाही थी। "
                              "हमारे कर्मचारी आपको वापस कॉल करेंगे।",
        "URGENT_HUMAN": "{org}: आपने जो खतरा बताया (शिकायत {id}), उसकी सूचना हमारे कर्मचारियों को दे दी "
                        "गई है। कृपया तार या खंभे से दूर रहें।",
        "MARK_UNVERIFIED": "{org}: शिकायत {id} की जाँच पूरी नहीं हो सकी। आपकी शिकायत दर्ज है; हमारे "
                           "कर्मचारी संपर्क करेंगे।",
        "REJECTED": "{org}: आपकी शिकायत {id} अभी खुली है। हमारे कर्मचारी इसकी समीक्षा कर रहे हैं।",
    },
}


# The number the consumer keeps: the section office, the helpline once closed, the emergency line for danger.
CONTACT = {
    "en": {"section": " Your {section} section office: {number} ({hours}).", "helpline": " Helpline: {number}.",
           "emergency": " Emergency line: {number}."},
    "ta": {"section": " உங்கள் {section} பிரிவு அலுவலகம்: {number}.", "helpline": " உதவி எண்: {number}.",
           "emergency": " அவசர எண்: {number}."},
    "hi": {"section": " आपका {section} सेक्शन कार्यालय: {number}.", "helpline": " हेल्पलाइन: {number}.",
           "emergency": " आपातकालीन नंबर: {number}."},
}


def contact_line(kind: str, ticket: dict, code: str) -> str:
    from . import grounding
    c = grounding.get_contacts_with_source()[0]
    sec = c["sections"].get(ticket.get("section", ""))
    if kind == "CLOSE":
        return CONTACT[code]["helpline"].format(number=c["helpline"]["number"])
    if kind == "URGENT_HUMAN":
        return CONTACT[code]["emergency"].format(number=c["emergency"]["number"])
    if sec:
        return CONTACT[code]["section"].format(section=ticket["section"], number=sec["number"], hours=sec["hours"])
    return CONTACT[code]["helpline"].format(number=c["helpline"]["number"])


def draft(review: dict, ticket: dict, decision: str) -> dict:
    kind = "REJECTED" if decision == "reject" else review["proposal"]["action"]
    want = ticket.get("language", "en")
    code = want if want in TEXT else "en"
    detail = ""
    if code == "en" and kind == "REOPEN_ITEMS":
        parts = [f["description"] + (f", at {f['location_hint']}" if f.get("location_hint") else "")
                 for f in review["proposal"].get("followups", [])]
        detail = (": " + "; ".join(parts)) if parts else ""
    return {"kind": kind, "language": code, "wanted_language": want,
            "note": "" if code == want else f"No template for this language yet, so the draft is in English. "
                                            "Edit it before sending if needed.",
            "text": TEXT[code][kind].format(id=ticket["id"], detail=detail, org=discom.get()["short_name"])
                    + contact_line(kind, ticket, code),
            "to": ticket.get("phone", ""), "status": "DRAFTED", "drafted_at": now_iso()}


REGISTERED = {
    "en": "{org}: Complaint {id} is registered and assigned to the {section} section. We will call you to check "
          "the work once it is done.",
    "ta": "{org}: உங்கள் புகார் {id} பதிவு செய்யப்பட்டு {section} பிரிவுக்கு ஒதுக்கப்பட்டது. வேலை முடிந்ததும் "
          "சரிபார்க்க உங்களை அழைப்போம்.",
    "hi": "{org}: आपकी शिकायत {id} दर्ज हो गई है और {section} सेक्शन को सौंपी गई है। काम पूरा होने पर जाँच के लिए "
          "हम आपको कॉल करेंगे।",
}


def registered(ticket: dict) -> dict:
    """Notice shown when the simulated complaint system assigns a complaint. Never sent."""
    want = ticket.get("language", "en")
    code = want if want in REGISTERED else "en"
    return {"language": code, "text": REGISTERED[code].format(id=ticket["id"], section=ticket.get("section", ""),
                                                                org=discom.get()["short_name"]),
            "simulated": True}
