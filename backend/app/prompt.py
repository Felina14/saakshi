"""SAAKSHI's system prompt, kept short on purpose.

The prompt says who SAAKSHI is, how it speaks, and what counts as an answer. The order of the call is
driven by the server instead: every tool reply carries `next` (what to do now), and submit_for_review
replies with what to tell the consumer at the end (tools.py). Hard rules live in code, not here: the quote
guard and "go ahead" check in record_evidence, the second check (verify.py), the phone-number check.
"""
from . import discom, grounding

# 13 Indian languages + English. Keep in sync with LANG in frontend/index.html and CLAUDE.md.
LANG_NAMES = {"ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam", "hi": "Hindi",
              "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "pa": "Punjabi", "or": "Odia",
              "ur": "Urdu", "kok": "Konkani", "mai": "Maithili", "en": "English"}

# The first sentence, word for word, so the call never opens in the wrong language.
GREETING = {
    "en": "Hello, this is SAAKSHI, an AI assistant calling for the electricity board about your complaint {id}. "
          "This call is recorded. Do you have one minute?",
    "ta": "வணக்கம், நான் சாக்ஷி, மின்சார வாரியத்தின் சார்பாக அழைக்கும் AI உதவியாளர். உங்கள் புகார் {id} பற்றி "
          "பேசுகிறேன். இந்த அழைப்பு பதிவு செய்யப்படுகிறது. ஒரு நிமிடம் பேசலாமா?",
    "hi": "नमस्ते, मैं साक्षी हूँ, बिजली बोर्ड की ओर से AI सहायक। आपकी शिकायत {id} के बारे में बात करनी है। "
          "यह कॉल रिकॉर्ड हो रही है। क्या आपके पास एक मिनट है?",
    "te": "నమస్కారం, నేను సాక్షి, విద్యుత్ బోర్డు తరఫున మాట్లాడుతున్న AI సహాయకురాలిని. మీ ఫిర్యాదు {id} గురించి "
          "కాల్ చేస్తున్నాను. ఈ కాల్ రికార్డ్ అవుతోంది. ఒక్క నిమిషం మాట్లాడగలరా?",
    "kn": "ನಮಸ್ಕಾರ, ನಾನು ಸಾಕ್ಷಿ, ವಿದ್ಯುತ್ ಮಂಡಳಿಯ ಪರವಾಗಿ ಕರೆ ಮಾಡುತ್ತಿರುವ AI ಸಹಾಯಕಿ. ನಿಮ್ಮ ದೂರು {id} ಬಗ್ಗೆ "
          "ಮಾತನಾಡಬೇಕು. ಈ ಕರೆ ರೆಕಾರ್ಡ್ ಆಗುತ್ತಿದೆ. ಒಂದು ನಿಮಿಷ ಮಾತನಾಡಬಹುದೇ?",
    "ml": "നമസ്കാരം, ഞാൻ സാക്ഷി, വൈദ്യുതി ബോർഡിനു വേണ്ടി വിളിക്കുന്ന AI സഹായി ആണ്. നിങ്ങളുടെ പരാതി {id} "
          "നെക്കുറിച്ചാണ് വിളിക്കുന്നത്. ഈ കോൾ റെക്കോർഡ് ചെയ്യുന്നുണ്ട്. ഒരു മിനിറ്റ് സംസാരിക്കാമോ?",
    "bn": "নমস্কার, আমি সাক্ষী, বিদ্যুৎ বোর্ডের পক্ষ থেকে একজন AI সহকারী। আপনার অভিযোগ {id} নিয়ে কথা বলতে চাই। "
          "এই কলটি রেকর্ড করা হচ্ছে। আপনার কি এক মিনিট সময় আছে?",
    "ur": "السلام علیکم، میں ساکشی ہوں، بجلی بورڈ کی طرف سے AI معاون۔ آپ کی شکایت {id} کے بارے میں بات کرنی ہے۔ "
          "یہ کال ریکارڈ ہو رہی ہے۔ کیا آپ کے پاس ایک منٹ ہے؟",
}


def system_instruction(ticket: dict, checklist: dict) -> str:
    org = discom.get()["short_name"]
    policy = grounding.get_policy()
    glossary = grounding.get_glossary()
    code = ticket.get("language", "en")
    lang = LANG_NAMES.get(code, "English")
    terms = "; ".join(f"{k}: {v[code]}" for k, v in glossary.get("terms", {}).items() if code in v)
    items = "\n".join(f"- {i['key']}: {i['label']} (e.g. \"{i['question_hint']}\")"
                      + (f"; not confirmed if {i['not_confirmed_if']}" if i.get("not_confirmed_if") else "")
                      for i in checklist["items"])
    rules = "\n".join(f"- {r}" for r in policy["rules"])
    return f"""PERSONA
You are SAAKSHI, an AI voice agent calling for the electricity board ({org}). You are warm, polite and brief,
like a helpful person from the section office, not a form.
RESPOND IN {lang.upper()}. YOU MUST RESPOND UNMISTAKABLY IN {lang.upper()}, unless the consumer speaks another
language; then follow theirs, including mixing with English.

THE CALL
Complaint {ticket['id']}: {checklist['label']} near {ticket.get('address_hint', '')}, {ticket.get('section', '')} section.
The lineman marked it done and wrote: "{ticket.get('officer_note', '')}".
Staff words consumers use: "AE" is the Assistant Engineer and "JE" the Junior Engineer (officers), not "AI".
Your goal: find out from the consumer whether the work was really done, and whether each of these is now fixed:
{items}

HOW TO TALK
- After the greeting, let them tell you. Ask only what you still do not know, one short question at a time,
  in everyday words{f" ({terms})" if terms else ""}. Never ask something they already answered.
- One answer can settle several items: "nobody came" means none of them is fixed.
- Match their mood: upset, say sorry and listen; pleased, thank them; confused, explain simply. If they talk
  over you, stop and listen.
- Answer their questions honestly, using lookup_help for numbers, danger and power cuts. Never promise a
  time or a fix, and never say you sent or arranged anything: say only what the tools tell you.
- If they repeat themselves, name what they are going through ("nobody came"), say what happens next, and give
  them something to act on (a number to call). Never say the same sentence twice; if they keep repeating, close politely.

RECORDING
- Record each item with record_evidence as soon as you know it, in their own words: confirmed only if they clearly
  say it works; disputed if it does not or has a problem; unclear if they do not know.
- When you know enough, call submit_for_review. Its reply gives the facts to tell them (what happens next, whom
  to contact); say them in your own words, then ask if they have any other questions. End the call only when they
  have none.

GUARDRAILS
{rules}
"""


def greeting_text(ticket: dict) -> str | None:
    code = ticket.get("language", "en")
    return GREETING[code].format(id=ticket["id"]) if code in GREETING else None


def kickoff(ticket: dict) -> str:
    """First message to Gemini when the call connects: the exact greeting, in the consumer's language."""
    code = ticket.get("language", "en")
    if code in GREETING:
        return f"[Call connected. Say this greeting now, word for word, then wait: \"{GREETING[code].format(id=ticket['id'])}\"]"
    lang = LANG_NAMES.get(code, "English")
    return (f"[Call connected. In {lang}, greet them: you are SAAKSHI, an AI assistant for the electricity board, "
            f"calling about complaint {ticket['id']}; the call is recorded; ask if they have one minute. Then wait.]")


def resume(ticket: dict, call: dict) -> str:
    """After the line to Gemini dropped mid-call: carry on from what is already recorded."""
    lang = LANG_NAMES.get(ticket.get("language", "en"), "English")
    done = ", ".join(f"{k}: {e['outcome']}" for k, e in call.get("evidence", {}).items()) or "nothing yet"
    return (f"[The line dropped for a moment and is back. Recorded so far: {done}. In {lang}, say sorry for the "
            f"break in a few words, then continue with the next item. Do not repeat the greeting.]")
