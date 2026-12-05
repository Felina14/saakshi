"""Settings loaded from environment (.env in local dev, Cloud Run env vars in production)."""
import os
from dotenv import load_dotenv

load_dotenv()

PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
LIVE_MODEL = os.getenv("LIVE_MODEL", "gemini-3.8-live")
# adk: the SAAKSHI ADK agent runs the live call (app/agent.py, app/adk_live.py). direct: the plain Live API bridge.
LIVE_ENGINE = os.getenv("LIVE_ENGINE", "adk").lower()
# Live tuning (app/live_config.py). Empty = Gemini's default. Tune against measured reply_ms.
LIVE_SILENCE_MS = int(os.getenv("LIVE_SILENCE_MS", "300") or 0)          # silence before Gemini ends the user turn
LIVE_PREFIX_MS = int(os.getenv("LIVE_PREFIX_MS", "0") or 0)
LIVE_END_SENSITIVITY = os.getenv("LIVE_END_SENSITIVITY", "high").lower()  # high | low
LIVE_NOISE_GATE = os.getenv("LIVE_NOISE_GATE", "true").lower() in ("1", "true", "yes")  # experimental: turn down audio well below the consumer's voice (cannot tell TV speech from the consumer; not tested on phone audio)
LIVE_START_SENSITIVITY = os.getenv("LIVE_START_SENSITIVITY", "low").lower()  # low: TV or traffic is less likely to count as the consumer starting to talk
LIVE_VOICE = os.getenv("LIVE_VOICE", "Kore")  # Gemini prebuilt voice; Kore is a female voice
LIVE_PROACTIVE = os.getenv("LIVE_PROACTIVE", "true").lower() in ("1", "true", "yes")  # proactive audio: ignore chatter not for SAAKSHI
LIVE_RESUMPTION = os.getenv("LIVE_RESUMPTION", "true").lower() in ("1", "true", "yes")  # Gemini session resumption (ADK)
LIVE_RECONNECTS = int(os.getenv("LIVE_RECONNECTS", "1") or 0)  # Gemini dropped the session mid-call: reconnect and carry on
NOISE_NUDGE_S = float(os.getenv("NOISE_NUDGE_S", "12") or 0)  # SAAKSHI silent this long on a busy line: ask them to lower the TV
GREETING_RETRY_S = float(os.getenv("GREETING_RETRY_S", "8") or 0)  # no greeting by then: send the start once more
LIVE_HOLD_UNTIL_GREETING_S = float(os.getenv("LIVE_HOLD_UNTIL_GREETING_S", "4") or 0)  # agent speaks first; caller audio waits for the greeting
LIVE_NONBLOCKING_TOOLS = [t.strip() for t in os.getenv("LIVE_NONBLOCKING_TOOLS", "record_evidence,record_correction").split(",") if t.strip()]
LIVE_THINKING = os.getenv("LIVE_THINKING", "").lower()                # minimal | low | medium | high | off
STORE_BACKEND = os.getenv("STORE_BACKEND", "memory")
SEARCH_SERVING_CONFIG = os.getenv("SEARCH_SERVING_CONFIG", "")

EXOTEL_SID = os.getenv("EXOTEL_SID", "")
EXOTEL_API_KEY = os.getenv("EXOTEL_API_KEY", "")
EXOTEL_API_TOKEN = os.getenv("EXOTEL_API_TOKEN", "")
EXOTEL_SUBDOMAIN = os.getenv("EXOTEL_SUBDOMAIN", "api.exotel.com")
EXOTEL_CALLER_ID = os.getenv("EXOTEL_CALLER_ID", "")
EXOTEL_FLOW_URL = os.getenv("EXOTEL_FLOW_URL", "")
EXOTEL_SAMPLE_RATE = int(os.getenv("EXOTEL_SAMPLE_RATE", "16000"))
# SMS to the consumer after a supervisor decision. India needs a DLT-registered sender and templates.
EXOTEL_SMS_SENDER = os.getenv("EXOTEL_SMS_SENDER", "")
EXOTEL_DLT_ENTITY_ID = os.getenv("EXOTEL_DLT_ENTITY_ID", "")

PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8080")

# Shared passcode a supervisor must enter before approving, rejecting or bulk-closing.
SUPERVISOR_PASSCODE = os.getenv("SUPERVISOR_PASSCODE", "")  # dev scripts only (with DEV_TOOLS); people sign in
# Console sign-in (Google Cloud Identity Platform). The browser key is public by design and restricted to the
# sign-in APIs and our sites. SHOW_LOGINS puts the two test logins on the sign-in page (prototype access).
IDP_API_KEY = os.getenv("IDP_API_KEY", "")
L1_PASSWORD = os.getenv("L1_PASSWORD", "")
SUPERVISOR_PASSWORD = os.getenv("SUPERVISOR_PASSWORD", "")
# Dev-only console helpers (reset a ticket to OPEN). Never enable on the deployed service.
DEV_TOOLS = os.getenv("DEV_TOOLS", "false").lower() in ("1", "true", "yes")
# DEV ONLY: replace Gemini Live with a scripted session (app/dev_live.py) to click through the console.
# Needs DEV_TOOLS too. Scripted calls are flagged and left out of all metrics. Never record the demo with it.
SUBTITLES = os.getenv("SUBTITLES", "true").lower() in ("1", "true", "yes")  # English subtitle per transcript line
SUBTITLE_MODEL = os.getenv("SUBTITLE_MODEL", "gemini-2.5-flash")
VERIFY_CONFIRMATIONS = os.getenv("VERIFY_CONFIRMATIONS", "true").lower() in ("1", "true", "yes")  # second check on every confirmed item
VERIFY_MODEL = os.getenv("VERIFY_MODEL", "gemini-2.5-flash")
ASSISTANT_MODEL = os.getenv("ASSISTANT_MODEL", "gemini-2.5-flash")  # Ask SAAKSHI (console Q&A, read only)
DISCOM = os.getenv("DISCOM", "tnpdcl").strip().lower()  # data/discoms/<id>.json
DEMO_SEED = os.getenv("DEMO_SEED", "false").lower() in ("1", "true", "yes")  # start from data/demo/seed.json
DEMO_PHONE = os.getenv("DEMO_PHONE", "").strip()  # demo: every phone call rings this tester instead
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() in ("1", "true", "yes")  # hide setup notices on screen
SHOW_LOGINS = os.getenv("SHOW_LOGINS", "false").lower() in ("1", "true", "yes")
LIVE_SCRIPTED = os.getenv("LIVE_SCRIPTED", "false").lower() in ("1", "true", "yes")
# Two-track WAV per call (consumer left, agent right). Empty disables. Cloud Run disk is temporary.
RECORDINGS_DIR = os.getenv("RECORDINGS_DIR", os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "eval", "results", "audio"))
# Memory store snapshot so calls and reviews survive a restart. Empty disables it.
STORE_SNAPSHOT = os.getenv("STORE_SNAPSHOT", os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "eval", "results", "store.json"))

LIVE_INPUT_RATE = 16000   # Gemini Live expects 16 kHz PCM16 mono input
LIVE_OUTPUT_RATE = 24000  # Gemini Live returns 24 kHz PCM16 mono audio

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def exotel_configured() -> bool:
    return all([EXOTEL_SID, EXOTEL_API_KEY, EXOTEL_API_TOKEN, EXOTEL_CALLER_ID, EXOTEL_FLOW_URL])


def sms_configured() -> bool:
    return all([EXOTEL_SID, EXOTEL_API_KEY, EXOTEL_API_TOKEN, EXOTEL_SMS_SENDER])
