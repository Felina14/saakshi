"""Gemini Live tuning shared by the ADK and direct paths: turn detection and thinking.

Reply time is mostly Gemini deciding the consumer has finished (end-of-speech detection) plus
any thinking before it speaks. These settings come from .env so they can be tuned from measured
calls without code changes. Empty means Gemini's default.
"""
from google.genai import types

from . import config


def realtime_input() -> types.RealtimeInputConfig | None:
    aad = {}
    if config.LIVE_SILENCE_MS:
        aad["silence_duration_ms"] = config.LIVE_SILENCE_MS
    if config.LIVE_END_SENSITIVITY in ("high", "low"):
        aad["end_of_speech_sensitivity"] = getattr(types.EndSensitivity, f"END_SENSITIVITY_{config.LIVE_END_SENSITIVITY.upper()}")
    if config.LIVE_START_SENSITIVITY in ("high", "low"):
        aad["start_of_speech_sensitivity"] = getattr(types.StartSensitivity, f"START_SENSITIVITY_{config.LIVE_START_SENSITIVITY.upper()}")
    if config.LIVE_PREFIX_MS:
        aad["prefix_padding_ms"] = config.LIVE_PREFIX_MS
    return types.RealtimeInputConfig(automatic_activity_detection=types.AutomaticActivityDetection(**aad)) if aad else None


def thinking() -> types.ThinkingConfig | None:
    lvl = config.LIVE_THINKING
    if lvl in ("minimal", "low", "medium", "high"):
        return types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, lvl.upper()))
    if lvl == "off":
        return types.ThinkingConfig(thinking_budget=0)
    return None


# BCP-47 codes for the transcriber: the consumer's language plus Indian English (people mix them).
BCP47 = {"ta": "ta-IN", "te": "te-IN", "kn": "kn-IN", "ml": "ml-IN", "hi": "hi-IN", "mr": "mr-IN", "bn": "bn-IN",
         "gu": "gu-IN", "pa": "pa-IN", "or": "or-IN", "ur": "ur-IN", "kok": "kok-IN", "mai": "mai-IN", "en": "en-IN"}


def input_transcription(ticket: dict) -> types.AudioTranscriptionConfig:
    """Tell the transcriber which languages to expect and which words matter (Google's Live API guidance:
    custom_vocabulary biases recognition; listing words in the prompt does not)."""
    from . import grounding
    code = ticket.get("language", "en")
    codes = list(dict.fromkeys([BCP47.get(code, "en-IN"), "en-IN"]))
    glossary = grounding.get_glossary()
    vocab = [ticket["id"], ticket["id"].replace("-", " "), "phase", "three phase", "meter", "meter box", "seal",
             "pole", "service wire", "lineman", "motor", "fuse", "voltage", "street light", "transformer",
             "AE", "Assistant Engineer", "JE", "Junior Engineer", "officer", "section office"]
    vocab += [v[code] for v in glossary.get("terms", {}).values() if code in v]
    return types.AudioTranscriptionConfig(language_codes=codes, custom_vocabulary=list(dict.fromkeys(vocab))[:200])


def speech() -> types.SpeechConfig:
    """SAAKSHI's voice: a female prebuilt Gemini voice (LIVE_VOICE)."""
    return types.SpeechConfig(voice_config=types.VoiceConfig(
        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=config.LIVE_VOICE)))


def proactivity() -> types.ProactivityConfig | None:
    """Proactive audio: Gemini ignores background noise and chatter not meant for it (TV, other people)."""
    return types.ProactivityConfig(proactive_audio=True) if config.LIVE_PROACTIVE else None
