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
