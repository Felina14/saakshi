"""Which language the consumer is speaking, from the script of Gemini's input transcription.

Scripts map to languages directly except Devanagari (Hindi, Marathi, Konkani, Maithili), where we
keep the ticket's registered language if it uses Devanagari, else Hindi. Latin text counts as
English; when it is mixed with an Indic script we report code-switching, e.g. "Tamil + English".
"""
from .prompt import LANG_NAMES

SCRIPTS = [  # (first, last code point, language code)
    (0x0B80, 0x0BFF, "ta"), (0x0C00, 0x0C7F, "te"), (0x0C80, 0x0CFF, "kn"), (0x0D00, 0x0D7F, "ml"),
    (0x0900, 0x097F, "deva"), (0x0980, 0x09FF, "bn"), (0x0A80, 0x0AFF, "gu"), (0x0A00, 0x0A7F, "pa"),
    (0x0B00, 0x0B7F, "or"), (0x0600, 0x06FF, "ur"),
]
DEVANAGARI = ("hi", "mr", "kok", "mai")


class LanguageTracker:
    def __init__(self, registered: str):
        self.registered = registered
        self.counts: dict[str, int] = {}

    def add(self, text: str):
        for ch in text:
            o = ord(ch)
            if ch.isascii():
                if ch.isalpha():
                    self.counts["en"] = self.counts.get("en", 0) + 1
                continue
            for lo, hi, code in SCRIPTS:
                if lo <= o <= hi:
                    if code == "deva":
                        code = self.registered if self.registered in DEVANAGARI else "hi"
                    self.counts[code] = self.counts.get(code, 0) + 1
                    break

    def current(self) -> dict | None:
        if not self.counts:
            return None
        indic = {k: v for k, v in self.counts.items() if k != "en"}
        latin = self.counts.get("en", 0)
        if not indic:
            return {"code": "en", "label": "English", "mixed": False}
        main = max(indic, key=indic.get)
        total = latin + sum(indic.values())
        mixed = latin >= 0.15 * total and latin >= 4
        label = LANG_NAMES.get(main, main) + (" + English" if mixed else "")
        return {"code": main, "label": label, "mixed": mixed}
