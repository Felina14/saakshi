"""PCM16 mono helpers (numpy only; audioop is gone in Python 3.13)."""
import numpy as np


def resample(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    if src_rate == dst_rate or not pcm:
        return pcm
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n_out = int(round(len(x) * dst_rate / src_rate))
    if n_out <= 1:
        return b""
    idx = np.linspace(0, len(x) - 1, n_out)
    y = np.interp(idx, np.arange(len(x)), x)
    return np.clip(y, -32768, 32767).astype(np.int16).tobytes()


def rms(pcm: bytes) -> float:
    if not pcm:
        return 0.0
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(x * x)))


class SpeechDetector:
    """Energy-based speech start/end detection with an adaptive noise floor.

    A frame is loud when its RMS is above both MIN_RMS and FLOOR_RATIO x the noise floor. The floor
    follows quiet frames down at once and drifts up slowly, so a steady fan or TV raises the bar
    instead of counting as speech. Speech starts after START_MS of continuous loud audio and ends
    after HANG_MS of quiet. Times are whatever clock the caller passes in (seconds).
    """
    MIN_RMS = 500.0
    FLOOR_RATIO = 3.0
    START_MS = 200
    HANG_MS = 300

    def __init__(self, rate: int = 16000):
        self.rate = rate
        self.floor = None
        self.speaking = False
        self.loud_ms = 0.0
        self.quiet_ms = 0.0
        self.run_start = None        # arrival time of the first frame in the current loud run
        self.last_loud = None        # arrival time of the most recent loud frame
        self.speech_started_at = None
        self.speech_ended_at = None

    def threshold(self) -> float:
        return max(self.MIN_RMS, self.FLOOR_RATIO * (self.floor or 0.0))

    def feed(self, pcm: bytes, now: float) -> str | None:
        """Returns "start" or "end" when speech begins or ends with this frame, else None."""
        if not pcm:
            return None
        r = rms(pcm)
        dur = len(pcm) / 2 / self.rate * 1000
        if self.floor is None:
            self.floor = r
        loud = r > self.threshold()
        if not loud and not self.speaking:
            self.floor = r if r < self.floor else self.floor + 0.01 * (r - self.floor)
        if loud:
            if self.loud_ms == 0:
                self.run_start = now
            self.loud_ms += dur
            self.quiet_ms = 0.0
            self.last_loud = now
            if not self.speaking and self.loud_ms >= self.START_MS:
                self.speaking = True
                self.speech_started_at = self.run_start
                return "start"
        else:
            self.quiet_ms += dur
            self.loud_ms = 0.0
            self.run_start = None
            if self.speaking and self.quiet_ms >= self.HANG_MS:
                self.speaking = False
                self.speech_ended_at = self.last_loud
                return "end"
        return None
