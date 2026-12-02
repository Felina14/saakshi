"""Two-track call recording: consumer on the left channel, agent on the right, on one timeline.

Consumer frames are placed at their arrival time. Agent audio is placed where the caller is
estimated to play it, and anything after a barge-in clear is cut, so the file sounds like the call
did. Saved as a 16 kHz stereo WAV. Stereo also makes end-to-end latency easy to read off a waveform.
"""
import os
import wave

import numpy as np

from . import config
from .audio import resample

RATE = 16000


class CallRecorder:
    def __init__(self, t0: float):
        self.t0 = t0
        self.left: list[tuple[int, np.ndarray]] = []   # (start sample, samples)
        self.right: list[tuple[int, np.ndarray]] = []
        self.right_cut: list[int] = []                 # agent audio after these points was cleared

    def _pos(self, t: float) -> int:
        return max(0, int(round((t - self.t0) * RATE)))

    def consumer(self, pcm16k: bytes, arrived: float):
        x = np.frombuffer(pcm16k, dtype=np.int16)
        self.left.append((max(0, self._pos(arrived) - len(x)), x.copy()))

    def agent(self, pcm24k: bytes, plays_at: float):
        x = np.frombuffer(resample(pcm24k, 24000, RATE), dtype=np.int16)
        self.right.append((self._pos(plays_at), x.copy()))

    def cut_agent(self, at: float):
        self.right_cut.append(self._pos(at))

    def render(self) -> np.ndarray:
        ends = [s + len(x) for s, x in self.left + self.right] or [0]
        out = np.zeros((max(ends), 2), dtype=np.int32)
        for s, x in self.left:
            out[s:s + len(x), 0] += x
        cuts = sorted(self.right_cut)
        for s, x in self.right:
            end = s + len(x)
            # a clear at c removes agent audio that was queued before c but would play after it
            later_cut = next((c for c in cuts if s <= c < end), None)
            if later_cut is not None:
                x = x[:later_cut - s]
            out[s:s + len(x), 1] += x
        return np.clip(out, -32768, 32767).astype(np.int16)

    def save(self, call_id: str) -> str | None:
        if not config.RECORDINGS_DIR or not (self.left or self.right):
            return None
        os.makedirs(config.RECORDINGS_DIR, exist_ok=True)
        path = os.path.join(config.RECORDINGS_DIR, f"{call_id}.wav")
        with wave.open(path, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(self.render().tobytes())
        return path


def recording_path(call_id: str) -> str | None:
    if not config.RECORDINGS_DIR or "/" in call_id or ".." in call_id:
        return None
    path = os.path.join(config.RECORDINGS_DIR, f"{call_id}.wav")
    if os.path.exists(path):
        return path
    demo = os.path.join(config.DATA_DIR, "demo", "audio", f"{call_id}.wav")  # demo seed test calls
    return demo if os.path.exists(demo) else None
