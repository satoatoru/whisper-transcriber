import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@dataclass
class Seg:
    start: float
    end: float
    text: str


class FakeInfo:
    def __init__(self, duration=10.0, language="en"):
        self.duration = duration
        self.language = language


class FakeModel:
    """Stands in for faster_whisper.WhisperModel."""

    def __init__(self, segments=None, duration=10.0, fail_on=()):
        self.segments = segments or [Seg(0.0, 4.0, " Hello"), Seg(4.0, 10.0, " world ")]
        self.duration = duration
        self.fail_on = fail_on
        self.calls = []

    def transcribe(self, path, **options):
        self.calls.append((path, options))
        if Path(path).name in self.fail_on:
            raise RuntimeError("cannot decode audio")
        return iter(self.segments), FakeInfo(self.duration)
