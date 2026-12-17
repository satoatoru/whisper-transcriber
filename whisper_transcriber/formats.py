"""Rendering transcripts as TXT, SRT, VTT and JSON."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

FORMATS = ("txt", "srt", "vtt", "json")


class Segment(Protocol):
    start: float
    end: float
    text: str


def format_timestamp(seconds: float, vtt: bool = False) -> str:
    """'00:01:02,345' for SRT, '00:01:02.345' for VTT.

    Works on whole milliseconds, so 1.9996 s gives 00:00:02,000 rather than an invalid ',1000'.
    """
    total_ms = max(int(round(seconds * 1000)), 0)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    separator = "." if vtt else ","
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def render_txt(segments: Sequence[Segment], **_: Any) -> str:
    return "\n".join(seg.text.strip() for seg in segments) + "\n"


def render_srt(segments: Sequence[Segment], **_: Any) -> str:
    blocks = []
    for number, seg in enumerate(segments, 1):
        blocks.append(
            f"{number}\n{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n"
            f"{seg.text.strip()}\n"
        )
    return "\n".join(blocks)


def render_vtt(segments: Sequence[Segment], **_: Any) -> str:
    blocks = ["WEBVTT\n"]
    for seg in segments:
        blocks.append(
            f"{format_timestamp(seg.start, vtt=True)} --> {format_timestamp(seg.end, vtt=True)}\n"
            f"{seg.text.strip()}\n"
        )
    return "\n".join(blocks)


def render_json(segments: Sequence[Segment], *, source: Path, duration: float,
                language: str, model: str, task: str, **_: Any) -> str:
    data = {
        "file": source.name,
        "duration": round(duration, 3),
        "language": language,
        "model": model,
        "task": task,
        "created": datetime.now().isoformat(timespec="seconds"),
        "segments": [
            {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
            for s in segments
        ],
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


RENDERERS: dict[str, Callable[..., str]] = {
    "txt": render_txt, "srt": render_srt, "vtt": render_vtt, "json": render_json,
}


def write_outputs(segments: Sequence[Segment], dest_dir: Path, stem: str,
                  formats: Sequence[str], **meta: Any) -> list[Path]:
    """Write one file per requested format and return their paths."""
    unknown = [f for f in formats if f not in RENDERERS]
    if unknown:
        raise ValueError(f"Unknown output format: {', '.join(unknown)}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = dest_dir / f"{stem}.{fmt}"
        path.write_text(RENDERERS[fmt](segments, **meta), encoding="utf-8")
        written.append(path)
    return written
