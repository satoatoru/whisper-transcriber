"""Finding media files among dropped or selected paths."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

MEDIA_EXTENSIONS = frozenset(
    {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma",
     ".mp4", ".mkv", ".avi", ".mov", ".webm", ".mka"}
)


def is_media(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS


def find_media(paths: Iterable[str | Path]) -> list[Path]:
    """Expand files and folders (recursively) into a sorted list of unique media files."""
    found: dict[Path, None] = {}
    for raw in paths:
        path = Path(str(raw).strip().strip('"'))
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if is_media(child):
                    found[child] = None
        elif is_media(path):
            found[path] = None
    return list(found)


def output_stems(files: Iterable[Path]) -> dict[Path, str]:
    """File name stems for the results, made unique.

    With a shared output folder, 'a/talk.mp3' and 'b/talk.mp3' would both write 'talk.txt'.
    The second one becomes 'talk_2', and so on.
    """
    used: set[str] = set()
    stems: dict[Path, str] = {}
    for path in files:
        stem, n = path.stem, 2
        candidate = stem
        while candidate.lower() in used:
            candidate = f"{stem}_{n}"
            n += 1
        used.add(candidate.lower())
        stems[path] = candidate
    return stems
