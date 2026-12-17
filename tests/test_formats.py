import json

import pytest

from tests.conftest import Seg
from whisper_transcriber.formats import (format_timestamp, render_srt, render_txt, render_vtt,
                                         write_outputs)

SEGS = [Seg(0.0, 2.5, " Привіт "), Seg(2.5, 3661.007, "world")]


@pytest.mark.parametrize("seconds,srt,vtt", [
    (0, "00:00:00,000", "00:00:00.000"),
    (1.5, "00:00:01,500", "00:00:01.500"),
    (3661.007, "01:01:01,007", "01:01:01.007"),
    (59.9996, "00:01:00,000", "00:01:00.000"),   # used to print ',1000'
    (-1, "00:00:00,000", "00:00:00.000"),
])
def test_timestamps(seconds, srt, vtt):
    assert format_timestamp(seconds) == srt
    assert format_timestamp(seconds, vtt=True) == vtt


def test_txt_strips_and_ends_with_newline():
    assert render_txt(SEGS) == "Привіт\nworld\n"


def test_srt_layout():
    assert render_srt(SEGS) == (
        "1\n00:00:00,000 --> 00:00:02,500\nПривіт\n\n"
        "2\n00:00:02,500 --> 01:01:01,007\nworld\n"
    )


def test_vtt_header_and_dots():
    out = render_vtt(SEGS)
    assert out.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nПривіт")


def test_write_outputs_all_formats(tmp_path):
    src = tmp_path / "talk.mp3"
    written = write_outputs(SEGS, tmp_path / "out", "talk", ["txt", "srt", "vtt", "json"],
                            source=src, duration=3661.0, language="uk", model="small", task="transcribe")
    assert [p.name for p in written] == ["talk.txt", "talk.srt", "talk.vtt", "talk.json"]
    data = json.loads((tmp_path / "out" / "talk.json").read_text(encoding="utf-8"))
    assert data["file"] == "talk.mp3"  # the file name only, never the full local path
    assert data["language"] == "uk" and data["segments"][0]["text"] == "Привіт"


def test_unknown_format_rejected(tmp_path):
    with pytest.raises(ValueError):
        write_outputs(SEGS, tmp_path, "x", ["docx"])
