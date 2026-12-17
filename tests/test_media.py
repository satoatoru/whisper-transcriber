from pathlib import Path

from whisper_transcriber.media import find_media, output_stems


def make(tmp_path, *names):
    for name in names:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")


def test_finds_files_and_folders_recursively(tmp_path):
    make(tmp_path, "a.MP3", "notes.txt", "sub/b.mp4", "sub/deep/c.wav", "sub/image.png")
    found = find_media([tmp_path])
    assert [p.name for p in found] == ["a.MP3", "b.mp4", "c.wav"]


def test_single_files_dedupe_and_skip_unsupported(tmp_path):
    make(tmp_path, "a.mp3", "b.txt")
    found = find_media([tmp_path / "a.mp3", str(tmp_path / "a.mp3"), tmp_path / "b.txt", tmp_path / "missing.mp3"])
    assert found == [tmp_path / "a.mp3"]


def test_folder_named_like_media_is_not_a_file(tmp_path):
    (tmp_path / "album.mp3").mkdir()
    assert find_media([tmp_path]) == []


def test_quotes_around_pasted_paths(tmp_path):
    make(tmp_path, "a.mp3")
    assert find_media([f'"{tmp_path / "a.mp3"}"']) == [tmp_path / "a.mp3"]


def test_output_stems_are_unique():
    files = [Path("a/talk.mp3"), Path("b/talk.mp4"), Path("c/Talk.wav"), Path("d/other.mp3")]
    stems = output_stems(files)
    assert [stems[f] for f in files] == ["talk", "talk_2", "Talk_3", "other"]
