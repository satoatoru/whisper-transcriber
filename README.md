# Whisper Transcriber

A desktop app that turns audio and video files into text, subtitles or JSON, locally, with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). Nothing is uploaded anywhere.

Drop files or whole folders into the window, pick a model and the output formats, press start.

## Features

- Batch processing of files and folders (searched recursively): mp3, wav, flac, ogg, opus, m4a, aac,
  wma, mp4, mkv, avi, mov, webm, mka
- Output as **TXT**, **SRT**, **VTT** and **JSON** (segments with timestamps), any combination
- Models from `tiny` to `large-v3`, language auto-detection or a fixed language, optional
  translation to English
- CPU or CUDA, selectable compute precision, VAD filter that skips silence
- Results next to each source file or in one chosen folder (name clashes get a `_2` suffix)
- A broken file is reported and skipped; the rest of the batch continues
- Stop button, per-file and overall progress, log

## Install

Python 3.9+ with Tk (included with the python.org installers; on Debian/Ubuntu `sudo apt install python3-tk`).

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m whisper_transcriber
```

`tkinterdnd2` (drag and drop) and `sv-ttk` (dark theme) are optional: without them the app still
works with the "Add files" buttons.

The model is downloaded on first use (39 MB for `tiny`, about 1.5 GB for `large-v3`) and cached by
Hugging Face. No separate ffmpeg install is needed, faster-whisper decodes media itself.

## Layout

```
whisper_transcriber/
  media.py     finding media files, unique output names
  formats.py   TXT / SRT / VTT / JSON writers
  worker.py    background transcription thread, communicates through a queue of events
  app.py       tkinter window
tests/         pytest suite (uses a fake model, no downloads)
```

The worker never touches the GUI and the GUI never calls the model: they only exchange the small
event classes defined in `worker.py`. That is what makes the core testable without a display.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
