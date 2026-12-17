"""Background transcription. Talks to the GUI only through a queue of events."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .formats import write_outputs
from .media import output_stems

PROGRESS_STEP = 5  # report file progress every N percent


@dataclass(frozen=True)
class Job:
    files: tuple[Path, ...]
    model: str = "small"
    language: Optional[str] = None  # None = detect automatically
    task: str = "transcribe"  # or "translate" (to English)
    device: str = "auto"
    compute_type: str = "auto"
    output_dir: Optional[Path] = None  # None = next to each source file
    formats: tuple[str, ...] = ("txt",)
    vad_filter: bool = True
    beam_size: int = 5
    best_of: int = 5
    cpu_threads: int = 4

    @property
    def resolved_compute_type(self) -> str:
        if self.compute_type != "auto":
            return self.compute_type
        return "float16" if self.device == "cuda" else "int8"


# ---- events sent to the GUI

@dataclass(frozen=True)
class Log:
    text: str
    level: str = "info"  # info | success | warning | error


@dataclass(frozen=True)
class ModelLoading:
    name: str


@dataclass(frozen=True)
class ModelReady:
    seconds: float


@dataclass(frozen=True)
class FileStarted:
    index: int
    total: int
    name: str


@dataclass(frozen=True)
class FileProgress:
    percent: int


@dataclass(frozen=True)
class FileDone:
    index: int
    total: int
    name: str
    outputs: tuple[Path, ...]
    elapsed: float
    duration: float
    language: str


@dataclass(frozen=True)
class Failed:
    message: str


@dataclass(frozen=True)
class Done:
    """Always the last event, whatever happened."""
    processed: int
    total: int
    cancelled: bool


def load_whisper_model(job: Job) -> Any:
    from faster_whisper import WhisperModel  # imported late: it is heavy and optional for tests

    return WhisperModel(
        job.model,
        device=job.device,
        compute_type=job.resolved_compute_type,
        cpu_threads=job.cpu_threads,
    )


class TranscriptionWorker(threading.Thread):
    def __init__(self, job: Job, events: "queue.Queue[Any]",
                 model_factory: Callable[[Job], Any] = load_whisper_model) -> None:
        super().__init__(daemon=True)
        self.job = job
        self.events = events
        self._model_factory = model_factory
        self._cancel = threading.Event()
        self._processed = 0

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def _emit(self, event: Any) -> None:
        self.events.put(event)

    def run(self) -> None:
        try:
            self._emit(ModelLoading(self.job.model))
            started = time.monotonic()
            model = self._model_factory(self.job)
            self._emit(ModelReady(time.monotonic() - started))

            stems = output_stems(self.job.files) if self.job.output_dir else {}
            total = len(self.job.files)
            for index, path in enumerate(self.job.files, 1):
                if self.cancelled:
                    break
                try:
                    self._process(model, path, index, total, stems.get(path, path.stem))
                except Exception as exc:  # one broken file must not stop the batch
                    self._emit(Failed(f"{path.name}: {exc}"))
        except Exception as exc:
            self._emit(Failed(str(exc)))
        finally:
            self._emit(Done(self._processed, len(self.job.files), self.cancelled))

    def _process(self, model: Any, path: Path, index: int, total: int, stem: str) -> None:
        job = self.job
        self._emit(FileStarted(index, total, path.name))
        started = time.monotonic()

        options: dict[str, Any] = {
            "task": job.task,
            "beam_size": job.beam_size,
            "best_of": job.best_of,
            "vad_filter": job.vad_filter,
        }
        if job.language:
            options["language"] = job.language
        segments, info = model.transcribe(str(path), **options)

        collected = []
        reported = -PROGRESS_STEP
        for segment in segments:  # a generator: the work happens while iterating
            if self.cancelled:
                self._emit(Log(f"Остановлено: {path.name} не сохранён", "warning"))
                return
            collected.append(segment)
            if info.duration > 0:
                percent = min(int(segment.end / info.duration * 100), 100)
                if percent >= reported + PROGRESS_STEP:
                    reported = percent
                    self._emit(FileProgress(percent))

        dest = job.output_dir if job.output_dir else path.parent
        outputs = write_outputs(
            collected, dest, stem, job.formats,
            source=path, duration=info.duration, language=info.language,
            model=job.model, task=job.task,
        )
        self._processed += 1
        self._emit(FileDone(index, total, path.name, tuple(outputs),
                            time.monotonic() - started, info.duration, info.language))
