import queue

from tests.conftest import FakeModel, Seg
from whisper_transcriber.worker import (Done, Failed, FileDone, FileProgress, FileStarted, Job,
                                        ModelLoading, ModelReady, TranscriptionWorker)


def run(job, model):
    events = queue.Queue()
    worker = TranscriptionWorker(job, events, model_factory=lambda _job: model)
    worker.run()  # synchronously: no need for a thread in tests
    out = []
    while not events.empty():
        out.append(events.get())
    return out


def kinds(events):
    return [type(e).__name__ for e in events]


def audio(tmp_path, *names):
    paths = []
    for n in names:
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        paths.append(p)
    return tuple(paths)


def test_happy_path_writes_next_to_source(tmp_path):
    files = audio(tmp_path, "a.mp3")
    events = run(Job(files=files, formats=("txt", "srt")), FakeModel())
    assert kinds(events)[:3] == ["ModelLoading", "ModelReady", "FileStarted"]
    assert isinstance(events[-1], Done) and events[-1] == Done(1, 1, False)
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "Hello\nworld\n"
    assert (tmp_path / "a.srt").exists()
    done = next(e for e in events if isinstance(e, FileDone))
    assert done.language == "en" and done.duration == 10.0


def test_output_dir_and_duplicate_names(tmp_path):
    files = audio(tmp_path, "x/talk.mp3", "y/talk.mp3")
    out = tmp_path / "results"
    run(Job(files=files, output_dir=out), FakeModel())
    assert sorted(p.name for p in out.iterdir()) == ["talk.txt", "talk_2.txt"]


def test_broken_file_does_not_stop_the_batch(tmp_path):
    files = audio(tmp_path, "bad.mp3", "good.mp3")
    events = run(Job(files=files), FakeModel(fail_on=("bad.mp3",)))
    failed = [e for e in events if isinstance(e, Failed)]
    assert len(failed) == 1 and "bad.mp3" in failed[0].message
    assert (tmp_path / "good.txt").exists() and not (tmp_path / "bad.txt").exists()
    assert events[-1] == Done(1, 2, False)


def test_model_load_failure_reports_and_finishes():
    def boom(_job):
        raise OSError("no network")

    events = queue.Queue()
    TranscriptionWorker(Job(files=()), events, model_factory=boom).run()
    items = [events.get() for _ in range(events.qsize())]
    assert any(isinstance(e, Failed) and "no network" in e.message for e in items)
    assert isinstance(items[-1], Done)


def test_cancel_during_file_saves_nothing(tmp_path):
    files = audio(tmp_path, "a.mp3", "b.mp3")
    events = queue.Queue()
    worker = TranscriptionWorker(Job(files=files), events, model_factory=lambda _j: FakeModel())

    class CancelAfterFirstSegment(FakeModel):
        def transcribe(self, path, **options):
            def gen():
                yield Seg(0, 1, "a")
                worker.cancel()
                yield Seg(1, 2, "b")
            return gen(), super().transcribe(path, **options)[1]

    worker._model_factory = lambda _j: CancelAfterFirstSegment()
    worker.run()
    items = [events.get() for _ in range(events.qsize())]
    assert items[-1] == Done(0, 2, True)
    assert not list(tmp_path.glob("*.txt"))
    assert sum(isinstance(e, FileStarted) for e in items) == 1  # b.mp3 never started


def test_progress_is_throttled_and_capped(tmp_path):
    segs = [Seg(i, i + 1, "x") for i in range(100)]
    events = run(Job(files=audio(tmp_path, "a.mp3")), FakeModel(segs, duration=100.0))
    percents = [e.percent for e in events if isinstance(e, FileProgress)]
    assert percents == sorted(percents) and max(percents) <= 100
    assert all(b - a >= 5 for a, b in zip(percents, percents[1:]))  # throttled
    assert len(percents) <= 21
    done = [e for e in events if isinstance(e, FileDone)]
    assert len(done) == 1  # 100% is announced by FileDone, not by FileProgress


def test_zero_duration_does_not_crash(tmp_path):
    events = run(Job(files=audio(tmp_path, "a.mp3")), FakeModel(duration=0.0))
    assert events[-1] == Done(1, 1, False)


def test_options_passed_to_model(tmp_path):
    model = FakeModel()
    run(Job(files=audio(tmp_path, "a.mp3"), language="uk", task="translate", beam_size=3, vad_filter=False), model)
    _path, options = model.calls[0]
    assert options == {"task": "translate", "beam_size": 3, "best_of": 5, "vad_filter": False, "language": "uk"}


def test_compute_type_defaults():
    assert Job(files=(), device="cuda").resolved_compute_type == "float16"
    assert Job(files=(), device="cpu").resolved_compute_type == "int8"
    assert Job(files=(), device="auto").resolved_compute_type == "int8"
    assert Job(files=(), device="cuda", compute_type="int8_float16").resolved_compute_type == "int8_float16"
