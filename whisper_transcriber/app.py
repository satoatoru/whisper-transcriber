"""The tkinter window."""

from __future__ import annotations

import os
import platform
import queue
import subprocess
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Optional

from .formats import FORMATS
from .media import MEDIA_EXTENSIONS, find_media
from .worker import (Done, Failed, FileDone, FileProgress, FileStarted, Job, Log,
                     ModelLoading, ModelReady, TranscriptionWorker)

try:  # optional: drag and drop
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    DND_FILES = TkinterDnD = None

try:  # optional: nicer theme
    import sv_ttk
except ImportError:
    sv_ttk = None

MODELS = {
    "tiny": "39 МБ, очень быстро",
    "base": "74 МБ, быстро",
    "small": "244 МБ, баланс скорости и точности",
    "medium": "769 МБ, высокая точность",
    "large-v2": "1.5 ГБ, очень высокая точность",
    "large-v3": "1.5 ГБ, максимальная точность",
}
LANGUAGES = {
    "auto": "Автоопределение", "ru": "Русский", "uk": "Українська", "en": "English",
    "de": "Deutsch", "fr": "Français", "es": "Español", "it": "Italiano",
    "pt": "Português", "pl": "Polski", "nl": "Nederlands",
    "zh": "中文", "ja": "日本語", "ko": "한국어",
}
POLL_MS = 100


def open_folder(path: Path) -> None:
    system = platform.system()
    if system == "Windows":
        os.startfile(path)  # type: ignore[attr-defined]
    elif system == "Darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.files: list[Path] = []
        self.output_dir: Optional[Path] = None
        self.last_output_dir: Optional[Path] = None
        self.worker: Optional[TranscriptionWorker] = None
        self.events: "queue.Queue[object]" = queue.Queue()

        root.title("Whisper Transcriber")
        root.geometry("900x760")
        root.minsize(820, 680)

        self._build()
        self._enable_drop()
        self._poll()

    # ---- layout

    def _build(self) -> None:
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)

        hint = "Перетащите файлы или папки в окно" if TkinterDnD else (
            "Перетаскивание недоступно: pip install tkinterdnd2")
        ttk.Label(main, text=hint, foreground="gray").pack(anchor="w")

        self._build_files(main)
        self._build_settings(main)
        self._build_output(main)
        self._build_controls(main)
        self._build_progress(main)
        self._build_log(main)

    def _build_files(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Файлы", padding=8)
        box.pack(fill="x", pady=(6, 8))

        buttons = ttk.Frame(box)
        buttons.pack(fill="x")
        for text, command in (("Добавить файлы", self.add_files), ("Добавить папку", self.add_folder),
                              ("Удалить выбранные", self.remove_selected), ("Очистить", self.clear_files)):
            ttk.Button(buttons, text=text, command=command).pack(side="left", padx=(0, 6))

        inner = ttk.Frame(box)
        inner.pack(fill="x", pady=6)
        self.listbox = tk.Listbox(inner, height=6, selectmode=tk.EXTENDED)
        scroll = ttk.Scrollbar(inner, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side="left", fill="x", expand=True)
        scroll.pack(side="right", fill="y")

        self.files_info = tk.StringVar(value="Файлов: 0")
        ttk.Label(box, textvariable=self.files_info, foreground="gray").pack(anchor="w")

    def _build_settings(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Настройки", padding=8)
        box.pack(fill="x", pady=(0, 8))

        row = ttk.Frame(box)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Модель", width=10).pack(side="left")
        self.model = tk.StringVar(value="small")
        combo = ttk.Combobox(row, textvariable=self.model, values=list(MODELS), state="readonly", width=10)
        combo.pack(side="left")
        self.model_hint = tk.StringVar(value=MODELS["small"])
        combo.bind("<<ComboboxSelected>>", lambda _e: self.model_hint.set(MODELS[self.model.get()]))
        ttk.Label(row, textvariable=self.model_hint, foreground="gray").pack(side="left", padx=8)

        ttk.Label(row, text="Язык").pack(side="left", padx=(16, 6))
        self.language = tk.StringVar(value="auto")
        ttk.Combobox(row, textvariable=self.language, values=list(LANGUAGES), state="readonly",
                     width=6).pack(side="left")
        self.language_name = tk.StringVar(value=LANGUAGES["auto"])
        self.language.trace_add("write", lambda *_: self.language_name.set(LANGUAGES[self.language.get()]))
        ttk.Label(row, textvariable=self.language_name, foreground="gray").pack(side="left", padx=6)

        row = ttk.Frame(box)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Форматы", width=10).pack(side="left")
        self.format_vars = {}
        for fmt in FORMATS:
            var = tk.BooleanVar(value=fmt == "txt")
            self.format_vars[fmt] = var
            ttk.Checkbutton(row, text=fmt.upper(), variable=var).pack(side="left", padx=(0, 8))

        ttk.Label(row, text="Устройство").pack(side="left", padx=(16, 6))
        self.device = tk.StringVar(value="auto")
        ttk.Combobox(row, textvariable=self.device, values=["auto", "cpu", "cuda"],
                     state="readonly", width=6).pack(side="left")
        ttk.Label(row, text="Точность").pack(side="left", padx=(12, 6))
        self.compute = tk.StringVar(value="auto")
        ttk.Combobox(row, textvariable=self.compute, values=["auto", "int8", "float16", "float32"],
                     state="readonly", width=8).pack(side="left")

        row = ttk.Frame(box)
        row.pack(fill="x", pady=2)
        self.vad = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="VAD (пропуск тишины)", variable=self.vad).pack(side="left")
        self.translate = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="Перевод на английский", variable=self.translate).pack(side="left", padx=12)
        self.beam = tk.IntVar(value=5)
        self.threads = tk.IntVar(value=4)
        for label, var, low, high in (("Beam", self.beam, 1, 10), ("Потоки CPU", self.threads, 1, 32)):
            ttk.Label(row, text=label).pack(side="left", padx=(12, 4))
            ttk.Spinbox(row, from_=low, to=high, textvariable=var, width=4).pack(side="left")

    def _build_output(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Куда сохранять", padding=8)
        box.pack(fill="x", pady=(0, 8))
        self.output_label = tk.StringVar(value="Рядом с исходными файлами")
        ttk.Label(box, textvariable=self.output_label, foreground="gray").pack(side="left", fill="x", expand=True)
        ttk.Button(box, text="Выбрать папку", command=self.select_output).pack(side="right")
        ttk.Button(box, text="Рядом с файлами", command=lambda: self._set_output(None)).pack(side="right", padx=6)

    def _build_controls(self, parent: ttk.Frame) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(0, 8))
        self.start_btn = ttk.Button(row, text="Начать", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(row, text="Остановить", command=self.stop, state=tk.DISABLED)
        self.stop_btn.pack(side="left", padx=6)
        self.open_btn = ttk.Button(row, text="Открыть папку с результатами", command=self.open_results,
                                   state=tk.DISABLED)
        self.open_btn.pack(side="right")

    def _build_progress(self, parent: ttk.Frame) -> None:
        box = ttk.Frame(parent)
        box.pack(fill="x", pady=(0, 8))
        self.current = tk.StringVar(value="Ожидание")
        ttk.Label(box, textvariable=self.current).pack(anchor="w")
        self.file_bar = ttk.Progressbar(box, maximum=100)
        self.file_bar.pack(fill="x", pady=(2, 6))
        self.total_bar = ttk.Progressbar(box, maximum=100)
        self.total_bar.pack(fill="x")
        self.summary = tk.StringVar(value="")
        ttk.Label(box, textvariable=self.summary, foreground="gray").pack(anchor="w", pady=(4, 0))

    def _build_log(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="Журнал", padding=4)
        box.pack(fill="both", expand=True)
        self.log_view = scrolledtext.ScrolledText(box, height=10, font=("Consolas", 9), wrap=tk.WORD,
                                                  state=tk.DISABLED)
        self.log_view.pack(fill="both", expand=True)
        for level, color in (("info", "#4a9bb0"), ("success", "#3a9a52"),
                             ("warning", "#b8860b"), ("error", "#c0392b")):
            self.log_view.tag_config(level, foreground=color)

    # ---- drag and drop

    def _enable_drop(self) -> None:
        if not (TkinterDnD and hasattr(self.root, "drop_target_register")):
            return
        self.root.drop_target_register(DND_FILES)
        self.root.dnd_bind("<<Drop>>", self._on_drop)

    def _on_drop(self, event) -> None:
        # splitlist understands Tk's brace quoting for paths with spaces
        self._add(find_media(self.root.tk.splitlist(event.data)))

    # ---- file list

    def _add(self, found: list[Path]) -> None:
        added = 0
        for path in found:
            if path not in self.files:
                self.files.append(path)
                self.listbox.insert(tk.END, str(path))
                added += 1
        self._refresh_files_info()
        if added:
            self.log(f"Добавлено файлов: {added}")
        elif not found:
            self.log("Поддерживаемых файлов не найдено", "warning")

    def add_files(self) -> None:
        pattern = " ".join(f"*{ext}" for ext in sorted(MEDIA_EXTENSIONS))
        chosen = filedialog.askopenfilenames(title="Аудио и видео",
                                             filetypes=[("Медиафайлы", pattern), ("Все файлы", "*.*")])
        self._add(find_media(chosen))

    def add_folder(self) -> None:
        folder = filedialog.askdirectory(title="Папка с медиафайлами")
        if folder:
            self._add(find_media([folder]))

    def remove_selected(self) -> None:
        for index in reversed(self.listbox.curselection()):
            self.listbox.delete(index)
            del self.files[index]
        self._refresh_files_info()

    def clear_files(self) -> None:
        self.files.clear()
        self.listbox.delete(0, tk.END)
        self._refresh_files_info()

    def _refresh_files_info(self) -> None:
        size = 0
        for path in self.files:
            try:
                size += path.stat().st_size
            except OSError:
                pass  # removed or unreadable since it was added
        self.files_info.set(f"Файлов: {len(self.files)}, {size / 1024 / 1024:.1f} МБ" if self.files
                            else "Файлов: 0")

    # ---- output folder

    def select_output(self) -> None:
        chosen = filedialog.askdirectory(title="Папка для результатов")
        if chosen:
            self._set_output(Path(chosen))

    def _set_output(self, path: Optional[Path]) -> None:
        self.output_dir = path
        self.output_label.set(str(path) if path else "Рядом с исходными файлами")

    def open_results(self) -> None:
        if self.last_output_dir and self.last_output_dir.exists():
            open_folder(self.last_output_dir)
        else:
            messagebox.showwarning("Нет папки", "Папка с результатами недоступна")

    # ---- running

    def start(self) -> None:
        if not self.files:
            messagebox.showwarning("Нет файлов", "Добавьте файлы для транскрибации")
            return
        formats = tuple(f for f, var in self.format_vars.items() if var.get())
        if not formats:
            messagebox.showwarning("Нет форматов", "Выберите хотя бы один формат")
            return

        lang = self.language.get()
        job = Job(
            files=tuple(self.files), model=self.model.get(),
            language=None if lang == "auto" else lang,
            task="translate" if self.translate.get() else "transcribe",
            device=self.device.get(), compute_type=self.compute.get(),
            output_dir=self.output_dir, formats=formats, vad_filter=self.vad.get(),
            beam_size=self._int(self.beam, 5), best_of=self._int(self.beam, 5),
            cpu_threads=self._int(self.threads, 4),
        )
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.open_btn.config(state=tk.DISABLED)
        self.file_bar["value"] = self.total_bar["value"] = 0
        self.summary.set("")
        self.log(f"Старт: {len(job.files)} файл(ов), модель {job.model}, "
                 f"{job.device}/{job.resolved_compute_type}")
        self.worker = TranscriptionWorker(job, self.events)
        self.worker.start()

    @staticmethod
    def _int(var: tk.IntVar, default: int) -> int:
        try:
            return int(var.get())
        except (tk.TclError, ValueError):
            return default

    def stop(self) -> None:
        if self.worker and self.worker.is_alive():
            self.worker.cancel()
            self.stop_btn.config(state=tk.DISABLED)
            self.log("Остановка после текущего сегмента...", "warning")

    # ---- events from the worker

    def _poll(self) -> None:
        try:
            while True:
                self._handle(self.events.get_nowait())
        except queue.Empty:
            pass
        self.root.after(POLL_MS, self._poll)

    def _handle(self, event: object) -> None:
        if isinstance(event, Log):
            self.log(event.text, event.level)
        elif isinstance(event, ModelLoading):
            self.current.set(f"Загрузка модели {event.name} (при первом запуске скачивается)...")
            self.file_bar.config(mode="indeterminate")
            self.file_bar.start(15)
        elif isinstance(event, ModelReady):
            self.file_bar.stop()
            self.file_bar.config(mode="determinate", value=0)
            self.log(f"Модель загружена за {event.seconds:.1f} с", "success")
        elif isinstance(event, FileStarted):
            self.current.set(f"[{event.index}/{event.total}] {event.name}")
            self.file_bar["value"] = 0
            self.total_bar["value"] = (event.index - 1) / event.total * 100
        elif isinstance(event, FileProgress):
            self.file_bar["value"] = event.percent
        elif isinstance(event, FileDone):
            self.file_bar["value"] = 100
            self.total_bar["value"] = event.index / event.total * 100
            speed = f", {event.duration / event.elapsed:.1f}x реального времени" if event.duration and event.elapsed else ""
            self.summary.set(f"Язык: {event.language.upper()}, {event.elapsed:.1f} с{speed}")
            self.log(f"{event.name}: готово за {event.elapsed:.1f} с", "success")
            for out in event.outputs:
                self.log(f"    {out.name}")
            if event.outputs:
                self.last_output_dir = event.outputs[0].parent
                self.open_btn.config(state=tk.NORMAL)
        elif isinstance(event, Failed):
            self.log(event.message, "error")
        elif isinstance(event, Done):
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
            self.file_bar.stop()
            self.worker = None
            if event.cancelled:
                self.current.set("Остановлено")
                self.log(f"Остановлено. Обработано {event.processed} из {event.total}", "warning")
            else:
                self.current.set("Готово")
                self.log(f"Готово. Обработано {event.processed} из {event.total}", "success")
                if event.processed:
                    messagebox.showinfo("Готово", f"Обработано файлов: {event.processed} из {event.total}")

    def log(self, text: str, level: str = "info") -> None:
        self.log_view.config(state=tk.NORMAL)
        self.log_view.insert(tk.END, f"{datetime.now():%H:%M:%S}  {text}\n", level)
        self.log_view.see(tk.END)
        self.log_view.config(state=tk.DISABLED)


def main() -> int:
    root = TkinterDnD.Tk() if TkinterDnD else tk.Tk()
    if sv_ttk:
        sv_ttk.set_theme("dark")
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
