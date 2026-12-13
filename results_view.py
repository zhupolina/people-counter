import csv
import json
import math
import os
import re
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageTk

from interface import PAPER, WHITE, Counters, show_video, video_canvas
from people_counting import PEOPLE_DIR, SESSION_PREFIX, CountingArea, draw_area


def completed_run(path):
    return (path / "summary.json").is_file()


def latest_run(root):
    candidates = [*root.glob(f"{SESSION_PREFIX}*"), *root.glob("подсчёт_*")]
    return max((path for path in candidates if path.is_dir() and completed_run(path)),
               key=lambda path: path.name.split("_", 1)[1], default=None)


def _read_rows(path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    except (OSError, UnicodeError, csv.Error):
        return []


def _time(seconds):
    minutes, centis = divmod(round(seconds * 100), 6000)
    return f"{minutes:02d}:{centis // 100:02d},{centis % 100:02d}"


def _event_seconds(event):
    try:
        seconds = float(event.get("time_s", ""))
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


class ResultsWindow(tk.Toplevel):
    def __init__(self, parent, folder):
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
        if not isinstance(summary, dict):
            raise ValueError("Некорректный файл итогов.")
        super().__init__(parent, background=WHITE)
        self.folder = folder
        self.from_file = summary.get("source_type") == "file"
        path = summary.get("source_file")
        self.video = Path(path) if isinstance(path, str) and path else None
        self.video_name = tk.StringVar(self, self.video.name if self.video else "")
        self.face_photos = summary.get("photo_kind") == "face"
        self.gallery_label = "Лица по трекам" if self.face_photos else "Снимки по трекам"
        self.gallery_title = tk.StringVar(self, self.gallery_label)
        try:
            self.area = CountingArea.load(folder / "area.json")
        except (OSError, ValueError, KeyError, TypeError):
            self.area = None
        self.events = _read_rows(folder / "events.csv")
        self.mappings = {row.get("track"): row.get("photo_folder")
                         for row in _read_rows(folder / "photo_tracks.csv")}
        self.frame = None
        self.preview_photo = None
        self.gallery_photos = []
        self.photo_folder = None
        self.notice = tk.StringVar(self)
        self.time = tk.StringVar(self)
        self.title("Результаты подсчёта")
        self.geometry("1110x710")
        self.minsize(780, 600)
        self._build(summary)
        if self.events:
            first = self.events_table.get_children()[0]
            self.events_table.selection_set(first)
        else:
            self._show_gallery()
            self._show_at(0.0)

    def _build(self, summary):
        outer = ttk.Frame(self, padding=(20, 14))
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 9))
        ttk.Label(header, text="Результаты подсчёта", style="Title.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.video_name, style="Muted.TLabel").pack(side="left", padx=12)
        ttk.Button(header, text="К подсчёту", command=self.destroy,
                   style="Primary.TButton").pack(side="right")
        ttk.Button(header, text="Открыть папку", command=self._open_folder).pack(side="right", padx=7)
        if self.from_file and (self.video is None or not self.video.is_file()):
            ttk.Button(header, text="Исходное видео…", command=self._choose_video).pack(side="right")
        ttk.Separator(outer).pack(fill="x")
        counters = Counters(outer)
        counters.set(summary.get("present", 0), summary.get("entered", 0), summary.get("exited", 0))
        counters.pack(anchor="w", pady=10)
        main = ttk.Frame(outer)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew")
        self.canvas = video_canvas(left)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self._render())
        ttk.Label(left, textvariable=self.time, style="Muted.TLabel").pack(anchor="w", pady=(6, 0))

        ttk.Separator(main, orient="vertical").grid(row=0, column=1, sticky="ns", padx=14)
        right = ttk.Frame(main, width=300)
        right.grid(row=0, column=2, sticky="nsew")
        right.grid_propagate(False)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        self.pages = ttk.Notebook(right)
        self.pages.grid(row=0, column=0, sticky="nsew")
        events = ttk.Frame(self.pages, padding=6)
        stats = ttk.Frame(self.pages, padding=6)
        self.pages.add(events, text="Пересечения")
        self.pages.add(stats, text="Статистика")
        self.events_table = self._table(events, (("Время", 84), ("Событие", 80), ("Трек", 55)))
        self.events_table.bind("<<TreeviewSelect>>", self._select_event)
        for index, row in enumerate(self.events):
            second = _event_seconds(row)
            label = {"in": "Вход", "out": "Выход"}.get(row.get("direction"), "—")
            track = row.get("track") or "—"
            self.events_table.insert("", "end", iid=str(index),
                                     values=(_time(second) if second is not None else "—",
                                             label, track.removeprefix("person_")))
        stats_table = self._table(stats, (("Время, с", 66), ("В зоне", 53),
                                          ("Вошло", 53), ("Вышло", 53)))
        for row in _read_rows(self.folder / "statistics.csv"):
            stats_table.insert("", "end", values=tuple(row.get(key, "—")
                               for key in ("time_s", "present", "entered", "exited")))
        gallery_header = ttk.Frame(right)
        gallery_header.grid(row=1, column=0, sticky="ew", pady=(12, 5))
        ttk.Label(gallery_header, textvariable=self.gallery_title,
                  style="Section.TLabel").pack(side="left")
        self.open_photos = ttk.Button(gallery_header, text="Все снимки",
                                      command=self._open_photo_folder, state="disabled")
        self.open_photos.pack(side="right")
        self.gallery = ttk.Frame(right)
        self.gallery.grid(row=2, column=0, sticky="ew")
        for column in range(3):
            self.gallery.columnconfigure(column, weight=1, uniform="photos")
        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(10, 0))
        ttk.Label(footer, textvariable=self.notice, style="Muted.TLabel").pack(side="left")
        ttk.Button(footer, text="Экспорт CSV", command=self._export_csv).pack(side="right")

    @staticmethod
    def _table(parent, columns):
        names = tuple(name for name, _ in columns)
        tree = ttk.Treeview(parent, columns=names, show="headings", height=5, selectmode="browse")
        scroll = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        for name, width in columns:
            tree.heading(name, text=name, anchor="w")
            tree.column(name, width=width, minwidth=width - 12)
        return tree

    def _render(self):
        self.preview_photo, _ = show_video(self.canvas, self.frame,
                                           "Для этого сеанса доступна таблица и снимки")

    def _select_event(self, _event=None):
        selection = self.events_table.selection()
        if not selection:
            return
        row = self.events[int(selection[0])]
        self._show_gallery(row.get("track"))
        self._show_at(_event_seconds(row))

    def _show_at(self, seconds):
        self.frame = None
        self.time.set(_time(seconds) if seconds is not None else "")
        if seconds is not None and self.video is not None and self.video.is_file():
            capture = cv2.VideoCapture(str(self.video), cv2.CAP_FFMPEG)
            try:
                fps = capture.get(cv2.CAP_PROP_FPS)
                if fps > 0:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, round(seconds * fps))
                else:
                    capture.set(cv2.CAP_PROP_POS_MSEC, 1000 * seconds)
                ok, frame = capture.read()
                if ok:
                    self.frame = frame
                    if self.area:
                        draw_area(frame, self.area.zone, self.area.line, self.area.reverse)
            finally:
                capture.release()
        self._render()

    def _show_gallery(self, track=None):
        for widget in self.gallery.winfo_children():
            widget.destroy()
        self.gallery_photos.clear()
        root = self.folder / PEOPLE_DIR
        if not root.is_dir():
            root = self.folder / "люди"
        self.gallery_title.set(self.gallery_label)
        self.photo_folder = root if root.is_dir() else None
        if track:
            photos = []
            group = self.mappings.get(track, track)
            if group and re.fullmatch(r"person_\d+", group):
                track_folder = root / group
                snapshots = sorted(track_folder.glob("*.jpg"))
                label = "Лица трека" if self.face_photos else "Снимки трека"
                self.gallery_title.set(f"{label} {group.removeprefix('person_')} · {len(snapshots)}")
                photos = snapshots[:3]
                if snapshots:
                    self.photo_folder = track_folder
        else:
            groups = (p for p in root.glob("person_*") if re.fullmatch(r"person_\d+", p.name))
            photos = [photo for group in sorted(groups, key=lambda p: int(p.name[7:]))
                      if (photo := min(group.glob("*.jpg"), default=None)) is not None][:3]
            if not photos and self.face_photos:
                pending = sorted((root / "unassigned").glob("*.jpg"))
                photos = pending[:3]
                if pending:
                    self.gallery_title.set(f"Лица без трека · {len(pending)}")
                    self.photo_folder = root / "unassigned"
        self.open_photos.configure(state="normal" if self.photo_folder else "disabled")
        for column, path in enumerate(photos):
            try:
                with Image.open(path) as image:
                    image.thumbnail((84, 110))
                    photo = ImageTk.PhotoImage(image, master=self.gallery)
            except (OSError, ValueError):
                continue
            self.gallery_photos.append(photo)
            cell = ttk.Frame(self.gallery)
            cell.grid(row=0, column=column, sticky="n", padx=3)
            label = tk.Label(cell, image=photo, background=PAPER, width=86, height=112)
            label.pack()
            ttk.Label(cell, text=path.stem if track or path.parent.name == "unassigned" else path.parent.name.removeprefix("person_"),
                      style="Muted.TLabel").pack(pady=2)
        if not self.gallery_photos:
            ttk.Label(self.gallery, text="Снимков для этого трека нет." if track else "Снимков нет.",
                      style="Muted.TLabel").grid(row=0, column=0, columnspan=3, sticky="w")

    def _choose_video(self):
        path = filedialog.askopenfilename(parent=self, title="Выбрать исходное видео",
                                          filetypes=[("Видеофайлы", "*.mp4 *.mkv *.avi *.mov"),
                                                     ("Все файлы", "*.*")])
        if path:
            self.video = Path(path)
            self.video_name.set(self.video.name)
            if self.events_table.selection():
                self._select_event()
            else:
                self._show_at(0.0)

    def _open_folder(self):
        try:
            os.startfile(self.folder)
        except OSError:
            self.notice.set("Не удалось открыть папку.")

    def _open_photo_folder(self):
        if self.photo_folder is None:
            return
        try:
            os.startfile(self.photo_folder)
        except OSError:
            self.notice.set("Не удалось открыть папку со снимками.")

    def _export_csv(self):
        name = "statistics.csv" if self.pages.index("current") == 1 else "events.csv"
        source = self.folder / name
        if not source.is_file():
            self.notice.set("Для этого сеанса таблица не записана.")
            return
        target = filedialog.asksaveasfilename(parent=self, initialfile=name, defaultextension=".csv",
                                               filetypes=[("CSV", "*.csv")])
        if target:
            try:
                if source.resolve() != Path(target).resolve():
                    shutil.copyfile(source, target)
                self.notice.set("Таблица сохранена.")
            except OSError:
                self.notice.set("Не удалось сохранить таблицу.")
