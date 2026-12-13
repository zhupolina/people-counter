from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import cv2

from interface import WHITE, Counters, install_theme, show_video, video_canvas
from people_counting import CountingArea, PROJECT, VideoInput, draw_area, run_counting
from results_view import ResultsWindow, completed_run, latest_run

SOURCES = {"Видеофайл": "file", "Веб-камера": "camera", "RTSP": "rtsp"}


class CountingApp:
    def __init__(self, root):
        self.root = root
        root.title("Подсчёт людей в видеопотоке")
        install_theme(root)
        root.geometry("1110x735")
        root.minsize(760, 620)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self.kind = tk.StringVar(value="Видеофайл")
        self.source = tk.StringVar()
        self.output = tk.StringVar(value=str(PROJECT / "results"))
        self.status = tk.StringVar(value="Выбери источник и нажми «Показать кадр».")
        self.reverse = tk.BooleanVar()
        self.zone = []
        self.line = []
        self.frame = None
        self.frame_is_preview = False
        self.preview_source = None
        self.preview_frame = None
        self.photo = None
        self.image_rect = None
        self.edit = None
        self.latest = None
        self.lock = threading.Lock()
        self.messages = queue.SimpleQueue()
        self.stop_flag = threading.Event()
        self.busy = False
        self.closing = False
        self.focused = False
        self.stats_visible = False
        self.markup_tool = None
        self.last_run = None
        self.results_window = None
        self._build()
        root.after(35, self._poll)

    def _build(self):
        outer = ttk.Frame(self.root, padding=(20, 12))
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=1)
        header = ttk.Frame(outer)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        self.heading = tk.StringVar(value="Подсчёт людей")
        ttk.Label(header, textvariable=self.heading, style="Title.TLabel").pack(side="left")
        self.results_button = ttk.Button(header, text="Открыть результаты", command=self._open_results)
        self.results_button.pack(side="right")
        self.steps = ttk.Frame(header)
        ttk.Button(self.steps, text="Источник", command=lambda: self._set_markup_view(False)).pack(side="left")
        ttk.Label(self.steps, text="Разметка", style="Section.TLabel").pack(side="left", padx=11)
        ttk.Label(self.steps, text="Подсчёт", style="Muted.TLabel").pack(side="left")
        ttk.Separator(outer).grid(row=1, column=0, sticky="ew")

        self.source_bar = ttk.Frame(outer)
        self.source_bar.grid(row=2, column=0, sticky="ew", pady=10)
        self.chooser = ttk.Combobox(self.source_bar, textvariable=self.kind, values=list(SOURCES),
                                    state="readonly", width=12)
        self.chooser.pack(side="left", padx=(0, 6))
        self.chooser.bind("<<ComboboxSelected>>", self._source_kind)
        self.source_entry = ttk.Entry(self.source_bar, textvariable=self.source)
        self.source_entry.pack(side="left", fill="x", expand=True)
        self.source_entry.bind("<Return>", lambda _event: self._preview())
        self.browse = ttk.Button(self.source_bar, text="Открыть видео", command=self._browse_file)
        self.browse.pack(side="left", padx=6)
        self.preview_button = ttk.Button(self.source_bar, text="Показать кадр", command=self._preview)
        self.preview_button.pack(side="left")

        workspace = ttk.Frame(outer)
        workspace.grid(row=3, column=0, sticky="nsew")
        workspace.columnconfigure(0, weight=1)
        workspace.rowconfigure(0, weight=1)
        video = ttk.Frame(workspace)
        video.grid(row=0, column=0, sticky="nsew")
        video.columnconfigure(0, weight=1)
        video.rowconfigure(0, weight=1)
        self.canvas = video_canvas(video)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _event: self._show_frame())
        self.canvas.bind("<Button-1>", self._click)

        self.area_buttons = []
        self.tool_buttons = {"zone": [], "line": []}
        self.reverse_buttons = []
        self.markup_toolbar = ttk.Frame(video)
        controls = (("Зона", lambda: self._edit("zone"), "zone"),
                    ("Линия", lambda: self._edit("line"), "line"),
                    ("Отменить точку", self._undo, None),
                    ("Сбросить", self._clear_area, None))
        for caption, action, tool in controls:
            self._markup_button(self.markup_toolbar, caption, action, tool).pack(side="left", padx=3)
        self._reverse_checkbox(self.markup_toolbar).pack(side="left", padx=(9, 0))

        self.rail_separator = ttk.Separator(workspace, orient="vertical")
        self.rail_separator.grid(row=0, column=1, sticky="ns", padx=14)
        self.sidebar = ttk.Frame(workspace, width=211)
        self.sidebar.grid(row=0, column=2, sticky="nsew")
        self.sidebar.pack_propagate(False)
        ttk.Label(self.sidebar, text="Разметка", style="Section.TLabel").pack(anchor="w", pady=(0, 7))
        controls = (("Нарисовать зону", lambda: self._edit("zone"), "zone"),
                    ("Нарисовать линию", lambda: self._edit("line"), "line"),
                    ("Отменить точку", self._undo, None),
                    ("Сбросить разметку", self._clear_area, None),
                    ("Загрузить разметку", self._load_area, None),
                    ("Разметка на большом кадре", self._focus_markup, None))
        for caption, action, tool in controls:
            self._markup_button(self.sidebar, caption, action, tool).pack(fill="x", pady=(0, 5))
        self._reverse_checkbox(self.sidebar).pack(anchor="w", pady=(3, 0))
        ttk.Separator(self.sidebar).pack(fill="x", pady=10)
        self._legend("#a6c7a9", "Зона — кто внутри")
        self._legend("#e4b27f", "Линия — вход и выход")
        ttk.Label(self.sidebar, text="Проход считается по белой точке у ног.",
                  style="Muted.TLabel", wraplength=190).pack(anchor="w", pady=(1, 0))
        self.output_button = ttk.Button(self.sidebar, text="Папка сохранения", command=self._browse_output)
        self.output_button.pack(anchor="w", pady=(10, 0))

        self.stats_panel = ttk.Frame(video)
        cols = ("second", "present", "enter", "exit")
        self.table = ttk.Treeview(self.stats_panel, columns=cols, show="headings", height=3)
        for col, label in zip(cols, ("Время, с", "В зоне", "Вошло", "Вышло")):
            self.table.heading(col, text=label)
            self.table.column(col, anchor="center", width=100, minwidth=62)
        self.table.pack(fill="x")

        ttk.Separator(outer).grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.main_footer = ttk.Frame(outer)
        self.main_footer.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        self.counters = Counters(self.main_footer)
        self.counters.pack(side="left")
        self.start_button = ttk.Button(self.main_footer, text="Начать подсчёт",
                                       command=self._start, style="Primary.TButton")
        self.start_button.pack(side="right")
        self.stop_button = ttk.Button(self.main_footer, text="Остановить", state="disabled",
                                      command=self.stop)
        self.stop_button.pack(side="right", padx=6)
        self.stats_button = ttk.Button(self.main_footer, text="Статистика", command=self._toggle_stats)
        self.stats_button.pack(side="right")
        self.markup_footer = ttk.Frame(outer)
        ttk.Button(self.markup_footer, text="Назад", command=lambda: self._set_markup_view(False)).pack(side="left")
        ttk.Button(self.markup_footer, text="Далее к подсчёту",
                   command=self._start, style="Primary.TButton").pack(side="right")
        ttk.Label(outer, textvariable=self.status, style="Muted.TLabel", wraplength=765).grid(
            row=6, column=0, sticky="w", pady=(7, 0))
        self._show_frame()

    def _markup_button(self, parent, caption, action, tool):
        button = ttk.Button(parent, text=caption, command=action)
        self.area_buttons.append(button)
        if tool:
            self.tool_buttons[tool].append(button)
        return button

    def _reverse_checkbox(self, parent):
        checkbox = ttk.Checkbutton(parent, text="Развернуть вход",
                                   variable=self.reverse, command=self._redraw_markup)
        self.reverse_buttons.append(checkbox)
        return checkbox

    def _legend(self, color, text):
        row = ttk.Frame(self.sidebar)
        row.pack(fill="x", pady=(0, 5))
        swatch = tk.Canvas(row, width=13, height=11, background=WHITE, highlightthickness=0)
        swatch.create_rectangle(1, 2, 12, 9, outline=color, fill=color)
        swatch.pack(side="left", padx=(0, 6))
        ttk.Label(row, text=text, style="Muted.TLabel").pack(side="left")

    def _toggle_stats(self):
        self.stats_visible = not self.stats_visible
        self._show_stats()

    def _show_stats(self):
        if self.stats_visible and not self.focused:
            self.stats_panel.grid(row=2, column=0, sticky="ew", pady=(7, 0))
        else:
            self.stats_panel.grid_remove()
        self.stats_button.configure(text="Скрыть статистику" if self.stats_visible else "Статистика")

    def _focus_markup(self):
        if not self._restore_preview():
            self.status.set("Сначала покажи кадр выбранного источника.")
            return
        self._set_markup_view(True)
        self.status.set("Нарисуй зону и линию или поправь последнюю точку.")
        self._show_frame()

    def _set_markup_view(self, focused):
        if self.focused == focused:
            return
        self.focused = focused
        ordinary = (self.source_bar, self.rail_separator, self.sidebar, self.main_footer)
        self.heading.set("Настройка подсчёта" if focused else "Подсчёт людей")
        if focused:
            self.results_button.pack_forget()
            self.steps.pack(side="right")
            for widget in ordinary:
                widget.grid_remove()
            self.markup_toolbar.grid(row=1, column=0, pady=(7, 0))
            self.markup_footer.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        else:
            self.steps.pack_forget()
            self.results_button.pack(side="right")
            self.markup_toolbar.grid_remove()
            self.markup_footer.grid_remove()
            for widget in ordinary:
                widget.grid()
        self._show_stats()

    def _open_results(self):
        if self.results_window is not None and self.results_window.winfo_exists():
            self.results_window.lift()
            return
        root = Path(self.output.get()).resolve()
        folder = self.last_run
        if folder is None or folder.parent != root or not completed_run(folder):
            folder = latest_run(root)
        if folder is None:
            self.status.set("В этой папке пока нет завершённых запусков.")
            return
        try:
            self.results_window = ResultsWindow(self.root, folder)
        except (OSError, ValueError, UnicodeError) as exc:
            self.status.set(f"Не удалось открыть результаты. {exc}")


    def _source_kind(self, _event):
        if self.busy:
            return
        kind = SOURCES[self.kind.get()]
        self.source.set("0" if kind == "camera" else "")
        self.browse.configure(state="normal" if kind == "file" else "disabled")
        self.status.set("Введи номер камеры, обычно 0." if kind == "camera" else
                        "Введи адрес rtsp://…" if kind == "rtsp" else
                        "Выбери видеофайл.")

    def _browse_file(self):
        if self.busy:
            return
        picked = filedialog.askopenfilename(parent=self.root,
                                            filetypes=[("Видеофайлы", "*.mp4 *.mkv *.avi *.mov"),
                                                       ("Все файлы", "*.*")])
        if picked:
            self.source.set(picked)
            self._preview()

    def _browse_output(self):
        if not self.busy:
            selected = filedialog.askdirectory(parent=self.root, title="Папка для результатов подсчёта")
            if selected:
                self.output.set(selected)
                self.status.set(f"Результаты будут записаны в {selected}")

    def _get_source(self):
        kind = SOURCES[self.kind.get()]
        source = self.source.get().strip()
        if kind == "file" and not Path(source).is_file():
            raise ValueError("Выбери существующий видеофайл.")
        if kind == "camera":
            if not source.isdecimal():
                raise ValueError("Укажи номер камеры, например 0.")
            return kind, int(source)
        if kind == "rtsp" and not source.lower().startswith(("rtsp://", "rtsps://")):
            raise ValueError("Укажи адрес вида rtsp://…")
        return kind, source

    def _preview(self):
        if self.busy:
            return
        try:
            kind, source = self._get_source()
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.status.set("Открываю источник…")
        self._set_busy(True)
        threading.Thread(target=self._read_preview, args=(kind, source), daemon=True).start()

    def _read_preview(self, kind, source):
        video = None
        try:
            video = VideoInput(kind, source)
            item = video.read(self.stop_flag)
            if item is None and not self.stop_flag.is_set():
                raise OSError("В источнике не удалось прочитать кадр.")
            if item is not None:
                self.messages.put(("preview", (kind, source), item[0]))
        except (OSError, ValueError, cv2.error):
            if not self.stop_flag.is_set():
                self.messages.put(("error", "Не удалось показать кадр. Проверь источник."))
        finally:
            if video is not None:
                video.close()
            self.messages.put(("idle",))

    def _show_frame(self):
        frame = self.frame
        if frame is not None and self.frame_is_preview:
            frame = draw_area(frame.copy(), self.zone, self.line, self.reverse.get())
        self.photo, self.image_rect = show_video(self.canvas, frame, "Открой видео или покажи кадр камеры")


    def _restore_preview(self):
        if self.preview_frame is None:
            return False
        try:
            source = self._get_source()
        except ValueError:
            return False
        if self.preview_source != source:
            return False
        with self.lock:
            self.latest = None
        self.frame = self.preview_frame
        self.frame_is_preview = True
        return True

    def _redraw_markup(self):
        if not self.busy and self._restore_preview():
            self._show_frame()

    def _clear_area(self):
        if self.busy:
            return
        self.zone.clear()
        self.line.clear()
        self.reverse.set(False)
        self.edit = None
        self.markup_tool = None
        self._refresh_tools()
        if self._restore_preview():
            self.status.set("Разметка сброшена. Нарисуй новую зону и линию.")
        else:
            self.frame = None
            self.frame_is_preview = False
            self.status.set("Разметка сброшена. Выбери источник и нажми «Показать кадр».")
        self._show_frame()

    def _edit(self, kind):
        if self.busy:
            return
        if not self._restore_preview():
            self.status.set("Сначала нажми «Показать кадр».")
            return
        self.edit = self.markup_tool = kind
        self._refresh_tools()
        if kind == "zone":
            self.zone.clear()
            self.status.set("На кадре выбери углы зоны по порядку. Минимум три точки.")
        else:
            self.line.clear()
            self.status.set("Поставь две точки поперёк прохода. Стрелка покажет направление входа.")
        self._show_frame()

    def _undo(self):
        if self.busy or self.markup_tool is None or not self._restore_preview():
            return
        points = self.zone if self.markup_tool == "zone" else self.line
        if not points:
            self.status.set("В выбранной разметке пока нет точек.")
            return
        points.pop()
        self.edit = self.markup_tool
        self.status.set("Последняя точка убрана. Щёлкни по кадру, чтобы поставить новую.")
        self._show_frame()

    def _refresh_tools(self):
        for tool, buttons in self.tool_buttons.items():
            style = "ActiveTool.TButton" if tool == self.markup_tool else "TButton"
            for button in buttons:
                button.configure(style=style)


    def _click(self, event):
        if self.busy or not self.edit or self.image_rect is None:
            return
        x, y, w, h = self.image_rect
        point = ((event.x - x) / w, (event.y - y) / h)
        if not all(0 <= value <= 1 for value in point):
            return
        if self.edit == "zone":
            self.zone.append(point)
            if len(self.zone) >= 3:
                self.status.set(f"В зоне {len(self.zone)} углов. Можно добавить ещё или нарисовать линию.")
        else:
            self.line.append(point)
            if len(self.line) == 2:
                self.edit = None
                self.status.set("Линия готова. Направление входа можно развернуть.")
        self._show_frame()

    def _load_area(self):
        if self.busy:
            return
        filename = filedialog.askopenfilename(parent=self.root, title="Загрузить разметку",
                                              filetypes=[("Разметка", "*.json")])
        if not filename:
            return
        try:
            area = CountingArea.load(filename)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.status.set(f"Проверь файл разметки. {exc}")
            return
        self.zone, self.line = list(area.zone), list(area.line)
        self.reverse.set(area.reverse)
        self.edit = None
        self.markup_tool = None
        self._refresh_tools()
        self.status.set("Разметка загружена.")
        self._redraw_markup()

    def _set_busy(self, busy):
        self.busy = busy
        if busy:
            self.stop_flag = threading.Event()
        self.chooser.configure(state="disabled" if busy else "readonly")
        self.source_entry.configure(state="disabled" if busy else "normal")
        self.browse.configure(state="disabled" if busy or SOURCES[self.kind.get()] != "file" else "normal")
        for button in (*self.area_buttons, *self.reverse_buttons, self.results_button, self.output_button):
            button.configure(state="disabled" if busy else "normal")
        self.preview_button.configure(state="disabled" if busy else "normal")
        self.start_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if busy else "disabled")

    def _start(self):
        if self.busy:
            return
        try:
            kind, source = self._get_source()
            area = CountingArea(tuple(self.zone), tuple(self.line), self.reverse.get())
            if self.preview_source != (kind, source):
                raise ValueError("Покажи кадр выбранного источника перед запуском.")
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.edit = None
        self._set_markup_view(False)
        self.counters.set()
        self.table.delete(*self.table.get_children())
        self.status.set("Загружаю модель…")
        self._set_busy(True)
        threading.Thread(target=self._run, args=(kind, source, area, self.output.get()),
                         daemon=True).start()

    def _run(self, kind, source, area, output):
        try:
            folder, summary = run_counting(kind, source, area, output, self.stop_flag, self._update)
            self.messages.put(("done", folder, summary))
        except Exception as exc:
            self.messages.put(("error", f"Не удалось записать результаты. {exc}"))
        finally:
            self.messages.put(("idle",))

    def _update(self, frame, stats, fps, new_stat):
        with self.lock:
            self.latest = frame, stats, fps
        if new_stat:
            self.messages.put(("stat", stats))

    def _poll(self):
        with self.lock:
            latest, self.latest = self.latest, None
        if latest is not None:
            self.frame, (_, present, entered, exited), fps = latest
            self.frame_is_preview = False
            self.counters.set(present, entered, exited)
            if not self.stop_flag.is_set():
                self.status.set(f"Обработка · {fps:.1f} кадров/с")
            self._show_frame()
        while not self.messages.empty():
            event = self.messages.get_nowait()
            kind = event[0]
            if kind == "stat":
                self.table.insert("", 0, values=event[1])
                rows = self.table.get_children()
                if len(rows) > 60:
                    self.table.delete(rows[-1])
            elif kind == "preview":
                self.preview_source, self.preview_frame = event[1:]
                self.frame = self.preview_frame
                self.frame_is_preview = True
                self.edit = None
                self.markup_tool = None
                self._refresh_tools()
                self.status.set("Кадр готов. Нарисуй зону и линию или загрузи разметку.")
                self._show_frame()
            elif kind == "done":
                folder, summary = event[1:]
                self.last_run = folder.resolve()
                if summary.get("error"):
                    self.status.set(f"{summary['error']} Журнал в папке {folder}")
                else:
                    status = "Остановлено" if summary.get("cancelled") else "Готово"
                    self.status.set(f"{status}. Снимки и таблицы доступны через «Открыть результаты».")
            elif kind == "error":
                self.status.set(event[1])
            elif kind == "idle":
                self._set_busy(False)
        if self.closing and not self.busy:
            self.root.destroy()
        else:
            self.root.after(35, self._poll)

    def stop(self):
        self.stop_flag.set()
        self.status.set("Завершаю обработку и сохраняю результаты…")

    def _close(self):
        if self.busy:
            self.closing = True
            self.stop()
        else:
            self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    CountingApp(window)
    window.mainloop()
