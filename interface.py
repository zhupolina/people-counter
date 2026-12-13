import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk


WHITE = "#ffffff"
PAPER = "#f6f7f4"
INK = "#28312e"
MUTED = "#626d67"
RULE = "#e1e6e0"
SAGE = "#dfece3"
LAVENDER = "#edeaf3"
BODY = ("Segoe UI", 10)
SMALL = ("Segoe UI", 9)
SECTION = ("Segoe UI", 10, "bold")
TITLE = ("Segoe UI", 15, "bold")


def install_theme(root):
    root.configure(background=WHITE)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=WHITE, foreground=INK, font=BODY, bordercolor=RULE,
                    lightcolor=RULE, darkcolor=RULE, focuscolor="#87a794")
    style.configure("TFrame", background=WHITE)
    style.configure("TLabel", background=WHITE)
    style.configure("Title.TLabel", font=TITLE)
    style.configure("Section.TLabel", font=SECTION)
    style.configure("Muted.TLabel", font=SMALL, foreground=MUTED)
    style.configure("Metric.TLabel", font=("Segoe UI", 11, "bold"))
    style.configure("TButton", background=WHITE, padding=(10, 5), borderwidth=1,
                    relief="solid", focusthickness=1)
    style.map("TButton", background=[("active", "#f1f4f0")],
              foreground=[("disabled", "#909b93")])
    style.configure("Primary.TButton", background=SAGE, bordercolor="#ccded2")
    style.map("Primary.TButton", background=[("disabled", PAPER), ("active", "#d5e7da")])
    style.configure("ActiveTool.TButton", background=LAVENDER, bordercolor="#dfdaea")
    style.map("ActiveTool.TButton", background=[("disabled", PAPER), ("active", "#e5e0ef")])
    style.configure("TEntry", fieldbackground=PAPER, padding=(6, 5))
    style.configure("TCombobox", fieldbackground=WHITE, padding=(6, 5),
                    arrowcolor=MUTED)
    style.map("TCombobox", fieldbackground=[("readonly", WHITE), ("disabled", PAPER)])
    style.configure("TCheckbutton", background=WHITE, indicatorbackground=WHITE)
    style.map("TCheckbutton", background=[("active", PAPER)],
              indicatorbackground=[("selected", SAGE)], foreground=[("disabled", "#909b93")])
    style.configure("TSeparator", background=RULE)
    style.configure("Treeview", fieldbackground=WHITE, background=WHITE, rowheight=25)
    style.configure("Treeview.Heading", font=SECTION, background=PAPER, relief="flat",
                    padding=(6, 4))
    style.map("Treeview", background=[("selected", SAGE)], foreground=[("selected", INK)])
    style.map("Treeview.Heading", background=[("active", "#edf2ed")])
    style.configure("TNotebook", background=WHITE, bordercolor=RULE)
    style.configure("TNotebook.Tab", background=PAPER, padding=(8, 4), bordercolor=RULE)
    style.map("TNotebook.Tab", background=[("selected", SAGE)])
    return style


class Counters(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.values = [tk.StringVar(self, "0") for _ in range(3)]
        for index, (title, value) in enumerate(zip(("В зоне", "Вошло", "Вышло"), self.values)):
            if index:
                ttk.Separator(self, orient="vertical").pack(side="left", fill="y", padx=11, pady=3)
            ttk.Label(self, text=title, style="Muted.TLabel").pack(side="left", padx=(0, 5))
            ttk.Label(self, textvariable=value, style="Metric.TLabel").pack(side="left")

    def set(self, present=0, entered=0, exited=0):
        for value, number in zip(self.values, (present, entered, exited)):
            value.set(str(number))


def video_canvas(parent):
    return tk.Canvas(parent, background=PAPER, highlightbackground=RULE, highlightthickness=1)


def show_video(canvas, frame, placeholder):
    canvas.delete("all")
    width, height = canvas.winfo_width(), canvas.winfo_height()
    if frame is None:
        canvas.create_text(width // 2, height // 2, text=placeholder, fill=MUTED, font=BODY)
        return None, None
    frame_height, frame_width = frame.shape[:2]
    scale = min(max(1, width) / frame_width, max(1, height) / frame_height)
    new_width, new_height = max(1, int(frame_width * scale)), max(1, int(frame_height * scale))
    resized = cv2.resize(frame, (new_width, new_height))
    photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)),
                               master=canvas)
    x, y = (width - new_width) // 2, (height - new_height) // 2
    canvas.create_image(x, y, image=photo, anchor="nw")
    return photo, (x, y, new_width, new_height)
