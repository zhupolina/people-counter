from __future__ import annotations

import csv
import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from math import ceil, floor, hypot
from pathlib import Path

import cv2
import numpy as np

from person_face import IMAGE_SIZE, MODEL_DIR, PersonFaceDetector
from photo_groups import PhotoGroups

PROJECT = Path(__file__).resolve().parent
OPENVINO_MODEL = PROJECT / "models" / MODEL_DIR
PREVIEW_SIZE = (960, 540)
SESSION_PREFIX = "session_"
PEOPLE_DIR = "people"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CountingArea:
    zone: tuple[tuple[float, float], ...]
    line: tuple[tuple[float, float], tuple[float, float]]
    reverse: bool = False

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(tuple(map(tuple, data["zone"])), tuple(map(tuple, data["line"])),
                   bool(data.get("reverse", False)))

    def save(self, path):
        data = {"zone": self.zone, "line": self.line, "reverse": self.reverse}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def __post_init__(self):
        for point in (*self.zone, *self.line):
            if len(point) != 2 or not all(0 <= value <= 1 for value in point):
                raise ValueError("Координаты должны лежать в пределах кадра.")
        if len(self.zone) < 3 or cv2.contourArea(np.asarray(self.zone, np.float32)) < 0.001:
            raise ValueError("Задай зону минимум тремя точками.")
        if len(self.line) != 2 or hypot(self.line[1][0] - self.line[0][0],
                                       self.line[1][1] - self.line[0][1]) < 0.02:
            raise ValueError("Задай линию двумя разнесёнными точками.")


@dataclass
class TrackState:
    last_seen: float
    path: deque = field(default_factory=lambda: deque(maxlen=18))
    side: int = 0
    side_point: tuple[float, float] | None = None
    pending: tuple[float, float] | None = None
    in_zone: bool = False


@dataclass(frozen=True)
class Crossing:
    track_id: int
    direction: str
    second: float


class PeopleCounter:
    def __init__(self, area: CountingArea):
        self.area = area
        self.contour = np.asarray(area.zone, dtype=np.float32)
        self.tracks: dict[int, TrackState] = {}
        self.entered = 0
        self.exited = 0
        self.present = 0

    def _distance(self, point):
        (ax, ay), (bx, by) = self.area.line
        return ((bx - ax) * (point[1] - ay) - (by - ay) * (point[0] - ax)) / hypot(bx - ax, by - ay)

    def _crossed_segment(self, before, after):
        (ax, ay), (bx, by) = self.area.line
        previous = self._distance(before)
        fraction = previous / (previous - self._distance(after))
        x = before[0] + fraction * (after[0] - before[0])
        y = before[1] + fraction * (after[1] - before[1])
        dx, dy = bx - ax, by - ay
        position = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)
        return 0 <= position <= 1

    def update(self, points, second):
        self.tracks = {key: state for key, state in self.tracks.items()
                       if second - state.last_seen <= 0.8}
        events = []
        for track_id, point in points.items():
            state = self.tracks.setdefault(track_id, TrackState(second))
            state.last_seen = second
            state.path.append(point)
            state.in_zone = cv2.pointPolygonTest(self.contour, point, False) >= 0
            distance = self._distance(point)
            if abs(distance) < 0.012:
                state.pending = None
                continue
            side = 1 if distance > 0 else -1
            if not state.side or side == state.side:
                state.side, state.side_point, state.pending = side, point, None
                continue
            if state.pending is None:
                state.pending = point
                continue
            if self._crossed_segment(state.side_point, state.pending):
                is_entry = (side > 0) != self.area.reverse
                events.append(Crossing(track_id, "in" if is_entry else "out", second))
                self.entered += int(is_entry)
                self.exited += int(not is_entry)
            state.side, state.side_point, state.pending = side, point, None
        self.present = sum(state.in_zone for state in self.tracks.values())
        return events


class VideoInput:
    """Reads files in order and keeps only the latest frame for a live source."""

    def __init__(self, kind, source):
        self.kind = kind
        self.live = kind != "file"
        if kind == "rtsp":
            if not source.lower().startswith(("rtsp://", "rtsps://")):
                raise ValueError("Укажи адрес RTSP, начинающийся с rtsp://.")
            self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
            ])
        elif kind == "camera":
            self.cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = cv2.VideoCapture(int(source))
        else:
            self.cap = cv2.VideoCapture(os.fspath(source), cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            self.cap.release()
            raise OSError("Не удалось открыть источник видео.")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.latest = None
        self.ended = False
        self.reader = None
        if self.live:
            self.reader = threading.Thread(target=self._read_live, daemon=True)
            self.reader.start()

    def _read_live(self):
        try:
            while not self.stopped.is_set():
                ok, frame = self.cap.read()
                if not ok:
                    break
                with self.condition:
                    self.latest = (frame, time.perf_counter())
                    self.condition.notify()
        finally:
            self.cap.release()
            with self.condition:
                self.ended = True
                self.condition.notify_all()

    def read(self, stop):
        if not self.live:
            ok, frame = self.cap.read()
            return (frame, time.perf_counter()) if ok else None
        with self.condition:
            deadline = time.perf_counter() + 5
            while self.latest is None and not self.ended and not stop.is_set():
                if time.perf_counter() > deadline:
                    raise OSError("Источник не передал новый кадр.")
                self.condition.wait(0.1)
            if self.ended and self.latest is None and not stop.is_set():
                raise OSError("Поток прервался. Проверь подключение и запусти снова.")
            frame, self.latest = self.latest, None
            return frame

    def close(self):
        self.stopped.set()
        if self.reader is None:
            self.cap.release()
        else:
            self.reader.join(timeout=0.8)


def _pixel(point, width, height):
    return round(point[0] * (width - 1)), round(point[1] * (height - 1))


def draw_area(frame, zone, line, reverse=False):
    height, width = frame.shape[:2]
    if zone:
        points = np.asarray([_pixel(p, width, height) for p in zone], dtype=np.int32)
        cv2.polylines(frame, [points], len(zone) >= 3, (169, 199, 166), 2)
        for x, y in points:
            cv2.circle(frame, (x, y), 4, (169, 199, 166), -1)
    if line:
        start = _pixel(line[0], width, height)
        cv2.circle(frame, start, 4, (127, 178, 228), -1)
        if len(line) == 2:
            end = _pixel(line[1], width, height)
            cv2.line(frame, start, end, (127, 178, 228), 2)
            cv2.circle(frame, end, 4, (127, 178, 228), -1)
            dx, dy = end[0] - start[0], end[1] - start[1]
            size = hypot(dx, dy)
            if size:
                mid = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2)
                direction = -1 if reverse else 1
                tip = (mid[0] - round(direction * 30 * dy / size),
                       mid[1] + round(direction * 30 * dx / size))
                cv2.arrowedLine(frame, mid, tip, (127, 178, 228), 2, tipLength=0.3)
    return frame


def _draw_tracks(frame, boxes, counter):
    height, width = frame.shape[:2]
    for track_id, (x1, y1, x2, y2) in boxes.items():
        state = counter.tracks[track_id]
        color = (169, 199, 166) if state.in_zone else (217, 200, 158)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"#{track_id}", (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        path = np.asarray([_pixel(p, width, height) for p in state.path], dtype=np.int32)
        if len(path) > 1:
            cv2.polylines(frame, [path], False, color, 2)
        foot = tuple(map(int, path[-1]))
        cv2.circle(frame, foot, 5, (49, 52, 48), -1, cv2.LINE_AA)
        cv2.circle(frame, foot, 3, (245, 247, 245), -1, cv2.LINE_AA)


def _face_tracks(faces, boxes):
    """Return at most one confidently assigned face for each current track."""
    assignments = {}
    scores = {}
    for index, (left, top, right, bottom, confidence) in enumerate(faces):
        center_x, center_y = (left + right) / 2, (top + bottom) / 2
        candidates = []
        for track_id, (x1, y1, x2, y2) in boxes.items():
            width, height = x2 - x1, y2 - y1
            if not (x1 <= center_x <= x2 and y1 <= center_y <= y1 + 0.60 * height):
                continue
            if min(x2, right) - max(x1, left) < 0.7 * (right - left):
                continue
            offset_x = abs(center_x - (x1 + x2) / 2) / width
            offset_y = abs(center_y - (y1 + 0.14 * height)) / height
            candidates.append((offset_x + offset_y, track_id))
        candidates.sort()
        if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.10):
            continue
        distance, track_id = candidates[0]
        score = (distance, -confidence)
        if track_id not in scores or score < scores[track_id]:
            assignments[track_id] = index
            scores[track_id] = score
    return {index: track_id for track_id, index in assignments.items()}


def _save_snapshots(frame, preview_size, faces, boxes, groups, saved, folder, unassigned):
    height, width = frame.shape[:2]
    preview_width, preview_height = preview_size
    scale_x, scale_y = width / preview_width, height / preview_height
    tracks = _face_tracks(faces, boxes)
    for index, (x1, y1, x2, y2, _) in enumerate(faces):
        pad_x, pad_y = (x2 - x1) * 0.12, (y2 - y1) * 0.12
        left = max(0, floor((x1 - pad_x) * scale_x))
        top = max(0, floor((y1 - pad_y) * scale_y))
        right = min(width, ceil((x2 + pad_x) * scale_x))
        bottom = min(height, ceil((y2 + pad_y) * scale_y))
        if right <= left or bottom <= top:
            continue
        ok, encoded = cv2.imencode(".jpg", frame[top:bottom, left:right],
                                   [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            continue
        track_id = tracks.get(index)
        if track_id is None:
            target = folder / "unassigned"
            count = unassigned
        else:
            group = groups.folder_for(track_id)
            target = folder / f"person_{group}"
            count = saved.get(group, 0)
        if count == 0:
            target.mkdir(parents=True, exist_ok=True)
        (target / f"{count + 1:06d}.jpg").write_bytes(encoded.tobytes())
        if track_id is None:
            unassigned += 1
        else:
            saved[group] = count + 1
    return unassigned


def _session_folder(output_dir):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    folder = root / f"{SESSION_PREFIX}{stamp}"
    folder.mkdir()
    return folder


def _load_model():
    model_file = OPENVINO_MODEL / "det.xml"
    if not model_file.is_file() or not model_file.with_suffix(".bin").is_file():
        raise FileNotFoundError("Отсутствует модель YOLO11n-Person-Face. Выполни py -3.11 prepare.py.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT / ".yolo"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    return PersonFaceDetector(model_file), MODEL_DIR



def run_counting(kind, source, area, output_dir, stop=None, update=None, limit=None):
    """Run a single session and return its folder and summary."""
    stop = stop if stop is not None else threading.Event()
    folder = _session_folder(output_dir)
    area.save(folder / "area.json")
    counter = PeopleCounter(area)
    handler = logging.FileHandler(folder / "errors.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    frames = 0
    fps = 0.0
    saved = {}
    unassigned = 0
    photo_groups = PhotoGroups()
    timed_start = None
    read_age_sum = 0.0
    last_stat = -1
    video = None
    model_name = ""
    error = ""
    try:
        model, model_name = _load_model()
        if stop.is_set():
            return folder, {"frames": 0, "cancelled": True}
        video = VideoInput(kind, source)
        started = time.perf_counter()
        with (folder / "events.csv").open("w", encoding="utf-8-sig", newline="") as event_file, \
             (folder / "statistics.csv").open("w", encoding="utf-8-sig", newline="") as stat_file:
            event_csv = csv.writer(event_file)
            stat_csv = csv.writer(stat_file)
            event_csv.writerow(("time_s", "track", "direction"))
            stat_csv.writerow(("time_s", "present", "entered", "exited"))
            while not stop.is_set() and (limit is None or frames < limit):
                item = video.read(stop)
                if item is None:
                    break
                source_frame, captured = item
                frame = source_frame
                second = max(0.0, captured - started) if video.live else frames / video.fps
                height, width = frame.shape[:2]
                scale = min(1, PREVIEW_SIZE[0] / width, PREVIEW_SIZE[1] / height)
                if scale != 1:
                    frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
                    height, width = frame.shape[:2]
                boxes, faces = model.process(frame)
                points = {track_id: (min(1., (x1 + x2) / (2 * width)), min(1., y2 / height))
                          for track_id, (x1, y1, x2, y2) in boxes.items()}
                for event in counter.update(points, second):
                    event_csv.writerow((f"{event.second:.3f}", f"person_{event.track_id}",
                                        event.direction))
                    event_file.flush()
                photo_groups.observe(frame, boxes, second)
                unassigned = _save_snapshots(source_frame, (width, height), faces, boxes,
                                             photo_groups, saved, folder / PEOPLE_DIR, unassigned)
                draw_area(frame, area.zone, area.line, area.reverse)
                _draw_tracks(frame, boxes, counter)
                for left, top, right, bottom, _ in faces:
                    cv2.rectangle(frame, (round(left), round(top)), (round(right), round(bottom)),
                                  (228, 178, 127), 1)
                frames += 1
                now = time.perf_counter()
                if frames <= 3:
                    timed_start = now
                measured = max(0, frames - 3)
                fps = measured / max(0.001, now - timed_start)
                if video.live and measured:
                    read_age_sum += max(0, now - captured)
                stats = (round(max(0, second), 2), counter.present, counter.entered, counter.exited)
                new_stat = int(second) > last_stat
                if new_stat:
                    stat_csv.writerow(stats)
                    stat_file.flush()
                    last_stat = int(second)
                if update is not None:
                    update(frame, stats, fps, new_stat)
    except Exception as exc:
        error = str(exc).replace(str(source), "<источник>") if kind == "rtsp" else str(exc)
        LOGGER.error("%s: %s", type(exc).__name__, error)
    finally:
        if video is not None:
            video.close()
        if photo_groups.folders:
            with (folder / "photo_tracks.csv").open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("track", "photo_folder"))
                writer.writerows((f"person_{key}", f"person_{group}")
                                 for key, group in photo_groups.folders.items()
                                 if group in saved)
        summary = {
            "source_type": kind,
            "source_file": str(Path(source).resolve()) if kind == "file" else None,
            "model": model_name,
            "model_input_size": IMAGE_SIZE,
            "frames": frames,
            "present": counter.present,
            "entered": counter.entered,
            "photo_folders": len(saved),
            "photo_kind": "face",
            "photos_saved": sum(saved.values()) + unassigned,
            "unassigned_face_photos": unassigned,
            "joined_photo_tracks": sum(key != group for key, group in photo_groups.folders.items()
                                       if group in saved),
            "exited": counter.exited,
            "fps_after_3_frames": round(fps, 2) if frames else None,
            "capture_to_overlay_ms": round(1000 * read_age_sum / (frames - 3), 1)
            if kind != "file" and frames > 3 else None,
            "cancelled": stop.is_set(),
            "error": error,
        }
        (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        LOGGER.removeHandler(handler)
        handler.close()
    return folder, summary
