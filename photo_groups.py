from dataclasses import dataclass
from math import hypot

import cv2


Box = tuple[int, int, int, int]
GAP_SECONDS = 1.2
LOOK_REFRESH_SECONDS = 0.25


def _look(frame, box: Box):
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    if min(x1, y1, width - x2, height - y2) < 5 or y2 - y1 < 36 or x2 - x1 < 16:
        return None
    body = cv2.resize(frame[y1:y2, x1:x2], (24, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0][hsv[:, :, 1] < 45] = 0
    bands = []
    for start, end in ((11, 25), (25, 41)):
        # Compare the middle of the torso and legs, away from the outline and face.
        region = hsv[start:end, 5:19]
        hist = cv2.calcHist([region], [0, 1, 2], None, [10, 4, 6], [0, 180, 0, 256, 0, 256])
        bands.append(cv2.normalize(hist, None, alpha=1, norm_type=cv2.NORM_L1))
    return tuple(bands)


@dataclass
class Observation:
    first_seen: float
    last_seen: float
    box: Box
    look: tuple | None = None
    look_at: float = -1.0


class PhotoGroups:
    """Connect short breaks in tracks for photo storage only."""

    def __init__(self):
        self.recent: dict[int, Observation] = {}
        self.folders: dict[int, int] = {}
        self._occupied: set[int] = set()

    def observe(self, frame, boxes, second):
        self.recent = {key: item for key, item in self.recent.items()
                       if second - item.last_seen <= GAP_SECONDS}
        self._occupied = {self.folders[key] for key in boxes if key in self.folders}

        for key, box in boxes.items():
            item = self.recent.setdefault(key, Observation(second, second, box))
            item.last_seen = second
            item.box = box
            if second - item.look_at >= LOOK_REFRESH_SECONDS:
                look = _look(frame, box)
                if look is not None:
                    item.look, item.look_at = look, second

    def _score(self, current, previous):
        if current.look is None or previous.look is None:
            return None
        gap = current.first_seen - previous.last_seen
        if not 0 < gap <= GAP_SECONDS or previous.last_seen - previous.look_at > 0.5:
            return None
        x1, y1, x2, y2 = current.box
        px1, py1, px2, py2 = previous.box
        h, ph = y2 - y1, py2 - py1
        if min(h, ph) < 0.65 * max(h, ph):
            return None
        distance = hypot((x1 + x2 - px1 - px2) / 2, (y1 + 3 * y2 - py1 - 3 * py2) / 4)
        reach = max(14, 0.53 * max(h, ph)) + 12 * gap
        if distance > reach:
            return None

        distances = [cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)
                     for a, b in zip(current.look, previous.look)]
        color = sum(distances) / len(distances)
        if color > 0.39 or max(distances) > 0.52:
            return None
        return color + 0.20 * distance / reach

    def folder_for(self, key):
        if key in self.folders:
            return self.folders[key]
        current = self.recent[key]
        matches = {}
        for previous_key, previous in self.recent.items():
            folder = self.folders.get(previous_key)
            if folder is None or folder in self._occupied:
                continue
            score = self._score(current, previous)
            if score is not None:
                matches[folder] = min(score, matches.get(folder, score))
        ranked = sorted(matches, key=matches.get)
        group = key
        if ranked and (len(ranked) == 1 or matches[ranked[1]] - matches[ranked[0]] >= 0.07):
            group = ranked[0]
        self.folders[key] = group
        self._occupied.add(group)
        return group
