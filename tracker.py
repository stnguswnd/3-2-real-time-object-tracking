from collections import deque
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Track:
    bbox: tuple
    center: tuple
    missed: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=60))


class Tracker:
    def __init__(self, distance=60, max_missed=15):
        if distance < 0 or max_missed < 0:
            raise ValueError('negative tracker limit')
        self.distance, self.max_missed = distance, max_missed
        self.active, self.next_id, self.frame = {}, 1, -1

    def update(self, detections, frame_id):
        if frame_id <= self.frame:
            raise ValueError('frames must increase')
        # Gaps count as unobserved frames, even when the caller skips updates.
        gap = frame_id - self.frame - 1
        if gap:
            for key, track in list(self.active.items()):
                track.missed += gap
                if track.missed > self.max_missed:
                    del self.active[key]
        self.frame = frame_id
        ids = sorted(self.active)
        a = np.asarray([self.active[i].center for i in ids], float).reshape(-1, 2)
        b = np.asarray([d[1] for d in detections], float).reshape(-1, 2)
        distances = np.linalg.norm(a[:, None] - b[None], axis=2)
        pairs = sorted((distances[i, j], ids[i], int(j))
                       for i, j in zip(*np.where(distances <= self.distance)))
        used, seen = set(), {}
        for _, key, j in pairs:
            if key not in seen and j not in used:
                seen[key] = j
                used.add(j)
        for key in ids:
            if key not in seen:
                self.active[key].missed += 1
                if self.active[key].missed > self.max_missed:
                    del self.active[key]
        for j, det in enumerate(detections):
            if j not in used:
                self.active[self.next_id] = Track(*det)
                seen[self.next_id] = j
                self.next_id += 1
        for key, j in seen.items():
            tr = self.active[key]
            tr.bbox, tr.center = detections[j]
            tr.missed = 0
            tr.history.append((frame_id, tr.center))
        return {key: self.active[key] for key in seen}
