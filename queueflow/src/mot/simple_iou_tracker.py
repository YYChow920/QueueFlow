from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    frame: int
    x: float
    y: float
    w: float
    h: float
    conf: float


@dataclass
class TrackedBox:
    frame: int
    track_id: int
    x: float
    y: float
    w: float
    h: float
    conf: float


@dataclass
class TrackState:
    track_id: int
    last_frame: int
    x: float
    y: float
    w: float
    h: float
    age_since_update: int = 0


def _iou(ax: float, ay: float, aw: float, ah: float, bx: float, by: float, bw: float, bh: float) -> float:
    ax2 = ax + aw
    ay2 = ay + ah
    bx2 = bx + bw
    by2 = by + bh

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0

    inter = iw * ih
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


class SimpleIoUTracker:
    """A deterministic greedy IoU tracker.

    Designed for MOT17 det.txt where ids are -1.
    No appearance features, no images.
    """

    def __init__(self, *, min_iou: float = 0.3, max_age: int = 30):
        if max_age < 0:
            raise ValueError("max_age must be >= 0")
        self.min_iou = float(min_iou)
        self.max_age = int(max_age)
        self._next_id = 1
        self._tracks: dict[int, TrackState] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = {}

    def update(self, *, frame: int, detections: list[Detection]) -> list[TrackedBox]:
        # Age tracks (frames without update)
        for tid, st in list(self._tracks.items()):
            if st.last_frame < frame:
                st.age_since_update += 1
                if st.age_since_update > self.max_age:
                    del self._tracks[tid]

        # Candidate tracks are those still alive.
        track_ids = sorted(self._tracks.keys())

        # Build all pairs with IoU
        pairs: list[tuple[float, int, int]] = []  # (iou, track_id, det_index)
        for tid in track_ids:
            st = self._tracks[tid]
            for j, det in enumerate(detections):
                iou = _iou(st.x, st.y, st.w, st.h, det.x, det.y, det.w, det.h)
                if iou >= self.min_iou:
                    pairs.append((iou, tid, j))

        # Greedy match in descending IoU; tie-break deterministically
        pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        assignments: list[tuple[int, int]] = []  # (track_id, det_index)

        for iou, tid, j in pairs:
            if tid in matched_tracks or j in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(j)
            assignments.append((tid, j))

        # Update matched tracks
        for tid, j in assignments:
            det = detections[j]
            st = self._tracks[tid]
            st.x, st.y, st.w, st.h = det.x, det.y, det.w, det.h
            st.last_frame = frame
            st.age_since_update = 0

        # Create new tracks for unmatched detections
        for j, det in enumerate(detections):
            if j in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = TrackState(
                track_id=tid,
                last_frame=frame,
                x=det.x,
                y=det.y,
                w=det.w,
                h=det.h,
                age_since_update=0,
            )
            assignments.append((tid, j))

        # Output tracked boxes for current frame (only those with a detection this frame)
        out: list[TrackedBox] = []
        for tid, j in sorted(assignments, key=lambda t: t[0]):
            det = detections[j]
            out.append(
                TrackedBox(
                    frame=frame,
                    track_id=tid,
                    x=det.x,
                    y=det.y,
                    w=det.w,
                    h=det.h,
                    conf=det.conf,
                )
            )
        return out
