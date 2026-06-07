"""
Person Tracker for DualGuard

Implements a lightweight, zero-dependency Intersection-over-Union (IoU) tracker.
Assigns persistent `track_id`s to the `Detection` objects from `person_detector.py`
so that temporal sequences (like Gait silhouettes) can be accumulated.
"""

import logging
from typing import List, Dict
import numpy as np
from scipy.optimize import linear_sum_assignment

from modules.person_detector import Detection

logger = logging.getLogger(__name__)

def compute_iou(boxA: List[int], boxB: List[int]) -> float:
    # box = [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


class Track:
    def __init__(self, track_id: int, bbox: List[int]):
        self.track_id = track_id
        self.bbox = bbox
        self.time_since_update = 0
        self.hits = 1

    def update(self, bbox: List[int]):
        self.bbox = bbox
        self.time_since_update = 0
        self.hits += 1


class SortTracker:
    def __init__(self, max_age: int = 5, min_hits: int = 2, iou_threshold: float = 0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.tracks: List[Track] = []
        self.next_id = 1

    def update(self, detections: List[Detection]) -> List[Detection]:
        """
        Takes current frame detections, matches them to existing tracks via IoU,
        updates tracks, and assigns `track_id` to the Detection objects.
        """
        # If no tracks exist, just spawn new ones
        if not self.tracks:
            for det in detections:
                new_track = Track(self.next_id, det.bbox)
                self.tracks.append(new_track)
                det.track_id = self.next_id
                self.next_id += 1
            return detections

        if not detections:
            # Increment age of all tracks
            for trk in self.tracks:
                trk.time_since_update += 1
            self._prune_tracks()
            return detections

        # Compute IoU matrix
        iou_matrix = np.zeros((len(detections), len(self.tracks)), dtype=np.float32)
        for d, det in enumerate(detections):
            for t, trk in enumerate(self.tracks):
                iou_matrix[d, t] = compute_iou(det.bbox, trk.bbox)

        # Hungarian assignment (we want to maximize IoU, so minimize negative IoU)
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        unmatched_detections = set(range(len(detections)))
        unmatched_tracks = set(range(len(self.tracks)))
        
        matches = []

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] >= self.iou_threshold:
                matches.append((r, c))
                unmatched_detections.remove(r)
                unmatched_tracks.remove(c)
            else:
                pass # rejected by threshold

        # Update matched tracks
        for d_idx, t_idx in matches:
            self.tracks[t_idx].update(detections[d_idx].bbox)
            detections[d_idx].track_id = self.tracks[t_idx].track_id

        # Spawn new tracks for unmatched detections
        for d_idx in unmatched_detections:
            det = detections[d_idx]
            new_track = Track(self.next_id, det.bbox)
            self.tracks.append(new_track)
            det.track_id = self.next_id
            self.next_id += 1

        # Increment age for unmatched tracks
        for t_idx in unmatched_tracks:
            self.tracks[t_idx].time_since_update += 1

        self._prune_tracks()

        # Only return detections that are matched to tracks with >= min_hits?
        # For our purposes, we'll return all, but downstream can ignore un-established tracks if they want.
        # However, to be strict like SORT, we could set track_id=None if hits < min_hits.
        for det in detections:
            # Find the track
            trk = next((t for t in self.tracks if t.track_id == det.track_id), None)
            if trk and trk.hits < self.min_hits:
                det.track_id = None  # Track not yet established

        return detections

    def _prune_tracks(self):
        """Remove dead tracks."""
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
