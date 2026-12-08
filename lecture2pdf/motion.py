"""Find transient samples between locally stable frames."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MotionEdge:
    frame: int
    time: float
    area: float


class MotionTracker:
    def __init__(self, settings):
        self.settings = settings
        self.targets = {}
        self.hard_targets = {}
        self.run = []
        self.settled = []
        self.quiet = []
        self.recover = settings.get("recover_stable_content", False)

    def active_area(self, left, right):
        delta = cv2.absdiff(left, right)
        mask = cv2.compare(delta, self.settings["motion_pixel_delta"], cv2.CMP_GE)
        count = cv2.countNonZero(mask)
        tile = self.settings["motion_tile_size"]
        minimum = self.settings["motion_tile_pixels"]
        if count < 3 * minimum:
            return 0.0
        # Padding keeps tiles at the right and bottom edges in the decision.
        h, w = mask.shape
        padded = cv2.copyMakeBorder(mask, 0, -h % tile, 0, -w % tile, cv2.BORDER_CONSTANT)
        tiles = padded.reshape(padded.shape[0] // tile, tile, padded.shape[1] // tile, tile)
        if tiles.sum(axis=(1, 3)).max() < minimum * 255:
            return 0.0
        return count / mask.size

    def finish(self, settled):
        if self.run and settled.time - self.run[0].time <= self.settings["motion_max_span"]:
            hard_cut = self.settings["motion_hard_cut_area"]
            for left, right in zip(self.run, self.run[1:]):
                # Two large cuts might delimit a genuine one-sample slide.
                if min(left.area, right.area) < hard_cut:
                    self.targets[right.frame] = settled
                else:
                    self.hard_targets[right.frame] = settled
        self.run.clear()

    def observe(self, samples):
        previous = previous_gray = None
        max_gap = 1.75 / self.settings["sample_hz"]
        for sample in samples:
            gray = cv2.cvtColor(sample.pixels, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                if not 0 < sample.time - previous.time <= max_gap:
                    self.run.clear()
                    self.quiet.clear()
                else:
                    area = self.active_area(previous_gray, gray)
                    if area:
                        self.quiet.clear()
                        self.run.append(MotionEdge(previous.frame, previous.time, area))
                    else:
                        if self.recover:
                            if self.run:
                                self.quiet = [previous]
                            if self.quiet:
                                self.quiet.append(sample)
                                if sample.time - self.quiet[0].time >= self.settings.get("content_dwell", .8):
                                    # Use an interior frame after two quiet edges, not the last moving frame.
                                    self.settled.append(self.quiet[len(self.quiet)//2])
                                    self.quiet.clear()
                        self.finish(previous)
            previous, previous_gray = sample, gray
            yield sample


def verify_source_motion(video, targets, settings, hard_frames=()):
    """Keep short plateaus that the sampling grid did not capture twice."""
    tracker = MotionTracker(settings)
    radius = max(1, round(settings["motion_source_window"] * video.fps))
    windows = {frame: range(max(0, frame-radius), min(video.count, frame+radius+1)) for frame in targets}
    indices = sorted({index for window in windows.values() for index in window})
    # Only thumbnails for suspect neighborhoods are retained, never the full recording.
    samples = {}
    for index, timestamp, picture in video.read_many(indices):
        gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        width = 480
        height = max(8, round(width * gray.shape[0] / gray.shape[1]))
        samples[index] = timestamp, cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)

    verified = {}
    for frame, window in windows.items():
        timestamp, center = samples[frame]
        left = right = timestamp
        for indices_, is_left in ((range(frame-1, window.start-1, -1), True),
                                  (range(frame+1, window.stop), False)):
            for index in indices_:
                time, image = samples[index]
                if tracker.active_area(center, image):
                    break
                if is_left:
                    left = time
                else:
                    right = time
        if right - left + .001 >= settings["motion_source_dwell"]:
            continue
        if frame in hard_frames:
            # A sharp cut into and out of a real brief page produces two
            # moving edges. Require continuing motion across both sides.
            moving = [index for index in range(window.start+1, window.stop)
                      if tracker.active_area(samples[index-1][1], samples[index][1])]
            if len(moving) < 3 or not moving[0] <= frame < moving[-1]:
                continue
        verified[frame] = targets[frame]
    return verified
