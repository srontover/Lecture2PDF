import unittest

import cv2
import numpy as np

from lecture2pdf.detect import describe, recover_stable_content
from lecture2pdf.motion import MotionTracker, verify_source_motion
from lecture2pdf.video import Sample


class MotionTest(unittest.TestCase):
    def track(self, frames):
        tracker = MotionTracker({"sample_hz": 2, "motion_pixel_delta": 10, "motion_tile_size": 24,
                                 "motion_tile_pixels": 16, "motion_max_span": 6,
                                 "motion_hard_cut_area": .075})
        list(tracker.observe(Sample(i, i/2, frame) for i, frame in enumerate(frames)))
        return {key: target.frame for key, target in tracker.targets.items()}

    def test_local_fade_waits_for_quiet_frame_but_keeps_dwell(self):
        stable = np.full((100, 160, 3), 240, np.uint8)
        fade, visible = stable.copy(), stable.copy()
        fade[25:33, 25:49] = 205
        visible[25:33, 25:49] = 90
        pointer = visible.copy()
        pointer[60:64, 60:64] = 0
        self.assertEqual(self.track([stable, stable, fade, visible, pointer]), {2: 3})

    def test_brief_independent_page_between_two_hard_cuts_is_preserved(self):
        first = np.full((100, 160, 3), 240, np.uint8)
        short, last = first.copy(), first.copy()
        short[:, :80] = 90
        last[:, 80:] = 90
        self.assertEqual(self.track([first, first, short, last, last]), {})

    def test_source_frames_keep_short_plateau_and_reject_continuing_wipe(self):
        class Source:
            fps = 25
            count = 30

            def __init__(self, moving):
                self.moving = moving

            def read_many(self, indices):
                for i in indices:
                    image = np.full((360, 480, 3), 240, np.uint8)
                    if self.moving:
                        image[:, :i*12] = 40
                    elif 9 <= i <= 15:
                        image[:, :220] = 40
                    elif i > 15:
                        image[:, 220:] = 40
                    yield i, i / self.fps, image

        settings = {"motion_pixel_delta": 10, "motion_tile_size": 24, "motion_tile_pixels": 16,
                    "motion_source_window": .24, "motion_source_dwell": .24}
        targets = {12: "settled"}
        self.assertEqual(verify_source_motion(Source(False), targets, settings, {12}), {})
        self.assertEqual(verify_source_motion(Source(True), targets, settings, {12}), targets)

    def test_recover_local_formula_after_motion_settles(self):
        first = np.full((120, 240, 3), 240, np.uint8)
        fade, full = first.copy(), first.copy()
        cv2.putText(fade, "A = B + C", (25, 62), cv2.FONT_HERSHEY_SIMPLEX, .65, (190,)*3, 2)
        cv2.putText(full, "A = B + C", (25, 62), cv2.FONT_HERSHEY_SIMPLEX, .65, (40,)*3, 2)
        pointer = full.copy()
        pointer[100:105, 90:95] = 0
        frames = [first, first, fade, full, pointer, full]
        samples = [Sample(i, i/2, frame) for i, frame in enumerate(frames)]
        cfg = {"sample_hz": 2, "motion_pixel_delta": 10, "motion_tile_size": 24,
               "motion_tile_pixels": 16, "motion_max_span": 6, "motion_hard_cut_area": .075,
               "recover_stable_content": True}
        tracker = MotionTracker(cfg)
        list(tracker.observe(samples))
        self.assertEqual([sample.frame for sample in tracker.settled], [4])
        pages, _, review = recover_stable_content([describe(samples[0])], [], [], tracker.settled, cfg)
        self.assertEqual([page.sample.frame for page in pages], [0, 4])
        self.assertEqual(review[-1]["reason"], "stable_local_content")

    def test_recovery_does_not_promote_a_moving_cursor(self):
        first = np.full((120, 240, 3), 240, np.uint8)
        old, moved = first.copy(), first.copy()
        old[10:17, 20:26] = 0
        moved[25:32, 90:96] = 0
        pages, _, review = recover_stable_content([describe(Sample(0, 0, old))], [], [],
                                                  [Sample(4, 2, moved)], {})
        self.assertEqual(len(pages), 1)
        self.assertEqual(review, [])

    def test_recovery_skips_disappearing_overlay(self):
        clean = np.full((120, 240, 3), 240, np.uint8)
        overlay = clean.copy()
        overlay[100:116, 10:130] = 100
        pages, _, _ = recover_stable_content([describe(Sample(0, 0, overlay))], [], [],
                                            [Sample(4, 2, clean)], {})
        self.assertEqual(len(pages), 1)

    def test_recovery_skips_changes_concentrated_in_one_outer_strip(self):
        clean = np.full((120, 240, 3), 240, np.uint8)
        overlay = clean.copy()
        overlay[-10:-2, 0:78] = 100
        overlay[45:49, 210:214] = 0
        pages, _, _ = recover_stable_content([describe(Sample(0, 0, clean))], [], [],
                                            [Sample(4, 2, overlay)], {})
        self.assertEqual(len(pages), 1)
