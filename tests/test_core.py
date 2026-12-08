import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image

from lecture2pdf.detect import detect
from lecture2pdf.export import image_pdf
from lecture2pdf.video import Sample, Video


class CoreTest(unittest.TestCase):
    def setUp(self):
        self.white = np.full((100, 160, 3), 230, np.uint8)
        self.slide = self.white.copy()
        self.slide[30:70, 30:130] = 10
        self.settings = {"pixel_delta": 23, "change_ssim": 0.94, "change_area": 0.007,
                         "local_ssim": 0.982, "local_area": 0.005, "stable_ssim": 0.94,
                         "stable_samples": 2, "duplicate_ssim": 0.975, "duplicate_area": 0.006,
                         "duplicate_hash": 8, "candidate_ssim": 0.85}

    def samples(self, *pictures):
        return [Sample(i, float(i), picture) for i, picture in enumerate(pictures)]

    def test_b_suppresses_repeat_and_keeps_playback_time(self):
        samples = self.samples(self.white, self.slide, self.slide, self.white, self.white)
        a, _, _ = detect(samples, "A", self.settings)
        b, duplicates, _ = detect(samples, "B", self.settings)
        self.assertEqual([page.start for page in a], [0, 1, 3])
        self.assertEqual([page.start for page in b], [0, 1])
        self.assertEqual(duplicates[0]["same_as_output"], 1)

    def test_pdf_contains_lossless_rgb_image(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            png = path / "page.png"
            Image.fromarray(self.slide).save(png)
            pdf = path / "slides.pdf"
            image_pdf([png], pdf)
            self.assertIn(b"/FlateDecode", pdf.read_bytes())
            self.assertIn(b"/Count 1", pdf.read_bytes())

    def test_brief_slide_is_preserved_and_flagged(self):
        third = self.white.copy()
        third[5:25, 5:145] = 30
        third[45:85, 40:120] = 100
        settings = {**self.settings, "keep_brief": True, "brief_ssim": 0.91, "brief_area": 0.01}
        samples = self.samples(self.white, self.white, self.slide, third, third)
        pages, _, review = detect(samples, "B", settings)
        self.assertEqual([page.start for page in pages], [0, 2, 3])
        self.assertEqual(review[0]["reason"], "brief_visual_change")

    def test_decoding_multiple_frames_sequentially_preserves_variable_timestamps(self):
        video = Video.__new__(Video)
        video.capture = Mock()
        video.crop = (0, 0, 160, 100)
        video.capture.set.return_value = True
        video.capture.grab.return_value = True
        video.capture.read.side_effect = [(True, self.white), (True, self.slide)]
        video.capture.get.side_effect = [38.0, 211.0]
        frames = list(video.read_many([1, 4]))
        self.assertEqual([(index, timestamp) for index, timestamp, _ in frames], [(1, 0.038), (4, 0.211)])
        video.capture.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 0)
        self.assertEqual(video.capture.grab.call_count, 3)


if __name__ == "__main__":
    unittest.main()

