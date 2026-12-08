import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from lecture2pdf.detect import page_changed, changes, almost_black
from lecture2pdf.video import Video


def recording(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        raise RuntimeError("MJPG writer unavailable")
    try:
        for n in range(18):
            writer.write(np.full((48, 64, 3), 45 if n < 9 else 210, np.uint8))
    finally:
        writer.release()


class PerformanceTests(unittest.TestCase):
    def test_area_short_circuit_matches_reference_at_thresholds(self):
        left = np.full((100, 100), 40, np.uint8)
        settings = {"pixel_delta": 23, "change_area": .007, "local_area": .005,
                    "change_ssim": .94, "local_ssim": .982}
        for count in (0, 1, 49, 50, 51, 69, 70, 71, 9999):
            right = left.copy()
            right.flat[:count] = 210
            score, area = changes(left, right, 23)
            for baseline in ("A", "B", "C"):
                expect = (area >= .007 and score < .94
                          or baseline != "A" and area >= .005 and score < .982)
                self.assertEqual(page_changed(left, right, settings, baseline), expect)
        for count in (94, 95, 96, 100):
            image = left[:8, :25].copy()
            image.flat[:2*count] = 14
            self.assertEqual(almost_black(image), np.percentile(image, 95) < 15)

    def test_cache_resume_is_lossless_and_avoids_decoding_on_hot_run(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.avi"
            recording(source)
            with Video(source, None, 5, 0, None, root / "cache") as video:
                complete = list(video.samples())
                entries = sorted(video.cache.glob("*.npz"))
                missing = entries[2]
                np.savez_compressed(entries[0], time=complete[0].time, pixels=complete[0].pixels)
                first_mtime = entries[0].stat().st_mtime_ns
                missing.unlink()
            with Video(source, None, 5, 0, None, root / "cache") as video:
                resumed = list(video.samples())
                self.assertEqual(entries[0].stat().st_mtime_ns, first_mtime)
                self.assertEqual(len(resumed), len(complete))
                for expected, actual in zip(complete, resumed):
                    self.assertEqual((expected.frame, expected.time), (actual.frame, actual.time))
                    np.testing.assert_array_equal(expected.pixels, actual.pixels)
                def unexpected_decode(_):
                    self.fail("decoded hot cache")
                    yield
                with patch.object(video, "read_many", side_effect=unexpected_decode):
                    hot = list(video.samples())
                    self.assertEqual(len(hot), len(complete))

    def test_parallel_preserves_order_and_resumes_after_a_failed_recording(self):
        project = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / "inputs"
            inputs.mkdir()
            (inputs/"01-broken.mp4").write_bytes(b"not an mp4")
            recording(inputs/"02-lecture.avi")
            recording(inputs/"03-lecture.avi")
            out = root / "out"
            argv = [sys.executable, str(project/"main.py"), str(inputs), "--output", str(out),
                    "--sample-hz", "5", "--jobs", "2"]
            run = subprocess.run(argv, cwd=project, capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 1, run.stdout+run.stderr)
            summary = json.loads((out/"batch-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["counts"], {"successful": 2, "no_slide_content": 0,
                                                 "needs_review": 0, "failed": 1})
            self.assertEqual([row["source"] for row in summary["recordings"]],
                             ["01-broken.mp4", "02-lecture.avi", "03-lecture.avi"])
            manifest = out/"02-lecture.avi"/"B"/"run.json"
            modified = manifest.stat().st_mtime_ns
            replay = subprocess.run(argv, cwd=project, capture_output=True, text=True, timeout=60)
            self.assertEqual(replay.returncode, 1, replay.stdout+replay.stderr)
            self.assertEqual(replay.stdout.count("already complete"), 2)
            self.assertEqual(manifest.stat().st_mtime_ns, modified)
