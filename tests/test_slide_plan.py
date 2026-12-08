import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


class SlidePlanTest(unittest.TestCase):
    def test_batch_skips_blank_keeps_unconfirmed_and_exports_confirmed_projection(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "videos"
            source.mkdir()
            output = root / "output"
            empty = np.zeros((180, 320, 3), dtype=np.uint8)
            projection = empty.copy()
            projection[:, 160:] = 245
            cv2.putText(projection, "Slide", (175, 74), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            for name, frame in (("01-blank", empty), ("02-review", projection),
                                ("03-projection", projection), ("04-confirmed-empty", projection)):
                writer = cv2.VideoWriter(str(source / f"{name}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
                self.assertTrue(writer.isOpened())
                try:
                    for _ in range(20):
                        writer.write(frame)
                finally:
                    writer.release()

            camera = [160, 0, 160, 180]
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "02-review.avi": {"projection_crop": camera},
                "03-projection.avi": {"decision": "projection", "projection_crop": camera},
                "04-confirmed-empty.avi": {"decision": "no_slides"},
            }), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(project / "main.py"), str(source), "--output", str(output),
                 "--slide-plan", str(plan), "--crop", "0", "0", "160", "180", "--sample-hz", "2"],
                check=False, capture_output=True, text=True, encoding="utf-8", timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = ("blank_sampled_regions", "empty_screen_projection_candidate",
                        "confirmed_projection", "confirmed_no_slides")
            for path, reason in zip(sorted(source.glob("*.avi")), expected, strict=True):
                status = json.loads((output / path.name / "lecture-status.json").read_text(encoding="utf-8"))
                self.assertEqual(status["reason"], reason)
            self.assertFalse((output / "01-blank.avi" / "B" / "slides.pdf").exists())
            candidates = output / "02-review.avi" / "candidates" / "B"
            self.assertTrue((candidates / "images" / "0001.png").is_file())
            self.assertFalse((candidates / "slides.pdf").exists())
            self.assertTrue((output / "03-projection.avi" / "B" / "slides.pdf").is_file())
            self.assertFalse((output / "04-confirmed-empty.avi" / "_cache").exists())


if __name__ == "__main__":
    unittest.main()
