import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from PIL import Image
from pypdf import PdfReader

from course_output import CourseOutput
from lecture2pdf.export import image_pdf, write_json
from lecture2pdf.video import video_key
from pdf_pipeline import PdfPipeline


class CourseOutputTest(unittest.TestCase):
    def test_publishes_each_completion_in_class_order_with_gaps(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "videos").mkdir()
            write_json(output / "recordings.json", [
                {"id": "late", "title": "课 2026-10-01 10:40:00", "status": "saved"},
                {"id": "missing", "title": "课 2026-10-01 10:00:00", "status": "camera_only"},
                {"id": "early", "title": "课 2026-10-01 09:00:00", "status": "saved"},
            ])
            course = CourseOutput(output)
            early_can_finish = Event()
            late_published = Event()

            def convert(video, destination):
                if video.name.startswith("early") and not early_can_finish.wait(10):
                    raise TimeoutError("late lecture did not publish")
                final = destination / "B"
                final.mkdir(parents=True)
                image = final / "page.png"
                Image.new("RGB", (9, 5), "red").save(image)
                image_pdf([image], final / "slides.pdf")
                write_json(final / "pages.json", [{"page": 1, "frame": 10, "time": 2, "image": image.name}])
                write_json(final / "run.json", {"status": "complete", "signature": {"video": video_key(video)},
                                                "lecture_outcome": "successful", "pdf": True})
                return "successful"

            def publish(states):
                if course.refresh(states) == (1, 1):
                    late_published.set()

            with PdfPipeline(output, convert, validate=lambda _: True, jobs=2, publish=publish) as pipeline:
                for name in ("early", "late"):
                    (output / "videos" / f"{name}-teacher_screen.mp4").touch()
                pipeline.scan()
                try:
                    self.assertTrue(late_published.wait(10))
                    merged = course.folder / "整门课程.pdf"
                    self.assertEqual([item.title for item in PdfReader(merged).outline], ["第03课  2026-10-01 10:40"])
                finally:
                    early_can_finish.set()

            self.assertFalse(pipeline.failed)
            reader = PdfReader(merged)
            self.assertEqual([item.title for item in reader.outline],
                             ["第01课  2026-10-01 09:00", "第03课  2026-10-01 10:40"])
            self.assertEqual([reader.get_destination_page_number(item) for item in reader.outline], [0, 1])
            names = sorted(image.name for image in (course.folder / "审核图片").glob("*.png"))
            self.assertEqual(names, ["001_第01课_P01_00-00-02.png", "002_第03课_P01_00-00-02.png"])
            with (course.folder / "未生成PDF.csv").open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual([row["reason"] for row in csv.DictReader(handle)], ["classroom_camera"])
            original = merged.stat().st_mtime_ns
            self.assertEqual(course.refresh(), (2, 2))
            self.assertEqual(merged.stat().st_mtime_ns, original)
