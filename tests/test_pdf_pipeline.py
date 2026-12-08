import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
import unittest

from lecture2pdf.export import write_json
from lecture2pdf.video import video_key
from njupt import PDF_CONFIG, existing_conversion
from pdf_pipeline import PdfPipeline, exclusive_output, read_json


class PdfPipelineTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)
        (self.output / "videos").mkdir()

    def file(self, name):
        path = self.output / "videos" / name
        path.write_bytes(b"mock media")
        return path

    @staticmethod
    def complete(path, output):
        (output / "B").mkdir(parents=True, exist_ok=True)
        (output / "B" / "slides.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
        write_json(output / "lecture-status.json", {"status": "successful"})
        return "successful"

    def test_producer_keeps_going_with_three_active_workers(self):
        started = Event()
        release = Event()
        lock = Lock()
        running = []

        def convert(path, output):
            with lock:
                running.append(path.name)
                if len(running) == 3:
                    started.set()
            if not release.wait(5):
                raise TimeoutError("test did not release converters")
            return self.complete(path, output)

        with PdfPipeline(self.output, convert) as batch:
            try:
                for i in range(4):
                    path = self.file(f"{i}-teacher_screen.mp4")
                    batch.download_started(path.name, str(i))
                    batch.submit(path, validated=True)
                    batch.download_finished(path.name, "saved")
                self.assertTrue(started.wait(3))
                with batch.lock:
                    self.assertEqual(sum(row["status"] == "running" for row in batch.records.values()), 3)
                    self.assertEqual(sum(row["status"] == "queued" for row in batch.records.values()), 1)
            finally:
                release.set()
        self.assertFalse(batch.failed)
        self.assertEqual(len(running), 4)

    def test_scan_never_validates_partial_and_does_not_convert_camera(self):
        partial = self.file("unfinished-teacher_screen.mp4.part")
        camera = self.file("a-track-3-classroom_camera.mp4")
        invalid_camera = self.file("bad-classroom_camera.mp4")
        invalid = self.file("bad-teacher_screen.mp4")
        valid = self.file("a-teacher_screen.mp4")
        validated = []
        converted = []

        def probe(path):
            validated.append(path)
            return path not in {invalid, invalid_camera}

        def convert(path, output):
            converted.append(path)
            return self.complete(path, output)

        with PdfPipeline(self.output, convert, validate=probe) as batch:
            batch.scan()
            batch.submit(partial, validated=True)
            batch.submit(valid, validated=True)
        self.assertCountEqual(validated, [camera, invalid_camera, invalid, valid])
        self.assertEqual(converted, [valid])
        self.assertEqual(batch.records[camera.name]["status"], "needs_review")
        self.assertEqual(batch.download_failures[invalid.name], "invalid_media")
        self.assertNotIn(invalid_camera.name, batch.download_failures)
        self.assertEqual(batch.records[invalid_camera.name]["reason"], "invalid_existing_camera")

    def test_resume_reuses_complete_and_retries_stale_or_failed(self):
        good = self.file("good-teacher_screen.mp4")
        failed = self.file("failed-teacher_screen.mp4")
        stale = self.file("stale-teacher_screen.mp4")
        calls = []

        def initial(path, output):
            if path == failed:
                raise RuntimeError("simulated converter error")
            return self.complete(path, output)

        with PdfPipeline(self.output, initial, jobs=1, validate=lambda _: True) as batch:
            batch.submit(failed)
            batch.submit(good)
            batch.download_finished("other", "transfer_stalled")
        self.assertTrue(batch.failed)
        self.assertEqual(batch.records[good.name]["status"], "successful")
        state = json.loads(batch.journal.read_text("utf-8"))
        state[stale.name] = {"status": "running", "video": video_key(stale)}
        write_json(batch.journal, state)

        def retry(path, output):
            calls.append(path)
            return self.complete(path, output)

        with PdfPipeline(self.output, retry, validate=lambda _: True) as restarted:
            restarted.scan()
        self.assertFalse(restarted.failed)
        self.assertCountEqual(calls, [failed, stale])
        self.assertEqual(restarted.records[good.name]["reason"], "reused")

    def test_output_lock_releases_after_failure(self):
        lock = self.output / ".pipeline.lock"
        with exclusive_output(lock):
            with self.assertRaises(OSError):
                with exclusive_output(lock):
                    self.fail("output was opened twice")
        with exclusive_output(lock):
            self.assertTrue(lock.is_file())

    def test_startup_adopts_matching_historical_manifest_without_writing_it(self):
        video = self.file("legacy-teacher_screen.mp4")
        historical = self.output / "review-pdf-full" / video.name / "B"
        historical.mkdir(parents=True)
        for filename in ("pages.json", "duplicates.json", "review.json", "timestamps.csv", "pdf-quality.json"):
            (historical / filename).touch()
        pdf = historical / "slides.pdf"
        pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
        signature = {"video": video_key(video), "config": {**read_json(PDF_CONFIG), "device": "auto"},
                     "start": 0, "end": None, "crop": None, "review_pdf": True, "version": 10,
                     "guard": "needs_review", "region": "screen", "baseline": "B",
                     "language": "zh-CN", "ocr": "windows" if os.name == "nt" else "rapidocr"}
        write_json(historical / "run.json",
                   {"status": "complete", "signature": signature, "lecture_outcome": "successful", "pdf": True})
        original_time = pdf.stat().st_mtime_ns
        with PdfPipeline(self.output, self.complete, validate=lambda _: True, existing=existing_conversion) as batch:
            batch.scan()
        self.assertEqual(batch.records[video.name]["result"], str(pdf))
        self.assertFalse((self.output / "pdfs" / "legacy").exists())
        self.assertEqual(original_time, pdf.stat().st_mtime_ns)
