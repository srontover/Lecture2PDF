from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch

from lecture2pdf.progress import ConversionProgress, describe_running
from pdf_pipeline import PdfPipeline, describe_conversions


class ProgressTest(unittest.TestCase):
    def test_scan_reports_actual_frames_and_ignores_previous_run(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root / "pdfs" / "lesson"
            destination.mkdir(parents=True)
            progress = ConversionProgress(destination, True)
            active = {"status": "running", "started": time(), "title": "第一讲"}
            self.assertIn("等待转换器报告", describe_running(active, destination))
            with patch("lecture2pdf.progress.monotonic", side_effect=[0, 2.1, 4.2]):
                frames = progress.track(["a", "b"], "scan", 2)
                self.assertEqual(next(frames), "a")
                snapshot = describe_conversions(root, {"lesson-teacher_screen.mp4": active})
                self.assertIn("扫描画面 1/2 帧（50%）", snapshot)
                self.assertEqual(list(frames), ["b"])
            progress.report("export", pages=5)
            self.assertIn("导出课件 5 页", describe_running(active, destination))
            self.assertNotIn("导出课件", describe_running({**active, "started": time() + 1}, destination))

    def test_terminal_snapshot_contains_download_and_conversion_together(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            batch = PdfPipeline(root, lambda *_: "successful")
            try:
                batch.download_progress("[第二讲] 50.0% | 20/40 MiB | ETA 4 s")
                with patch("builtins.print") as output:
                    batch._print("progress")
                line = output.call_args.args[0]
                self.assertIn("下载 [第二讲] 50.0%", line)
                self.assertIn("已处理 0/0", line)
            finally:
                batch.finish()
