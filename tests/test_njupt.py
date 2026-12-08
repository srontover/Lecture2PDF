import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from njupt import capture, convert_pdf, needs_retry, pick_track, recording_id
from pdf_pipeline import PdfPipeline


class NJUPTTest(unittest.TestCase):
    def test_playback_links_are_limited_to_njupt_and_one_recording(self):
        url = "https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID=record-123"
        self.assertEqual(recording_id(url), "record-123")
        self.assertIsNone(recording_id(url.replace("njupt.smartclass.cn", "example.org")))
        self.assertIsNone(recording_id(url + "&NewID=another"))

    def test_classroom_only_is_not_an_empty_recording(self):
        classroom = {"number": 2, "url": "https://example.org/camera"}
        screen = {"number": 1, "url": "https://example.org/screen"}
        self.assertEqual(pick_track([classroom]), ("classroom_camera", classroom["url"]))
        self.assertEqual(pick_track([classroom, screen]), ("teacher_screen", screen["url"]))
        self.assertEqual(pick_track([]), (None, None))

    def test_pdf_result_uses_latest_status_instead_of_existing_pdf(self):
        with TemporaryDirectory() as directory:
            destination = Path(directory)
            (destination/"B").mkdir()
            (destination/"B"/"slides.pdf").touch()
            (destination/"lecture-status.json").write_text('{"status":"needs_review"}')
            with patch("njupt.subprocess.run",return_value=CompletedProcess([],0)):
                self.assertEqual(convert_pdf(Path("source.mp4"),destination),"needs_review")

    def test_batch_continues_and_keeps_both_stream_roles_and_prior_records(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = {key: (f"https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID={key}", key)
                     for key in ("first", "next")}
            context = Mock()
            players = []
            for key, (url, _) in items.items():
                player = Mock()
                player.goto.return_value = SimpleNamespace(status=200)
                player.url = url
                player.evaluate.return_value = [{"number": 1, "url": "https://example.org/screen"},
                                                {"number": 2, "url": "https://example.org/camera"}]
                players.append(player)
            context.new_page.side_effect = players
            previous = [{"id": "older", "status": "saved", "role": "teacher_screen",
                         "file": "videos/older-teacher_screen.mp4"}]
            with patch("njupt.download_media",
                       side_effect=("transfer_stalled", "saved", "saved", "saved")) as run:
                rows = capture(context, items, root, True, RuntimeError, TimeoutError, previous=previous,
                               include_camera=True)
            self.assertEqual(run.call_count, 4)
            self.assertEqual([r["status"] for r in rows], ["download_failed", "saved"])
            self.assertTrue(needs_retry(rows[0]))
            self.assertFalse(needs_retry(rows[1]))
            self.assertEqual([x["role"] for x in rows[1]["tracks"]], ["teacher_screen", "classroom_camera"])
            self.assertEqual([x["id"] for x in json.loads((root/"recordings.json").read_text("utf-8"))],
                             ["older", "first", "next"])
            self.assertIn("classroom_camera", (root/"slide-plan.json").read_text("utf-8"))

    def test_capture_dispatches_next_track_while_pdf_is_still_running(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            context = Mock()
            url = "https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID=lesson"
            player = context.new_page.return_value
            player.goto.return_value = SimpleNamespace(status=200)
            player.url = url
            player.evaluate.return_value = [{"number": 1, "url": "https://example.org/screen"},
                                            {"number": 2, "url": "https://example.org/camera"}]
            converting = Event()
            next_transfer = Event()
            overlaps = []

            def convert(*_):
                converting.set()
                overlaps.append(next_transfer.wait(4))
                return "needs_review"

            def download(url, path, **_):
                path.touch()
                if url.endswith("camera"):
                    self.assertTrue(converting.wait(3))
                    next_transfer.set()
                return "saved"

            with (PdfPipeline(root, convert) as pipeline,
                  patch("njupt.download_media", side_effect=download)):
                rows = capture(context, {"lesson": (url, "test")}, root, True, RuntimeError,
                               TimeoutError, pipeline=pipeline, include_camera=True)
            self.assertEqual(overlaps, [True])
            self.assertEqual(rows[0]["status"], "saved")
            self.assertEqual(pipeline.records["lesson-classroom_camera.mp4"]["reason"], "classroom_camera")

    def test_default_skips_camera_only_and_keeps_downloaded_camera(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "videos").mkdir()
            camera = root / "videos" / "camera-classroom_camera.mp4"
            camera.write_bytes(b"existing camera recording")
            context = Mock()
            items, players = {}, []
            for key, sources in (("camera", [2]), ("mixed", [1, 2])):
                url = f"https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID={key}"
                items[key] = (url, key)
                player = Mock(url=url)
                player.goto.return_value = SimpleNamespace(status=200)
                player.evaluate.return_value = [{"number": n, "url": f"https://example.org/{n}"} for n in sources]
                players.append(player)
            context.new_page.side_effect = players
            prior = [{"id": "camera", "role": "classroom_camera", "status": "saved",
                      "tracks": [{"number": 2, "role": "classroom_camera", "status": "saved",
                                  "file": "videos/" + camera.name}]}]
            with (PdfPipeline(root, Mock()) as pipeline,
                  patch("njupt.download_media", return_value="saved") as download):
                rows = capture(context, items, root, True, RuntimeError, TimeoutError,
                               pipeline=pipeline, previous=prior)
            self.assertEqual(download.call_count, 1)
            self.assertEqual(download.call_args.args[1].name, "mixed-teacher_screen.mp4")
            self.assertEqual([row["status"] for row in rows], ["camera_only", "saved"])
            self.assertEqual(rows[0]["tracks"], prior[0]["tracks"])
            self.assertEqual(camera.read_bytes(), b"existing camera recording")
            self.assertFalse(needs_retry(rows[0]))
            self.assertTrue(needs_retry(rows[0], include_camera=True))
            self.assertFalse(pipeline.failed)
            self.assertEqual(json.loads((root / "download-summary.json").read_text("utf-8")),
                             {"saved": 1, "camera_only": 1, "failed": 0, "camera_only_downloaded": 0})

    def test_opt_in_downloads_camera_only_for_review(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            context = Mock()
            url = "https://njupt.smartclass.cn/PlayPages/Video.aspx?NewID=camera"
            player = context.new_page.return_value
            player.url = url
            player.goto.return_value = SimpleNamespace(status=200)
            player.evaluate.return_value = [{"number": 2, "url": "https://example.org/camera"}]
            def save(_, path, **kwargs):
                path.touch()
                return "saved"
            convert = Mock()
            with PdfPipeline(root, convert) as pipeline, patch("njupt.download_media", side_effect=save):
                rows = capture(context, {"camera": (url, "test")}, root, True, RuntimeError,
                               TimeoutError, pipeline=pipeline, include_camera=True)
            self.assertEqual(rows[0]["status"], "saved")
            self.assertEqual(pipeline.records["camera-classroom_camera.mp4"]["status"], "needs_review")
            self.assertEqual(json.loads((root / "download-summary.json").read_text("utf-8"))["camera_only_downloaded"], 1)
            convert.assert_not_called()
