import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from download_monitor import attempt_transfer, download_media, failure_code, media_valid, worker


FAKE_WORKER = """import json,sys,time
from pathlib import Path
data=json.loads(sys.stdin.readline())
path=Path(data['path'])
part=path.with_suffix('.mp4.part')
mode=data['url'].rsplit('/',1)[-1]
def emit(event, **values):
    print(json.dumps({'event':event, **values}),flush=True)
if mode=='startup':
    time.sleep(2)
elif mode=='stall':
    part.touch()
    emit('progress',bytes=1,total=4)
    while True:
        time.sleep(.04)
        emit('progress',bytes=1,total=4)
        emit('retry',code='network_timeout')
elif mode=='postprocess':
    emit('progress',bytes=4,total=4)
    emit('postprocess')
    time.sleep(.32)
    path.write_bytes(b'abcd')
    emit('result',code='saved')
elif mode=='disconnect' and not part.exists():
    part.write_bytes(b'ab')
    emit('progress',bytes=2,total=4)
    emit('retry',code='connection_interrupted',current=1,maximum=1)
    emit('result',code='connection_interrupted')
else:
    old=part.read_bytes() if part.exists() else b''
    part.touch()
    for i in range(len(old)+1,5):
        emit('progress',bytes=i,total=4,speed=10,eta=1)
        time.sleep(.13 if mode=='slow' else .01)
    with part.open('ab') as f:
        f.write(b'abcd'[len(old):])
    part.replace(path)
    emit('postprocess')
    emit('result',code='saved')
"""


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.path = self.root/"sample.mp4"
        script = self.root/"fake_worker.py"
        script.write_text(FAKE_WORKER)
        self.command = [sys.executable, str(script)]
        self.events = []

    def emit(self, event, **data):
        self.events.append((event, data))

    def simulate(self, url, path, emit, *, stall=.3):
        return attempt_transfer(url, path, emit, command=self.command,
                                stall=stall, startup=.8, finishing=.8)

    def test_slow_progress_does_not_depend_on_part_size(self):
        def check(event, **data):
            if event == "progress":
                self.assertEqual(self.path.with_suffix(".mp4.part").stat().st_size, 0)
            self.emit(event, **data)

        begin = monotonic()
        result = self.simulate("https://example.org/slow", self.path, check)
        self.assertGreater(monotonic()-begin, .3)
        self.assertEqual(result, "saved")
        self.assertEqual(self.path.read_bytes(), b"abcd")
        self.assertEqual([d["bytes"] for e, d in self.events if e == "progress"], [1, 2, 3, 4])

    def test_normal_and_postprocessing(self):
        for state in ("normal", "postprocess"):
            self.path = self.root/f"{state}.mp4"
            result = self.simulate(f"https://example.org/{state}", self.path, self.emit, stall=.21)
            self.assertEqual(result, "saved")
            self.assertEqual(self.path.read_bytes(), b"abcd")

    def test_retry_after_disconnect_keeps_partial_file_and_sanitizes_log(self):
        log = self.root/"events.jsonl"
        result = download_media("https://example.org/?secret=token/disconnect", self.path,
                                transfer=self.simulate, validate=lambda p: p.read_bytes() == b"abcd",
                                log=log, retry_delay=0)
        self.assertEqual(result, "saved")
        self.assertEqual(self.path.read_bytes(), b"abcd")
        raw = log.read_text()
        self.assertNotIn("secret", raw)
        events = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual([row["attempt"] for row in events if row["event"] == "attempt"], [1, 2])
        self.assertIn("connection_interrupted", raw)

    def test_nonadvancing_events_bound_retries_and_keep_partial(self):
        begin = monotonic()
        result = download_media("https://example.org/stall", self.path, transfer=self.simulate,
                                attempts=2, stall=.17, retry_delay=0)
        self.assertLess(monotonic() - begin, 4)
        self.assertEqual(result, "transfer_stalled")
        self.assertTrue(self.path.with_suffix(".mp4.part").exists())
        self.assertFalse(self.path.exists())

    def test_startup_timeout(self):
        self.assertEqual(self.simulate("https://example.org/startup", self.path, self.emit),
                         "startup_timeout")

    def test_existing_complete_skips_downloader_and_truncated_file_is_preserved(self):
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64,48))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(15):
                writer.write(np.full((48,64,3), i*13, np.uint8))
        finally:
            writer.release()
        self.assertTrue(media_valid(self.path))
        def forbidden(*args, **kwargs):
            self.fail("existing file was downloaded")
        self.assertEqual(download_media("https://example.org/private", self.path, transfer=forbidden), "saved")
        truncated = self.path.read_bytes()[:-50]
        self.path.write_bytes(truncated)
        self.assertEqual(download_media("https://example.org/private", self.path, transfer=forbidden),
                         "invalid_media")
        self.assertEqual(self.path.read_bytes(), truncated)

    def test_only_safe_failure_classification(self):
        self.assertEqual(failure_code("https://example.org/?secret=abc HTTP Error 403"), "http_403")
        self.assertEqual(failure_code("read timed out"), "network_timeout")

    def test_real_ytdlp_http_backend_resumes_range_without_socket(self):
        from yt_dlp import YoutubeDL
        from yt_dlp.downloader.http import HttpFD
        from yt_dlp.networking.common import Response
        from yt_dlp.networking.exceptions import TransportError

        payload = bytes(range(256)) * 256
        url = "https://example.org/private.mp4?signature=hidden"
        ranges = []

        class Disconnected(io.BytesIO):
            def read(self, size=-1):
                result = super().read(size)
                if not result:
                    raise TransportError("connection reset on fixture")
                return result

        def respond(ydl, request):
            start = int(request.headers.get("Range", "bytes=0-").split("=")[1].split("-")[0])
            ranges.append(start)
            headers = {"Content-Length": str(len(payload) - start)}
            if request.headers.get("Range"):
                headers["Content-Range"] = f"bytes {start}-{len(payload)-1}/{len(payload)}"
            body = io.BytesIO(payload[start:]) if start else Disconnected(payload[:16384])
            return Response(body, url, headers, status=206 if request.headers.get("Range") else 200)

        def direct(ydl, urls):
            fd = HttpFD(ydl, ydl.params)
            for hook in ydl.params["progress_hooks"]:
                fd.add_progress_hook(hook)
            ok, _ = fd.download(str(self.path), {"url": urls[0]})
            return 0 if ok else 1

        with patch.object(YoutubeDL, "download", direct), patch.object(YoutubeDL, "urlopen", respond):
            self.assertEqual(worker(url, self.path, self.emit), "saved")
        self.assertEqual(ranges, [0, 16384])
        self.assertEqual(self.path.read_bytes(), payload)
        self.assertTrue(any(name == "retry" for name, _ in self.events), self.events)
        self.assertNotIn("signature", repr(self.events))
