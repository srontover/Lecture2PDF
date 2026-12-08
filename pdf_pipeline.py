"""Schedule validated NJUPT recordings without blocking the download producer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import re
import runpy
import sys
from threading import Event, RLock, Thread
from time import monotonic, sleep, time

from download_monitor import media_valid
from lecture2pdf.export import write_json
from lecture2pdf.progress import describe_running
from lecture2pdf.video import video_key


TRACK = re.compile(r"([A-Za-z0-9_-]{1,88})-(teacher_screen|classroom_camera)\.mp4", re.IGNORECASE)
TERMINAL = {"successful", "needs_review", "no_slide_content"}


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def describe_conversions(output, records):
    counts = {status: 0 for status in ("queued", "running", "successful", "needs_review", "no_slide_content", "failed")}
    running = []
    for name, entry in sorted(records.items()):
        status = entry["status"]
        counts[status] += 1
        if status == "running":
            identifier = TRACK.fullmatch(name)[1]
            running.append(describe_running(entry, output / "pdfs" / identifier))
    ready = counts["successful"]
    processed = ready + counts["needs_review"] + counts["no_slide_content"] + counts["failed"]
    text = (f"已处理 {processed}/{len(records)} | PDF {ready} | 处理中 {counts['running']}"
            f" | 排队 {counts['queued']} | 待审核 {counts['needs_review']}"
            f" | 无课件 {counts['no_slide_content']} | 转换失败 {counts['failed']}")
    return text + ("\n  " + "\n  ".join(running) if running else "")


def valid_pdf(path):
    try:
        with path.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                return False
            stream.seek(max(0, path.stat().st_size - 1024))
            return stream.read().rstrip().endswith(b"%%EOF")
    except OSError:
        return False


@contextmanager
def exclusive_output(path, *, wait_seconds=0):
    """The OS releases the lock even if the process is terminated."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            acquire = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = monotonic() + wait_seconds
        while True:
            try:
                acquire()
                break
            except OSError as error:
                if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK} or monotonic() >= deadline:
                    raise
                sleep(0.25)
        yield


class PdfPipeline:
    def __init__(self, output, convert, *, jobs=3, validate=media_valid, interval=10,
                 revision=None, existing=None, publish=None):
        self.output = output
        self.journal = output / "conversion-state.json"
        self.convert = convert
        self.validate = validate
        self.interval = interval
        self.revision = revision
        self.existing = existing
        self.records = read_json(self.journal)
        self.lock = RLock()
        self.seen = set()
        self.active_download = None
        self.download_failures = {}
        self.camera_only = set()
        self.pool = ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="lecture")
        self.futures = []
        self.publish = publish
        self.publisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="course-output") if publish else None
        self.publications = []
        self.stop = Event()
        self.reporter = Thread(target=self._report, daemon=True)
        self.reporter.start()

    def _report(self):
        while not self.stop.wait(self.interval):
            with self.lock:
                self._print("progress")

    def _print(self, event):
        current = {name: self.records[name] for name in self.seen}
        print(f"[Pipeline] {event} | 下载 {self.active_download or '空闲'}"
              f" | camera_only={len(self.camera_only)} | 下载失败 {len(self.download_failures)}\n"
              + describe_conversions(self.output, current), flush=True)

    def _update(self, name, status, **fields):
        self.records[name].update(status=status, **fields)
        write_json(self.journal, self.records)
        self._print(f"{name} {status}")

    def download_started(self, key, title):
        with self.lock:
            self.active_download = title
            self._print(f"{key} download started")

    def download_progress(self, line):
        with self.lock:
            self.active_download = line

    def download_finished(self, key, reason):
        with self.lock:
            self.active_download = None
            if reason == "saved":
                self.download_failures.pop(key, None)
            else:
                self.download_failures[key] = reason
            self._print(f"{key} download {reason}")

    def skip_camera(self, identifier):
        with self.lock:
            self.camera_only.add(identifier)
            self._print(f"{identifier} camera_only")

    def scan(self, titles=None):
        titles = titles or {}
        videos = self.output / "videos"
        if videos.is_dir():
            for path in sorted(videos.iterdir()):
                self.submit(path, title=titles.get(path.name), publish_reused=False)
        self.publish_course()

    def publish_course(self):
        if self.publisher:
            with self.lock:
                snapshot = {name: entry.copy() for name, entry in self.records.items()}
                self.publications.append(self.publisher.submit(self.publish, snapshot))

    def submit(self, path, *, title=None, validated=False, publish_reused=True):
        match = TRACK.fullmatch(path.name)
        if match is None or path.is_symlink() or not path.is_file():
            return
        with self.lock:
            if path.name in self.seen:
                return
        identifier, role = match.groups()
        role = role.lower()
        usable = validated or self.validate(path)
        if not usable and role == "teacher_screen":
            with self.lock:
                self.records[path.name] = {"video": video_key(path), "title": title or path.name,
                                           "role": role, "revision": self.revision}
                self._update(path.name, "failed", reason="invalid_media")
            self.download_finished(path.name, "invalid_media")
            return
        destination = self.output / "pdfs" / identifier
        identity = video_key(path)
        with self.lock:
            if path.name in self.seen:
                return
            self.seen.add(path.name)
            previous = self.records.get(path.name, {})
            self.records[path.name] = {"video": identity, "title": title or path.name, "role": role,
                                       "revision": self.revision}
            if role == "classroom_camera":
                reason = "classroom_camera" if usable else "invalid_existing_camera"
                self._update(path.name, "needs_review", reason=reason)
            elif (previous.get("video") == identity and previous.get("revision") == self.revision
                  and previous.get("status") in TERMINAL
                  and read_json(destination / "lecture-status.json").get("status") == previous["status"]
                  and (previous["status"] != "successful" or valid_pdf(destination / "B" / "slides.pdf"))):
                self._update(path.name, previous["status"], reason="reused", result=previous.get("result"))
            elif self.existing and (completed := self.existing(path, destination, identity)):
                self._update(path.name, completed[0], reason="reused_manifest", result=str(completed[1]))
            else:
                self._update(path.name, "queued")
                self.futures.append(self.pool.submit(self._run, path, destination))
                return
            if publish_reused and role == "teacher_screen":
                self.publish_course()

    def _run(self, path, destination):
        with self.lock:
            self._update(path.name, "running", started=time())
        start = monotonic()
        try:
            status = self.convert(path, destination)
            outcome = read_json(destination / "lecture-status.json")
            reason = outcome.get("reason") if outcome.get("status") == status else None
            if status == "failed" and not reason:
                reason = "converter_failed"
        except Exception as error:
            status, reason, outcome = "failed", type(error).__name__, {}
        pdf = outcome.get("baselines", {}).get("B", {}).get("pdf")
        with self.lock:
            self._update(path.name, status, reason=reason, seconds=round(monotonic()-start, 3),
                         result=str(destination / pdf) if status == "successful" and pdf else None)
            self.publish_course()

    def finish(self, *, cancel=False):
        try:
            self.pool.shutdown(wait=True, cancel_futures=cancel)
            if not cancel:
                for future in self.futures:
                    future.result()
        finally:
            self.stop.set()
            self.reporter.join()
            if self.publisher:
                self.publish_course()
                self.publisher.shutdown(wait=True)
        publish_failed = False
        for publication in self.publications:
            try:
                publication.result()
            except Exception as error:
                publish_failed = True
                print(f"[Course output] {error}", file=sys.stderr)
        with self.lock:
            counts = {kind: sum(self.records[name]["status"] == kind for name in self.seen)
                      for kind in ("successful", "no_slide_content", "needs_review", "failed")}
            failures = {name: self.records[name].get("reason") for name in self.seen
                        if self.records[name]["status"] == "failed"}
            write_json(self.output / "pdf-summary.json",
                       {"counts": counts, "camera_only": len(self.camera_only),
                        "download_failures": self.download_failures, "pdf_failures": failures})
            self._print("finished" if not cancel else "interrupted")
            return bool(counts["failed"] or self.download_failures or publish_failed)

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.failed = self.finish(cancel=kind is not None)


if __name__ == "__main__":
    # Hold a per-recording lock in the converter itself. A surviving child
    # after an abrupt parent exit must finish before a new writer can start.
    lock_path, *arguments = sys.argv[1:]
    sys.argv = arguments
    with exclusive_output(Path(lock_path), wait_seconds=600):
        runpy.run_path(sys.argv[0], run_name="__main__")
