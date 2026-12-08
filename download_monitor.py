"""Observable, bounded yt-dlp transfers. The worker receives URLs over stdin."""

import json
from pathlib import Path
from queue import Empty, Queue
import re
import struct
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep, time


PERMANENT_FAILURES = {"http_401", "http_403", "http_404", "invalid_media", "io_error"}


def media_valid(path):
    """Check complete MP4 boxes and that OpenCV can decode both ends."""
    import cv2

    try:
        with path.open("rb") as stream:
            size = path.stat().st_size
            boxes = set()
            while stream.tell() < size:
                offset = stream.tell()
                length, kind = struct.unpack(">I4s", stream.read(8))
                header = 8
                if length == 1:
                    length, = struct.unpack(">Q", stream.read(8))
                    header = 16
                elif length == 0:
                    length = size - offset
                if length < header or offset + length > size:
                    return False
                boxes.add(kind)
                stream.seek(offset + length)
        if not {b"moov", b"mdat"}.issubset(boxes):
            return False
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            if not cap.read()[0]:
                return False
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if count <= 1:
                return count == 1
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, count - 2):
                return False
            return cap.read()[0]
        finally:
            cap.release()
    except (OSError, struct.error, ValueError, cv2.error):
        return False


def failure_code(message):
    if code := re.search(r"HTTP (?:Error\s+)?(\d{3})", message, re.I):
        return f"http_{code[1]}"
    if re.search(r"timed out|timeout", message, re.I):
        return "network_timeout"
    if re.search(r"connection (?:reset|closed|refused)|incomplete read|content too short|remote end closed|bytes read", message, re.I):
        return "connection_interrupted"
    if re.search(r"permission denied|no space left|could not write|access is denied", message, re.I):
        return "io_error"
    return "media_downloader_error"


def worker(url, path, emit):
    import yt_dlp

    error = "media_downloader_error"
    last = -1.0

    class Logger:
        def debug(self, message):
            if message.startswith("[download]") and ("retrying" in message.lower()
                                                       or "unable to resume" in message.lower()):
                self.warning(message)

        def warning(self, message):
            code = failure_code(message)
            match = re.search(r"Retrying[^()]*\(\s*(\d+)\s*/\s*(\d+)", message, re.I)
            fields = {"current": int(match[1]), "maximum": int(match[2])} if match else {}
            emit("retry" if match or "retrying" in message.lower() else "warning", code=code, **fields)

        def error(self, message):
            nonlocal error
            error = failure_code(message)
            emit("error", code=error)

    def progress(event):
        nonlocal last
        state = event.get("status")
        if state == "finished":
            count = event.get("downloaded_bytes") or event.get("total_bytes")
            emit("postprocess", bytes=count)
        elif state == "downloading" and monotonic() - last >= .25:
            last = monotonic()
            emit("progress", bytes=event.get("downloaded_bytes"),
                 total=event.get("total_bytes") or event.get("total_bytes_estimate"),
                 estimated=not bool(event.get("total_bytes")),
                 speed=event.get("speed"), eta=event.get("eta"))

    options = {
        "logger": Logger(), "quiet": True, "noprogress": True,
        "proxy": "", "noplaylist": True, "socket_timeout": 30,
        "overwrites": False, "updatetime": False, "continuedl": True,
        "http_chunk_size": 8 * 1024 * 1024, "retries": 1, "fragment_retries": 1,
        "skip_unavailable_fragments": False, "format": "best",
        "hls_prefer_native": True, "progress_hooks": [progress],
        "outtmpl": str(path).replace("%", "%%"),
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            return "saved" if downloader.download([url]) == 0 else error
    except (yt_dlp.utils.DownloadError, OSError) as exc:
        return error if error != "media_downloader_error" else failure_code(str(exc))


def drain(stream, queue):
    for line in stream:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            queue.put(event)
    queue.put(None)


STALL_REASONS = {"startup": "startup_timeout", "transfer": "transfer_stalled",
                 "postprocess": "postprocess_timeout"}


def stop_worker(child):
    # Windows venv launchers and ffmpeg can introduce descendant processes.
    # Restrict cancellation to the process tree created for this one attempt.
    import psutil

    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        descendants = []
    for process in reversed(descendants):
        try:
            process.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if child.poll() is None:
        child.terminate()
    _, alive = psutil.wait_procs(descendants, timeout=2)
    for process in alive:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def attempt_transfer(url, path, emit, *, command=None, stall=120, startup=180, finishing=600):
    """Use advancing byte counts. File metadata and retry lines are excluded."""
    command = command or [sys.executable, str(Path(__file__).resolve()), "--worker"]
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, encoding="utf-8")
    queue = Queue()
    reader = Thread(target=drain, args=(child.stdout, queue), daemon=True)
    reader.start()
    started = last_activity = monotonic()
    phase, previous, transferred, outcome = "startup", None, 0, None
    limit = startup
    try:
        with child.stdin:
            json.dump({"url": url, "path": str(path.absolute())}, child.stdin)
            child.stdin.write("\n")
        while True:
            try:
                event = queue.get(timeout=.1)
            except Empty:
                if monotonic() - last_activity >= limit:
                    return STALL_REASONS[phase]
                continue
            if event is None:
                return outcome or "worker_exited"
            name = event.pop("event", None)
            if name == "result":
                outcome = event["code"]
            elif name == "progress":
                count = event.get("bytes")
                if isinstance(count, int) and count >= 0:
                    if previous is None or count > previous or phase == "postprocess":
                        last_activity = monotonic()
                        phase, limit = "transfer", stall
                        if previous is not None and count > previous:
                            transferred += count - previous
                    previous = count
                event["average"] = transferred / max(monotonic() - started, .001)
                emit(name, **event)
            elif name == "postprocess" and phase != "postprocess":
                phase, limit, last_activity = "postprocess", finishing, monotonic()
                emit(name, **event)
            elif name in {"retry", "warning", "error"}:
                emit(name, **event)
            if monotonic() - last_activity >= limit:
                return STALL_REASONS[phase]
    finally:
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            stop_worker(child)
        reader.join(timeout=2)
        if not reader.is_alive():
            child.stdout.close()


def progress_line(title, event, data):
    if event == "postprocess" and isinstance(data.get("bytes"), int):
        return f"[{title}] transferred {data['bytes'] / 2**20:.2f} MiB, verifying/finalizing"
    if event != "progress":
        status = data.get("code", event)
        return f"[{title}] {event}: {status} {data.get('current', '')}/{data.get('maximum', '')}".rstrip(" /")

    def mib(value):
        return f"{value / 2**20:.2f}" if isinstance(value, (float, int)) else "—"

    def rate(value):
        if not isinstance(value, (float, int)):
            return "—"
        if value < 1024:
            return f"{value:.0f} B/s"
        if value < 2**20:
            return f"{value/1024:.1f} KiB/s"
        return f"{value/2**20:.2f} MiB/s"

    count, total, eta = (data.get(k) for k in ("bytes", "total", "eta"))
    percent = f"{100*count/total:.1f}%" if isinstance(count, int) and total else "—"
    if total and data.get("estimated"):
        percent = "~" + percent
    eta = f"{int(eta)} s" if isinstance(eta, (int, float)) else "—"
    return (f"[{title}] {percent} | {mib(count)}/{mib(total)} MiB | "
            f"{rate(data.get('speed'))} | avg {rate(data.get('average'))} | ETA {eta}")


def download_media(url, path, *, title=None, log=None, attempts=3, stall=120,
                   transfer=attempt_transfer, validate=media_valid, retry_delay=2, on_line=None):
    title = title or path.name
    number = 0
    last_line = -1.0

    def emit(event, **data):
        nonlocal last_line
        if log is not None:
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time": time(), "title": title, "file": path.name,
                                         "attempt": number, "event": event, **data}, ensure_ascii=False)+"\n")
        if event != "progress" or monotonic() - last_line >= 1:
            line = progress_line(title, event, data)
            print(line, flush=True)
            if on_line is not None:
                on_line(line)
            last_line = monotonic()

    if path.exists():
        result = "saved" if validate(path) else "invalid_media"
        emit("reuse" if result == "saved" else "error", code=result)
        return result
    result = "worker_exited"
    for number in range(1, attempts + 1):
        emit("attempt", current=number, maximum=attempts)
        try:
            result = transfer(url, path, emit, stall=stall)
        except OSError:
            result = "io_error"
        if result == "saved":
            result = "saved" if validate(path) else "invalid_media"
        emit("result", code=result)
        if result == "saved" or result in PERMANENT_FAILURES or path.exists():
            break
        if number < attempts:
            sleep(retry_delay)
    return result


def emit_json(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["--worker"]:
    request = json.loads(sys.stdin.readline())
    result = worker(request["url"], Path(request["path"]), emit_json)
    emit_json("result", code=result)
