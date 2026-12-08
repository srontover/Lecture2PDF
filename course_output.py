"""Publish an ordered course from existing NJUPT conversion artifacts."""
import csv
import json
from math import ceil
from pathlib import Path
import re
from shutil import copy2
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError

from lecture2pdf.export import write_json
from lecture2pdf.video import Video, video_key
from pdf_pipeline import TRACK, read_json

CLASS_TIME = re.compile(r"\b(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2})(?::\d{2})?")
TEACHER = "-teacher_screen.mp4"
IMAGE_COLUMNS = ("image", "lesson", "class_start", "title", "page", "video",
                 "timestamp_seconds", "frame", "quality_status", "reason", "source_image")
LESSON_COLUMNS = ("lesson", "class_start", "title", "video", "status", "reason",
                  "quality_status", "pdf", "page_count", "first_course_page")


def recordings(path):
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or any(not isinstance(row, dict) or "id" not in row for row in rows):
        raise ValueError(f"Invalid recording inventory: {path}")
    return rows


def course_inventory(root, supplemental):
    lessons = {}
    for row in supplemental + recordings(root / "course-catalogue.json") + recordings(root / "recordings.json"):
        lessons.setdefault(row["id"], {}).update(row)
    for path in sorted((root / "videos").glob("*.mp4")):
        match = TRACK.fullmatch(path.name)
        if match is None:
            continue
        identifier, role = match.groups()
        if role.lower() == "classroom_camera":
            identifier = re.sub(r"-track-[2-4]$", "", identifier)
        row = lessons.setdefault(identifier, {"id": identifier})
        if role.lower() == "classroom_camera":
            row.setdefault("local_camera", path.name)
    return sorted(lessons.values(), key=lambda row: (class_start(row) or "~", row["id"]))


def class_start(row):
    match = CLASS_TIME.search(row.get("title") or "")
    return " ".join(match.groups()) if match else ""


def video_name(root, row):
    teacher = row["id"] + TEACHER
    for track in row.get("tracks", [row]):
        if track.get("role") == "teacher_screen" and track.get("file"):
            teacher = Path(track["file"]).name
    if (root / "videos" / teacher).is_file() or row.get("role") == "teacher_screen":
        return teacher
    for track in row.get("tracks", [row]):
        if track.get("file"):
            return Path(track["file"]).name
    return row.get("local_camera", teacher)


def find_conversion(root, identifier, video, state):
    if not video.name.endswith(TEACHER):
        return None, {}
    identity = video_key(video) if video.is_file() else None
    current = root / "pdfs" / identifier
    locations = [current, root / "pdfs" / video.name, root / "review-pdf-full" / video.name]
    if state.get("status") in {"queued", "running", "failed"}:
        locations.remove(current)
    unreviewed = None
    status_only = {}
    for location in locations:
        final = location / "B"
        run = read_json(final / "run.json")
        if not run and not status_only:
            status = read_json(location / "lecture-status.json")
            if status.get("status") in {"no_slide_content", "needs_review"}:
                status_only = status
        signature = run.get("signature", {}).get("video") or []
        if (run.get("status") != "complete" or len(signature) != 3
                or Path(signature[0]).name != video.name
                or (identity and signature[1:] != identity[1:])):
            continue
        if run.get("lecture_outcome") or run.get("signature", {}).get("review_pdf"):
            return final, run
        if unreviewed is None:
            unreviewed = final, run
    # Older directory runs did not record an outcome. Their saved pages are
    # reviewable, but only a PDF explicitly exported by that run is admitted.
    return unreviewed or (None, {"lecture_outcome": status_only.get("status"), "reason": status_only.get("reason")})


def read_rows(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else []


def timestamp_name(seconds):
    minutes, sec = divmod(int(seconds), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02d}-{minute:02d}-{sec:02d}"


def file_stamp(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def replace_copy(source, destination):
    temp = destination.with_suffix(".tmp")
    copy2(source, temp)
    temp.replace(destination)


def write_csv(path, columns, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def missing_reason(lesson, state, video):
    tracks = lesson.get("tracks", [lesson])
    teacher = next((track for track in tracks if track.get("role") == "teacher_screen"), {})
    status = state.get("status")
    if status in {"queued", "running", "failed", "no_slide_content", "needs_review"}:
        return status, state.get("reason") or "conversion_" + status
    if video.name.endswith("-classroom_camera.mp4") or lesson.get("status") == "camera_only":
        return "needs_review", "classroom_camera"
    if video.is_file():
        return "not_generated", "no_completed_conversion"
    return "not_generated", teacher.get("reason") or lesson.get("reason") or lesson.get("status") or "video_missing"


def rejected_frames(final, retained):
    actions = read_json(final / "pdf-quality.json").get("actions", []) if (final / "pdf-quality.json").is_file() else []
    for name in ("review.json", "candidate-review.json"):
        actions.extend({"frame": item["original_frame"], "time": item["time"], "reason": item["reason"]}
                       for item in read_rows(final / name)
                       if item.get("original_frame") is not None
                       and item["original_frame"] != item.get("settled_frame"))
    rows = {}
    for entry, reason in [(row, "duplicate") for row in read_rows(final / "duplicates.json")] + [
        (row, row["reason"]) for row in actions
    ]:
        frame = entry["frame"]
        if frame not in retained:
            current = rows.setdefault(frame, {"frame": frame, "time": entry["time"], "reasons": set(), "exact": False})
            current["reasons"].add(reason)
            if reason != "duplicate":
                current.update(time=entry["time"], exact=True)
    return [rows[frame] for frame in sorted(rows)]


def write_frame(target, picture):
    ok, data = cv2.imencode(".png", picture)
    if not ok:
        raise OSError(f"Cannot encode {target}")
    temp = target.with_suffix(".tmp")
    temp.write_bytes(data.tobytes())
    temp.replace(target)


def seek_timestamp(capture, frame, expected):
    """Find a known PTS even when OpenCV maps frame seeks using average FPS."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    for _ in range(4):
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame):
            break
        ok, picture = capture.read()
        if not ok:
            break
        actual = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if actual > expected + 0.005:
            frame = max(0, frame - ceil((actual - expected) * fps) - 3)
            continue
        for _ in range(ceil(max(0, expected - actual) * fps * 2) + 5):
            if abs(actual - expected) < 0.005:
                return picture
            if actual > expected or not capture.grab():
                break
            actual = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if abs(actual - expected) < 0.005:
                ok, picture = capture.retrieve()
                return picture if ok else None
        break
    return None


def extract_rejected(video, final, signature, pending):
    """Materialize only frames named in the old reports. Never run detection."""
    crop = signature.get("crop")
    caches = list((final.parent / "_cache").glob("*"))
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    remaining = {}
    try:
        for frame, (candidate, target) in pending.items():
            expected = candidate["time"] if candidate["exact"] else None
            if expected is None:
                for cache in caches:
                    path = cache / f"{frame:09d}.npz"
                    if path.is_file():
                        try:
                            with np.load(path) as sample:
                                expected = float(sample["time"])
                        except (OSError, KeyError, ValueError):
                            continue
                        break
            if expected is not None:
                picture = seek_timestamp(capture, frame, expected)
                if picture is not None:
                    if crop:
                        x, y, width, height = crop
                        picture = picture[y:y+height, x:x+width]
                    write_frame(target, picture)
                    candidate["time"] = expected
                    continue
            remaining[frame] = candidate, target
    finally:
        capture.release()
    if remaining:
        # Use the converter's ordinal reader when a seek cannot be verified.
        # Its cache is unused here. Existing video and cache data stay read-only.
        with TemporaryDirectory() as cache, Video(video, crop, 1, 0, None, Path(cache)) as source:
            for frame, actual, picture in source.read_many(remaining):
                candidate, target = remaining[frame]
                write_frame(target, picture)
                candidate["time"] = actual


class CourseOutput:
    def __init__(self, root, extra_catalogues=()):
        self.root = root
        self.extra_catalogues = extra_catalogues
        self.folder = root / "course-output"
        self.state_path = self.folder / ".published.json"

    def refresh(self, states=None):
        states = states if states is not None else read_json(self.root / "conversion-state.json")
        previous = read_json(self.state_path)
        files = {}
        for name in ("审核图片", "剔除候选", "待审核候选", "分课PDF"):
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        metadata = self.folder / ".recordings-metadata.json"
        saved_metadata = recordings(metadata)
        supplemental = {row["id"]: row for row in saved_metadata}
        for source in self.extra_catalogues:
            for row in recordings(source):
                supplemental[row["id"]] = row
        supplemental = list(supplemental.values())
        if supplemental != saved_metadata:
            write_json(metadata, supplemental)

        def copy(source, name):
            stamp = file_stamp(source)
            target = self.folder / name
            if previous.get("files", {}).get(name) != stamp or not target.is_file():
                replace_copy(source, target)
            files[name] = stamp

        image_rows, lessons, pdfs, candidates = [], [], [], []
        total = selected = 0
        for index, lesson in enumerate(course_inventory(self.root, supplemental), 1):
            label = f"第{index:02d}课"
            title = lesson.get("title") or lesson["id"]
            start = class_start(lesson)
            video = self.root / "videos" / video_name(self.root, lesson)
            state = states.get(video.name, {})
            final, run = find_conversion(self.root, lesson["id"], video, state)
            details = dict(lesson=index, class_start=start, title=title, video=str(video.resolve()))
            row = dict(details, pdf="", page_count=0, first_course_page="")
            row["status"], row["reason"] = missing_reason(lesson, state, video)
            pages = []
            outcome = run.get("lecture_outcome")
            if outcome in {"needs_review", "no_slide_content"}:
                row.update(status=outcome, reason=run.get("reason") or outcome)
            if final is not None:
                quality = {page["frame"]: page for page in
                           read_json(final / "pdf-quality.json").get("pages", [])}
                row["quality_status"] = run.get("quality_status")
                try:
                    pages = sorted(read_rows(final / "pages.json"), key=lambda item: item["page"])
                except (OSError, ValueError, KeyError, TypeError):
                    row.update(status="not_generated", reason="invalid_pages_manifest")
                if outcome == "successful" or (not outcome and run.get("pdf")):
                    try:
                        source = final / "slides.pdf"
                        count = len(PdfReader(source).pages)
                        if not pages or count != len(pages):
                            raise ValueError("PDF page count does not match pages.json")
                        if any(not (final / item["image"]).is_file() for item in pages):
                            raise ValueError("Missing exported page PNG")
                    except (OSError, PdfReadError, ValueError, KeyError):
                        row.update(status="not_generated", reason="missing_or_invalid_pdf_or_pages")
                    else:
                        name = f"分课PDF/{index:03d}_{label}_{start.replace(' ', '_').replace(':', '-') or lesson['id']}.pdf"
                        copy(source, name)
                        pdfs.append((f"{label}  {start or title}", name, files[name]))
                        row.update(status="successful", reason="", pdf=name, page_count=count, first_course_page=total+1)
                        total += count

                for item in pages:
                    source = final / item["image"]
                    if not source.is_file():
                        continue
                    if row["status"] == "successful":
                        selected += 1
                        prefix = f"审核图片/{selected:03d}"
                    else:
                        prefix = f"待审核候选/{index:03d}"
                    name = f"{prefix}_{label}_P{item['page']:02d}_{timestamp_name(item['time'])}.png"
                    copy(source, name)
                    assessment = quality.get(item["frame"], {})
                    image_rows.append(dict(details, image=name, page=item["page"], frame=item["frame"],
                                           timestamp_seconds=item["time"], source_image=str(source.resolve()),
                                           quality_status=assessment.get("quality_status"),
                                           reason=assessment.get("quality_reason") or row["reason"]))

                pending = {}
                rejected = []
                for candidate in rejected_frames(final, {item["frame"] for item in pages}):
                    frame = candidate["frame"]
                    name = f"剔除候选/{index:03d}_{label}_F{frame:07d}.png"
                    target = self.folder / name
                    signature = run.get("signature", {})
                    stamp = [signature.get("video"), signature.get("crop"), frame]
                    saved = previous.get("files", {}).get(name)
                    if saved and saved[:-1] == stamp and target.is_file():
                        candidate["time"] = saved[-1]
                    elif video.is_file():
                        pending[frame] = candidate, target
                    candidate["name"] = name
                    candidate["stamp"] = stamp
                    rejected.append(candidate)
                candidates.append((video, final, run.get("signature", {}), details, rejected, pending))
            lessons.append(row)

        merged = self.folder / "整门课程.pdf"
        inputs = [[title, name, stamp] for title, name, stamp in pdfs]
        if pdfs and (previous.get("pdfs") != inputs or not merged.is_file()):
            writer = PdfWriter()
            for title, name, _ in pdfs:
                first_page = len(writer.pages)
                writer.append(str(self.folder / name), import_outline=False)
                writer.add_outline_item(title=title, page_number=first_page)
            temp = merged.with_suffix(".tmp")
            writer.write(str(temp))
            temp.replace(merged)
        elif not pdfs and previous.get("pdfs"):
            merged.unlink(missing_ok=True)

        for video, final, signature, details, rejected, pending in candidates:
            if pending:
                extract_rejected(video, final, signature, pending)
            for candidate in rejected:
                name = candidate["name"]
                saved = previous.get("files", {}).get(name, [])
                available = candidate["frame"] in pending or (
                    saved[:-1] == candidate["stamp"] and (self.folder / name).is_file()
                )
                if available:
                    files[name] = candidate["stamp"] + [candidate["time"]]
                image_rows.append(dict(details, image=name if available else "", page="", frame=candidate["frame"],
                                       timestamp_seconds=candidate["time"], source_image="",
                                       reason="; ".join(sorted(candidate["reasons"]))))

        write_csv(self.folder / "图片与录像对应.csv", IMAGE_COLUMNS, image_rows)
        write_csv(self.folder / "课次目录.csv", LESSON_COLUMNS, lessons)
        write_csv(self.folder / "未生成PDF.csv", LESSON_COLUMNS, (row for row in lessons if row["status"] != "successful"))
        for name in previous.get("files", {}).keys() - files.keys():
            target = self.folder / name
            if target.parent.parent == self.folder and target.parent.name in {"审核图片", "剔除候选", "待审核候选", "分课PDF"}:
                target.unlink(missing_ok=True)
        write_json(self.state_path, {"files": files, "pdfs": inputs})
        return len(pdfs), total

