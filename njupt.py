"""Collect NJUPT recordings from a course list filtered in a normal browser session."""
from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit

from course_output import CourseOutput, recordings
from download_monitor import download_media
from lecture2pdf.export import write_json
from pdf_pipeline import PdfPipeline, exclusive_output, read_json, valid_pdf


ORIGIN = "https://njupt.smartclass.cn"
CATALOG = ORIGIN + "/UserSpace/CourseList.aspx"
ITEMS = ".vClassSectionCenter a.h4Click"
NEXT = "#pageToolbar .js-page-next"
NEXT_DISABLED = ".disabled,.ui-pager-disabled,.ui-paging-disable,[aria-disabled=true]"
TRACKS = """() => [1, 2, 3, 4].flatMap(number => {
    const players = Array.from(document.querySelectorAll(
        'video[id="Video' + number + '"], video[id="Video' + number + 'New"], ' +
        'video[id="Video' + number + '_html5_api"], video[id="Video' + number + 'New_html5_api"]'));
    const wrapper = document.querySelector('.video' + number + '[data-src]');
    const sources = players.filter(Boolean).flatMap(v => [v.currentSrc, v.getAttribute('src'),
      ...Array.from(v.querySelectorAll('source'), source => source.getAttribute('src'))]);
    sources.push(wrapper?.getAttribute('data-src'));
    const source = sources.filter(Boolean).map(s => new URL(s, location.href))
      .find(u => /^https?:$/.test(u.protocol) && !u.username && !u.password);
    return source ? [{number, url: source.href}] : [];
})"""
PROJECT = Path(__file__).resolve().parent
PDF_CONFIG = PROJECT / "config" / "review-sensitive-stable-content.json"


def converter_revision():
    files = [PROJECT / "main.py", PDF_CONFIG, *sorted((PROJECT / "lecture2pdf").glob("*.py"))]
    return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()


def existing_conversion(path, destination, identity):
    """Reuse matching manifests from both the single-file and prior directory CLI."""
    config = {**read_json(PDF_CONFIG), "device": "cpu"}
    signature = {"video": identity, "crop": None, "start": 0, "end": None, "config": config,
                 "ocr": "windows" if os.name == "nt" else "rapidocr", "language": "zh-CN",
                 "version": 10, "review_pdf": True, "guard": "needs_review", "region": "screen", "baseline": "B"}
    # Baseline B does not construct the optional OCR engine. Older batches
    # recorded 'auto' in this field while running the same CPU detector.
    automatic = {**signature, "config": {**config, "device": "auto"}}
    root = destination.parent.parent
    for location in (destination, destination.parent / path.name, root / "review-pdf-full" / path.name):
        final = location / "B"
        manifest = read_json(final / "run.json")
        status = manifest.get("lecture_outcome")
        if (manifest.get("status") == "complete" and manifest.get("signature") in (signature, automatic)
                and all((final / name).is_file() for name in
                        ("pages.json", "duplicates.json", "review.json", "timestamps.csv", "pdf-quality.json"))):
            if status == "successful" and manifest.get("pdf") and valid_pdf(final / "slides.pdf"):
                return status, final / "slides.pdf"
            if status in {"needs_review", "no_slide_content"}:
                return status, location / "lecture-status.json"
    return None


def recording_id(link):
    url = urlsplit(link)
    if (f"{url.scheme}://{url.netloc}" != ORIGIN
            or url.path.casefold() != "/playpages/video.aspx"):
        return None
    values = parse_qs(url.query).get("NewID", [])
    if len(values) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", values[0]):
        return None
    return values[0]


def pick_track(tracks):
    for number in (1, 2, 3, 4):
        for track in tracks:
            if track["number"] == number:
                return "teacher_screen" if number == 1 else "classroom_camera", track["url"]
    return None, None


def catalog_items(page):
    page.locator(ITEMS).first.wait_for(state="visible", timeout=12000)
    result, fingerprints = {}, set()
    while True:
        rows = page.locator(ITEMS).evaluate_all(
            "nodes => nodes.map(n => [n.href, n.textContent.trim()])"
        )
        fingerprint = tuple(link for link, _ in rows)
        if not rows or fingerprint in fingerprints:
            raise RuntimeError("The course list did not advance to a new page")
        fingerprints.add(fingerprint)
        for link, title in rows:
            if identifier := recording_id(link):
                result[identifier] = (link, title)
        print(f"Catalogue page {len(fingerprints)}: {len(result)} unique recording(s)", flush=True)
        next_page = page.locator(NEXT)
        if not next_page.count() or next_page.evaluate(
            "(n, selector) => n.matches(selector)", NEXT_DISABLED
        ):
            break
        next_page.click()
        try:
            page.wait_for_function(
                """([selector, old]) => {
                    const rows = Array.from(document.querySelectorAll(selector), n => n.href);
                    return rows.length && JSON.stringify(rows) !== JSON.stringify(old);
                }""",
                arg=[ITEMS, list(fingerprint)],
                timeout=10000,
            )
        except Exception as error:
            raise RuntimeError("The next catalogue page did not load; inventory is incomplete") from error
    if not result:
        raise RuntimeError("No supported NJUPT playback links were visible in this course list")
    return result


def convert_pdf(path, destination):
    try:
        command = [
            sys.executable, str(PROJECT / "pdf_pipeline.py"), str(destination / ".converter.lock"),
            str(PROJECT / "main.py"), str(path), "--output", str(destination),
            "--config", str(PDF_CONFIG),
            "--baselines", "B", "--device", "cpu", "--auto-slides", "--processing-progress",
        ]
        prior_pdf = destination / "B" / "slides.pdf"
        if prior_pdf.exists() and not valid_pdf(prior_pdf):
            command.append("--force")
        job = subprocess.run(command, check=False)
        if job.returncode != 0:
            return "failed"
        outcome = json.loads((destination / "lecture-status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "failed"
    status = outcome.get("status")
    if status == "successful":
        pdf = outcome.get("baselines", {}).get("B", {}).get("pdf")
        return "successful" if pdf and valid_pdf(destination / pdf) else "failed"
    return status if status in {"no_slide_content", "needs_review"} else "failed"


def track_filename(identifier, number, legacy_camera=2):
    if number == 1:
        return f"{identifier}-teacher_screen.mp4"
    if number == legacy_camera:
        return f"{identifier}-classroom_camera.mp4"
    return f"{identifier}-track-{number}-classroom_camera.mp4"


def needs_retry(record, include_camera=False):
    if record["status"] == "camera_only":
        return include_camera
    if record["status"] not in {"saved", "download_failed"}:
        return True
    tracks = record.get("tracks", [])
    if not include_camera:
        tracks = [track for track in tracks if track["role"] == "teacher_screen"]
        if not tracks and record.get("role") == "classroom_camera":
            return False
    return any(track["status"] != "saved" for track in tracks) if tracks else record["status"] != "saved"


def capture(context, items, output, download, playwright_error, playwright_timeout, pipeline=None,
            previous=(), stall=120, attempts=3, include_camera=False):
    videos = output / "videos"
    if download:
        videos.mkdir(exist_ok=True)
    records = {record["id"]: record for record in previous}
    results = []

    def save():
        write_json(output / "recordings.json", list(records.values()))

    for identifier, (link, title) in items.items():
        old = records.get(identifier, {})
        legacy_camera = old.get("legacy_camera", 2)
        if "tracks" not in old and old.get("role") == "classroom_camera":
            legacy_camera = min((n for n in old.get("available_tracks", []) if n > 1), default=2)
        old_tracks = {track["number"]: track for track in old.get("tracks", [])}
        record = {**old, "id": identifier, "title": title}
        player = None
        try:
            player = context.new_page()
            response = player.goto(link, wait_until="domcontentloaded", timeout=18000)
            if response is None or response.status >= 400 or recording_id(player.url) != identifier:
                record["status"] = "playback_unavailable"
                continue
            player.wait_for_function(f"() => ({TRACKS})().length > 0", timeout=12000)
            tracks = player.evaluate(TRACKS)
            if not any(item["number"] == 1 for item in tracks):
                try:
                    player.wait_for_function(
                        f"() => ({TRACKS})().some(item => item.number === 1)", timeout=2500
                    )
                    tracks = player.evaluate(TRACKS)
                except playwright_timeout:
                    pass
            found = {track["number"]: track["url"] for track in tracks
                     if track["number"] in (1, 2, 3, 4) and track.get("url")}
            if not found:
                record["status"] = "media_not_observed"
                continue
            primary = min(found)
            record.update(status="detected", role="teacher_screen" if primary == 1 else "classroom_camera",
                          available_tracks=sorted(found), legacy_camera=legacy_camera)
            if primary != 1 and not include_camera:
                record.pop("reason", None)
                record["status"] = "camera_only"
                if pipeline:
                    pipeline.skip_camera(identifier)
                continue
            if not download:
                continue
            observed = {}
            def save_tracks():
                record["tracks"] = [entry for _, entry in sorted({**old_tracks, **observed}.items())]
                records[identifier] = record
                save()

            record["status"] = "downloading"
            save_tracks()
            selected = sorted(found) if include_camera else [1]
            for number in selected:
                url = found[number]
                role = "teacher_screen" if number == 1 else "classroom_camera"
                path = videos / track_filename(identifier, number, legacy_camera)
                entry = {"number": number, "role": role, "status": "downloading"}
                observed[number] = entry
                save_tracks()
                if pipeline:
                    pipeline.download_started(path.name, title)
                result = download_media(url, path, title=f"{title} / {role} #{number}",
                                        log=output / "download-events.jsonl", attempts=attempts, stall=stall,
                                        on_line=pipeline.download_progress if pipeline else None)
                if pipeline:
                    pipeline.download_finished(path.name, result)
                if result == "saved":
                    entry.update(status="saved", file=path.relative_to(output).as_posix())
                    if pipeline:
                        pipeline.submit(path, title=title, validated=True)
                else:
                    entry.update(status="download_failed", reason=result)
                save_tracks()
            record.pop("file", None)
            record.pop("reason", None)
            record.pop("pdf_status", None)
            for key in ("file", "reason", "pdf_status"):
                if key in observed[primary]:
                    record[key] = observed[primary][key]
            record["status"] = ("saved" if all(t["status"] == "saved" for t in observed.values())
                                else "download_failed")
        except playwright_timeout:
            record["status"] = "media_not_observed"
        except playwright_error:
            record["status"] = "playback_unavailable"
        except OSError:
            record.update(status="download_failed", reason="io_error")
        finally:
            if pipeline and record["status"] in {"download_failed", "media_not_observed", "playback_unavailable"}:
                if not any(entry.get("status") == "download_failed" for entry in record.get("tracks", [])):
                    pipeline.download_finished(identifier, record.get("reason", record["status"]))
            if player is not None:
                try:
                    player.close()
                except playwright_error:
                    pass
            records[identifier] = record
            results.append(record)
            save()
            print(f"{identifier}: {record['status']} {record.get('role', '')}", flush=True)
    if download:
        plan = {}
        for record in records.values():
            for track in record.get("tracks", [record]):
                if "file" in track:
                    plan[Path(track["file"]).name] = {"source_role": track["role"]}
        write_json(output / "slide-plan.json", plan)
        counts = {
            "saved": sum(row["status"] == "saved" for row in results),
            "camera_only": sum(row["status"] == "camera_only" for row in results),
            "failed": sum(row["status"] not in {"saved", "camera_only"} for row in results),
            "camera_only_downloaded": sum(row["status"] == "saved" and row.get("role") == "classroom_camera"
                                          for row in results),
        }
        write_json(output / "download-summary.json", counts)
        print("Download: " + ", ".join(f"{key}={value}" for key, value in counts.items()), flush=True)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download the observed authorized media")
    parser.add_argument("--pdf", action="store_true", help="Automatically process downloaded video with local CPU rules")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pipeline", action="store_true", help="Download and convert continuously in one run")
    mode.add_argument("--convert-only", action="store_true", help="Resume local conversions without opening Chrome")
    mode.add_argument("--organize-only", action="store_true", help="Publish course output from existing results")
    parser.add_argument("--recordings-metadata", action="append", default=[], type=Path,
                        help="Supplement course ordering with a saved recordings.json (repeatable)")
    parser.add_argument("--jobs", type=int, default=3, help="Concurrent PDF conversions (default: 3)")
    parser.add_argument("--include-camera", action="store_true",
                        help="Include classroom camera videos in addition to teacher screen")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Download only unresolved recordings listed in recordings.json")
    parser.add_argument("--stall-seconds", type=int, default=120)
    parser.add_argument("--download-attempts", type=int, default=3)
    args = parser.parse_args()
    if args.pipeline:
        args.download = args.pdf = True
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.convert_only and (args.download or args.pdf or args.retry_failed or args.include_camera):
        parser.error("--convert-only cannot be combined with download options")
    if args.organize_only and (args.download or args.pdf or args.retry_failed or args.include_camera):
        parser.error("--organize-only cannot be combined with download options")
    if args.retry_failed and not args.download:
        parser.error("--retry-failed requires --download")
    if args.stall_seconds < 1 or args.download_attempts < 1:
        parser.error("stall timeout and download attempts must be positive")
    try:
        previous = recordings(args.output / "recordings.json")
        for source in args.recordings_metadata:
            if not source.is_file():
                parser.error(f"Metadata file does not exist: {source}")
            recordings(source)
    except (ValueError, OSError):
        parser.error("Could not read recordings.json")
    if not isinstance(previous, list) or any(
        not isinstance(item, dict) or "id" not in item or "status" not in item for item in previous
    ):
        parser.error("Invalid recordings.json")
    if args.retry_failed:
        unresolved = {item["id"] for item in previous if needs_retry(item, args.include_camera)}
        if not unresolved and not args.pdf:
            print("No unresolved recordings in recordings.json")
            return 0
    if args.pdf and not args.download:
        parser.error("--pdf requires --download")
    if not (args.convert_only or args.organize_only) and importlib.util.find_spec("playwright") is None:
        parser.error("Install requirements-njupt.txt to use the NJUPT collector")
    if args.download and importlib.util.find_spec("yt_dlp") is None:
        parser.error("yt-dlp is required for --download")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        with exclusive_output(args.output / ".pipeline.lock"):
            return run(args, previous, unresolved if args.retry_failed else set())
    except (OSError, ValueError) as error:
        print(f"Could not use the output directory: {error}", file=sys.stderr)
        return 1


def run(args, previous, unresolved):
    course = CourseOutput(args.output, args.recordings_metadata)
    if args.organize_only:
        count, pages = course.refresh()
        print(f"Course output: {count} PDFs, {pages} pages | {course.folder.resolve()}")
        return 0
    titles = {Path(track["file"]).name: item.get("title")
              for item in previous for track in item.get("tracks", [item]) if track.get("file")}
    with ExitStack() as stack:
        pipeline = None
        if args.pdf or args.convert_only:
            pipeline = stack.enter_context(PdfPipeline(args.output, convert_pdf, jobs=args.jobs,
                                                       revision=converter_revision(), existing=existing_conversion,
                                                       publish=course.refresh))
            pipeline.scan(titles)
        code = 0
        if not args.convert_only and (not args.retry_failed or unresolved):
            code = collect(args, previous, unresolved, pipeline)
    return int(bool(code or (pipeline and pipeline.failed)))


def collect(args, previous, unresolved, pipeline):
    from playwright.sync_api import Error, TimeoutError, sync_playwright

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome", headless=False, args=["--no-proxy-server"])
            context = browser.new_context()
            page = context.new_page()
            page.goto(CATALOG, wait_until="domcontentloaded")
            prompt = "In the new Chrome window, sign in and filter the list to one course. Press Enter here when it is visible. "
            while True:
                input(prompt)
                pages = [candidate for candidate in context.pages if candidate.url.split("#")[0].split("?")[0] == CATALOG]
                try:
                    if not pages:
                        raise RuntimeError("The NJUPT course list is not open after sign-in")
                    items = catalog_items(pages[-1])
                    break
                except (Error, RuntimeError) as error:
                    print(str(error) if isinstance(error, RuntimeError)
                          else "Chrome could not read the course list.", file=sys.stderr, flush=True)
                    prompt = "The browser is still open. Return to the first filtered page and press Enter to retry. "
            catalogue = items
            if args.retry_failed:
                missing = unresolved - items.keys()
                items = {key: item for key, item in items.items() if key in unresolved}
                if missing:
                    print(f"{len(missing)} unresolved recording(s) were outside the selected catalogue.")
                if not items:
                    return 1
            if args.download:
                print(f"Found {len(items)} recording(s). First listed: {next(iter(items.values()))[1]}")
                input("Confirm this is the intended course, then press Enter to start the batch. ")
                write_json(args.output / "course-catalogue.json", [
                    {"id": identifier, "title": title} for identifier, (_, title) in catalogue.items()
                ])
                if pipeline:
                    pipeline.publish_course()
            results = capture(context, items, args.output, args.download, Error, TimeoutError, pipeline=pipeline,
                              previous=previous, stall=args.stall_seconds, attempts=args.download_attempts,
                              include_camera=args.include_camera)
            expected_status = "saved" if args.download else "detected"
            return int((args.retry_failed and bool(missing)) or any(
                item["status"] not in {expected_status, "camera_only"}
                for item in results))
    except (Error, OSError, RuntimeError, EOFError) as error:
        if isinstance(error, Error):
            # Browser exceptions may contain session URLs.
            print("Chrome could not complete the NJUPT page operation.", file=sys.stderr)
        else:
            print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
