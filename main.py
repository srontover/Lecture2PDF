from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import threading
from subprocess import TimeoutExpired
from time import perf_counter

import cv2
import psutil

from lecture2pdf.detect import detect
from lecture2pdf.export import export, write_json
from lecture2pdf.ocr import OCR, cache_recognizer
from lecture2pdf.motion import verify_source_motion
from lecture2pdf.progress import ConversionProgress
from lecture2pdf.review_pdf import review_pdf
from lecture2pdf.slide_guard import recording_policy, screen_samples, visibly_empty
from lecture2pdf.video import Video, video_key


ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts"}


@contextmanager
def resources():
    process = psutil.Process()
    stop = threading.Event()
    usage = {"peak_working_set_mib": 0.0, "gpu_utilization": None}
    start = process.cpu_times()
    now = perf_counter()

    def sample():
        while True:
            processes = [process, *process.children(recursive=True)]
            rss = 0
            for member in processes:
                try:
                    rss += member.memory_info().rss
                except psutil.Error:
                    pass
            usage["peak_working_set_mib"] = max(usage["peak_working_set_mib"], rss/2**20)
            if stop.wait(0.2):
                break

    observer = threading.Thread(target=sample, daemon=True)
    observer.start()
    try:
        yield usage
    finally:
        stop.set()
        observer.join()
        end = process.cpu_times()
        elapsed = perf_counter()-now
        usage["wall_seconds"] = round(elapsed, 3)
        usage["python_cpu_seconds"] = round(end.user+end.system-start.user-start.system, 3)
        usage["python_mean_cpu_percent"] = round(100*usage["python_cpu_seconds"]/elapsed, 2)
        usage["peak_working_set_mib"] = round(usage["peak_working_set_mib"], 2)


def classify(path, output, arguments, settings, entry):
    decision, screen, projection = recording_policy(entry, arguments.crop)
    if decision == "no_slides":
        return "no_slide_content", "confirmed_no_slides", "screen", screen
    if decision == "projection":
        return "confirmed", "confirmed_projection", "projection", projection
    if decision == "screen":
        return "confirmed", "confirmed_teacher_screen", "screen", screen
    with Video(path, screen, settings["sample_hz"], arguments.start, arguments.end,
               output / "_cache") as source:
        has_content = next(screen_samples(source.samples()), None) is not None
    if has_content:
        return "needs_review", "screen_content_unconfirmed", "screen", screen
    if projection is not None:
        with Video(path, projection, settings["sample_hz"], arguments.start, arguments.end,
                   output / "_cache") as source:
            if next(screen_samples(source.samples()), None) is not None:
                return "needs_review", "empty_screen_projection_candidate", "projection", projection
    if arguments.start != 0 or arguments.end is not None:
        return "needs_review", "blank_partial_recording", "screen", screen
    if screen is not None:
        with Video(path, None, settings["sample_hz"], 0, None, output / "_cache") as source:
            if next(screen_samples(source.samples()), None) is not None:
                return "needs_review", "blank_crop_only", "screen", screen
    return "no_slide_content", "blank_sampled_regions", "screen", screen


def extract(path, output, arguments, settings, entry=None):
    output.mkdir(parents=True, exist_ok=True)
    progress = ConversionProgress(output, getattr(arguments, "processing_progress", False))
    progress.report("prepare")
    status, region = "confirmed", "screen"
    crop = arguments.crop
    cache = output / "_cache"
    root = output
    reason = "direct_input"
    if entry is not None:
        decision, screen, projection = recording_policy(entry, arguments.crop)
        if arguments.auto_slides and decision == "auto":
            if entry.get("source_role") == "classroom_camera" or path.stem.endswith("-classroom_camera"):
                write_json(root / "lecture-status.json", {"status": "needs_review", "reason": "classroom_camera"})
                print(f"{path.name}: needs_review (classroom_camera)", flush=True)
                return 0
            status, reason, region, crop = "needs_review", "screen_content_unconfirmed", "screen", screen
        else:
            status, reason, region, crop = classify(path, output, arguments, settings, entry)
        if status == "no_slide_content":
            write_json(root / "lecture-status.json", {"status": status, "reason": reason})
            print(f"{path.name}: {status} ({reason})", flush=True)
            return 0
    if status == "needs_review" and not arguments.auto_slides:
        output = root / "candidates"
        output.mkdir(exist_ok=True)
    based_on = {"video": video_key(path), "crop": crop, "start": arguments.start,
                "end": arguments.end, "config": settings, "ocr": arguments.ocr,
                "language": arguments.language, "version": 10 if arguments.auto_slides else 9,
                "review_pdf": arguments.auto_slides,
                "guard": status, "region": region}
    outcomes = {}
    remaining = []
    for name in dict.fromkeys(arguments.baselines):
        destination = output / name
        manifest = destination / "run.json"
        signature = {**based_on, "baseline": name}
        if not arguments.force and manifest.exists():
            existing = json.loads(manifest.read_text(encoding="utf-8"))
            required = ["pages.json", "duplicates.json", "review.json", "timestamps.csv"]
            if arguments.auto_slides:
                required.append("pdf-quality.json")
            if existing.get("pdf"):
                required.append("slides.pdf")
            if (existing.get("signature") == signature and existing.get("status") == "complete"
                    and all((destination / filename).is_file() for filename in required)):
                outcomes[name] = {"status": existing["lecture_outcome"], "reason": existing["reason"],
                                  "quality_status": existing.get("quality_status"),
                                  "pdf": (destination / "slides.pdf").relative_to(root).as_posix()
                                  if existing.get("pdf") else None}
                print(f"{name}: already complete", flush=True)
                continue
        remaining.append((name, destination, manifest, signature))
    def publish():
        result = "successful"
        for category in ("failed", "needs_review"):
            if any(record["status"] == category for record in outcomes.values()):
                result = category
                break
        why = next((record["reason"] for record in outcomes.values() if record["status"] == result), reason)
        write_json(root / "lecture-status.json", {"status": result, "reason": why, "region": region,
                   "crop": crop, "baselines": outcomes})
        print(f"{path.name}: {result} ({why})", flush=True)

    if not remaining:
        publish()
        return 0
    with Video(path, crop, settings["sample_hz"], arguments.start,
               arguments.end, cache) as video:
        sample_time = perf_counter()
        with resources() as sample_usage:
            # Probe only as far as needed for the blank-recording guard.
            # The detector will build or reuse the rest of the cache.
            has_signal = True
            if arguments.auto_slides and crop is None and arguments.start == 0 and arguments.end is None:
                samples = progress.track(video.samples(), "probe", len(video.indices))
                try:
                    has_signal = any(not visibly_empty(sample) for sample in samples)
                finally:
                    samples.close()
        frames_sampled = len(video.indices)
        if arguments.auto_slides and not has_signal and crop is None and arguments.start == 0 and arguments.end is None:
            write_json(root / "lecture-status.json", {"status":"no_slide_content","reason":"blank_full_recording"})
            print(f"{path.name}: no_slide_content (blank_full_recording)", flush=True)
            return 0
        write_json(output / "sampling.json", {"frames": frames_sampled, "width": video.width,
                   "height": video.height, "crop": list(video.crop), "source_fps": video.fps,
                   "backend": video.capture.getBackendName(), "analysis_device": "cpu",
                   "resource": sample_usage, "timing_scope": "initial_signal_probe"})
        print(f"{path.name}: {frames_sampled} scheduled samples, initial probe {perf_counter()-sample_time:.2f}s", flush=True)

        def candidate_samples():
            samples = progress.track(video.samples(), "scan", frames_sampled)
            return screen_samples(samples) if entry is not None else samples

        def verify_motion(targets, hard):
            progress.report("motion")
            return verify_source_motion(video, targets, settings, hard)

        failures = 0
        for name, destination, manifest, signature in remaining:
            destination.mkdir(exist_ok=True)
            try:
                with resources() as usage:
                    engine = None
                    if name == "C":
                        engine = OCR(arguments.ocr, settings["device"], arguments.language)
                        # Candidate collection is visual and uses the same sampled video as A and B.
                        provisional, removed, _ = detect(candidate_samples(), "B", {**settings, "stabilize_motion": False})
                        frames = [page.sample.frame for page in provisional]
                        frames += [item["frame"] for item in removed]
                        recognize = cache_recognizer(video, engine, frames)
                    else:
                        recognize = None
                    pages, duplicates, review = detect(
                        candidate_samples(), name, settings, recognize,
                        verify_motion=verify_motion,
                    )
                    admitted = status == "confirmed"
                    run_reason = reason
                    quality_status = None
                    if arguments.auto_slides:
                        progress.report("review", pages=len(pages))
                        result = review_pdf(pages, video, settings)
                        review_count = sum(row["quality_status"] == "needs_review" for row in result.page_quality)
                        quality_status = "needs_review" if review_count else "confirmed"
                        write_json(destination / "pdf-quality.json", {
                            "candidates": len(pages), "evidence": result.evidence, "actions": result.actions,
                            "quality_status": quality_status, "review_pages": review_count, "pages": result.page_quality,
                        })
                        pages = result.pages
                        for row in duplicates:
                            row["same_as_candidate"] = row.pop("same_as_output")
                        write_json(destination / "candidate-review.json", review)
                        review = []
                        if admitted or result.evidence["confirmed"]:
                            admitted = True
                            run_reason = reason if status == "confirmed" else "sustained_slide_canvases"
                    make_pdf = admitted and bool(pages)
                    if admitted and not pages:
                        run_reason = "no_valid_pages"
                    progress.report("export", pages=len(pages))
                    export(video, pages, duplicates, review, destination, make_pdf=make_pdf)
                outcome = "successful" if make_pdf else "needs_review"
                outcomes[name] = {"status": outcome, "reason": run_reason, "quality_status": quality_status,
                                  "pdf": (destination / "slides.pdf").relative_to(root).as_posix() if make_pdf else None}
                write_json(manifest, {"status": "complete", "signature": signature, "pages": len(pages),
                           "lecture_outcome": outcome, "reason": run_reason, "pdf": make_pdf,
                           "quality_status": quality_status,
                           "duplicates_suppressed": len(duplicates), "review_candidates": len(review),
                           "decoding_device": "cpu", "ocr_device": engine.actual_device if engine else None,
                           "fallback": engine.fallback if engine else None, "resources": usage})
                print(f"{name}: {len(pages)} pages in {usage['wall_seconds']:.2f}s", flush=True)
            except (OSError, ValueError, RuntimeError, ImportError, TimeoutExpired, cv2.error) as error:
                write_json(manifest, {"status": "failed", "signature": signature, "error": str(error)})
                print(f"{name}: {error}", file=sys.stderr, flush=True)
                failures += 1
                outcomes[name] = {"status": "failed", "reason": str(error), "pdf": None}
    publish()
    return failures


def convert_recording(task):
    path, key, destination, arguments, settings, entry = task
    try:
        failures = extract(path, destination, arguments, settings, entry)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"{path}: {error}", file=sys.stderr, flush=True)
        failures = 1
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / "lecture-status.json", {"status": "failed", "reason": str(error)})
    record = json.loads((destination / "lecture-status.json").read_text(encoding="utf-8"))
    return failures, {"source": key, **record}


def main():
    cli = ArgumentParser(description="Extract PPT pages from local lecture recordings.")
    cli.add_argument("source", type=Path, help="Video file or directory of already acquired videos")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=ROOT / "config" / "default.json")
    cli.add_argument("--baselines", choices=("A", "B", "C"), nargs="+", default=["B"])
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"))
    cli.add_argument("--ocr", choices=("windows", "rapidocr"), default="windows" if os.name == "nt" else "rapidocr")
    cli.add_argument("--language", default="zh-CN", help="Windows OCR language code")
    cli.add_argument("--crop", type=int, nargs=4, metavar=("X","Y","W","H"))
    cli.add_argument("--sample-hz", type=float)
    cli.add_argument("--start", type=float, default=0)
    cli.add_argument("--end", type=float)
    cli.add_argument("--force", action="store_true")
    cli.add_argument("--slide-plan", type=Path, help="Enable cautious batch triage with per-video decisions and crops")
    cli.add_argument("--auto-slides", action="store_true", help="Confirm slide content and remove visual artifacts before exporting a review PDF")
    cli.add_argument("--jobs", type=int, default=1, help="Number of local recordings to convert concurrently")
    cli.add_argument("--processing-progress", action="store_true", help="Record live processing progress in the output directory")
    arguments = cli.parse_args()
    if arguments.jobs < 1:
        cli.error("--jobs must be at least one")
    settings = json.loads(arguments.config.read_text(encoding="utf-8-sig"))
    if arguments.device is not None:
        settings["device"] = arguments.device
    if arguments.sample_hz is not None:
        settings["sample_hz"] = arguments.sample_hz
    if settings["stable_samples"] < 1:
        cli.error("stable_samples must be at least one")
    paths = [arguments.source] if arguments.source.is_file() else sorted(
        p for p in arguments.source.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if not paths:
        cli.error("No video files found")
    plan = None
    if arguments.slide_plan:
        plan = json.loads(arguments.slide_plan.read_text(encoding="utf-8-sig"))
        if not isinstance(plan, dict) or any(not isinstance(entry, dict) for entry in plan.values()):
            cli.error("Slide plan must be an object mapping video paths to decision objects")
    tasks = []
    for path in paths:
        single_file = arguments.source.is_file()
        key = path.name if single_file else path.relative_to(arguments.source).as_posix()
        destination = arguments.output if single_file else arguments.output / key
        entry = (plan or {}).get(key, {}) if arguments.auto_slides or plan is not None else None
        tasks.append((path, key, destination, arguments, settings, entry))
    if arguments.jobs == 1 or len(tasks) == 1:
        results = list(map(convert_recording, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(arguments.jobs, len(tasks))) as pool:
            results = list(pool.map(convert_recording, tasks))
    failures = sum(failed for failed, _ in results)
    batch = [record for _, record in results]
    counts = {status: sum(row["status"] == status for row in batch)
              for status in ("successful", "no_slide_content", "needs_review", "failed")}
    write_json(arguments.output / "batch-summary.json", {"counts": counts, "recordings": batch})
    print("Recordings: " + ", ".join(f"{kind}={count}" for kind, count in counts.items()), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())

