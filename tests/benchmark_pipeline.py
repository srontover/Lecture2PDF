"""Replay approved recordings through the FIFO and compare to the audited PDFs."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psutil

from download_monitor import media_valid
from lecture2pdf.export import write_json
from lecture2pdf.video import Video
from njupt import convert_pdf, converter_revision
from pdf_pipeline import PdfPipeline


RECORDINGS = {
    "01-dip-duality": "dip-dilation-duality",
    "02-dip-structuring-elements": "dip-structuring-elements",
    "03-autocontrol-lyapunov": "autocontrol-lyapunov",
}


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def compare(result, approved, name):
    actual = json.loads((result / "pages.json").read_text("utf-8"))
    reference = json.loads((approved / name / "pages.json").read_text("utf-8"))
    def contents(root, pages):
        return [(row["time"], digest(root / row["image"])) for row in pages]
    return {
        "pages": len(actual),
        "pdf_equal": digest(result / "slides.pdf") == digest(approved / f"{name}.pdf"),
        "ordered_images_and_timestamps_equal": contents(result, actual) == contents(approved / name, reference),
    }


def measure(root, originals, cached, approved, overlap, delay):
    root.mkdir()
    (root / "videos").mkdir()
    timings = {"download": {}, "pdf": {}}
    fixtures = {}
    for identifier in RECORDINGS:
        source = originals / f"{identifier}.mp4"
        incoming = root / f"{identifier}.part"
        final = root / "videos" / f"{identifier}-teacher_screen.mp4"
        cache = root / "pdfs" / identifier / "_cache"
        # Precompute the cache key with the final path and exact copied metadata.
        shutil.copy2(source, final)
        with Video(final, None, 2, 0, None, cache) as video:
            seed = next((cached / source.name / "_cache").iterdir())
            shutil.copytree(seed, video.cache, dirs_exist_ok=True)
        final.replace(incoming)
        fixtures[identifier] = (source, incoming, final)

    def convert(path, destination):
        row = timings["pdf"][destination.name] = {"start": monotonic() - start}
        try:
            return convert_pdf(path, destination)
        finally:
            row["end"] = monotonic() - start

    with PdfPipeline(root, convert, jobs=3, revision=converter_revision()) as batch:
        start = monotonic()
        for identifier, (source, incoming, final) in fixtures.items():
            row = timings["download"][identifier] = {"start": monotonic() - start}
            batch.download_started(final.name, identifier)
            # Fixed transfer wait plus a real local copy. This keeps the
            # production connection out of the benchmark.
            sleep(delay)
            shutil.copy2(source, incoming)
            incoming.replace(final)
            assert media_valid(final), final
            row["end"] = monotonic() - start
            batch.download_finished(final.name, "saved")
            if overlap:
                batch.submit(final, validated=True)
        if not overlap:
            for _, _, final in fixtures.values():
                batch.submit(final, validated=True)
    timings["wall_seconds"] = monotonic() - start
    assert not batch.failed
    timings["quality"] = {identifier: compare(root / "pdfs" / identifier / "B", approved, name)
                          for identifier, name in RECORDINGS.items()}
    return timings


if __name__ == "__main__":
    evidence, historical, cache_root = map(Path, sys.argv[1:4])
    if sys.platform == "win32":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    evidence.mkdir()
    results = {}
    for name in ("staged", "overlap"):
        results[name] = measure(evidence / name, historical / "three-originals", cache_root,
                                historical / "verified-final", name == "overlap", 20)
        write_json(evidence / "timings.json", results)
