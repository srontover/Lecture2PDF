"""Match source-video and extracted images to independently rendered reference slides."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from lecture2pdf.export import write_json
from lecture2pdf.ocr import normalized, windows_ocr


def pixels(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def descriptor(picture):
    # Remove broad luminance and background texture to emphasize text and diagram shapes.
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    scaled = cv2.resize(gray, (192, 144), interpolation=cv2.INTER_AREA).astype(np.float32)
    edges = scaled - cv2.GaussianBlur(scaled, (0, 0), 1.15)
    edges = np.abs(edges)
    edges = cv2.GaussianBlur(edges, (0, 0), 0.75)
    feature = edges.ravel()
    feature = feature - feature.mean()
    return feature / max(0.0001, np.linalg.norm(feature))


class Matcher:
    def __init__(self, reference, threshold, margin):
        files = sorted(reference.glob("*.png"))
        if not files:
            raise ValueError("No rendered reference pages")
        self.features = np.stack([descriptor(pixels(path)) for path in files])
        self.ids = np.array([int(path.stem) for path in files])
        self.threshold, self.margin = threshold, margin

    def match(self, picture):
        scores = self.features @ descriptor(picture)
        order = np.argsort(-scores)[:3]
        best = order[0]
        accepted = scores[best] >= self.threshold and (len(order) == 1 or scores[best]-scores[order[1]] >= self.margin)
        return (int(self.ids[best]) if accepted else None,
                [{"page": int(self.ids[i]), "score": round(float(scores[i]), 4)} for i in order])


def raw_timeline(cache, matcher):
    result = []
    for path in cache:
        with np.load(path) as item:
            match, candidates = matcher.match(item["pixels"])
            result.append({"time": float(item["time"]), "page": match, "candidates": candidates})
    return result


def read_presentation(path):
    if path is None:
        return {}
    with ZipFile(path) as deck:
        files = [n for n in deck.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
        result = {}
        for n in files:
            root = ET.fromstring(deck.read(n))
            result[int(Path(n).stem[5:])] = normalized("".join(
                element.text or "" for element in root.iter() if element.tag.endswith("}t")
            ))
        return result


def character_coverage(ground_truth, extracted):
    if not ground_truth:
        return None
    # Coverage measures character inventory only. Position and duplication of full lines are separate.
    characters = Counter(ground_truth)
    seen = Counter(extracted)
    return sum((characters & seen).values()) / len(ground_truth)


def compare(result, matcher, reference_ids, page_text, review_overrides, ocr):
    pages = json.loads((result / "pages.json").read_text(encoding="utf-8"))
    extracted = [result / page["image"] for page in pages]
    texts = [tuple(page["ocr"]) for page in pages]
    if ocr and not any(texts):
        for index in range(0, len(extracted), 30):
            texts[index:index+30] = windows_ocr(extracted[index:index+30], "zh-CN")
    matched = []
    seen = set()
    duplicate_pages = []
    for page, image, lines in zip(pages, extracted, texts, strict=True):
        match, candidates = matcher.match(pixels(image))
        key = str(page["page"])
        if key in review_overrides:
            match = review_overrides[key]
        if match in seen:
            duplicate_pages.append(page["page"])
        if match is not None:
            seen.add(match)
        expected = page_text.get(match)
        coverage = character_coverage(expected, "".join(lines)) if expected and ocr else None
        matched.append({"output_page": page["page"], "time": page["time"], "reference_page": match,
                        "candidates": candidates, "ocr_coverage": coverage})
    reference = set(reference_ids)
    effective = [row for row in matched if row["reference_page"] in reference]
    # Compare first appearances to the order seen during the video, independently of the deck order.
    ranks = {page: index for index, page in enumerate(reference_ids)}
    order = list(dict.fromkeys(ranks[row["reference_page"]] for row in effective))
    total_pairs = len(order)*(len(order)-1)//2
    correct_pairs = sum(value < following for index, value in enumerate(order) for following in order[index+1:])
    coverages = [row["ocr_coverage"] for row in effective if row["ocr_coverage"] is not None]
    missing = [page for page in reference_ids if page not in seen]
    uncertain = [row for row in matched if row["reference_page"] not in reference]
    write_json(result / "matched.json", matched)
    write_json(result / "missed.json", missing)
    write_json(result / "duplicate_outputs.json", duplicate_pages)
    write_json(result / "unmatched.json", uncertain)
    run = json.loads((result / "run.json").read_text(encoding="utf-8"))
    return {"pages": len(pages), "confirmed_effective_outputs": len(effective), "references": len(reference_ids),
            "recall": len(seen & reference)/len(reference_ids) if reference_ids else None,
            "precision": len(effective)/len(pages) if pages else None, "repeat_rate": len(duplicate_pages)/len(pages) if pages else None,
            "order_pair_accuracy": correct_pairs/total_pairs if total_pairs else None,
            "ocr_character_coverage": sum(coverages)/len(coverages) if coverages else None,
            "unmatched_outputs": len(uncertain), **run["resources"], "ocr_device": run["ocr_device"]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--rendered", required=True, type=Path)
    parser.add_argument("--pptx", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--reviewed", type=Path, help="Reviewed reference IDs in playback order and optional matching overrides")
    parser.add_argument("--windows-ocr", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.42)
    parser.add_argument("--margin", type=float, default=0.03)
    args = parser.parse_args()
    matcher = Matcher(args.rendered, args.threshold, args.margin)
    if args.cache:
        timeline = raw_timeline(sorted(args.cache.glob("*.npz")), matcher)
        write_json(args.result / "raw_reference_matches.json", timeline)
    if not args.reviewed:
        return
    reviewed = json.loads(args.reviewed.read_text(encoding="utf-8"))
    refs = reviewed["references"]
    page_text = read_presentation(args.pptx)
    metrics = {}
    for baseline in ("A", "B", "C"):
        destination = args.result / baseline
        if not (destination / "run.json").exists():
            continue
        if json.loads((destination / "run.json").read_text(encoding="utf-8"))["status"] == "complete":
            overrides = reviewed.get("matches", {}).get(baseline, {})
            metrics[baseline] = compare(destination, matcher, refs, page_text, overrides, args.windows_ocr)
    write_json(args.result / "comparison.json", metrics)


if __name__ == "__main__":
    main()

