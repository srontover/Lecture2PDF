"""Compare slides at analysis resolution and keep original frames for export."""
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from lecture2pdf.motion import MotionTracker


@dataclass
class Page:
    sample: object
    gray: np.ndarray
    hash: np.ndarray
    start: float
    end: float
    text: tuple = ()
    brief: bool = False


def gray(pixels):
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)


def phash(image):
    thumbnail = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    coefficients = cv2.dct(thumbnail.astype(np.float32))[:8, :8].ravel()[1:]
    return coefficients > np.median(coefficients)


def changes(left, right, pixel_delta):
    delta = cv2.absdiff(left, right)
    if not cv2.countNonZero(delta):
        return 1.0, 0.0
    return structural_similarity(left, right, data_range=255), float(np.mean(delta >= pixel_delta))


def changed_area(left, right, pixel_delta):
    delta = cv2.absdiff(left, right)
    if pixel_delta <= 0 and not cv2.countNonZero(delta):
        return 0.0
    return np.count_nonzero(delta >= pixel_delta) / delta.size


def page_changed(left, right, settings, baseline):
    area = changed_area(left, right, settings["pixel_delta"])
    whole = area >= settings["change_area"]
    local = baseline != "A" and area >= settings["local_area"]
    # A rejected area cannot be changed by the SSIM result.
    if not (whole or local):
        return False
    score = structural_similarity(left, right, data_range=255)
    return (whole and score < settings["change_ssim"]
            or local and score < settings["local_ssim"])


def almost_black(image):
    # If both samples of the percentile interpolation are at least 15,
    # there is no need to partition the image.
    rank = int(.95 * (image.size - 1))
    if cv2.countNonZero(cv2.compare(image, 15, cv2.CMP_LT)) <= rank:
        return False
    return np.percentile(image, 95) < 15


def describe(sample):
    image = gray(sample.pixels)
    return Page(sample, image, phash(image), sample.time, sample.time)


def detect(samples, baseline, settings, recognize=None, verify_motion=None):
    if baseline == "B" and settings.get("stabilize_motion", False):
        tracker = MotionTracker(settings)
        pages, duplicates, review = _detect(tracker.observe(samples), baseline, settings, recognize)
        targets = {page.sample.frame: tracker.targets[page.sample.frame]
                   for page in pages if page.sample.frame in tracker.targets}
        if verify_motion is not None:
            hard_targets = {page.sample.frame: tracker.hard_targets[page.sample.frame]
                            for page in pages if page.sample.frame in tracker.hard_targets}
            if targets or hard_targets:
                targets = verify_motion({**targets, **hard_targets}, hard_targets.keys())
        pages, duplicates, review = refine_motion(pages, duplicates, review, targets)
        if tracker.settled:
            return recover_stable_content(pages, duplicates, review, tracker.settled, settings)
        return pages, duplicates, review
    return _detect(samples, baseline, settings, recognize)


def refine_motion(pages, duplicates, review, targets):
    if not targets:
        return pages, duplicates, review
    by_frame, frames, adjustments = {}, [], []
    for index, page in enumerate(pages, 1):
        sample = targets.get(page.sample.frame, page.sample)
        frames.append(sample.frame)
        if sample.frame != page.sample.frame:
            adjustments.append({"reason": "motion_settled", "original_candidate": index,
                                "time": page.sample.time, "settled_time": sample.time,
                                "original_frame": page.sample.frame, "settled_frame": sample.frame})
        if sample.frame in by_frame:
            retained = by_frame[sample.frame]
            retained.end = max(retained.end, page.end)
        elif sample.frame == page.sample.frame:
            by_frame[sample.frame] = page
        else:
            replacement = describe(sample)
            replacement.start = page.start
            replacement.end = max(page.end, sample.time)
            by_frame[sample.frame] = replacement
    if not adjustments:
        return pages, duplicates, review
    ordered = sorted(by_frame)
    output_indices = {frame: number for number, frame in enumerate(ordered, 1)}
    index_map = {index: output_indices[frame] for index, frame in enumerate(frames, 1)}
    for row in duplicates:
        row["same_as_output"] = index_map[row["same_as_output"]]
    remapped = []
    for row in review:
        row = {**row, "candidate": index_map[row["candidate"]]}
        if "previous" in row:
            row["previous"] = index_map[row["previous"]]
            if row["previous"] == row["candidate"]:
                continue
        remapped.append(row)
    for adjustment in adjustments:
        adjustment["candidate"] = index_map[adjustment["original_candidate"]]
    return [by_frame[frame] for frame in ordered], duplicates, remapped + adjustments


# A one-pixel tolerance suppresses edge shifts while preserving new strokes.
_CONTENT_KERNEL = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def structural_delta(left, right, threshold):
    dark = cv2.subtract(cv2.erode(left, _CONTENT_KERNEL), right)
    light = cv2.subtract(right, cv2.dilate(left, _CONTENT_KERNEL))
    return cv2.compare(cv2.max(dark, light), threshold, cv2.CMP_GE)


def recover_stable_content(pages, duplicates, review, settled, settings):
    """Recover local changes from proven plateaus without changing baseline cuts."""
    if not pages:
        return pages, duplicates, review
    min_pixels = settings.get("content_min_pixels", 72)
    min_span = settings.get("content_min_span", 24)
    threshold = settings.get("content_pixel_delta", 14)
    max_area = settings.get("content_max_area", .035)
    min_edges = settings.get("content_min_edge_pixels", 24)
    edge_margin = settings.get("content_edge_margin", .10)
    edge_fraction = settings.get("content_edge_fraction", .95)
    prior_index = 0
    additions = []
    last = pages[0]
    for sample in settled:
        if sample.frame <= pages[0].sample.frame:
            continue
        while prior_index + 1 < len(pages) and pages[prior_index + 1].sample.frame <= sample.frame:
            prior_index += 1
            last = pages[prior_index]
        image = gray(sample.pixels)
        mask = structural_delta(last.gray, image, threshold)
        count = cv2.countNonZero(mask)
        if not min_pixels <= count <= max_area * mask.size:
            continue
        _, _, width, height = cv2.boundingRect(mask)
        if max(width, height) < min_span:
            continue
        # A thin strip at one outer edge is weak evidence of new slide content.
        # Count the pixels because the cursor can widen the bounding box.
        margin_y, margin_x = (max(1, round(size * edge_margin)) for size in mask.shape)
        strips = (mask[:margin_y], mask[-margin_y:], mask[:, :margin_x], mask[:, -margin_x:])
        if edge_margin and max(cv2.countNonZero(strip) for strip in strips) >= count * edge_fraction:
            continue
        # A disappearing overlay exposes the background but adds few new edges.
        previous_edges = cv2.morphologyEx(last.gray, cv2.MORPH_GRADIENT, _CONTENT_KERNEL)
        current_edges = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, _CONTENT_KERNEL)
        new_edges = cv2.subtract(current_edges, cv2.dilate(previous_edges, _CONTENT_KERNEL))
        if cv2.countNonZero(cv2.compare(new_edges, threshold, cv2.CMP_GE)) < min_edges:
            continue
        if any(cv2.countNonZero(structural_delta(page.gray, image, threshold)) < min_pixels
               for page in pages[max(0, prior_index-1):prior_index+2]):
            continue
        last = Page(sample, image, phash(image), sample.time, sample.time)
        additions.append(last)

    if not additions:
        return pages, duplicates, review
    ordered = sorted(pages + additions, key=lambda page: page.sample.frame)
    indices = {page.sample.frame: i for i, page in enumerate(ordered, 1)}
    remap = {i: indices[page.sample.frame] for i, page in enumerate(pages, 1)}
    duplicates = [{**row, "same_as_output": remap[row["same_as_output"]]} for row in duplicates]
    review = [{**row, **{key: remap[row[key]] for key in ("candidate", "previous") if key in row}}
              for row in review]
    review.extend({"candidate": indices[page.sample.frame], "time": page.sample.time,
                   "reason": "stable_local_content"} for page in additions)
    return ordered, duplicates, review


def _detect(samples, baseline, settings, recognize=None):
    pages, duplicates, review = [], [], []
    current = pending = None
    hits = 0

    def close(page):
        if page is None:
            return
        if recognize:
            page.text = recognize(page.sample.frame)
        if baseline == "A":
            pages.append(page)
            return
        for previous_id, previous in enumerate(pages, 1):
            if np.count_nonzero(previous.hash != page.hash) > settings["duplicate_hash"]:
                continue
            score, area = changes(previous.gray, page.gray, settings["pixel_delta"])
            if score >= settings["duplicate_ssim"] and area <= settings["duplicate_area"]:
                if previous.text and page.text and previous.text[0] != page.text[0]:
                    continue
                duplicates.append({"time": page.start, "frame": page.sample.frame,
                                   "same_as_output": previous_id, "ssim": score})
                return
        if page.brief:
            review.append({"candidate": len(pages)+1, "time": page.start, "reason": "brief_visual_change"})
        if pages:
            prior = pages[-1]
            score, area = changes(prior.gray, page.gray, settings["pixel_delta"])
            previous_body, body = set(prior.text[1:]), set(page.text[1:])
            same_title = bool(prior.text and page.text and prior.text[0] == page.text[0])
            if score >= settings["candidate_ssim"] or (same_title and previous_body <= body):
                review.append({"previous": len(pages), "candidate": len(pages)+1,
                               "time": page.start, "ssim": score, "changed_area": area,
                               "reason": "text_added" if same_title and previous_body < body else "similar_visual_content"})
        pages.append(page)

    for sample in samples:
        incoming = describe(sample)
        if settings.get("skip_black", False) and almost_black(incoming.gray):
            continue
        if current is None:
            current = incoming
            continue
        if not page_changed(current.gray, incoming.gray, settings, baseline):
            current.end = sample.time
            pending = None
            hits = 0
            continue
        if baseline == "A":
            close(current)
            current = incoming
            continue
        if pending is not None:
            delta = changed_area(pending.gray, incoming.gray, settings["pixel_delta"])
            if (delta < settings["change_area"] or
                    structural_similarity(pending.gray, incoming.gray, data_range=255) >= settings["stable_ssim"]):
                hits += 1
                pending.end = sample.time
            else:
                if settings.get("keep_brief", False):
                    entry_ssim, entry_area = changes(current.gray, pending.gray, settings["pixel_delta"])
                    exit_ssim, exit_area = changes(pending.gray, incoming.gray, settings["pixel_delta"])
                    if max(entry_ssim, exit_ssim) < settings["brief_ssim"] and min(entry_area, exit_area) > settings["brief_area"]:
                        close(current)
                        pending.brief = True
                        close(pending)
                        current, pending, hits = incoming, None, 0
                        continue
                pending, hits = incoming, 1
        else:
            pending, hits = incoming, 1
        if hits >= settings["stable_samples"]:
            close(current)
            current, pending, hits = pending, None, 0
    close(current)
    if pending:
        # Retain the final candidate even if the source ends before it can stabilize.
        close(pending)
    return pages, duplicates, review

