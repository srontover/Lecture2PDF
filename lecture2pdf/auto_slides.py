"""CPU-only rules for validated lecture slide layouts."""
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SlideProfile:
    starts: float | None
    ends: float | None
    anchors: int
    frames: int
    template: str = "modern-control"

    @property
    def recognized(self):
        minimum_fraction = .65 if self.template == "warm-pillarboxed" else .12
        return self.anchors >= max(3, self.frames * minimum_fraction)

    def as_dict(self):
        return asdict(self)


def image_features(pixels):
    h, w = pixels.shape[:2]
    rail = pixels[h//10:9*h//10, 2:w//24].astype(np.int16)
    red = ((rail[:, :, 2] > 95) & (rail[:, :, 2]-rail[:, :, 1] > 45)
           & (rail[:, :, 2]-rail[:, :, 0] > 45)).mean()
    white = (pixels[:, w//8:7*w//8].min(axis=2) > 190).mean()
    return red, white


def warm_pillarboxed(pixels):
    h, w = pixels.shape[:2]
    if w / h < 1.6:
        return False
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    rows = gray[h//12:11*h//12]
    dark = (rows < 14).mean(axis=0)
    visible = np.flatnonzero(dark < .9)
    if not len(visible):
        return False
    left, right = visible[0] / w, (w-1-visible[-1]) / w
    if not (.105 <= left <= .145 and .105 <= right <= .145 and abs(left-right) < .015):
        return False
    center = pixels[h//7:6*h//7, w//4:3*w//4].astype(np.int16)
    blue, green, red = np.moveaxis(center, 2, 0)
    warm = ((red > 170) & (green > 145) & (red-blue > 25) & (green-blue > 13)).mean()
    return warm > .22


def profile(samples):
    first = last = warm_first = warm_last = None
    anchors = warm_anchors = count = 0
    for sample in samples:
        count += 1
        red, white = image_features(sample.pixels)
        if red > .5 and white > .45:
            first = sample.time if first is None else first
            last = sample.time
            anchors += 1
        elif warm_pillarboxed(sample.pixels):
            warm_first = sample.time if warm_first is None else warm_first
            warm_last = sample.time
            warm_anchors += 1
    modern = SlideProfile(first, last, anchors, count)
    if modern.recognized:
        return modern
    warm = SlideProfile(warm_first, warm_last, warm_anchors, count, "warm-pillarboxed")
    return warm if warm.recognized else modern


def slideshow_samples(samples, layout):
    for sample in samples:
        if layout.starts <= sample.time <= layout.ends:
            if layout.template == "warm-pillarboxed":
                if warm_pillarboxed(sample.pixels):
                    yield sample
                continue
            red, white = image_features(sample.pixels)
            # The same deck uses white, unbranded pages for long proofs.
            if (red > .5 and white > .45) or white > .70:
                yield sample


def ink(pixels):
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    body = gray[h//5:9*h//10, w//12:19*w//20]
    footer = gray[9*h//10:97*h//100, 90*w//100:98*w//100]
    return body < 160, footer < 165


def retain_complete_phases(pages):
    """Merge only consecutive, same-footer frames with strict body-ink containment."""
    kept, merged = [], []
    if not pages:
        return kept, merged
    previous = pages[0]
    body, footer = ink(previous.sample.pixels)
    for current in pages[1:]:
        new_body, new_footer = ink(current.sample.pixels)
        same_footer = (np.count_nonzero(footer) >= 18
                       and np.count_nonzero(footer ^ new_footer) <= 2)
        amount = np.count_nonzero(body)
        removed = np.count_nonzero(body & ~new_body)
        added = np.count_nonzero(new_body & ~body)
        if same_footer and amount >= 45 and removed <= max(3, amount * .018) and added >= 30:
            merged.append({"time": previous.sample.time, "replaced_by": current.sample.time})
        else:
            kept.append(previous)
        previous, body, footer = current, new_body, new_footer
    kept.append(previous)
    return kept, merged
