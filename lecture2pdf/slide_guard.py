"""Conservative per-recording triage for screen and projection views."""
import numpy as np


def recording_policy(entry, default_crop):
    decision = entry.get("decision", "auto")
    if decision not in {"auto", "screen", "projection", "no_slides"}:
        raise ValueError(f"Unknown slide decision: {decision}")
    screen = entry.get("screen_crop", default_crop)
    projection = entry.get("projection_crop")
    for crop in (screen, projection):
        if crop is not None and (not isinstance(crop, list) or len(crop) != 4
                                 or any(type(value) is not int for value in crop)):
            raise ValueError("A slide crop must contain four integer source-pixel coordinates")
    if decision == "projection" and projection is None:
        raise ValueError("A confirmed projection requires projection_crop")
    return decision, screen, projection


def visibly_empty(sample):
    # The empty pane can be black or have a nearly black background. Meaningful
    # dark slides, even sparse ones, are sent for review when their pixels differ.
    pixels = sample.pixels.astype(np.int16)
    channel_min = pixels.min(axis=(0, 1))
    channel_max = pixels.max(axis=(0, 1))
    return bool(np.max(channel_max) <= 20 and np.max(channel_max - channel_min) <= 6)


def screen_samples(samples):
    for sample in samples:
        if not visibly_empty(sample):
            yield sample
