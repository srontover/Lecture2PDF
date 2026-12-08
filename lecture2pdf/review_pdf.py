"""Conservative review-PDF admission, obstruction and containment rules."""

from bisect import bisect_right
from dataclasses import dataclass

import cv2
import numpy as np

from lecture2pdf.detect import describe, structural_delta
from lecture2pdf.motion import verify_source_motion
from lecture2pdf.slide_guard import visibly_empty
from lecture2pdf.video import Sample


@dataclass
class QualityResult:
    pages: list
    actions: list
    evidence: dict
    page_quality: list


def edges(gray):
    return cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))


def canvas(gray):
    """Look for a broad flat canvas with small, distributed high-contrast strokes."""
    h, w = gray.shape
    interior = gray[h//12:11*h//12, w//12:11*w//12]
    if min(interior.shape) < 8:
        return False
    histogram = cv2.calcHist([interior], [0], None, [16], [0, 256]).ravel()
    if np.convolve(histogram, np.ones(3), mode="same").max() < .62 * interior.size:
        return False
    detail = edges(interior) > 40
    rows = np.count_nonzero(detail, axis=1)
    return (detail.mean() > .004 and detail.mean() < .28
            and np.count_nonzero(rows > interior.shape[1] * .015) >= 9)


def similar_content(a, b):
    # Strong color shifts can be pedagogical highlighting even at equal luma.
    if cv2.countNonZero(structural_delta(a.gray, b.gray, 18)) > max(36, a.gray.size * .00065):
        return False
    color = cv2.absdiff(a.sample.pixels, b.sample.pixels).max(axis=2)
    return np.count_nonzero(color > 33) <= max(70, a.gray.size * .0012)


def replay_duplicate(a, b):
    if similar_content(a, b):
        return True
    if abs(a.sample.time-b.sample.time) < 2:
        return False
    mask = structural_delta(a.gray,b.gray,18)
    _, _, width, height = cv2.boundingRect(mask)
    h,w = mask.shape
    if width < w*.34 or height < h*.08 or cv2.countNonZero(mask) > mask.size*.0015:
        return False
    smoothed = cv2.absdiff(cv2.GaussianBlur(a.sample.pixels,(5,5),0),
                          cv2.GaussianBlur(b.sample.pixels,(5,5),0)).max(axis=2)
    return (np.count_nonzero(smoothed > 25) <= mask.size*.004
            and np.count_nonzero(smoothed > 45) <= mask.size*.0005)


def icon_band(page):
    """Collect a repeated desktop taskbar only with clustered colored icons."""
    h,w = page.gray.shape
    pixels = page.sample.pixels[-max(4,round(h*.056)):]
    if np.median(cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY)) < 175:
        return None
    saturated = pixels.max(axis=2)-pixels.min(axis=2)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(cv2.inRange(saturated,36,255))
    icons = [box for box in boxes[1:]
             if w*.012 <= box[2] <= w*.038 and pixels.shape[0]*.28 <= box[3] <= pixels.shape[0]*.8
             and box[4] >= box[2]*box[3]*.4]
    if len(icons) >= 4 and np.ptp([x[1] for x in icons]) <= pixels.shape[0]*.27:
        return pixels
    return None


def shared_desktop_band(page, band, references):
    if band is None:
        return False
    for other, other_band in references:
        if other is page or other_band is None:
            continue
        if (np.mean(cv2.absdiff(band,other_band).max(axis=2) < 24) > .91
                and np.mean(cv2.absdiff(page.gray[:-band.shape[0]],other.gray[:-band.shape[0]]) > 40) > .45):
            return True
    return False


def aligned_icons(pixels, *, minimum, columns):
    """Find small colored controls repeated down a narrow column."""
    h, w = pixels.shape[:2]
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(cv2.inRange(chroma, 36, 255))
    icons = [box for box in boxes[1:] if 2 <= box[2] <= 13 and 2 <= box[3] <= 13
             and box[4] >= 5 and h*.08 < box[1] < h*.89 and box[0] < w*.65]
    groups = []
    for x, y, *_ in icons:
        group = next((ys for left, ys in groups if abs(left-x) <= 2), None)
        if group is None:
            group = []
            groups.append((x, group))
        if not group or min(abs(y-prior) for prior in group) >= 4:
            group.append(y)
    return sum(len(ys) >= minimum and max(ys)-min(ys) > h*.14 for _, ys in groups) >= columns


def file_list_surface(gray):
    h, w = gray.shape
    header = gray[:max(4,h//24), w//8:7*w//8]
    body = gray[h//5:4*h//5, w//3:9*w//10]
    return (header > 210).mean() > .64 and (body > 222).mean() > .55


def non_teaching_shell(page, band, references):
    """Require positive desktop or file-list geometry before dropping content."""
    if band is None:
        return None
    gray, pixels = page.gray, page.sample.pixels
    h, w = gray.shape
    # Wallpaper can be colorful slide art too. Require an icon grid in addition
    # to the bottom taskbar and broad saturated background.
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    if (np.mean(chroma[h//8:7*h//8, w//5:4*w//5] > 80) > .45 and not canvas(gray)
            and shared_desktop_band(page, band, references)):
        return "desktop_wallpaper"
    # File lists pair tightly aligned colored icons down the navigation pane
    # with a light pane and a vertical split. Code and document editors can
    # have multiple panes but lack this dense run of navigation icons.
    interior = gray[h//7:5*h//6, :w//3]
    dividers = (cv2.absdiff(interior[:, 1:], interior[:, :-1]) > 5).mean(axis=0)
    if (file_list_surface(gray) and np.max(dividers, initial=0) > .85
            and aligned_icons(pixels[:, :w//3], minimum=7, columns=1)
            and not presentation_inset(gray)):
        return "file_browser"
    surround = gray[h//4:3*h//4, np.r_[w//8:13*w//40, 5*w//8:7*w//8]]
    histogram = np.bincount(surround.ravel() // 8, minlength=32)
    background = int(histogram.argmax()) * 8
    if 200 <= background <= 232 and histogram.max() > .78*surround.size and not presentation_inset(gray):
        _, _, boxes, _ = cv2.connectedComponentsWithStats(cv2.inRange(gray, background+5, 255))
        if any(.20*w < ww < .44*w and .10*h < hh < .30*h and area > .65*ww*hh
               and x < w/2 < x+ww and y < h/2 < y+hh
               for x, y, ww, hh, area in boxes[1:]):
            return "dialog_over_empty_application"
    if np.mean(chroma > 36) > .18 and not presentation_inset(gray):
        detected, corners = cv2.QRCodeDetector().detect(gray)
        if detected:
            x, y, width, height = cv2.boundingRect(corners)
            if .30*w < width < .52*w and .36*h < height < .65*h and x < .30*w:
                return "qr_prompt_in_application"
    return None


def same_non_teaching_surface(page, band, references):
    """Use chrome learned from clear shell frames of this recording."""
    if band is None or presentation_inset(page.gray):
        return None
    gray = page.gray
    h, w = gray.shape
    for other, reason in references:
        delta = cv2.absdiff(gray, other.gray)
        if reason == "desktop_wallpaper":
            edges = delta[h//8:7*h//8, np.r_[:w//8, 7*w//8:w]]
            if (edges < 16).mean() > .92:
                return "desktop_window"
        elif reason == "file_browser":
            header = delta[h//48:h//9, w//8:7*w//8]
            gutter = delta[h//7:5*h//6, w//16:w//4]
            if ((header < 14).mean() > .94 and (gutter < 14).mean() > .69
                    and file_list_surface(gray)):
                return "file_browser"
        elif reason == "qr_prompt_in_application" and (delta < 22).mean() > .87:
            return reason
    return None


def presentation_inset(gray):
    """Look for a large readable canvas paired with a stack of slide previews."""
    h, w = gray.shape
    _, _, boxes, _ = cv2.connectedComponentsWithStats(cv2.inRange(gray, 237, 255))
    previews = [box for box in boxes[1:] if .055*w < box[2] < .16*w and .04*h < box[3] < .16*h
                and box[0] < .13*w and .18*h < box[1] < .91*h and 1.0 < box[2]/box[3] < 2.1]
    if not any(sum(abs(x-other[0]) <= .02*w and abs(width-other[2]) <= .02*w
                   for other in previews) >= 3 for x, _, width, _, _ in previews):
        return False
    for x, y, width, height, _ in boxes[1:]:
        if (.42*w < width < .88*w and .25*h < height < .80*h
                and .13*w < x < .38*w and .16*h < y < .52*h
                and canvas(gray[y:y+height, x:x+width])):
            return True
    return False


def assess_page(page):
    if presentation_inset(page.gray):
        return "needs_review", "presentation_in_application"
    if icon_band(page) is not None or window_rules(page.gray):
        return "needs_review", "application_chrome"
    if canvas(page.gray):
        return "confirmed", "slide_canvas"
    return "needs_review", "visual_content_unconfirmed"


def modal_overlay(gray, background):
    """Require the same underlying picture around a brighter box and a dimming transform."""
    h, w = gray.shape
    corners = np.ones(gray.shape, dtype=bool)
    corners[h//4:3*h//4, w//5:4*w//5] = False
    old, new = background[corners].astype(np.float32), gray[corners].astype(np.float32)
    centered = old - old.mean()
    variance = np.mean(centered**2)
    if variance < 240:
        return False
    scale = float(np.mean(centered * (new-new.mean())) / variance)
    offset = float(new.mean() - scale*old.mean())
    if not .33 < scale < .88 or abs(offset) > 25:
        return False
    fitted = background.astype(np.float32) * scale + offset
    residual = gray.astype(np.float32) - fitted
    if np.mean(np.abs(residual[corners]) < 8) < .963:
        return False
    mask = (residual > 32).astype(np.uint8)
    count, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
    for x,y,ww,hh,area in boxes[1:count]:
        if (.16*w < ww < .72*w and .09*h < hh < .64*h
                and x < w/2 < x+ww and y < h/2 < y+hh and area > .69*ww*hh
                and np.count_nonzero(mask[corners]) < .015*gray.size):
            return True
    return False


def scaled_slide_in_window(gray, references):
    """Recognize editor/desktop frames only when a clean copy explains the inset."""
    h,w = gray.shape
    binary = cv2.inRange(gray, 237, 255)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(binary)
    thumbnails = sum(.055*w < ww < .19*w and .04*h < hh < .19*h and x < .20*w
                     and .15*h < y < .9*h and .9 < (ww/hh)/(w/h) < 1.25
                     and area > ww*hh*.40 for x,y,ww,hh,area in boxes[1:])
    if thumbnails < 2:
        return False
    for x,y,ww,hh,area in boxes[1:]:
        if not (.47*w < ww < .88*w and .46*h < hh < .84*h
                and x > .045*w and y > .075*h and h-y-hh > .075*h
                and abs((ww/hh)/(w/h)-1) < .14 and area > .48*ww*hh):
            continue
        window = gray[y:y+hh,x:x+ww]
        for ref in references:
            shown = cv2.resize(ref.gray,(ww,hh),interpolation=cv2.INTER_AREA)
            if np.mean(cv2.absdiff(shown,window)) < 8 and np.std(shown) > 9:
                return True
    return False


def toolbar_on(gray, clean):
    """A rounded corner strip must explain the change while the slide stays the same."""
    h,w = gray.shape
    delta = clean.astype(np.int16) - gray
    for start,end in ((0,round(w*.43)), (round(w*.57),w)):
        mask = (delta[-round(h*.14):, start:end] > 13).astype(np.uint8)
        _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
        for x,y,ww,hh,area in boxes[1:]:
            if not (.14*w < ww < .41*w and .022*h < hh < .10*h
                    and min(x+start, w-(x+start+ww)) < w*.05
                    and area > ww*hh*.66):
                continue
            outside = cv2.absdiff(gray, clean)
            xx, yy = x+start, y+h-mask.shape[0]
            outside[max(0,yy-2):yy+hh+2,max(0,xx-2):xx+ww+2] = 0
            if np.count_nonzero(outside > 16) < max(55, gray.size*.0015):
                return True
    return False


def preserved_content(previous, current):
    """Require a positive page-identity cue and preserve even colored content."""
    left, right = previous.gray, current.gray
    h,w = left.shape
    if min(h,w) < 100:
        return False
    footer = np.s_[round(h*.90):round(h*.974), round(w*.90):round(w*.983)]
    old_marks = edges(left[footer]) > 48
    new_marks = edges(right[footer]) > 48
    # Textured figures in the corner are weak evidence of a page number.
    if not 12 <= np.count_nonzero(old_marks) <= old_marks.size*.28:
        return False
    if np.count_nonzero(old_marks ^ new_marks) > max(4, np.count_nonzero(old_marks)*.12):
        return False

    delta = cv2.absdiff(previous.sample.pixels, current.sample.pixels).max(axis=2)
    marks = edges(left) > 42
    substantial = delta > 28
    if not 65 <= np.count_nonzero(substantial) <= left.size*.22:
        return False
    # If a line, highlighted cell, or illustration changes where it was already
    # visible, this is not a containment relationship.
    if np.count_nonzero(substantial & marks) > max(22, np.count_nonzero(marks)*.018):
        return False
    if np.count_nonzero(substantial[:round(h*.16)]) > 24:
        return False
    # Existing solid diagram regions count as content as well as their edges.
    dark = left < 160
    if np.count_nonzero(substantial & dark) > max(18,np.count_nonzero(dark)*.018):
        return False
    return True


def cached_neighbors(video, page, upper_frame, *, allow_single=False):
    """Read a few already-sampled frames within this candidate's time interval."""
    stride = video.indices.step
    for offset in (1, 2, 3, 4, 5, 6, 7, 9, 11):
        i = page.sample.frame + offset*stride
        if i >= upper_frame:
            break
        pair = []
        for idx in (i, i+stride):
            if idx >= upper_frame:
                break
            path = video.cache / f"{idx:09d}.npz"
            if not path.is_file():
                break
            with np.load(path) as n:
                pair.append(describe(Sample(idx, float(n["time"]), n["pixels"])))
        if pair and (allow_single or (len(pair) == 2 and similar_content(*pair))):
            yield pair[0]


def window_rules(gray):
    """Window chrome usually adds full-width dividers close to both edges."""
    bright_rows = np.flatnonzero((gray > 30).mean(axis=1) > .15)
    if not len(bright_rows):
        return False
    content = gray[bright_rows[0]:bright_rows[-1]+1]
    if len(content) < 32:
        return False
    lines = (cv2.absdiff(content[1:],content[:-1]) > 32).mean(axis=1)
    margin = max(2,round(len(content)*.11))
    top = lines[:margin]
    detail = cv2.absdiff(content[:margin,1:-1],content[:margin,2:])
    # Slide artwork can have a single ruler at both ends. Require an upper
    # toolbar with multiple dividers as well as distributed small controls.
    return (np.count_nonzero(top > .6) >= 3 and top.max() > .76
            and lines[-margin:].max() > .76 and (detail > 26).mean() > .018)


def recording_evidence(video):
    """Time-uniform source checks prevent short camera cuts biasing the PDF gate."""
    sample_step = video.indices.step
    interval = sample_step * max(2,round(video.fps*6/sample_step))
    delay = sample_step * max(1,round(video.fps*1.8/sample_step))
    checks = windows = static = 0
    for index in range(video.indices.start, video.indices.stop-delay, interval):
        pair = []
        for at in (index,index+delay):
            path = video.cache / f"{at:09d}.npz"
            if not path.is_file():
                break
            with np.load(path) as row:
                pair.append(cv2.cvtColor(row["pixels"],cv2.COLOR_BGR2GRAY))
        if len(pair) != 2:
            continue
        checks += 1
        if window_rules(pair[0]) and window_rules(pair[1]):
            windows += 1
        elif ((cv2.absdiff(pair[0],pair[1]) > 22).mean() <= .0035
              and np.count_nonzero(edges(pair[0]) > 45) >= .003*pair[0].size):
            static += 1
    return {"uniform_source_checks": checks, "static_visual_checks": static,
            "window_chrome_checks":windows,
            "source_supported": checks >= 3 and static >= .62*checks and windows <= .24*checks}


def review_pdf(pages, video, settings=None):
    clean, actions = [], []
    desktop = [(p,icon_band(p)) for p in pages]
    shells = {p.sample.frame: non_teaching_shell(p, band, desktop) for p, band in desktop}
    shell_references = [(p, shells[p.sample.frame]) for p, _ in desktop if shells[p.sample.frame]]
    for i,(page,band) in enumerate(desktop):
        nearby = pages[max(0,i-4):i] + pages[i+1:i+5]
        if visibly_empty(page.sample):
            reason = "blank"
        elif any(modal_overlay(page.gray, other.gray) for other in nearby):
            reason = "modal_over_known_slide"
        elif scaled_slide_in_window(page.gray, nearby):
            reason = "inset_copy_in_editor"
        elif (shell := shells[page.sample.frame] or same_non_teaching_surface(page, band, shell_references)):
            reason = shell
        else:
            # Try only if the corner resembles a toolbar difference against a
            # nearby page or the candidate contains a flat corner band.
            limit = pages[i+1].sample.frame if i+1 < len(pages) else video.indices.stop
            replacement = next((s for s in cached_neighbors(video,page,limit)
                                if toolbar_on(page.gray,s.gray)), None)
            if replacement is not None:
                actions.append({"time":page.sample.time,"frame":page.sample.frame,
                                "reason":"toolbar_clean_frame","kept_time":replacement.sample.time})
                replacement.start, replacement.end = page.start, page.end
                page = replacement
            clean.append(page)
            continue
        actions.append({"time":page.sample.time,"frame":page.sample.frame,"reason":reason})

    merged = []
    for page in clean:
        if merged and preserved_content(merged[-1],page):
            prior = merged.pop()
            actions.append({"time":prior.sample.time,"frame":prior.sample.frame,
                            "reason":"content_preserved_in_next_phase","kept_time":page.sample.time})
        merged.append(page)

    kept = []
    for page in merged:
        prior = next((p for p in kept if replay_duplicate(p,page)),None)
        if prior is not None:
            actions.append({"time":page.sample.time,"frame":page.sample.frame,
                            "reason":"same_teaching_content","kept_time":prior.sample.time})
        else:
            kept.append(page)

    # A final answer can be visible on just one sampled frame. Validate the
    # native-frame plateau before replacing a readable page with that answer.
    boundaries = sorted({p.sample.frame for p in pages} | {video.indices.stop})
    probes = {}
    for index, page in enumerate(kept):
        next_boundary = bisect_right(boundaries, page.sample.frame)
        if next_boundary == len(boundaries):
            continue
        limit = min(boundaries[next_boundary], video.indices.stop)
        for later in cached_neighbors(video,page,limit,allow_single=True):
            if not preserved_content(page,later):
                continue
            h,w = page.gray.shape
            delta = cv2.absdiff(page.sample.pixels,later.sample.pixels).max(axis=2) > 28
            if np.count_nonzero(delta[h//6:9*h//10,w//10:9*w//10]) >= .9*np.count_nonzero(delta):
                probes[later.sample.frame] = (index,later)
    motion_settings = {"motion_pixel_delta":10,"motion_tile_size":24,"motion_tile_pixels":16,
                       "motion_source_dwell":.24,"motion_source_window":.30, **(settings or {})}
    rejected = verify_source_motion(video,probes,motion_settings) if probes else {}
    for frame,(index,later) in probes.items():
        prior = kept[index]
        if frame not in rejected and preserved_content(prior,later):
            actions.append({"time":prior.sample.time,"frame":prior.sample.frame,
                            "reason":"completed_answer_in_same_interval","kept_time":later.sample.time})
            later.start, later.end = prior.start, prior.end
            kept[index] = later

    quality = []
    for number, page in enumerate(kept, 1):
        status, reason = assess_page(page)
        quality.append({"page": number, "frame": page.sample.frame, "time": page.sample.time,
                        "quality_status": status, "quality_reason": reason})
    assessed = [(p, assess_page(p)) for p in clean]
    supported = [p for p, (status, _) in assessed if status == "confirmed" and p.end-p.start >= 2]
    insets = [p for p, (_, reason) in assessed if reason == "presentation_in_application" and p.end-p.start >= 1]
    total = sum(min(max(0,p.end-p.start),60) for p in clean)
    distinct = len({bytes(p.hash) for p in supported})
    unresolved = sum(icon_band(p) is not None for p in kept)
    support = sum(min(p.end-p.start,60) for p in supported)
    inset_distinct = len({bytes(p.hash) for p in insets})
    inset_support = sum(min(p.end-p.start, 60) for p in insets)
    source_evidence = recording_evidence(video)
    # Positive page evidence admits a mixed recording. Recording-wide ratios
    # and unresolved pages are diagnostics, never vetoes.
    evidence = {**source_evidence, "distinct_sustained_canvases":distinct,
                "unresolved_desktop_candidates": unresolved,
                "supported_seconds_capped":round(support,3),
                "eligible_seconds_capped":round(total,3),
                "distinct_sustained_presentation_insets": inset_distinct,
                "confirmed": (
                    distinct >= 3 and support >= 12
                    and any(row["quality_status"] == "confirmed" for row in quality)
                ) or (
                    inset_distinct >= 3 and inset_support >= 6
                    and any(row["quality_reason"] == "presentation_in_application" for row in quality)
                )}
    return QualityResult(kept, actions, evidence, quality)
