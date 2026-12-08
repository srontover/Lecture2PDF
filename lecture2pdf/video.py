"""Video reading and resumable thumbnail sampling through OpenCV's FFmpeg backend."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np


@dataclass(frozen=True)
class Sample:
    frame: int
    time: float
    pixels: np.ndarray


def video_key(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def write_sample(handle, timestamp, pixels):
    # Same lossless NPZ members as numpy.savez_compressed. Level 1 is
    # substantially faster on slide thumbnails and remains compatible.
    with ZipFile(handle, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name, array in (("time", np.asarray(timestamp)), ("pixels", pixels)):
            with archive.open(f"{name}.npy", "w") as member:
                np.lib.format.write_array(member, array, allow_pickle=False)


class Video:
    def __init__(self, path, crop, sample_hz, start, end, cache):
        self.capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        if not self.capture.isOpened():
            raise ValueError(f"FFmpeg backend could not open {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.crop = crop or (0, 0, self.width, self.height)
        x, y, w, h = self.crop
        if min(x, y) < 0 or min(w, h) < 1 or x+w > self.width or y+h > self.height:
            raise ValueError(f"Crop must fit the {self.width}×{self.height} source")
        if min(self.fps, self.count, sample_hz) <= 0 or start < 0:
            raise ValueError("Video must expose FPS and frame count, and sampling must be positive")
        stop = min(self.count, round(end*self.fps)) if end is not None else self.count
        self.indices = range(round(start*self.fps), stop, max(1, round(self.fps/sample_hz)))
        if not self.indices:
            raise ValueError("Sampling interval is outside the video")
        identity = [4, video_key(path), self.crop, self.indices.start, self.indices.stop, self.indices.step]
        self.cache = cache / hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
        self.cache.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.capture.release()

    def read(self, index):
        _, timestamp, picture = next(self.read_many([index]))
        return timestamp, picture

    def read_many(self, indices):
        # OpenCV's frame seek estimates timestamps from average FPS. Sequential
        # decoding keeps frame ordinals and their timestamps aligned for VFR MP4.
        position = None
        for index in indices:
            if position is None:
                if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    raise OSError("Cannot rewind the video")
                position = 0
            if index < position:
                raise ValueError("Video frame indices must be strictly increasing")
            for skipped in range(position, index):
                if not self.capture.grab():
                    raise OSError(f"Cannot advance through video frame {skipped}")
            timestamp, picture = self.finish_read(index, *self.capture.read())
            position = index + 1
            yield index, timestamp, picture

    def finish_read(self, index, ok, picture):
        if not ok:
            raise OSError(f"Cannot read video frame {index}")
        timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if timestamp <= 0 and index:
            timestamp = index / self.fps
        x, y, w, h = self.crop
        return timestamp, picture[y:y+h, x:x+w]

    def samples(self):
        missing = (index for index in self.indices if not (self.cache / f"{index:09d}.npz").exists())
        decoded = self.read_many(missing)
        for index in self.indices:
            entry = self.cache / f"{index:09d}.npz"
            if not entry.exists():
                decoded_index, timestamp, picture = next(decoded)
                if decoded_index != index:
                    raise OSError(f"Sample cache changed while decoding frame {index}")
                h, w = picture.shape[:2]
                size = (480, max(8, round(480*h/w)))
                pixels = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
                temp = entry.with_suffix(".tmp")
                with temp.open("wb") as handle:
                    write_sample(handle, timestamp, pixels)
                temp.replace(entry)
                yield Sample(index, timestamp, pixels)
                continue
            with np.load(entry) as record:
                yield Sample(index, float(record["time"]), record["pixels"])

