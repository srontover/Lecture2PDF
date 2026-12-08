"""Optional local OCR backends. The detector can run without either backend."""
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2


SCRIPT = Path(__file__).with_name("winrt.ps1")


def winrt_command(mode):
    return ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "& {\n" + SCRIPT.read_text(encoding="utf-8") + "\n} -Mode " + mode]


def normalized(text):
    return "".join(character.casefold() for character in text if character.isalnum())


def windows_ocr(paths, language):
    if not language or not all(part.isascii() and part.isalnum() for part in language.split("-")):
        raise ValueError("Invalid Windows OCR language code")
    command = winrt_command("ocr")
    command[-1] += " -Language " + language
    result = subprocess.run(command,
                            input="\n".join(str(path.resolve()) for path in paths),
                            encoding="utf-8", capture_output=True, timeout=240)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Windows OCR failed")
    return [tuple(clean for line in json.loads(row) if (clean := normalized(line)))
            for row in result.stdout.splitlines() if row.strip()]


class OCR:
    def __init__(self, backend, device, language):
        self.backend = backend
        self.language = language
        self.actual_device = "cpu"
        self.engine = None
        self.fallback = None
        if backend == "windows":
            if os.name != "nt":
                raise RuntimeError("Windows OCR is available only on Windows")
            if device != "cpu":
                self.fallback = "Windows OCR runs on CPU"
        elif backend == "rapidocr":
            import onnxruntime as ort
            from rapidocr import RapidOCR
            providers = ort.get_available_providers()
            cuda = device != "cpu" and "CUDAExecutionProvider" in providers
            dml = device == "auto" and "DmlExecutionProvider" in providers
            try:
                self.engine = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": cuda,
                                              "EngineConfig.onnxruntime.use_dml": dml})
                # Session execution providers are checked after the first inference.
                self.requested_gpu = cuda or dml
            except (RuntimeError, OSError, ValueError):
                if not (cuda or dml):
                    raise
                self.engine = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": False,
                                              "EngineConfig.onnxruntime.use_dml": False})
                self.requested_gpu = False
            if device != "cpu" and not self.requested_gpu:
                self.fallback = "Compatible ONNX GPU provider unavailable; using CPU"
        else:
            raise ValueError(f"Unknown OCR backend: {backend}")

    def run_batch(self, pictures):
        if self.backend == "windows":
            with tempfile.TemporaryDirectory(prefix="lecture2pdf-ocr-") as directory:
                paths = []
                for index, picture in enumerate(pictures):
                    path = Path(directory) / f"{index}.png"
                    success, data = cv2.imencode(".png", picture)
                    if not success:
                        raise OSError("Cannot encode frame for Windows OCR")
                    path.write_bytes(data.tobytes())
                    paths.append(path)
                return windows_ocr(paths, self.language)
        return [self.rapid(picture) for picture in pictures]

    def rapid(self, picture):
        try:
            result = self.engine(picture)
        except (RuntimeError, OSError, ValueError):
            if not self.requested_gpu:
                raise
            from rapidocr import RapidOCR
            self.engine = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": False,
                                          "EngineConfig.onnxruntime.use_dml": False})
            self.requested_gpu = False
            self.fallback = "GPU inference failed; using CPU"
            result = self.engine(picture)
        if self.requested_gpu:
            active = set()
            for name in ("text_det", "text_rec", "text_cls"):
                module = getattr(self.engine, name, None)
                wrapper = getattr(module, "session", None)
                session = getattr(wrapper, "session", wrapper)
                if hasattr(session, "get_providers"):
                    active.update(session.get_providers())
            if "CUDAExecutionProvider" in active:
                self.actual_device = "cuda"
            elif "DmlExecutionProvider" in active:
                self.actual_device = "directml"
            else:
                self.actual_device = "unverified"
                self.fallback = "Could not verify the OCR execution provider"
        return tuple(clean for line in (result.txts or []) if (clean := normalized(line)))


def cache_recognizer(video, engine, frames):
    from itertools import islice

    selected = sorted(set(frames))
    values = {}
    decoded = video.read_many(selected)
    while batch := list(islice(decoded, 30)):
        results = engine.run_batch([picture for _, _, picture in batch])
        values.update(zip((index for index, _, _ in batch), results, strict=True))

    @lru_cache(maxsize=256)
    def recognize(index):
        if index not in values:
            return engine.run_batch([video.read(index)[1]])[0]
        return values[index]
    return recognize

