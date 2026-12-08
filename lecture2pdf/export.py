"""Lossless image PDF, page images, timecodes and contact sheets."""
import csv
import json
from pathlib import Path
import zlib

import cv2
from PIL import Image, ImageDraw


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def image_pdf(paths, destination):
    # RGB Flate streams keep the source pixels intact, including 1-pixel formula strokes.
    with destination.open("wb") as pdf:
        pdf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]

        def obj(data):
            offsets.append(pdf.tell())
            pdf.write(f"{len(offsets)-1} 0 obj\n".encode() + data + b"\nendobj\n")

        def stream(data, attributes=""):
            return f"<< /Length {len(data)} {attributes} >>\nstream\n".encode() + data + b"\nendstream"

        obj(b"<< /Type /Catalog /Pages 2 0 R >>")
        children = " ".join(f"{3+i*3} 0 R" for i in range(len(paths)))
        obj(f"<< /Type /Pages /Count {len(paths)} /Kids [{children}] >>".encode())
        for index, path in enumerate(paths):
            with Image.open(path) as src:
                src = src.convert("RGB")
                width, height = src.size
                page = 3 + index*3
                obj(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Resources << /XObject << /Im {page+2} 0 R >> >> /Contents {page+1} 0 R >>".encode())
                obj(stream(f"q {width} 0 0 {height} 0 0 cm /Im Do Q".encode()))
                obj(stream(zlib.compress(src.tobytes()), f"/Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode"))
        xref = pdf.tell()
        pdf.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
        for offset in offsets[1:]:
            pdf.write(f"{offset:010d} 00000 n \n".encode())
        pdf.write(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())


def contact(paths, labels, destination, width=300, columns=4, tile_height=230):
    if not paths:
        return
    for start in range(0, len(paths), columns*8):
        subset = paths[start:start+columns*8]
        rows = (len(subset)+columns-1)//columns
        canvas = Image.new("RGB", (columns*width, rows*tile_height), "#172332")
        draw = ImageDraw.Draw(canvas)
        for pos, path in enumerate(subset):
            x, y = pos%columns*width, pos//columns*tile_height
            with Image.open(path) as src:
                thumbnail = src.convert("RGB")
                thumbnail.thumbnail((width-12, tile_height-32))
                canvas.paste(thumbnail, (x+(width-thumbnail.width)//2, y+6))
            draw.text((x+8, y+tile_height-19), labels[start+pos], fill="white")
        name = destination if start == 0 else destination.with_stem(f"{destination.stem}-{start//(columns*8)+1}")
        canvas.save(name)


def export(video, pages, duplicates, review, destination, *, make_pdf=True):
    pictures = destination / "images"
    pictures.mkdir(parents=True, exist_ok=True)
    rows, paths = [], []
    decoded = video.read_many(page.sample.frame for page in pages)
    for index, (page, (_, timestamp, picture)) in enumerate(zip(pages, decoded, strict=True), 1):
        path = pictures / f"{index:04d}.png"
        success, data = cv2.imencode(".png", picture)
        if not success:
            raise OSError(f"Could not encode {path}")
        path.write_bytes(data.tobytes())
        paths.append(path)
        rows.append({"page": index, "time": timestamp, "start": page.start, "end": page.end, "frame": page.sample.frame,
                     "image": path.relative_to(destination).as_posix(), "ocr": list(page.text)})
    if paths and make_pdf:
        image_pdf(paths, destination / "slides.pdf")
    with (destination / "timestamps.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        columns = ["page", "time", "start", "end", "frame", "image", "ocr"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    for prior in pictures.glob("*.png"):
        if prior.stem.isdecimal() and len(prior.stem) >= 4 and int(prior.stem) > len(paths):
            prior.unlink()
    write_json(destination / "pages.json", rows)
    write_json(destination / "duplicates.json", duplicates)
    write_json(destination / "review.json", review)
    contact(paths, [f"{row['page']:03d}  {row['time']:.2f}s" for row in rows], destination / "contact.png")

