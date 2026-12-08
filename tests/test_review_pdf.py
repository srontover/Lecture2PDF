import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from lecture2pdf.detect import describe
from lecture2pdf.review_pdf import modal_overlay, preserved_content, review_pdf, toolbar_on, window_rules
from lecture2pdf.video import Sample


class ReviewPdfTest(unittest.TestCase):
    def setUp(self):
        self.slide = np.full((360, 480, 3), 244, np.uint8)
        cv2.putText(self.slide, "Proof", (185, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10,)*3, 2)
        cv2.putText(self.slide, "A is a subset of B", (80, 128), cv2.FONT_HERSHEY_SIMPLEX, 1, (10,)*3, 2)
        cv2.rectangle(self.slide, (70, 215), (200, 270), (65,20,175), -1)
        cv2.putText(self.slide, "17", (442, 345), cv2.FONT_HERSHEY_SIMPLEX, .55, (10,)*3, 1)

    def test_containment_preserves_existing_cells_and_text(self):
        first = describe(Sample(0,0,self.slide))
        complete = self.slide.copy()
        cv2.putText(complete, "Therefore C", (80, 185), cv2.FONT_HERSHEY_SIMPLEX, 1, (10,)*3, 2)
        self.assertTrue(preserved_content(first, describe(Sample(4,2,complete))))
        complete[219:265,74:196] = (175,20,65)
        self.assertFalse(preserved_content(first, describe(Sample(4,2,complete))))

    def test_dialog_requires_dimmed_matching_source(self):
        gray = cv2.cvtColor(self.slide,cv2.COLOR_BGR2GRAY)
        dim = (gray*.56).astype(np.uint8)
        dim[130:225,151:329] = 250
        self.assertTrue(modal_overlay(dim, gray))
        changed = gray.copy()
        changed[130:225,151:329] = 250
        self.assertFalse(modal_overlay(changed, gray))

    def test_toolbar_requires_same_teaching_area(self):
        gray = cv2.cvtColor(self.slide,cv2.COLOR_BGR2GRAY)
        overlay = gray.copy()
        overlay[330:352,:126] = 173
        self.assertTrue(toolbar_on(overlay,gray))
        overlay[130:225,151:329] = 130
        self.assertFalse(toolbar_on(overlay,gray))

    def test_slide_rulers_do_not_count_as_application_chrome(self):
        gray = cv2.cvtColor(self.slide,cv2.COLOR_BGR2GRAY)
        gray[18:20] = 0
        gray[-21:-19] = 0
        self.assertFalse(window_rules(gray))
        gray[7:9] = 0
        gray[31:33] = 0
        cv2.putText(gray, "Tools      File       Save       Settings",(60,29),
                    cv2.FONT_HERSHEY_SIMPLEX,.45,0,1)
        self.assertTrue(window_rules(gray))

    def test_confirmed_pages_admit_mixed_recording_and_keep_uncertain_page(self):
        pages = []
        for i in range(5):
            pixels = self.slide.copy()
            cv2.rectangle(pixels, (250, 80+i*35), (410, 110+i*35), (40*i, 30, 80), -1)
            page = describe(Sample(i*30, i*10, pixels))
            page.start = i*10
            page.end = page.start + (60 if i == 4 else 5)
            pages.append(page)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("lecture2pdf.review_pdf.assess_page",
                  side_effect=lambda p: ("needs_review", "application_chrome") if p is pages[-1]
                  else ("confirmed", "slide_canvas")),
            patch("lecture2pdf.review_pdf.recording_evidence", return_value={"source_supported": False}),
        ):
            video = SimpleNamespace(indices=range(150), cache=Path(directory))
            result = review_pdf(pages, video)
        self.assertTrue(result.evidence["confirmed"])
        self.assertFalse(result.evidence["source_supported"])
        self.assertLess(result.evidence["supported_seconds_capped"], .72*result.evidence["eligible_seconds_capped"])
        self.assertEqual(result.page_quality[-1]["quality_status"], "needs_review")
        self.assertEqual(result.page_quality[-1]["page"], len(result.pages))

    def test_final_candidate_at_reported_boundary_needs_no_later_probe(self):
        page = describe(Sample(120, 4.8, self.slide))
        with tempfile.TemporaryDirectory() as directory, patch(
            "lecture2pdf.review_pdf.recording_evidence", return_value={"source_supported": False}
        ):
            video = SimpleNamespace(indices=range(120), cache=Path(directory))
            result = review_pdf([page], video)
        self.assertEqual([p.sample.frame for p in result.pages], [120])

    def test_batch_keeps_running_with_failure_blank_and_uncertain_input(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            (source/"00-invalid.mp4").write_text("not a video")
            blank = np.zeros_like(self.slide)
            # A single teaching-looking title is an insufficient admission signal.
            for name,image in (("01-blank",blank),("02-uncertain",self.slide)):
                writer = cv2.VideoWriter(str(source/f"{name}.avi"),cv2.VideoWriter_fourcc(*"MJPG"),
                                         10,(480,360))
                self.assertTrue(writer.isOpened())
                try:
                    for _ in range(20):
                        writer.write(image)
                finally:
                    writer.release()
            destination = root/"output"
            result = subprocess.run([sys.executable,str(project/"main.py"),str(source),
                                     "--output",str(destination),"--auto-slides"],
                                    capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode, 1, result.stdout+result.stderr)
            stats = json.loads((destination/"batch-summary.json").read_text())
            self.assertEqual(stats["counts"], {"successful":0,"no_slide_content":1,"needs_review":1,"failed":1})
            self.assertEqual(list(destination.rglob("slides.pdf")), [])
            self.assertTrue((destination/"02-uncertain.avi"/"B"/"pages.json").is_file())
