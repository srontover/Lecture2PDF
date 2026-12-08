import unittest

import numpy as np

from lecture2pdf.auto_slides import profile, retain_complete_phases, slideshow_samples
from lecture2pdf.detect import describe
from lecture2pdf.video import Sample


class AutoSlidesTest(unittest.TestCase):
    def test_template_is_located_while_white_proof_is_preserved(self):
        desktop = np.full((360, 480, 3), (160, 70, 20), dtype=np.uint8)
        proof = np.full_like(desktop, 250)
        slide = proof.copy()
        slide[30:325, 2:30] = (15, 10, 220)
        frames = [desktop, slide, slide, proof, slide, desktop]
        samples = [Sample(i, float(i), frame) for i, frame in enumerate(frames)]
        layout = profile(samples)
        self.assertTrue(layout.recognized)
        self.assertEqual([row.frame for row in slideshow_samples(samples, layout)], [1, 2, 3, 4])
        self.assertFalse(profile([samples[0], samples[-1]]).recognized)

    def test_warm_slide_canvas_needs_centered_dark_margins(self):
        borderless = np.full((270, 480, 3), (150, 209, 238), dtype=np.uint8)
        slide = np.zeros_like(borderless)
        slide[:, 60:420] = borderless[:, 60:420]
        blank = np.zeros_like(slide)
        captures = [Sample(i, float(i), frame) for i, frame in enumerate(
            (borderless, slide, slide, slide, slide, slide, blank)
        )]
        layout = profile(captures)
        self.assertTrue(layout.recognized)
        self.assertEqual(layout.template, "warm-pillarboxed")
        self.assertEqual([s.frame for s in slideshow_samples(captures, layout)], [1, 2, 3, 4, 5])

    def test_only_same_footer_animation_with_more_content_is_merged(self):
        initial = np.full((360, 480, 3), 250, dtype=np.uint8)
        initial[100:110, 80:145] = 0
        initial[329:333, 445:456] = 0
        complete = initial.copy()
        complete[150:162, 80:130] = 0
        different = complete.copy()
        different[329:333, 445:456] = 250
        different[338:342, 445:456] = 0
        different[200:218, 80:120] = 0
        pages = [describe(Sample(i, float(i), image)) for i, image in enumerate((initial, complete, different))]
        kept, merged = retain_complete_phases(pages)
        self.assertEqual([page.sample.frame for page in kept], [1, 2])
        self.assertEqual(merged, [{"time": 0.0, "replaced_by": 1.0}])
