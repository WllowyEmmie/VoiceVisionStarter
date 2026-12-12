"""Offline tests; optionally set FACE_TEST_IMAGE to a single-face still image."""
import os
import unittest

import cv2
import numpy as np

from face_matcher import QualityError, _select, _yaw, analyze


class FaceTests(unittest.TestCase):
    def test_no_face(self):
        with self.assertRaisesRegex(QualityError, 'No face'):
            analyze(np.zeros((240, 320, 3), np.uint8))

    def test_multiple_and_small(self):
        rows = np.zeros((2, 15), np.float32)
        rows[:, :4] = (20, 20, 63, 70)
        with self.assertRaisesRegex(QualityError, 'Multiple'):
            _select(rows, 200, 200)
        with self.assertRaisesRegex(QualityError, 'closer'):
            _select(rows[:1], 200, 200)

    def test_yaw(self):
        row = np.zeros(15, np.float32)
        row[4], row[6] = 10, 50
        for nose, expected in [(30, 0), (40, 0.25), (20, -0.25), (-20, -1), (80, 1)]:
            row[8] = nose
            self.assertEqual(_yaw(row), expected)

    @unittest.skipUnless(os.getenv('FACE_TEST_IMAGE'), 'set FACE_TEST_IMAGE for embedding test')
    def test_real_image(self):
        frame = cv2.imread(os.environ['FACE_TEST_IMAGE'])
        self.assertIsNotNone(frame)
        vector, (x, y, w, h), yaw = analyze(frame)
        self.assertEqual(vector.shape, (128,))
        self.assertEqual(vector.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1, places=5)
        self.assertTrue(0 <= x < x+w <= frame.shape[1] and 0 <= y < y+h <= frame.shape[0])
        self.assertTrue(-1 <= yaw <= 1)


if __name__ == '__main__':
    unittest.main()
