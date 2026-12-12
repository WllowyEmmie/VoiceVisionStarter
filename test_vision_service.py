"""Offline tests. The CPU integration test runs when the model is installed."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import setup_vision_model as setup
import vision_service as vision


def image_bytes(oriented=False):
    img = Image.new('RGB', (8, 4))
    exif = img.getexif()
    if oriented:
        exif[274] = 6
        img.putpixel((0, 0), (255, 0, 0))
    out = BytesIO()
    img.save(out, 'PNG', exif=exif)
    return out.getvalue()


class VisionTests(unittest.TestCase):
    def test_oriented_input_and_filtered_xyxy(self):
        with patch.object(vision, '_session') as session:
            run = session.return_value.run
            run.return_value = (np.array([3]), np.array([[[-.1, .25, .75, 1.2]] * 4]),
                                np.array([[.5, .49, .9, .8]]), np.array([[90, 1, 12, 2]]))
            version, result = vision.detect_image(image_bytes(True))
            self.assertEqual(version, vision.MODEL_VERSION)
            self.assertEqual(result, [dict(label='toothbrush', confidence=.5, box=[.25, 0., 1., .75])])
            names, feeds = run.call_args.args
            self.assertEqual(names, ['num_detections', 'detection_boxes', 'detection_scores', 'detection_classes'])
            rgb = feeds['inputs']
            self.assertEqual(rgb.shape, (1, 8, 4, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(rgb[0, 0, -1].tolist(), [255, 0, 0])

    def test_bad_input_never_starts_model(self):
        with patch.object(vision, '_session') as session:
            for invalid in (b'', b'not an image', None):
                with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError, OSError)):
                    vision.detect_image(invalid)
            for limit in ('MAX_FILE_BYTES', 'MAX_PIXELS'):
                with patch.object(vision, limit, 1), self.assertRaises(ValueError):
                    vision.detect_image(image_bytes())
            session.assert_not_called()

    def test_inference_failure_is_not_empty(self):
        with patch.object(vision, '_session') as session:
            session.return_value.run.side_effect = RuntimeError('failed')
            with self.assertRaises(RuntimeError):
                vision.detect_image(image_bytes())

    def test_missing_or_corrupt_model(self):
        with TemporaryDirectory() as tmp, patch.object(vision, 'MODEL_PATH', Path(tmp)/'model'):
            with self.assertRaises(FileNotFoundError):
                vision._session.__wrapped__()
            vision.MODEL_PATH.write_bytes(b'bad')
            with self.assertRaises(RuntimeError):
                vision._session.__wrapped__()

    def test_failed_download_does_not_replace_asset(self):
        with TemporaryDirectory() as tmp, patch.object(setup, 'MODEL_PATH', Path(tmp)/'model'):
            setup.MODEL_PATH.write_bytes(b'old')
            with patch.object(setup, 'urlopen', return_value=BytesIO(b'bad')), self.assertRaises(RuntimeError):
                setup.main()
            self.assertEqual(setup.MODEL_PATH.read_bytes(), b'old')

    @unittest.skipUnless(vision.MODEL_PATH.is_file(), 'run setup_vision_model.py for CPU integration')
    def test_cpu_blank_image(self):
        self.assertEqual(vision.detect_image(image_bytes()), (vision.MODEL_VERSION, []))
        self.assertEqual(vision._session().get_providers(), ['CPUExecutionProvider'])


if __name__ == '__main__':
    unittest.main()
