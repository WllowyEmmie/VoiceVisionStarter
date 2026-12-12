"""No biometric, microphone or webcam access in these workflow tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import recognition_demo as demo
import recognition_profile as profile


class DemoTests(unittest.TestCase):
    def test_both_modalities_required(self):
        a,b=np.eye(2)
        for face,voice,expected in ((a,a,'match'),(a,b,'disagree'),(b,a,'disagree'),(b,b,'unknown')):
            self.assertEqual(profile.compare(face,voice,a,a)[0],expected)

    def test_bad_template_rejected(self):
        for x in ([0,0],[float('nan'),1],[[1,2]]):
            with self.assertRaises(ValueError): profile.unit(x)

    def test_local_template_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile.json'; a,b=np.eye(2)
            profile.save('Test',a,b,path=p)
            with self.assertRaises(FileExistsError): profile.save('Other',b,a,path=p)
            name,x,y=profile.load(p); self.assertEqual(name,'Test');np.testing.assert_allclose(x,a);np.testing.assert_allclose(y,b)
            p.unlink()
            with self.assertRaises(ValueError): profile.load(p)

    def test_prompt_mismatch_never_reaches_speaker_matching(self):
        with patch('speaker_matcher.embed_voice') as embed, patch('voice_service.transcribe_note',return_value=('mock','unrelated sentence')), patch.object(demo,'record_note',return_value=b'fake'):
            with self.assertRaisesRegex(ValueError,'No usable'):demo.speech_sample(SimpleNamespace(mic=None),lambda _:None,'say this phrase')
            embed.assert_not_called()

    def test_declining_check_does_not_use_devices(self):
        with patch('guided_camera.capture_faces') as camera, patch.object(profile,'load',return_value=('Test',[],[])),patch('builtins.input',return_value='n'),patch.object(demo,'speech_sample') as mic:
            demo.check(SimpleNamespace(camera=0),lambda _:None)
            camera.assert_not_called();mic.assert_not_called()
