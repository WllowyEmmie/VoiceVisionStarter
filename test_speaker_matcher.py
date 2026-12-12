"""Offline smoke/regression tests. Uses only local synthetic Piper speech."""
import io
from pathlib import Path
import unittest
import wave

import numpy as np

from speaker_matcher import embed_voice

ROOT = Path(__file__).resolve().parent


def pcm(samples):
    out = io.BytesIO()
    with wave.open(out, 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', ''))
        wav.writeframes(samples.astype('<i2').tobytes())
    return out.getvalue()


class SpeakerTest(unittest.TestCase):
    def test_inadequate(self):
        for data in (b'not a wave', pcm(np.zeros(32000)), pcm(np.full(32000, 9000)),
                     pcm(np.arange(8000)), pcm(np.zeros(32000))[:-7],
                     pcm(np.r_[np.arange(4000), np.zeros(32000)])):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                embed_voice(data)

    def test_existing_piper_reply(self):
        data = (ROOT / 'audio/reply.wav').read_bytes()
        a = embed_voice(data)
        self.assertEqual(a.shape, (256,))
        self.assertEqual(a.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1., places=5)
        np.testing.assert_allclose(a, embed_voice(data), atol=1e-6)

    def test_synthetic_voice_ordering(self):
        from piper_tts import PiperVoice

        def voice(name):
            return PiperVoice.load(str(ROOT / 'voices' / f'en_US-{name}-medium.onnx'))

        def say(model, text):
            out = io.BytesIO()
            with wave.open(out, 'wb') as wav:
                model.synthesize_wav(text, wav)
            return embed_voice(out.getvalue())

        first = voice('lessac')
        phrase = 'The evening train will arrive at the station in twenty minutes.'
        a = say(first, phrase)
        b = say(first, 'Please put the book back on the shelf before you leave.')
        c = say(voice('ryan'), phrase)
        same, different = float(a @ b), float(a @ c)
        print(f'Piper cosine: same voice / different text {same:.3f}; different voice / same text {different:.3f}')
        self.assertGreater(same, different)


if __name__ == '__main__':
    unittest.main()
