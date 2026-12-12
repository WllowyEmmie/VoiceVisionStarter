"""English speech-to-text for a user-selected incident note, not speaker identification."""
from functools import lru_cache
import io
import wave

MODEL = 'faster-whisper/tiny.en'


@lru_cache(maxsize=1)
def _model():
    from faster_whisper import WhisperModel
    try:
        return WhisperModel('tiny.en', device='cpu', compute_type='int8', local_files_only=True)
    except (FileNotFoundError, OSError) as exc:
        raise RuntimeError('English model not cached. Run python voice_service.py --setup first.') from exc


def transcribe_note(data):
    import numpy as np
    with wave.open(io.BytesIO(data), 'rb') as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError('Expected a 16 kHz, 16-bit mono incident WAV.')
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype('float32') / 32768
    if not samples.size:
        return MODEL, ''
    segments, _ = _model().transcribe(samples, language='en', vad_filter=True, condition_on_previous_text=False)
    return MODEL, ' '.join(seg.text.strip() for seg in segments if seg.text.strip())


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--setup', required=True, action='store_true', help='download the English model (requires network)')
    parser.parse_args()
    from faster_whisper import WhisperModel
    WhisperModel('tiny.en', device='cpu', compute_type='int8')
    print('English model ready for offline incident transcription.')
