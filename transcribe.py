"""Transcribe a timed microphone clip locally; no audio file is saved."""
import argparse

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=10, help='recording duration (default: 10)')
    seconds = parser.parse_args().seconds
    if not 1 <= seconds <= 120:
        parser.error('--seconds must be between 1 and 120')
    print('Loading the English model (first run downloads it)...', flush=True)
    model = WhisperModel('tiny.en', device='cpu', compute_type='int8')
    input('Press Enter when ready to speak.')
    rate = 16000
    chunks = []
    with sd.InputStream(samplerate=rate, channels=1, dtype='float32', device=1) as mic:
        for remaining in range(seconds, 0, -1):
            print(f'\rListening: {remaining:3d}s left', end='', flush=True)
            chunk, _ = mic.read(rate)
            chunks.append(chunk)
    print('\nRecording finished. Transcribing...', flush=True)
    samples = np.concatenate(chunks)
    segments, _ = model.transcribe(np.ravel(samples), language='en')
    text = ' '.join(segment.text.strip() for segment in segments).strip()
    print('Transcript:', text or '(no speech detected)')


if __name__ == '__main__':
    main()
