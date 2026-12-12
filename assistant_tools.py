"""Local tools used by the desktop assistant."""
from pathlib import Path
import wave

ROOT = Path(__file__).resolve().parent


def listen(model, seconds, device):
    import numpy as np
    import sounddevice as sd

    chunks = []
    with sd.InputStream(device=device, channels=1, samplerate=16000, dtype='float32') as mic:
        for left in range(seconds, 0, -1):
            print(f'\rListening: {left:2}s left', end='', flush=True)
            chunks.append(mic.read(16000)[0])
    print('\nTranscribing...', flush=True)
    segments, _ = model.transcribe(np.concatenate(chunks).ravel(), language='en', vad_filter=True)
    return ' '.join(s.text.strip() for s in segments).strip()


def speak(voice, text, device):
    import sounddevice as sd

    path = ROOT / 'audio' / 'reply.wav'
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), 'wb') as wav:
        voice.synthesize_wav(text, wav)
    with wave.open(str(path), 'rb') as wav:
        with sd.RawOutputStream(device=device, samplerate=wav.getframerate(), channels=wav.getnchannels(), dtype='int16') as out:
            out.write(wav.readframes(wav.getnframes()))
