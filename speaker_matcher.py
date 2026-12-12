"""Local CPU embeddings for short, single-speaker PCM WAV clips."""
from functools import lru_cache
import io
import struct
import wave

import av
import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

from setup_speaker_model import MODEL, verified


@lru_cache(maxsize=1)
def _session():
    if not MODEL.is_file() or not verified(data := MODEL.read_bytes()):
        raise RuntimeError('Missing or corrupt speaker model. Run setup_speaker_model.py.')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(data, opts, providers=['CPUExecutionProvider'])


def _samples(data):
    try:
        with wave.open(io.BytesIO(data), 'rb') as wav:
            ch, width, rate, count, compression, _ = wav.getparams()
            if (ch not in (1, 2) or width != 2 or compression != 'NONE'
                    or not 8000 <= rate <= 48000):
                raise ValueError('Expected 16-bit mono or stereo PCM WAV at 8–48 kHz.')
            if not rate <= count <= 30 * rate:
                raise ValueError('Expected 1–30 seconds of audio.')
            raw = wav.readframes(count)
    except (wave.Error, EOFError, struct.error, TypeError) as exc:
        raise ValueError('Invalid WAV input.') from exc
    if len(raw) != count * ch * width:
        raise ValueError('Truncated WAV samples.')
    x = np.frombuffer(raw, '<i2').reshape(-1, ch).mean(axis=1, dtype=np.float32)
    if rate != 16000:
        frame = av.AudioFrame.from_ndarray(x[None, :], format='flt', layout='mono')
        frame.sample_rate = rate
        resampler = av.AudioResampler(format='flt', layout='mono', rate=16000)
        frames = resampler.resample(frame) + resampler.resample(None)
        x = np.concatenate([f.to_ndarray().ravel() for f in frames])
    # Count non-quiet 20 ms frames, ignoring DC. Not a speech/noise classifier.
    blocks = x[:x.size // 320 * 320].reshape(-1, 320)
    active = np.flatnonzero(blocks.std(axis=1) >= 64)
    if active.size < 50:
        raise ValueError('Need at least one second of non-quiet speech.')
    return x[active[0] * 320:(active[-1] + 1) * 320]


def embed_voice(wav_bytes: bytes) -> np.ndarray:
    """Return a unit-length float32[256]; invalid, short or quiet WAV raises ValueError."""
    x = _samples(wav_bytes)
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0
    opts.frame_opts.window_type = 'hamming'  # WeSpeaker inference frontend
    opts.mel_opts.num_bins = 80
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(16000, x.tolist())  # Kaldi expects int16-scale amplitudes
    fbank.input_finished()
    feats = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
    feats -= feats.mean(axis=0)
    vector = _session().run(['embs'], {'feats': feats[None, :, :]})[0][0]
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('Audio did not yield a finite speaker embedding.')
    return vector / norm
