"""Single-user demonstration profile; stores numeric templates, never raw recordings."""
import json
import os
from pathlib import Path
import numpy as np

PROFILE = Path(__file__).resolve().parent / 'private_data' / 'recognition_demo' / 'profile.json'
# Demo cutoffs, NOT calibrated identity or access-control thresholds.
FACE_MIN = 0.40
VOICE_MIN = 0.55
VERSION = 1


def unit(vector):
    a = np.asarray(vector, dtype=np.float32)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or np.linalg.norm(a) <= 1e-8:
        raise ValueError('Invalid recognition template.')
    return a / np.linalg.norm(a)


def average(samples):
    return unit(np.stack([unit(x) for x in samples]).mean(axis=0))


def save(name, face, voice, *, path=PROFILE):
    name = name.strip()
    if not name or len(name) > 64 or not name.isprintable():
        raise ValueError('Use a display name of 1–64 printable characters.')
    doc = {'version': VERSION, 'name': name, 'face': unit(face).tolist(), 'voice': unit(voice).tolist()}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: never replace another person's enrollment.
    with path.open('x', encoding='utf-8') as f:
        try:
            json.dump(doc, f, allow_nan=False); f.flush(); os.fsync(f.fileno())
        except BaseException:
            f.close(); path.unlink(missing_ok=True); raise


def load(path=PROFILE):
    if not path.is_file(): raise ValueError('No enrolled profile. Run the enroll command first.')
    doc = json.loads(path.read_text(encoding='utf-8'))
    if doc.get('version') != VERSION: raise ValueError('Incompatible profile. Delete and enroll again.')
    return doc['name'], unit(doc['face']), unit(doc['voice'])


def compare(face, voice, enrolled_face, enrolled_voice):
    f = float(np.dot(unit(face), unit(enrolled_face))); v = float(np.dot(unit(voice), unit(enrolled_voice)))
    face_ok, voice_ok = f >= FACE_MIN, v >= VOICE_MIN
    outcome = 'match' if face_ok and voice_ok else ('disagree' if face_ok != voice_ok else 'unknown')
    return outcome, f, v
