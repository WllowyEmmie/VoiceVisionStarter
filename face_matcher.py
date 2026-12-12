"""Local YuNet/SFace inference. No capture, downloads or model loads on import."""
from functools import lru_cache
from threading import Lock

import cv2
import numpy as np

from setup_face_models import MODEL_DIR, MODELS, SFACE, YUNET, verified

SCORE = 0.9
NMS = 0.3
MIN_SIDE = 64  # visible face box pixels, in original frame coordinates
_LOCK = Lock()  # YuNet input size is mutable; do not interleave frames.


class QualityError(ValueError):
    """Frame is unsuitable; message can be shown directly to the participant."""


@lru_cache(maxsize=1)
def _models():
    for name, (_, size, digest) in MODELS.items():
        if not verified(MODEL_DIR / name, size, digest):
            raise RuntimeError(f'Missing or invalid {name}; run setup_face_models.py')
    cpu = cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
    return (cv2.FaceDetectorYN.create(str(MODEL_DIR / YUNET), '', (320, 320), SCORE, NMS, 5000, *cpu),
            cv2.FaceRecognizerSF.create(str(MODEL_DIR / SFACE), '', *cpu))


def _select(faces, width, height):
    if faces is None or not len(faces):
        raise QualityError('No face detected. Face the camera in good light.')
    if len(faces) != 1:
        raise QualityError('Multiple faces. Keep only one person in view.')
    face = faces[0]
    x, y, w, h = face[:4]
    left, top = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    w = min(width, int(np.ceil(x + w))) - left
    h = min(height, int(np.ceil(y + h))) - top
    if min(w, h) < MIN_SIDE:
        raise QualityError('Face too small. Move closer and center your face.')
    return face, (left, top, w, h)


def _yaw(face):
    eye1, eye2, nose = face[[4, 6, 8]]
    span = np.hypot(eye2 - eye1, face[7] - face[5])
    if span < 1:
        raise QualityError('Eyes unclear. Turn toward the camera.')
    return float(np.clip((nose - (eye1 + eye2) / 2) / span, -1, 1))


def analyze(frame_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int], float]:
    """Return unit 128-D float32 embedding, clipped pixel (x,y,w,h), yaw proxy.

    Yaw is nose x-offset from eye midpoint / full 2-D inter-eye distance, clipped
    to [-1,1]: positive toward image right, zero centered. Not degrees. A
    horizontally mirrored input reverses the convention relative to the room.
    """
    if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8
            or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or not frame_bgr.size):
        raise QualityError('Supply a nonempty uint8 BGR image.')
    h, w = frame_bgr.shape[:2]
    with _LOCK:
        detector, recognizer = _models()
        detector.setInputSize((w, h))
        _, faces = detector.detect(frame_bgr)
        face, box = _select(faces, w, h)
        yaw = _yaw(face)
        aligned = recognizer.alignCrop(frame_bgr, face)
        vector = recognizer.feature(aligned).flatten()
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise QualityError('Unusable embedding. Try again in better light.')
    return vector / norm, box, yaw


def _demo():
    camera = cv2.VideoCapture(0)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit('Cannot read camera. Check device and permissions.')
            try:
                _, (x, y, w, h), yaw = analyze(frame)
                cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), (0, 255, 0), 2)
                message = f'Yaw {yaw:+.2f}'
            except QualityError as exc:
                message = str(exc)
            cv2.putText(frame, message, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow('Local face demo (Q or Esc to quit)', frame)
            if cv2.waitKey(1) & 0xff in (27, ord('q')):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--webcam', action='store_true', help='open camera 0 locally; save nothing')
    if parser.parse_args().webcam:
        _demo()
    else:
        parser.print_help()
