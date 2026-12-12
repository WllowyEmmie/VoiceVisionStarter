"""Interactive, local-only face capture. Importing this module opens no devices.

Matcher contract: analyze the original BGR image, not the mirrored preview.
Yaw is a signed landmark shift (nose x minus eye-midpoint x, divided by
inter-eye distance), positive towards image right; it is not an angle.
The matcher must raise QualityError for multiple faces or insufficient quality.
"""

from collections.abc import Callable
from math import isfinite
from time import monotonic


_STRAIGHT = 0.10
_TURN = 0.18
_MIN_COSINE = 0.55
_HOLD_SECONDS = 0.45
_MIN_FRAMES = 3
_POSE_TIMEOUT = 30.0
_WINDOW = 'Guided face capture'
_POSES = (
    ('Look straight at the camera.', lambda yaw: abs(yaw) <= _STRAIGHT),
    ('Turn slightly to your right.', lambda yaw: yaw <= -_TURN),
    ('Turn slightly to your left.', lambda yaw: yaw >= _TURN),
)


def capture_faces(enroll: bool, say: Callable[[str], None], camera_index: int = 0) -> list:
    """Return unit vectors: straight/right/left for enrollment, straight otherwise.

    Escape or closing the preview cancels the whole capture and returns [].
    Raise TimeoutError on a pose deadline or RuntimeError on device, preview,
    matcher-output or identity errors. No partial enrollment is returned.
    """
    import cv2
    import numpy as np
    from face_matcher import QualityError, analyze

    camera = None
    window_created = False
    accepted = []
    identity = None
    closer_spoken = False
    try:
        camera = cv2.VideoCapture(camera_index)
        if not camera.isOpened():
            raise RuntimeError('Could not open the camera.')
        cv2.namedWindow(_WINDOW, cv2.WINDOW_AUTOSIZE)
        window_created = True
        poses = _POSES if enroll else _POSES[:1]
        for step, (instruction, in_pose) in enumerate(poses, 1):
            say(instruction)
            deadline = monotonic() + _POSE_TIMEOUT
            stable_since = None
            count = 0
            total = None
            while True:
                if monotonic() >= deadline:
                    raise TimeoutError(f'Face capture timed out: {instruction}')
                ok, frame = camera.read()
                if not ok or frame is None or not frame.size:
                    raise RuntimeError('Camera stopped delivering images.')
                usable = False
                status = 'Adjust slowly until the hold prompt appears.'
                try:
                    raw, box, yaw = analyze(frame)
                except QualityError as exc:
                    # Some quality failures have no usable box. Never infer
                    # distance from a generic detection/quality failure.
                    reason = str(exc).strip()
                    status = reason or 'Show one clearly lit face.'
                    small = ('face too small' in reason.lower() or
                             'face is too small' in reason.lower() or
                             getattr(exc, 'code', None) == 'face_too_small')
                else:
                    _, _, width, height = box
                    fh, fw = frame.shape[:2]
                    if not (0 < width <= fw and 0 < height <= fh and isfinite(yaw)):
                        raise RuntimeError('Invalid face geometry from matcher.')
                    small = min(width / fw, height / fh) < 0.16
                    vec = np.asarray(raw, dtype=np.float64)
                    norm = np.linalg.norm(vec)
                    if vec.ndim != 1 or not np.isfinite(norm) or norm <= 0:
                        raise RuntimeError('Invalid face embedding from matcher.')
                    vec = vec / norm
                    # Check all analyzable frames, even between target poses;
                    # never let the identity reference drift with the stream.
                    if identity is None:
                        identity = vec
                    elif (vec.shape != identity.shape or vec @ identity < _MIN_COSINE
                          or any(vec @ ref < _MIN_COSINE for ref in accepted)):
                        raise RuntimeError('Face identity changed; restart capture.')
                    usable = not small and in_pose(yaw)

                if small:
                    status = 'Come a little closer.'
                    if not closer_spoken:
                        closer_spoken = True
                        say(status)
                if usable:
                    if stable_since is None:
                        stable_since = monotonic()
                        total = vec.copy()
                    else:
                        total += vec
                    count += 1
                    status = 'Hold this pose...'
                else:
                    stable_since = total = None
                    count = 0

                preview = cv2.flip(frame, 1)
                for y, text in ((28, f'{step}/{len(poses)}  {instruction}'),
                                (56, status[:68]), (84, 'Mirrored preview | Esc: cancel')):
                    cv2.putText(preview, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (0, 255, 255), 2)
                cv2.imshow(_WINDOW, preview)
                if cv2.waitKey(1) & 0xff == 27:
                    return []
                if cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return []
                now = monotonic()
                if now >= deadline:
                    raise TimeoutError(f'Face capture timed out: {instruction}')
                if count >= _MIN_FRAMES and now - stable_since >= _HOLD_SECONDS:
                    accepted.append(total / np.linalg.norm(total))
                    break
        return accepted
    except cv2.error as exc:
        raise RuntimeError('Camera or preview window unavailable.') from exc
    finally:
        try:
            if camera is not None:
                camera.release()
        finally:
            if window_created:
                try:
                    cv2.destroyWindow(_WINDOW)
                except cv2.error:
                    pass  # Already closed by the user.
