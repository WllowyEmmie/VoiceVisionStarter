"""Offline, on-demand CPU object detection. Images and results are never saved."""
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from vision_model import MODEL_PATH, MODEL_VERSION, SIZE, verified

MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 16_000_000
MIN_CONFIDENCE = 0.5
OUTPUTS = ['num_detections', 'detection_boxes', 'detection_scores', 'detection_classes']
# COCO category IDs are sparse; do not enumerate only the 80 named categories.
_LABELS = ('_|person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|'
           'fire hydrant|_|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|'
           'bear|zebra|giraffe|_|backpack|umbrella|_|_|handbag|tie|suitcase|frisbee|skis|'
           'snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|'
           'tennis racket|bottle|_|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|'
           'orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|_|'
           'dining table|_|_|toilet|_|tv|laptop|mouse|remote|keyboard|cell phone|microwave|'
           'oven|toaster|sink|refrigerator|_|book|clock|vase|scissors|teddy bear|hair drier|'
           'toothbrush').split('|')


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort
    try:
        with MODEL_PATH.open('rb') as f:
            data = f.read(SIZE + 1)
    except FileNotFoundError as e:
        raise FileNotFoundError('Missing vision model; run setup_vision_model.py') from e
    if not verified(data):
        raise RuntimeError('Invalid vision model; run setup_vision_model.py')
    ort.disable_telemetry_events()
    return ort.InferenceSession(data, providers=['CPUExecutionProvider'])


def _input(data):
    if not isinstance(data, bytes):
        raise TypeError('Expected encoded image bytes')
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError('Empty or oversized image file')
    with Image.open(BytesIO(data), formats=('JPEG', 'PNG', 'WEBP')) as img:
        if img.width * img.height > MAX_PIXELS:
            raise ValueError('Image exceeds pixel limit')
        # Use the first frame; no cropping or letterboxing before the graph.
        return np.array(ImageOps.exif_transpose(img).convert('RGB'))[None, ...]


def detect_image(data: bytes) -> tuple[str, list[dict]]:
    """Detect COCO objects in a JPEG, PNG or WebP. Boxes are oriented-view xyxy.

    An empty list means inference succeeded but no usable box scored >= 0.5.
    Invalid images, model setup errors and runtime failures raise exceptions.
    """
    tensor = _input(data)
    count, boxes, scores, classes = _session().run(OUTPUTS, {'inputs': tensor})
    n = int(count[0])
    if n != count[0] or not 0 <= n <= min(len(boxes[0]), len(scores[0]), len(classes[0])):
        raise RuntimeError('Invalid detection count')
    detections = []
    for i in range(n):
        score = float(scores[0, i])
        if not MIN_CONFIDENCE <= score <= 1 or not np.isfinite(boxes[0, i]).all():
            continue
        category = int(classes[0, i])
        if not 0 < category < len(_LABELS) or _LABELS[category] == '_':
            continue
        y1, x1, y2, x2 = np.clip(boxes[0, i], 0, 1).tolist()
        if x1 < x2 and y1 < y2:
            detections.append(dict(label=_LABELS[category], confidence=score, box=[x1, y1, x2, y2]))
    return MODEL_VERSION, detections
