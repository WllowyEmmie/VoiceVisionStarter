"""Identity of the pinned, local ONNX Model Zoo artifact."""
import hashlib
from pathlib import Path

FILENAME = 'ssd_mobilenet_v1_12.onnx'
MODEL_PATH = Path(__file__).resolve().parent / 'models' / FILENAME
REVISION = '019281f3fcb151a90e491f3b2f0273f9f31bd6be'
URL = f'https://huggingface.co/onnxmodelzoo/ssd_mobilenet_v1_12/resolve/{REVISION}/{FILENAME}'
SHA256 = 'b8fba5e404077d4048d27fcd1667e85e27e192eb9bf51e696c46a3acd7d21058'
SIZE = 29461455
MODEL_VERSION = f'ssd_mobilenet_v1_12:{SHA256}'


def verified(data: bytes) -> bool:
    return len(data) == SIZE and hashlib.sha256(data).hexdigest() == SHA256
