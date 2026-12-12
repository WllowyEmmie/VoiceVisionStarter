"""Install pinned OpenCV Zoo weights; SHA-256 values are upstream Git LFS OIDs."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL_DIR = Path(__file__).resolve().parent / 'models'
REV = '48b10fa505aeb51fbd127fc60a5c660040e823b7'
BASE = f'https://media.githubusercontent.com/media/opencv/opencv_zoo/{REV}/models'
YUNET = 'face_detection_yunet_2023mar.onnx'
SFACE = 'face_recognition_sface_2021dec.onnx'
MODELS = {
    YUNET: ('face_detection_yunet', 232589, '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'),
    SFACE: ('face_recognition_sface', 38696353, '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'),
}


def verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest() == digest


def install():
    MODEL_DIR.mkdir(exist_ok=True)
    for name, (folder, size, digest) in MODELS.items():
        dest = MODEL_DIR / name
        if not verified(dest, size, digest):
            tmp = None
            try:
                with urlopen(f'{BASE}/{folder}/{name}', timeout=60) as src, NamedTemporaryFile(dir=MODEL_DIR, delete=False) as out:
                    tmp = Path(out.name)
                    while chunk := src.read(1024 * 1024):
                        out.write(chunk)
                        if out.tell() > size:
                            raise ValueError(f'Oversized download: {name}')
                if not verified(tmp, size, digest):
                    raise ValueError(f'Integrity check failed: {name}')
                os.replace(tmp, dest)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
        print(f'Verified {name}')


if __name__ == '__main__':
    install()
