"""Explicit download/repair of the pinned WeSpeaker model; no audio is used."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = 'f0c48c298fd835726c27956a5d617bad7115627e'
NAME = 'voxceleb_resnet34_LM.onnx'
URL = f'https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/{REVISION}/{NAME}'
MODEL = Path(__file__).resolve().parent / 'models' / 'speaker' / NAME
SIZE = 26530309
SHA256 = '7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068'


def verified(data):
    return len(data) == SIZE and sha256(data).hexdigest() == SHA256


def main():
    if MODEL.is_file() and MODEL.stat().st_size == SIZE and verified(MODEL.read_bytes()):
        print('Verified existing model:', MODEL)
        return
    with urlopen(URL, timeout=90) as response:
        data = response.read(SIZE + 1)
    if not verified(data):
        raise RuntimeError('Model size or SHA-256 mismatch; not installed')
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MODEL.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        path.write_bytes(data)
        path.replace(MODEL)
    finally:
        path.unlink(missing_ok=True)
    print('Installed verified model:', MODEL)


if __name__ == '__main__':
    main()
