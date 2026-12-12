"""Run explicitly to fetch the model. Does not read or transmit user images."""
import os
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from vision_model import MODEL_PATH, SIZE, URL, verified


def main():
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size == SIZE and verified(MODEL_PATH.read_bytes()):
        print('Verified existing model:', MODEL_PATH)
        return
    with urlopen(URL, timeout=90) as response:
        data = response.read(SIZE + 1)
    if not verified(data):
        raise RuntimeError('Downloaded model size or SHA-256 mismatch; not installed')
    MODEL_PATH.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_PATH.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.close()
            os.replace(tmp.name, MODEL_PATH)
        finally:
            tmp.close()
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
    print('Installed verified model:', MODEL_PATH)


if __name__ == '__main__':
    main()
