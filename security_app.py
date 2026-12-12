"""Consent-based local security media collection demo."""
import argparse
from contextlib import closing
import io
from pathlib import Path
import wave
from tkinter import Tk, filedialog
from PIL import Image
import sounddevice as sd
import security_store as store


def confirm(prompt):
    return input(prompt + ' [y/N] ').strip().lower() == 'y'


def voice(seconds):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        with sd.RawInputStream(device=1, samplerate=16000, channels=1, dtype='int16') as mic:
            for left in range(seconds, 0, -1):
                print(f'\rRecording: {left:2}s left', end='', flush=True)
                wav.writeframes(mic.read(16000)[0])
    print()
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    rec = subs.add_parser('voice', help='request consent and record microphone audio')
    rec.add_argument('--seconds', type=int, default=10)
    subs.add_parser('image', help='choose a JPEG or PNG file to store')
    subs.add_parser('list', help='list stored items')
    subs.add_parser('delete').add_argument('id')
    args = parser.parse_args()
    with closing(store.connect()) as db:
        if args.command == 'list':
            items = list(store.list_items(db))
            print('ID | type | saved (UTC)' if items else 'No stored items.')
            for item in items:
                print(' | '.join(item))
        elif args.command == 'delete':
            if confirm('Delete this saved copy and catalog entry?'):
                print('Deleted.' if store.delete(db, args.id) else 'ID not found.')
        elif args.command == 'voice':
            if not 1 <= args.seconds <= 120:
                parser.error('--seconds must be between 1 and 120')
            if confirm(f'Record {args.seconds}s from the microphone and save locally?'):
                print('Saved ID:', store.save(db, 'voice', '.wav', voice(args.seconds)))
        else:
            root = Tk()
            root.withdraw()
            try:
                name = filedialog.askopenfilename(title='Choose an image to store locally', filetypes=[('Images', '*.png *.jpg *.jpeg')])
            finally:
                root.destroy()
            if not name or not confirm(f'Store a local copy of {Path(name).name}, including its metadata?'):
                return
            with open(name, 'rb') as stream:
                data = stream.read(20 * 1024 * 1024 + 1)
            if len(data) > 20 * 1024 * 1024:
                parser.error('Image exceeds 20 MiB')
            with Image.open(io.BytesIO(data), formats=['PNG', 'JPEG']) as image:
                suffix = '.png' if image.format == 'PNG' else '.jpg'
                image.verify()
            print('Saved ID:', store.save(db, 'image', suffix, data))


if __name__ == '__main__':
    main()
