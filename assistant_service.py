"""Interactive desktop voice service. Run from the project's virtual environment."""
import argparse
from assistant_tools import ROOT, listen, speak
from skills import reply


def main():
    models = {p.stem: p for p in (ROOT / 'voices').glob('*.onnx') if p.with_suffix('.onnx.json').is_file()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--voice', choices=sorted(models), default='en_US-ryan-medium')
    parser.add_argument('--seconds', type=int, default=10)
    parser.add_argument('--mic', type=int, default=1)
    parser.add_argument('--speaker', type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 120:
        parser.error('--seconds must be between 1 and 120')
    if args.voice not in models:
        parser.error('Select an installed voice from the voices folder using --voice.')
    from faster_whisper import WhisperModel
    from piper_tts import PiperVoice

    print('Loading speech models...', flush=True)
    ear = WhisperModel('tiny.en', device='cpu', compute_type='int8')
    voice = PiperVoice.load(str(models[args.voice]))
    while input('Enter to record, or Q then Enter to quit: ').strip().lower() != 'q':
        text = listen(ear, args.seconds, args.mic)
        answer = reply(text)
        print(f'You: {text}\nAssistant: {answer}')
        speak(voice, answer, args.speaker)


if __name__ == '__main__':
    main()
