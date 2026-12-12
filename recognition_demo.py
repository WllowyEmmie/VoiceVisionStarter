"""Opt-in, local face + voice matching demo. Not for authentication or surveillance."""
import argparse
import io
import re
import secrets
import sys
import wave
from pathlib import Path

import recognition_profile as profiles

PHRASES = ('I can see the {} {} near the {}.', 'There is a {} {} beside the {}.')
COLORS = ('yellow', 'purple', 'silver', 'green', 'blue')
THINGS = ('bottle', 'basket', 'pencil', 'jacket', 'flower')
PLACES = ('window', 'table', 'door', 'garden', 'river')


def words(text):
    return re.findall('[a-z]+', text.lower())


def phrase():
    return secrets.choice(PHRASES).format(*(secrets.choice(group) for group in (COLORS, THINGS, PLACES)))


class Guide:
    def __init__(self, silent, speaker):
        self.silent, self.speaker, self.voice = silent, speaker, None

    def __call__(self, text):
        print(text, flush=True)
        if self.silent: return
        try:
            from piper_tts import PiperVoice
            import sounddevice as sd
            if self.voice is None:
                self.voice = PiperVoice.load(str(Path(__file__).resolve().parent/'voices'/'en_US-ryan-medium.onnx'))
            buf = io.BytesIO()
            with wave.open(buf, 'wb') as w: self.voice.synthesize_wav(text, w)
            buf.seek(0)
            with wave.open(buf) as w, sd.RawOutputStream(device=self.speaker, channels=w.getnchannels(), samplerate=w.getframerate(), dtype='int16') as out:
                out.write(w.readframes(w.getnframes()))
        except Exception as exc:
            self.silent = True
            print(f'Playback unavailable; continuing with on-screen prompts: {exc}', file=sys.stderr)


def record_note(mic, seconds):
    import sounddevice as sd
    input('Press Enter to start the microphone (Ctrl+C cancels): ')
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w, sd.RawInputStream(device=mic, channels=1, samplerate=16000, dtype='int16') as stream:
        w.setparams((1,2,16000,0,'NONE',''))
        for left in range(seconds,0,-1):
            print(f'\rRecording: {left}s remaining ', end='', flush=True)
            for _ in range(10):
                frames, overflow = stream.read(1600)
                if overflow: raise ValueError('Microphone overflow. Please retry.')
                w.writeframes(frames)
    print('\nMicrophone off.'); return buf.getvalue()


def speech_sample(args, say, prompt):
    from voice_service import transcribe_note
    from speaker_matcher import embed_voice
    for _ in range(2):
        say('Read the sentence on screen after starting the microphone.')
        print(f'\n  {prompt}\n', flush=True)
        audio = record_note(args.mic, 6)
        _, transcript = transcribe_note(audio)
        if words(transcript) != words(prompt):
            print(f'Heard: {transcript or "(no speech)"}. Phrase did not match; check the microphone and read the exact sentence.')
            continue
        try: return embed_voice(audio)
        except ValueError as exc: print(exc)
    raise ValueError('No usable phrase sample. No match or enrollment was accepted.')


def enroll(args, say):
    from guided_camera import capture_faces
    from voice_service import transcribe_note
    if profiles.PROFILE.exists(): raise ValueError('Profile already exists. Use check, or explicitly delete before enrolling again.')
    if input('Enroll YOUR face and voice? Numeric templates and your name will be saved locally without encryption. Type ENROLL: ').strip() != 'ENROLL': return
    say('Introduce yourself, for example: My name is Emituntun.')
    _, intro = transcribe_note(record_note(args.mic, 5))
    guess = re.sub(r'^.*?\bmy name is\s+', '', intro, flags=re.I).strip(' .!?')
    print(f'Heard: {intro or "(no speech)"}')
    name = (input(f'Confirm display name [{guess}], or type the correct spelling: ').strip() or guess)
    if not name or len(name)>64 or not name.isprintable(): raise ValueError('Please use a short printable name.')
    faces = capture_faces(True, say, camera_index=args.camera)
    if not faces:
        print('Camera capture cancelled. No profile saved.'); return
    samples = [speech_sample(args, say, s) for s in ('The little yellow bird is sitting by the window.', 'Tomorrow morning I will go for a walk in the garden.')]
    if float(profiles.unit(samples[0]) @ profiles.unit(samples[1])) < profiles.VOICE_MIN:
        raise ValueError('Enrollment voice samples were inconsistent. Retry in a quieter room.')
    if input(f'Save this profile as {name}? [y/N] ').strip().lower() != 'y': return
    profiles.save(name, profiles.average(faces), profiles.average(samples)); say('Enrollment saved.')


def check(args, say):
    from guided_camera import capture_faces
    name, ef, ev = profiles.load()
    if input('Check your face and voice locally? [y/N] ').strip().lower() != 'y': return
    faces = capture_faces(False, say, camera_index=args.camera)
    if not faces:
        print('Camera capture cancelled.'); return
    face = profiles.average(faces)
    voice = speech_sample(args, say, phrase())
    outcome, f, v = profiles.compare(face, voice, ef, ev)
    print(f'Face similarity {f:.2f} (cutoff {profiles.FACE_MIN:.2f}); voice similarity {v:.2f} (cutoff {profiles.VOICE_MIN:.2f}). These are not probabilities.')
    say(f'Welcome back, {name}.' if outcome=='match' else 'Face and voice disagree. No confident match.' if outcome=='disagree' else 'Unknown. No confident match.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['enroll','check','delete'])
    parser.add_argument('--camera', type=int, default=0); parser.add_argument('--mic',type=int,default=None)
    parser.add_argument('--speaker',type=int,default=None,help='output device index; defaults to the current Windows playback device'); parser.add_argument('--silent',action='store_true',help='show prompts without spoken playback')
    args=parser.parse_args(); say=Guide(args.silent,args.speaker)
    if args.action=='delete':
        if input('Type DELETE to remove the local face and voice profile: ').strip()=='DELETE':
            profiles.PROFILE.unlink(missing_ok=True); print('No saved profile remains at the demo path.')
        return
    (enroll if args.action=='enroll' else check)(args,say)


if __name__=='__main__':
    try: main()
    except (KeyboardInterrupt, EOFError): print('\nCancelled.'); sys.exit(1)
    except Exception as exc: print(f'Demo stopped: {exc}',file=sys.stderr); sys.exit(1)
