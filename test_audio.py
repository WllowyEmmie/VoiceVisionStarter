"""Run manually to test microphone capture and playback; no files or network."""
import sounddevice as sd


def main():
    rate = 44100
    input_device, output_device = 1, 5  # Realtek microphone and speakers (MME)
    input('Press Enter to start a five-second microphone test...')
    print('Recording now. Say a few words.', flush=True)
    with sd.RawInputStream(device=input_device, samplerate=rate, channels=1, dtype='int16') as mic:
        audio = b''.join(bytes(mic.read(rate // 10)[0]) for _ in range(50))
    print('Playing back through your Realtek speakers/headphones...')
    with sd.RawOutputStream(device=output_device, samplerate=rate, channels=1, dtype='int16') as speaker:
        speaker.write(audio)


if __name__ == '__main__':
    main()
