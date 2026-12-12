# Face + voice recognition demo

Run `python recognition_demo.py enroll` from the active project environment. This separate single-profile demo does not require the incident app or cloud services. Use a quiet, well-lit space with just the consenting participant in view. Retry if pronunciation, background noise, or pose makes a sample unclear.

1. Confirm consent, speak your introduction, and confirm the spelling of your display name. The name is a label, not evidence of identity.
2. Follow the webcam prompts to face forward, turn slightly right, then left. Hold each pose briefly. Esc cancels the camera step. The guide asks you to come closer only when a face looks too small.
3. Read two sentences to enroll your voice. Each recording starts only after Enter, after the guide stops speaking. Confirm before saving. No raw photos, videos, microphone recordings or enrollment transcripts are saved by the demo.
4. Run `python recognition_demo.py check`. Look straight at the camera, then read the freshly selected sentence; don't introduce yourself again. Speech recognition checks the words; a separate WeSpeaker model compares the sound of your voice. Both speaker and face similarities must meet their own cutoffs. Scores are cosine similarities, not identity probabilities.
5. To try a different test, have a consenting helper participate. Both unfamiliar samples should be rejected; mixing a familiar face with an unfamiliar voice should report disagreement if only the face passes. These are intended outcomes, not guaranteed. Check uses the camera and microphone sequentially, not synchronized lip motion. Do not use the result to identify bystanders, unlock a device, or make security decisions. This is not liveness or spoof detection.

A single biometric template pair and name live at `private_data/recognition_demo/profile.json` unencrypted and ignored by git. Treat embeddings as sensitive; restrict access, do not upload or share them, and run `python recognition_demo.py delete` when finished. This removes the local profile, not external backups. Enrollment refuses to overwrite an existing profile.

Use `--silent` for text prompts, `--camera N` to select another webcam, or `--mic N` / `--speaker N` for audio devices (`python -m sounddevice` lists them). Ctrl+C cancels. Whisper tiny.en may mishear proper names; you can type the spelling. A failed phrase does not return a positive match.

On another machine: install `requirements-recognition.txt` in a venv (tested on Windows x64, Python 3.13), run `python setup_face_models.py`, `python setup_speaker_model.py` and `python voice_service.py --setup`. Model setup needs internet; ordinary recognition runs locally. The local Ryan Piper voice in `voices/` is optional; missing playback falls back to text. Review license and provenance files under `models/` and `models/speaker/` before redistribution.
