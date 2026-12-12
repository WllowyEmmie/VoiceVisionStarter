# Local Windows incident log

In the project's active Python environment run `python incident_app.py`. This is a desktop application, not a FastAPI endpoint or a Docker service.

1. Enter an incident title. Press **Record / retry** when you are ready to turn the default microphone on for ten seconds. The status line shows the countdown.
2. Select **Attach / replace image** and choose a JPEG or PNG. The original image (including metadata) will be kept if you save. No camera is activated.
3. Review the preview and use **Play voice note** (Realtek output 5 on this PC). Retake, replace, or discard the draft as needed.
4. Optional: **Image review → Analyze image locally** draws numbered boxes and lists labels. Dismiss incorrect detections. **Voice transcript → Transcribe recorded note locally** converts speech to English text; correct any mistakes before saving. Replacing a photo or recording clears that item's analysis. The models do not identify people or authenticate speakers.
5. Press **Save incident**. Search by title, select a result and click **Open selected**. The opened incident is read-only. Delete requires confirmation. Deleting the saved copy does not delete the original image.

Audio and image drafts stay in application memory until Save. Saved incident files and the catalog live under `private_data` outside the cloud. The earlier standalone voice/image collector remains separate. There is no continuous monitoring, upload, login, encryption by the app, or automatic retention policy. Use test data until access control, disk protection, retention, and backups are configured. Do not share or commit `private_data`.

On a new PC, install `requirements-desktop.txt`, run `python setup_vision_model.py` and `python voice_service.py --setup` to obtain models before first use. Setup needs internet; incident analysis does not. On reopen, saved labels and the reviewed transcript are loaded without inference.

Storage tests: `python -m unittest -v test_incident_store` (temporary storage only).
