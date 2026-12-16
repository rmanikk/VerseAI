# Manual real-audio validation (Windows)

This procedure requires a song file you are authorized to process, the optional transcription package, a local Whisper model, and FFmpeg/FFprobe. It does not require a diffusion model.

1. Activate the environment and set a valid `VERSEAI_SERVICE_TOKEN` in `.env`. Confirm `ffmpeg -version`, `ffprobe -version`, and that FFmpeg lists the `ass` filter.
2. Start the service with `uvicorn app.main:app --host 127.0.0.1 --port 8000`.
3. In another PowerShell window, set `$env:VERSEAI_SERVICE_TOKEN` to the same token and upload a short authorized audio file using the PowerShell sample in `docs/integration-contract.md`. First test an explicit timestamp pair. For an automatic selection test, omit both timestamps.
4. Poll the status endpoint. Check stage changes and progress, then retrieve result JSON and MP4 only after `COMPLETED`.
5. Check selected source offsets, word-relative times, original-song times, confidence/uncertainty, detected language, and Romanized `display_text`. Review whether named entities, dialect, code-switching, and sung words were recognized correctly.
6. Inspect the MP4 in a player and with `ffprobe -v error -show_streams -show_format .\verseai-reel.mp4`. Confirm 9:16 dimensions, duration/audio, font fallback, text contrast, no Devanagari in displayed subtitles, and word highlight timing against the singer.
7. Submit one `incorrect_lyrics` or `incorrect_synchronization` revision. Confirm it receives a new job ID and preserves attempt lineage. Then acknowledge artifacts only after saving outputs; confirm download returns `410` afterwards. Release original audio only after the full review/revision lifecycle ends.
8. Repeat with Nepali, Hindi, English, and mixed-language songs. Record recognizer version/model, language settings, miss rates, timing discrepancies, and measured calibration. A global offset should be based on repeated measurements, not one song.

Mocked automated tests do not verify actual transcription accuracy. This real-audio procedure has not been run as part of the code change because no user audio/model weights were supplied.
