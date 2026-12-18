# Manual real-audio validation (Windows)

This procedure requires audio and lyrics you are authorized to process, the optional CTC runtime/model/tokenizer, and FFmpeg/FFprobe. A Whisper model is not required when source lyrics are provided. No diffusion model is needed.

1. Activate the environment and set `VERSEAI_SERVICE_TOKEN` in `.env`. Confirm `ffmpeg -version`, `ffprobe -version`, and that FFmpeg lists the `ass` filter.
2. Install the CTC runtime and explicitly download the model and tokenizer using the commands in README. Confirm their configured paths. Begin with audio shorter than `VERSEAI_ALIGNMENT_MAX_AUDIO_SECONDS` (420 seconds by default).
3. Start the service with `uvicorn app.main:app --host 127.0.0.1 --port 8000`.
4. Upload audio with original lyrics in the existing `lyrics` option using the PowerShell example in `docs/integration-contract.md`. Test English/Roman lyrics with `language: "en"`, Hindi Devanagari with `language: "hi"`, Nepali Devanagari with `language: "ne"`, and a mixed English/Devanagari example. First provide an explicit start/end range; then omit both to test lyric-based section selection.
5. Poll status and retrieve results only after completion. Compare each supplied word with the actual vocal, and inspect `text`, `display_text`, section-relative/original timestamps, `matched`, posterior diagnostics, and warnings. Include a repeated phrase and a pause between words. Incorrect/missing lyrics should yield null timings and a low-confidence/unmatched status rather than plausible-looking guessed times.
6. Inspect the Reel in a player and with `ffprobe -v error -show_streams -show_format .\verseai-reel.mp4`. Confirm portrait dimensions, audio/duration, Romanized Devanagari display, exact highlight intervals, an unhighlighted line during pauses, and no premature highlighting during held notes.
7. Submit an `incorrect_lyrics` revision with corrected source-script lyrics and a word-corresponding Romanized display correction. Confirm a new job ID and preserved attempt lineage. Acknowledge artifacts after saving outputs; release source audio only after the review/revision lifecycle is complete.
8. Record the model revision, threshold configuration, aligned word rate, repeated-phrase behavior, measured timing differences, and admin review outcomes separately for English, Hindi, Nepali, and mixed-language songs. Tune calibration only from repeated measurements.

Mocked automated tests do not verify singing alignment accuracy. This procedure has not been run as part of the code change because no user audio or model weights were supplied. Do not claim real-song synchronization is validated until representative permitted audio passes this review.
