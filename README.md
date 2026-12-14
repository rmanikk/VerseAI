# VerseAI

VerseAI is an independent Python service for audio inspection, short-section selection, lyric transcription, word-level timing, and vertical lyric Reel rendering. VerseServer remains responsible for its production queue and approvals, database records, permanent Backblaze B2 storage, and publishing. VerseAI has no VerseServer database or B2 credentials.

## Architecture and limits

FastAPI exposes authenticated `/v1` endpoints. A bounded local worker executes the processing pipeline. SQLite stores job metadata, idempotency keys, status, and result JSON across API restarts. Audio and render files are temporary under `temp/`; the API retains them for 72 hours by default or until VerseServer acknowledges download. SQLite and temporary files are local to one VerseAI instance: run one instance against a given data directory. A future multi-machine deployment should move job state and queue to a shared database/queue.

Automatic section ranking currently uses loudness and energy-window heuristics. It does not detect vocals, musical form, transitions, or lyrics suitability. The result reports this limitation and returns alternate candidates. Explicit timestamps are honored and validated; they are never silently replaced. Transcription uses optional faster-whisper with a locally installed model. If the package/model is absent, the job fails clearly instead of downloading a model or fabricating lyrics. Word times are based on the recognizer's word timestamps; supplied lyric text is checked against the transcription and mismatches are reported.

## Windows setup (PowerShell)

Python 3.12 is required. Install FFmpeg separately and make both `ffmpeg` and `ffprobe` available in PATH. The renderer also needs an FFmpeg build with `libass`, `libfreetype`, and H.264 support. Install a font that includes Devanagari glyphs (for example, Noto Sans Devanagari) and set `VERSEAI_VIDEO_FONT` to its font family. Verify shaping on the target Windows/FFmpeg build before production use.

```powershell
cd C:\Users\dell\Desktop\VerseAI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Generate a secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"`, then set that value for `VERSEAI_SERVICE_TOKEN` in `.env` and share it with VerseServer using a secret store. The example placeholder is rejected; tokens shorter than 32 characters are treated as unconfigured. Never commit `.env`. Optional transcription install:

```powershell
python -m pip install -r requirements-transcription.txt
```

Download the desired CTranslate2 faster-whisper model files explicitly into `models\small` (or configure `VERSEAI_WHISPER_MODEL` and `VERSEAI_MODEL_DIR` accordingly). No model is fetched by application startup. A small model is a reasonable CPU-first starting point on an 8 GB laptop; the `small` model may still be slow or memory intensive. Start with one concurrent job and monitor memory.

After installing the optional transcription dependencies, this explicit command downloads the model snapshot (it is not run by VerseAI):

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Systran/faster-whisper-small', local_dir='models/small')"
```

After installing the optional transcription dependencies, this explicit command downloads the model snapshot (it is not run by VerseAI):

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Systran/faster-whisper-small', local_dir='models/small')"
```

Run the service:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Run automated tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Configuration

See `.env.example` for all supported settings. Authentication is required for all `/v1` endpoints. `/health` is intentionally unauthenticated for local liveness probing. `VERSEAI_DATA_DIR` and `VERSEAI_DATABASE_PATH` must be writable. Retention deletes files only; completed job metadata remains in SQLite. Set a suitably private data directory and disk quota.

## API and VerseServer integration

The detailed contract, schemas, examples, and known integration questions are in [`docs/integration-contract.md`](docs/integration-contract.md). Submit multipart audio, poll job status, fetch result JSON, download the MP4, persist both in VerseServer, then call acknowledge so VerseAI can remove temporary files. Do not send callback URLs or remote media URLs: this API intentionally accepts uploads only, avoiding SSRF.

The machine-readable karaoke timing schema is [`docs/karaoke-schema.json`](docs/karaoke-schema.json).

The machine-readable karaoke timing schema is [`docs/karaoke-schema.json`](docs/karaoke-schema.json).

## Manual smoke test

1. Confirm `ffmpeg -version`, `ffprobe -version`, and the required FFmpeg filters/codecs are available.
2. Install a local transcription model and set a private service token.
3. Start VerseAI and submit a short audio file with an explicit start/end range first.
4. Poll the returned status URL until completed; inspect the language, timing, alternatives, and warnings in result JSON.
5. Download the MP4 and verify its portrait dimensions, audio, lyric script, and duration in a media player and with `ffprobe`.
6. Repeat without timestamps to inspect ranked candidates. Submit a correction revision and confirm it receives a new job ID while the previous attempt metadata remains available.
7. After storing both outputs, acknowledge the job and verify the video is no longer downloadable.

No real Nepali/Hindi transcription, Devanagari shaping, or FFmpeg rendering is claimed until this procedure has been run on the target Windows machine with the actual model and font.
