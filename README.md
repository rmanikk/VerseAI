# VerseAI

VerseAI is an independent Python/FastAPI service that accepts authorized audio from VerseServer, selects or honors a song section, transcribes lyrics, produces Romanized display text, synchronizes available word timings, and renders a vertical lyric Reel. VerseServer remains the system of record and owns approvals, permanent storage, and publishing. VerseAI does not connect to its database or Backblaze B2.

## Processing and limitations

The API uses authenticated `/v1` routes and a bounded local worker. SQLite persists job states and idempotency across restarts. Each attempt uses temporary files and is retained for configured cleanup/acknowledgement. Use one service instance per data directory. Move queue/state to shared infrastructure before multi-instance deployment.

An explicit start/end range is validated and honored. Without it, VerseAI ranks up to five alternatives using transcript continuity, section length, and loudness; it does not claim to recognize choruses or objectively choose the best part. Faster-Whisper provides word timestamps, but these are not a singing-specific forced alignment. Supplied/corrected text is matched conservatively to recognized words. Unmatched words have null times; confidence and uncertainty remain visible.

Nepali/Hindi display text uses an included rule-based Romanizer with common colloquial spellings; original ASR text is preserved separately. Review Romanization for dialect, names, and song-specific spellings. English tokens are retained. No lyric is sent to background image generation or invented by it.

FFmpeg renders a 9:16 video with one adaptive lyric-safe background and word highlighting from the same timing JSON. The default background is procedural and is reported as such. An optional local Diffusers provider is available only when dependencies and model weights are installed explicitly. On an 8 GB RAM / 2 GB graphics laptop, CPU diffusion may be slow or fail; procedural fallback is recommended. The AI provider does not automatically download weights.

## Windows prerequisites

- Windows, Python 3.12 (tested environment: 3.12.10).
- FFmpeg and FFprobe in `PATH`; the build needs `libass`, FreeType/HarfBuzz support and `libx264`.
- A system font with Latin and Devanagari glyphs. The final displayed lyric text is Romanized; Devanagari remains in data for review.
- Free disk space for temporary audio/video and manually installed models.

Check the executable build with `ffmpeg -version` and `ffmpeg -filters | Select-String ass`. The API does not install FFmpeg.

## Setup

```powershell
cd C:\Users\dell\Desktop\VerseAI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `VERSEAI_SERVICE_TOKEN` in `.env` to a random secret of at least 32 characters, shared only with VerseServer through a secret store. Keep `.env` out of source control. Review the remaining options in `.env.example`. Do not put Backblaze credentials in VerseAI.

### Optional transcription engine and weights

```powershell
python -m pip install -r requirements-transcription.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Systran/faster-whisper-small', local_dir='models/small')"
```

The download command is an explicit setup action; API startup never downloads a model. The default `small` multilingual model and CPU `int8` setting are a starting point, not an accuracy guarantee for singing. `medium` may improve some language recognition at substantially higher memory and runtime cost; large models are not recommended on this laptop. Configure `VERSEAI_WHISPER_MODEL`, `VERSEAI_MODEL_DIR`, beam/best-of and decoding settings, then measure real songs. Automatic language detection is default; a job can provide an explicit Whisper language code. Keep concurrency at one on the stated machine.

### Optional local image generation

The default `procedural` provider needs only core dependencies and works without a model. For local Diffusers weights, install CPU PyTorch from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) first, then:

```powershell
python -m pip install -r requirements-image-generation.txt
```

Download a compatible model manually into a local directory, set `VERSEAI_BACKGROUND_PROVIDER=diffusers_local`, `VERSEAI_BACKGROUND_MODEL_PATH`, and a reviewed `VERSEAI_BACKGROUND_LICENSE_NOTE`. Use only model weights whose license and use restrictions you have checked. Smaller diffusion models can fit CPU-only use more readily but remain slow and do not guarantee anime quality. No model weights are included, and no paid service or API key is required.

## Run and test

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd C:\Users\dell\Desktop\VerseAI
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The automated FFmpeg render smoke test uses synthetic audio and does not load AI models. Mocked tests validate transcription and local diffusion interfaces, not model quality. See [`docs/manual-test.md`](docs/manual-test.md) for a real-audio procedure.

## API and VerseServer

All `/v1` operations require `Authorization: Bearer <token>`. Submit multipart audio at `POST /v1/jobs`, poll `GET /v1/jobs/{id}`, fetch `GET /v1/jobs/{id}/result`, download `GET /v1/jobs/{id}/video`, and submit corrections with `POST /v1/jobs/{id}/revisions`. VerseServer should acknowledge temporary artifact cleanup only after storing the result and video. There are no callback or arbitrary remote URL inputs.

See [`docs/integration-contract.md`](docs/integration-contract.md), [`docs/karaoke-schema.json`](docs/karaoke-schema.json), and [`docs/examples/karaoke.json`](docs/examples/karaoke.json). VerseServer source was not available in this workspace, so route/status/category/database conventions there still require confirmation before production integration.

## Troubleshooting

- `MODEL_UNAVAILABLE`: install `requirements-transcription.txt` and manually place the configured model under `VERSEAI_MODEL_DIR`.
- FFmpeg errors: ensure both `ffmpeg` and `ffprobe` resolve and the FFmpeg build supports ASS subtitles and H.264.
- Devanagari font problems in source-review data are separate from the Latin display text; use a font that supports both scripts if the artwork/metadata renderer needs it.
- Slow processing or memory pressure: keep one worker, use CPU `int8`, use `small`, avoid local diffusion, and ensure cleanup/retention has enough disk capacity.
- Timing offset: inspect the audio extraction and reported synchronization confidence first. Use `synchronization_offset_ms` only as a measured calibration, with positive values moving words later.
