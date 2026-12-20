# VerseAI

VerseAI is an independent Python/FastAPI service that accepts authorized audio and, when available, trusted original lyrics from VerseServer. For supplied lyrics, VerseAI aligns those exact words to the song audio and uses them as the displayed text source. It preserves original text and separately creates Romanized display text for Hindi/Nepali. Whisper transcription remains a fallback for requests without supplied lyrics and is not the primary lyric source when lyrics are supplied. VerseServer remains the system of record and owns approvals, permanent storage, and publishing. VerseAI does not connect to its database or Backblaze B2.

## Processing and limitations

The API uses authenticated `/v1` routes and a bounded local worker. SQLite persists job states and idempotency across restarts. Each attempt uses temporary files and is retained for configured cleanup/acknowledgement. Use one service instance per data directory. Move queue/state to shared infrastructure before multi-instance deployment.

When `lyrics` is supplied, VerseAI runs a local CTC forced aligner directly against the original script. It does not transcribe or replace those lyrics. With no explicit timestamps, the same aligned source lyrics provide candidate vocal passages, so section selection does not depend on Whisper. With timestamps, the provided range is honored. Word timing is taken from CTC frame paths; CTC posterior and blank-margin checks reject weak words and return explicit `partial_alignment`, `low_confidence`, or `unmatched` states. Even high-scoring output is marked `aligned_unverified`: the model is speech-trained, not singing-trained, and its scores are heuristics rather than calibrated proof. Unmatched words have null times.

The supplied `lyrics` field preserves VerseServer's original text. For Hindi/Nepali Devanagari, provide `language: "hi"` or `"ne"`. The CTC model aligns the original Devanagari. The Reel displays the original line with a smaller Romanized line underneath, using the same word intervals for both. English remains a single line. Optional `romanized_lyrics` supplies display spelling corrections and must retain the same lines and word order/count. Romanized-only input remains supported for compatibility. A category is not used to guess language.

Nepali/Hindi display text uses an included rule-based Romanizer with common colloquial spellings; original ASR text is preserved separately. Review Romanization for dialect, names, and song-specific spellings. English tokens are retained. No lyric is sent to background image generation or invented by it.

FFmpeg renders a 9:16 video and derives its word highlights from the same karaoke timestamps. The pipeline uses the configured procedural background by default. Set the existing job option `background: "solid"` for black, or select an explicitly configured local provider. A failed background generation can fall back to black when enabled.

## Windows prerequisites

- Windows, Python 3.12 (tested environment: 3.12.10).
- FFmpeg and FFprobe in `PATH`; the build needs `libass`, FreeType/HarfBuzz support and `libx264`.
- A font with Latin and Devanagari glyphs for bilingual Reels. VerseAI detects common Nirmala UI and Noto Sans Devanagari installations. Set `VERSEAI_DEVANAGARI_FONT_PATH` to a TTF, OTF or TTC file if needed. [Noto Sans Devanagari](https://fonts.google.com/noto/specimen/Noto+Sans+Devanagari) is available under the SIL Open Font License.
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

### Optional supplied-lyrics alignment model

The model used by the CTC adapter is the Apache-2.0 Mimia student CTC forced-alignment model, distilled from Omnilingual ASR CTC 300M v2 and trained on FLEURS audio in 102 languages. The model card lists the 10.9 MB `student-s6-r4fix.int8.onnx` weights. The required `tokens.txt` is in the corresponding Omnilingual CTC v2 vocabulary repository. FLEURS includes Hindi and Nepali, and the vocabulary is character based, but this documents speech/language coverage rather than reliability on singing. Neither singing accuracy nor this local model's results on VerseAI audio have been validated.

Install the optional CPU runtime and download the two exact assets explicitly:

```powershell
python -m pip install -r requirements-alignment.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='clairemcw/mimia-student-aligner', local_dir='models/alignment/mimia-student-aligner', allow_patterns=['student-s6-r4fix.int8.onnx'])"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='clairemcw/omnilingual-asr-300M-ctc-v2-int8', local_dir='models/alignment/omnilingual', allow_patterns=['tokens.txt'])"
```

The model card documents a 16 kHz mono waveform and a 50 Hz output frame rate with a 10,288-character vocabulary. VerseAI checks the model/tokenizer files lazily at job processing time and never downloads them at API startup. Defaults live in `models/alignment/`; override `VERSEAI_ALIGNMENT_MODEL_PATH` and `VERSEAI_ALIGNMENT_TOKENS_PATH` when needed. To contain memory use on an 8 GB development machine, the default maximum audio length is 420 seconds and a single alignment is limited to 5,000 normalized characters. If the model, vocabulary, or a required script character is absent/incompatible, supplied-lyrics jobs fail clearly; they do not silently fall back to Whisper. The thresholds `VERSEAI_ALIGNMENT_MIN_TOKEN_POSTERIOR` and `VERSEAI_ALIGNMENT_MIN_WORD_MARGIN` are conservative, uncalibrated gates and must be evaluated on permitted real songs.

The model cards are [Mimia student aligner](https://huggingface.co/clairemcw/mimia-student-aligner) and [Omnilingual CTC v2 tokens/model](https://huggingface.co/clairemcw/omnilingual-asr-300M-ctc-v2-int8). Both list Apache-2.0 for their model assets.

### Optional transcription engine and weights

```powershell
python -m pip install -r requirements-transcription.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Systran/faster-whisper-tiny', local_dir='models/tiny')"
```

The download command is an explicit setup action; API startup never downloads a model. The default multilingual `tiny` model uses CPU `int8`, beam size 1 and best-of 1 to reduce memory. It may recognize singing poorly. Larger models require more memory and should be measured on your machine. Configure `VERSEAI_WHISPER_MODEL`, `VERSEAI_MODEL_DIR`, beam/best-of and decoding settings, then measure real songs. Automatic language detection is default; a job can provide an explicit Whisper language code. Keep concurrency at one on the stated machine.

### Optional local image generation

The default `procedural` provider needs only core dependencies and works without a model. It draws a reduced-resolution image and upscales the finished background. For local Diffusers weights, install CPU PyTorch from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) first, then:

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

See [Memory and processing](docs/memory-and-processing.md) for low-memory settings, measured diagnostics, selection and verification behavior, and the benchmark procedure. The automated FFmpeg render smoke test uses synthetic audio. CTC tests use synthetic logits and mocked inference; they test data handling and rejection logic, not actual speech or singing alignment quality. See [`docs/manual-test.md`](docs/manual-test.md) for a real-audio procedure.

## API and VerseServer

All `/v1` operations require `Authorization: Bearer <token>`. Submit multipart audio at `POST /v1/jobs`, poll `GET /v1/jobs/{id}`, fetch `GET /v1/jobs/{id}/result`, download `GET /v1/jobs/{id}/video`, and submit corrections with `POST /v1/jobs/{id}/revisions`. VerseServer should acknowledge temporary artifact cleanup only after storing the result and video. There are no callback or arbitrary remote URL inputs.

For supplied-lyrics processing, VerseServer should send its original lyric text in the existing `lyrics` option and an explicit `language` for Devanagari (`hi` or `ne`). It may send a separate `romanized_lyrics` correction for display, which never replaces the original words used by the aligner. See [`docs/integration-contract.md`](docs/integration-contract.md), [`docs/karaoke-schema.json`](docs/karaoke-schema.json), and [`docs/examples/karaoke.json`](docs/examples/karaoke.json). VerseServer source was not available in this workspace, so its actual field meanings/category conventions still require confirmation before production integration.

## Troubleshooting

- `MODEL_UNAVAILABLE`: install `requirements-transcription.txt` and manually place the configured model under `VERSEAI_MODEL_DIR`.
- FFmpeg errors: ensure both `ffmpeg` and `ffprobe` resolve and the FFmpeg build supports ASS subtitles and H.264.
- `DEVANAGARI_FONT_UNAVAILABLE` means no configured font covers the lyric characters. Install a compatible font or set `VERSEAI_DEVANAGARI_FONT_PATH` and restart. FFmpeg needs libass with complex shaping support.
- Slow processing or memory pressure: keep one worker, use CPU `int8`, use `tiny`, avoid local diffusion, and ensure cleanup/retention has enough disk capacity.
- Timing offset: inspect the audio extraction and reported synchronization confidence first. Use `synchronization_offset_ms` only as a measured calibration, with positive values moving words later.
