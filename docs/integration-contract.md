# VerseAI ↔ VerseServer integration contract

**Contract revision:** 1.0 (VerseAI proposal; VerseServer source was not available in the inspected workspace.)

VerseAI does not know VerseServer database table names, status values, category IDs, or route conventions. The fields below are API transport fields, not proposed VerseServer columns. VerseServer should map its actual production request / flow identifiers to `request_id` and preserve its actual category value as `category`. Category is metadata only; VerseAI never infers a transcription language from it.

## Authentication and transport

All `/v1` routes require `Authorization: Bearer <VERSEAI_SERVICE_TOKEN>`. Use HTTPS between deployed services and keep the shared token in a secret manager. Health at `/health` is unauthenticated and returns no sensitive configuration. JSON errors use FastAPI's `detail` object with `code` and `message`. Uploads are multipart form data. VerseAI accepts no callback or remote URL fields. VerseServer authorizes and reads the audio, then uploads the bytes itself.

## Submit work

`POST /v1/jobs` returns `202 Accepted`.

Headers:

```http
Authorization: Bearer <secret>
Idempotency-Key: <stable unique submission key>
```

Multipart fields:

| Field | Required | Meaning |
|---|---|---|
| `request_id` | yes | VerseServer's opaque production request/flow identifier; kept as a string. |
| `options` | no | JSON serialized `JobOptions` object below. |
| `audio` | yes | Authorized audio bytes; accepted extension: wav, mp3, m4a, aac, flac, ogg, opus, mp4, webm; content signature checked before staging. |

`JobOptions`:

```json
{
  "target_duration_seconds": 30,
  "start_seconds": null,
  "end_seconds": null,
  "category": "Global",
  "language": null,
  "lyrics": null,
  "width": 720,
  "height": 1280,
  "fps": 30,
  "background": "dark_gradient"
}
```

`start_seconds` and `end_seconds` must both be null or both be supplied. Explicit ranges are checked against probed duration and target duration. Without a range, up to five candidate windows are returned; selection uses the documented energy heuristic. `language` should be a Whisper language code, not a VerseServer category. Leave it null for model detection. The category value is passed through unchanged.

Accepted response:

```json
{
  "job_id": "uuid",
  "request_id": "opaque-server-id",
  "status": "QUEUED",
  "status_url": "/v1/jobs/uuid",
  "idempotent_replay": false
}
```

PowerShell example using the Windows `curl.exe` binary (replace the request identifier and audio path):

```powershell
$token = $env:VERSEAI_SERVICE_TOKEN
$accepted = curl.exe -sS -X POST http://127.0.0.1:8000/v1/jobs `
  -H "Authorization: Bearer $token" `
  -H "Idempotency-Key: verse-request-123" `
  -F "request_id=verse-request-123" `
  -F 'options={"target_duration_seconds":30,"start_seconds":null,"end_seconds":null,"category":"Global","language":"en"}' `
  -F "audio=@C:\\Audio\\approved-song.mp3;type=audio/mpeg" | ConvertFrom-Json

$jobId = $accepted.job_id
curl.exe -sS "http://127.0.0.1:8000$($accepted.status_url)" -H "Authorization: Bearer $token" | ConvertFrom-Json
curl.exe -sS "http://127.0.0.1:8000/v1/jobs/$jobId/result" -H "Authorization: Bearer $token" | Set-Content -Encoding utf8 result.json
curl.exe -sS "http://127.0.0.1:8000/v1/jobs/$jobId/video" -H "Authorization: Bearer $token" -o .\verseai-reel.mp4
```

Only fetch the result and video once status is `COMPLETED`. After VerseServer confirms it has durably stored both, call `POST /v1/jobs/{job_id}/acknowledge` with the same authorization header.

Requests with the same idempotency key return the existing job. VerseServer must use one key per logical submission and a new key per revision. Keep keys unique within the VerseAI installation.

## Poll, cancel, and retrieve

- `GET /v1/jobs/{job_id}` returns `QUEUED`, `PROCESSING`, `COMPLETED`, `FAILED`, or `CANCELLED`, the current `stage`, integer progress, timestamps, and structured `error` on failure.
- `DELETE /v1/jobs/{job_id}` cancels queued work only; active processing returns `409 CANCELLATION_UNSAFE`.
- `GET /v1/jobs/{job_id}/result` returns completed result JSON; before completion it returns `409 RESULT_NOT_READY`.
- `GET /v1/jobs/{job_id}/video` streams `video/mp4`.
- `POST /v1/jobs/{job_id}/acknowledge` is called after VerseServer has durably saved the response JSON and video. It deletes VerseAI temporary audio and render artifacts but preserves SQLite job metadata. If no acknowledgement is sent, artifact cleanup occurs after configured retention.
- `GET /v1/jobs/{job_id}/attempts` reports the root job and its revision descendants.

Suggested result shape:

```json
{
  "schema_version": "1.0",
  "job_id": "uuid",
  "request_id": "opaque-server-id",
  "attempt": 1,
  "selected_section": {
    "start_seconds": 42.5,
    "end_seconds": 72.5,
    "duration_seconds": 30,
    "score": 0.62,
    "metadata": {
      "method": "energy_window_heuristic",
      "vocal_presence_assessed": false,
      "musical_structure_assessed": false
    }
  },
  "alternatives": [],
  "audio_analysis": {"duration_seconds": 180.0, "sample_rate": 44100, "channels": 2, "codec": "mp3"},
  "transcription": {"detected_language": "en", "language_probability": 0.91, "engine": "faster-whisper", "model": "small"},
  "lyrics": {
    "schema_version": "1.0",
    "timebase": "seconds",
    "section_offset_seconds": 42.5,
    "alignment_status": "word_timestamps",
    "segments": [{
      "text": "hello there",
      "start_seconds": 0.35,
      "end_seconds": 1.2,
      "original_start_seconds": 42.85,
      "original_end_seconds": 43.7,
      "confidence": -0.2,
      "words": [{
        "text": "hello",
        "start_seconds": 0.35,
        "end_seconds": 0.72,
        "original_start_seconds": 42.85,
        "original_end_seconds": 43.22,
        "confidence": 0.8
      }]
    }]
  },
  "video": {
    "filename": "lyric_reel.mp4",
    "content_type": "video/mp4",
    "download_url": "/v1/jobs/uuid/video",
    "width": 720,
    "height": 1280,
    "duration_seconds": 30.0,
    "codec": "h264/aac"
  },
  "warnings": []
}
```

Timestamps in `lyrics.segments` and `lyrics.segments[].words` are relative to the selected audio. `original_*_seconds` are positions in the source song. The renderer consumes the same relative word timestamps. Word-level `confidence` comes from the recognizer when available; segment confidence is the engine's average log probability and is not on the same scale. No language transliteration is performed. The response echoes category, requested language, and detected language separately under `lyrics.language`.

The machine-readable timing definition is [`karaoke-schema.json`](karaoke-schema.json), using JSON Schema draft 2020-12 and `schema_version: "1.0"`.

The machine-readable timing definition is [`karaoke-schema.json`](karaoke-schema.json), using JSON Schema draft 2020-12 and `schema_version: "1.0"`.

## Revisions

`POST /v1/jobs/{job_id}/revisions` accepts JSON and returns `202` with a new job ID:

```json
{
  "revision_idempotency_key": "server-review-2",
  "reason": "incorrect_lyrics",
  "feedback": "Use the corrected lyric text.",
  "corrected_lyrics": "Correct words here",
  "start_seconds": null,
  "end_seconds": null
}
```

Allowed reasons: `unsuitable_section`, `incorrect_lyrics`, `incorrect_synchronization`, `incorrect_timestamp`, `video_rendering`, `category_language`, `general`. Corrected lyrics are treated as alignment material and checked against audio transcription. Until a dedicated phoneme/forced-alignment model is installed, the implementation does not fabricate timings for a mismatched transcript: it reports the match ratio and retains recognizer timings. For `unsuitable_section`, VerseAI reruns candidate selection. For supplied revision timestamps, those values become the section source of truth. Every revision is a new job linked to its parent; no revision approves or publishes anything.

Optional revision fields `category` and `language` let VerseServer supply explicit corrected metadata. VerseAI preserves category as metadata and does not infer language from it. An `incorrect_timestamp` revision must include both replacement timestamps.

## Status and errors

Stages include `audio_validation`, `audio_analysis`, `section_selection`, `transcription`, `lyrics_alignment`, `video_rendering`, `output_validation`, `completed`, `failed`, and `interrupted`. Typical HTTP errors: `401` auth failure; `413` upload too large; `415` unsupported or invalid media; `422` invalid options/revision; `404` unknown job; `409` result not ready, unsafe cancellation, or disallowed revision; `503` missing auth configuration. Processing failures are reported in job status with stable codes such as `FFMPEG_UNAVAILABLE`, `MODEL_UNAVAILABLE`, and `PROCESSING_FAILED`.

## VerseServer details to confirm before production

The VerseServer source/ZIP was not present in the inspected workspace. Before connecting, confirm and map: the canonical production request/flow identifier; where approved source audio is read from; actual category representation and exact values; available language and trusted-lyric fields; how a request enters/exits its actual “In Production” state; preview/review data expectations; how rejected work is re-queued and revision feedback is stored; accepted video/lyric persistence fields; polling interval and timeout; expected audio formats/maximum size; and when VerseServer can acknowledge that results are durably stored. Do not map category names to languages without that source and product decision.
