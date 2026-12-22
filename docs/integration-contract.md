# VerseAI–VerseServer integration contract

**Contract revision:** 1.1. VerseServer source was not available in this workspace; this is the VerseAI transport contract only. It does not define VerseServer database fields, status values, category meanings, or routes.

## Ownership and transport

VerseServer remains authoritative for production records, admin review, source audio authorization, permanent media storage, approvals, and publishing. VerseAI processes uploaded audio and returns temporary outputs. It has no database or B2 integration. VerseServer must map its actual identifiers to `request_id` and preserve its actual category as opaque metadata. A category is not treated as a language.

All `/v1` routes require `Authorization: Bearer <VERSEAI_SERVICE_TOKEN>`. Use HTTPS and store the shared secret outside source code. `/health` is unauthenticated and returns only liveness. Uploads are multipart; arbitrary callback and remote media URLs are rejected/not accepted. VerseServer should read authorized source audio itself and upload bytes, which avoids SSRF and delegated remote access.

## Submit a job

`POST /v1/jobs` returns `202 Accepted`. Include `Idempotency-Key` with a stable unique key for each logical submission. Multipart fields:

| Field | Required | Description |
|---|---:|---|
| `request_id` | yes | Opaque VerseServer flow/request identifier, kept as a string. |
| `audio` | yes | Authorized audio file bytes. File type is checked; size/duration limits are configured by VerseAI. |
| `options` | no | JSON encoded options object. |

Options example:

```json
{
  "target_duration_seconds": 30,
  "start_seconds": null,
  "end_seconds": null,
  "category": "Global",
  "language": "ne",
  "lyrics": "म तिमीलाई माया गर्छु",
  "romanized_lyrics": null,
  "width": 720,
  "height": 1280,
  "fps": 30,
  "synchronization_offset_ms": 0,
  "background_provider": "procedural",
  "visual_instructions": "dreamy mountain sunset"
}
```

Both timestamps must be null or supplied. Supplied ranges are duration-validated and honored. When `lyrics` is supplied, it is the source text of truth: VerseAI force-aligns those exact words to audio and never replaces them with Whisper output. English can use normal Roman script. Hindi and Nepali should use Devanagari with `language: "hi"` or `"ne"`; category is not used to infer language. Mixed scripts are accepted. Without a hint or configured default, offline langdetect estimates the dominant language from supplied lyrics when available. Short or ambiguous text may remain unidentified. This estimate guides display and diagnostics only. CTC aligns the original script. `romanized_lyrics` is an optional display correction when `lyrics` is present and must preserve line count, word order, and word count. Original lyrics are preserved separately in result metadata.

With no timestamp range, VerseAI force-aligns the supplied lyrics against the full source audio and ranks candidate vocal passages from those word positions and loudness. This path does not require Whisper. For supplied-lyrics processing, install the optional CTC requirements and local ONNX/tokenizer files documented in README; startup does not download model files. Without supplied lyrics, the existing Whisper fallback remains available. Missing or incompatible CTC files produce an explicit processing error and do not trigger Whisper substitution.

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

Same idempotency key replays the existing job; use a new key for a revision. VerseAI persists job metadata in local SQLite, but a single instance/data directory is required. For horizontal scaling, replace local queue/state with shared infrastructure.

## Lifecycle and retrieval

- `GET /v1/jobs/{job_id}` returns status (`QUEUED`, `PROCESSING`, `COMPLETED`, `FAILED`, `CANCELLED`), stage, progress and timestamps; failures carry a stable code/message.
- `DELETE /v1/jobs/{job_id}` cancels queued work. Unsafe active cancellation returns `409`.
- `GET /v1/jobs/{job_id}/result` returns result JSON after completion.
- `GET /v1/jobs/{job_id}/video` streams `video/mp4`.
- `POST /v1/jobs/{job_id}/acknowledge` removes temporary artifacts after VerseServer confirms durable storage. Metadata remains for traceability.
- `GET /v1/jobs/{job_id}/attempts` lists revision lineage.
- `POST /v1/jobs/{job_id}/revisions` creates a new attempt; it does not approve or publish.

Example PowerShell upload/poll/download:

```powershell
$token = $env:VERSEAI_SERVICE_TOKEN
$accepted = curl.exe -sS -X POST http://127.0.0.1:8000/v1/jobs `
  -H "Authorization: Bearer $token" `
  -H "Idempotency-Key: verse-request-123" `
  -F "request_id=verse-request-123" `
  -F 'options={"target_duration_seconds":30,"start_seconds":null,"end_seconds":null,"category":"Nepali","language":"ne","lyrics":"म तिमीलाई माया गर्छु","romanized_lyrics":null}' `
  -F "audio=@C:\Audio\approved-song.mp3;type=audio/mpeg" | ConvertFrom-Json

$jobId = $accepted.job_id
curl.exe -sS "http://127.0.0.1:8000/v1/jobs/$jobId" -H "Authorization: Bearer $token"
curl.exe -sS "http://127.0.0.1:8000/v1/jobs/$jobId/result" -H "Authorization: Bearer $token" | Set-Content -Encoding utf8 result.json
curl.exe -sS "http://127.0.0.1:8000/v1/jobs/$jobId/video" -H "Authorization: Bearer $token" -o .\verseai-reel.mp4
```

Only fetch outputs once completed. Acknowledge only after both result data and video are durably stored by VerseServer.

## Revisions

`POST /v1/jobs/{id}/revisions` accepts JSON with a new `revision_idempotency_key` and one of: `unsuitable_section`, `incorrect_lyrics`, `incorrect_synchronization`, `incorrect_timestamp`, `video_rendering`, `category_language`, `general`.

```json
{
  "revision_idempotency_key": "server-review-2",
  "reason": "incorrect_lyrics",
  "feedback": "Use the corrected lyric text.",
  "corrected_lyrics": "तुमसे मुझे प्यार है",
  "corrected_romanized_lyrics": "tumse mujhe pyaar hai",
  "start_seconds": null,
  "end_seconds": null,
  "synchronization_offset_ms": null,
  "visual_instructions": null
}
```

Unsuitable-section revisions exclude the prior selection center and rank alternatives. Lyric corrections are aligned to recognized audio; missing matches are not assigned times. Synchronization revisions can request reprocessing and calibration. Replacement timestamps on timestamp revisions are authoritative. Visual instructions are passed to the background prompt builder, never to lyric generation. Each new job retains lineage and prior output until retention/acknowledgement rules remove artifacts. Admin review remains entirely in VerseServer.

## Result and shared karaoke timing

Result envelope is `schema_version: "1.1"`. The `lyrics` object uses the compatible `schema_version: "1.0"` JSON schema in [`karaoke-schema.json`](karaoke-schema.json). Example result excerpt:

```json
{
  "schema_version": "1.1",
  "request_id": "opaque-server-id",
  "selected_section": {"start_seconds": 42.5, "end_seconds": 72.5, "score": 0.68, "metadata": {"method": "admin_timestamp", "timestamps_honored": true}},
  "lyrics": {
    "schema_version": "1.0",
    "timebase": "seconds",
    "section_offset_seconds": 42.5,
    "source_start_seconds": 42.5,
    "duration_seconds": 30,
    "synchronization_offset_ms": 0,
    "alignment_status": "aligned_unverified",
    "language": {"requested": null, "detected": "ne", "category": "Nepali", "category_language_mapping": "not_inferred"},
    "original_supplied_lyrics": "म तिमीलाई माया गर्छु",
    "segments": [{
      "text": "म तिमीलाई माया गर्छु",
      "original_text": "म तिमीलाई माया गर्छु",
      "display_text": "ma timilai maya garxu",
      "start_seconds": 0.35,
      "end_seconds": 2.4,
      "original_start_seconds": 42.85,
      "original_end_seconds": 44.9,
      "words": [{"text": "तिमीलाई", "original_text": "तिमीलाई", "display_text": "timilai", "start_seconds": 0.8, "end_seconds": 1.4, "original_start_seconds": 43.3, "original_end_seconds": 43.9, "confidence": 0.83, "uncertain": false, "matched": true}]
    }]
  },
  "video": {"filename": "lyric_reel.mp4", "content_type": "video/mp4", "width": 720, "height": 1280, "duration_seconds": 30, "codec": "h264/aac"},
  "background_generation": {"provider": "solid_black"},
  "warnings": []
}
```

For supplied lyrics, possible statuses are `aligned_unverified`, `partial_alignment`, `low_confidence`, or `unmatched`. `aligned_unverified` means each word passed configurable CTC posterior and blank-margin heuristics and does not prove the lyric is present. Confidence is an uncalibrated acoustic posterior proxy. Weak words receive null timings, and if no word in the selected section passes, the job fails with `LYRICS_NOT_ALIGNED`. The renderer and karaoke JSON use the same section-relative word timestamps. `original_*_seconds` add the source section offset exactly once. `text` and `original_text` preserve the supplied script. Each word also has `romanized_text` and `romanization_uncertain`. The existing `display_text` field remains available. The original and Romanized lines share the word's `start_seconds` and `end_seconds`. Untimed words receive no highlight. English only uses one line. Whisper timing remains the legacy fallback when lyrics are not supplied.

## Errors and production mapping checklist

HTTP errors include `401` auth, `413` size, `415` invalid media, `422` malformed request, `404` missing job, `409` conflict/not ready/unsafe cancellation, and `503` missing service configuration. Processing errors are returned in the job record (for example `FFMPEG_UNAVAILABLE`, `MODEL_UNAVAILABLE`, `ALIGNMENT_MODEL_UNAVAILABLE`, `ALIGNMENT_MODEL_INCOMPATIBLE`, `ALIGNMENT_AUDIO_TOO_LONG`, `LYRICS_NOT_ALIGNED`, `PROCESSING_FAILED`).

The VerseServer source/ZIP was not present in this workspace. Before live integration, confirm its actual request/flow identifier, category values and meanings, source-audio retrieval, trusted-lyrics fields, “in production” transition, preview page contract, rejection/requeue route, permanent video and lyric fields, polling/retry/timeouts, upload limits and artifact acknowledgement point. Do not infer these details from this proposed contract.
