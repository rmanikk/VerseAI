# Memory and processing

## Low-memory operation

Use one VerseAI process per data directory and leave `VERSEAI_MAX_CONCURRENT_JOBS=1`. Heavy work is serialized within the worker manager even when more queue workers are configured. Multiple API processes would each have their own models and are not supported for this configuration.

The defaults use multilingual Whisper `tiny` on CPU with `int8`, beam size 1, best-of 1 and one CTranslate2 worker/thread. Models load on demand and are released after a stage by default. This trades additional model loading time for lower overlap in memory use. `VERSEAI_KEEP_MODELS_LOADED=true` can retain both model types and may exceed available memory. Local diffusion remains opt-in and can require substantially more memory than this laptop has. Use the procedural provider or solid black on constrained machines.

CTC decodes mono 16 kHz audio to a temporary file. The default 10-second core windows include 2 seconds of context on either side where available. Only core frames are kept on the original 50 Hz grid. The aligner retains log scores for target characters and blank, rather than the full vocabulary. Large backtracking tables use a temporary disk mapping. Chunk context can change model predictions near seams. Real singing accuracy has not been validated. Temporary disk space is needed for decoded audio and potentially hundreds of megabytes of backtracking data.

The existing 420-second CTC limit and 5,000-character limit remain explicit. Input exceeding a limit fails instead of being silently shortened. `VERSEAI_ALIGNMENT_MAX_EMISSION_MB` limits the compact score array. `VERSEAI_ALIGNMENT_CHUNK_SECONDS` accepts 1–30 and `VERSEAI_ALIGNMENT_OVERLAP_SECONDS` accepts 1–5. Increasing either can increase inference memory.

Automatic section selection without supplied lyrics transcribes overlapping 30-second windows. Word midpoint ownership avoids duplicating the same window's words at the seam, although recognition differences can still cause omissions or duplicates. This pass is only a selection hint. The selected clip is transcribed separately. Audio energy analysis streams bounded PCM windows. FFmpeg renders directly to a file using one encoding/filter thread by default.

## Lyrics and verification

Supplied lyrics remain the source of truth. CTC confidence thresholds are uncalibrated speech-model heuristics. Words that fail the checks remain untimed. By default verification is `unverified`, even when all words have timings. Optional `VERSEAI_VERIFY_WITH_WHISPER=true` compares an independently transcribed selected clip with the supplied words. It adds processing and requires the local Whisper model. Results include coverage, differences, repeat counts, timing discontinuities and a review flag. The `verified` label means the configured heuristic found high agreement with both sources; it does not certify singing accuracy. Differences or uncertain timing require review.

Without supplied lyrics, Whisper provides the original transcription. VerseAI attempts CTC alignment of the selected clip's transcription. When the local CTC model is unavailable, incompatible or finds no confident words, it retains Whisper's own word timestamps with a warning and identifies the timing method. Romanization remains separate from source text. Both script representations use the same timestamps.

## Diagnostics

Completed results include `processing_diagnostics.stages` with elapsed time, before/after memory snapshots and sampled peak Python RSS. Windows reports working set and available physical memory. Linux uses process and system counters where available. Unsupported measurements are null. Process peak RSS is a lifetime high-water mark where available. Sampling can miss brief peaks. These figures exclude FFmpeg and other processes, including model subprocesses if introduced later. Model load times are also logged.

`VERSEAI_MIN_AVAILABLE_MEMORY_MB=256` rejects processing before heavy stages if available system memory is below that threshold. It is a precaution, not a memory ceiling. A machine can still run out of memory during a native inference or encode. Reduce other workloads, keep diffusion disabled, and inspect both Python and FFmpeg in the operating system's memory monitor.

Run the local synthetic smoke benchmark from the project directory after installing the development dependencies and FFmpeg.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m scripts.benchmark_memory
python -m pytest -v
python -m compileall -q app tests
```

The benchmark uses synthetic model-shaped logits and real FFmpeg rendering of a generated tone. It does not load a speech model or test real-song alignment. Its temporary files are removed after the run.

## Job lifecycle and cleanup

SQLite retains job state, revisions and results across restarts. A job interrupted while processing is marked failed on restart. Queued jobs can be cancelled. Processing jobs cannot currently be cancelled through the API because a native inference or encoder may still be running. Failed attempts remove their incomplete output directory. Successful artifacts remain available until acknowledgement or retention cleanup. Source audio is retained for revisions until explicitly released through the existing source-release operation.

The configured background provider defaults to procedural. The existing `background: "solid"` option selects black. Local diffusion is only used when explicitly selected and configured. A failed provider can fall back to a procedural image or black according to the existing fallback setting. Backgrounds do not change the lyric timing data.

## Real-song validation

Use permitted English, Hindi and Nepali recordings with independently checked lyrics. Test explicit timestamps and automatic selection separately. Compare the first and last sung syllables of several words against the video and karaoke JSON, including repeated phrases, pauses and window boundaries. Record missing words, drift and model load time. Repeat with incorrect supplied lyrics and inspect the review flags. Synthetic tests cannot establish real singing accuracy.
