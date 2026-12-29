"""Lazy CPU-first Faster-Whisper adapter with singing-aware decoding defaults."""

import logging
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from app.core.config import settings


class TranscriptionError(Exception):
    code = "MODEL_UNAVAILABLE"


_model = None
_loaded_key = None
_last_load_seconds = None
_model_lock = threading.RLock()
log = logging.getLogger(__name__)


def _language_code(language):
    value = str(language or "").strip().lower().replace("_", "-").split("-")[0]
    aliases = {"nepali": "ne", "hindi": "hi", "english": "en", "auto": ""}
    return aliases.get(value, value) or None


def _get_model(model_name, model_dir, compute_type):
    global _model, _loaded_key, _last_load_seconds
    local_path = (Path(model_dir) / model_name).resolve()
    root = Path(model_dir).resolve()
    if root not in local_path.parents:
        raise TranscriptionError("The configured transcription model path is invalid.")
    if not local_path.is_dir():
        raise TranscriptionError(
            f"Transcription model folder is missing: {local_path}. Download model assets explicitly; startup downloads are disabled."
        )
    key = (str(local_path), compute_type)
    if _model is None or _loaded_key != key:
        # Drop the old weights before constructing a different model.
        _model = None
        _loaded_key = None
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise TranscriptionError(
                "Transcription requires faster-whisper. Install requirements-transcription.txt and place a converted model in VERSEAI_MODEL_DIR."
            ) from exc
        started = time.monotonic()
        try:
            _model = WhisperModel(str(local_path), device="cpu", compute_type=compute_type,
                                  cpu_threads=1, num_workers=1, local_files_only=True)
        except Exception as exc:
            raise TranscriptionError(f"Could not load the local transcription model: {exc}") from exc
        _last_load_seconds = round(time.monotonic() - started, 3)
        log.info("Whisper model loaded in %.3fs", _last_load_seconds)
        _loaded_key = key
    return _model


def transcribe(path, model_name, model_dir, compute_type, language=None, initial_prompt=None):
    try:
        return _transcribe(path, model_name, model_dir, compute_type, language, initial_prompt)
    except TranscriptionError:
        raise
    except Exception as exc:
        error = TranscriptionError(f"Local transcription failed: {exc}")
        error.code = "TRANSCRIPTION_FAILED"
        raise error from exc


def _transcribe(path, model_name, model_dir, compute_type, language=None, initial_prompt=None):
    with _model_lock:
        model = _get_model(model_name, model_dir, compute_type)
        prompt = str(initial_prompt or "").strip()
        prompt = prompt[:1200] or None
        explicit_language = _language_code(language)
        segments, info = model.transcribe(
            str(path),
            language=explicit_language,
            word_timestamps=True,
            # VAD commonly removes held notes and quiet sung syllables, so keep it disabled.
            vad_filter=False,
            beam_size=max(1, min(10, settings.whisper_beam_size)),
            best_of=max(1, min(10, settings.whisper_best_of)),
            temperature=max(0.0, min(1.0, settings.whisper_temperature)),
            no_speech_threshold=max(0.0, min(1.0, settings.whisper_no_speech_threshold)),
            log_prob_threshold=settings.whisper_log_prob_threshold,
            condition_on_previous_text=settings.whisper_condition_on_previous_text,
            initial_prompt=prompt,
        )

        output = []
        for segment in segments:
            words = []
            for word in segment.words or []:
                probability = getattr(word, "probability", None)
                confidence = max(0.0, min(1.0, float(probability))) if probability is not None else None
                words.append({
                    "text": str(word.word).strip(),
                    "start_seconds": float(word.start),
                    "end_seconds": float(word.end),
                    "confidence": confidence,
                    "uncertain": confidence is not None and confidence < settings.uncertain_word_threshold,
                })
            log_probability = float(segment.avg_logprob) if segment.avg_logprob is not None else None
            output.append({
                "text": str(segment.text).strip(),
                "start_seconds": float(segment.start),
                "end_seconds": float(segment.end),
                # Kept for compatibility; this value is a log probability, not a 0–1 score.
                "confidence": log_probability,
                "log_probability": log_probability,
                "no_speech_probability": getattr(segment, "no_speech_prob", None),
                "compression_ratio": getattr(segment, "compression_ratio", None),
                "uncertain": log_probability is not None and log_probability < -0.8,
                "words": words,
            })

        detected = getattr(info, "language", None)
        return output, {
            "detected_language": detected,
            "language_probability": getattr(info, "language_probability", None),
            "language_source": "explicit" if explicit_language else "automatic",
            "engine": "faster-whisper",
            "model": model_name,
            "compute_type": compute_type,
            "model_last_load_seconds": _last_load_seconds,
            "word_timestamp_method": "faster-whisper_attention_alignment",
            "decoding": {
                "beam_size": max(1, min(10, settings.whisper_beam_size)),
                "best_of": max(1, min(10, settings.whisper_best_of)),
                "temperature": max(0.0, min(1.0, settings.whisper_temperature)),
                "vad_filter": False,
                "condition_on_previous_text": settings.whisper_condition_on_previous_text,
                "initial_prompt_used": prompt is not None,
            },
        }


def reliable_segments(segments, duration):
    """Keep timed evidence only. Never fill gaps with the decoder's line text."""
    kept = []
    omitted = uncertain = 0
    for segment in segments:
        words = segment.get("words") or []
        score = segment.get("log_probability")
        silence = segment.get("no_speech_probability") or 0
        # Reject repetitive decoding loops even after Whisper exhausts its retries.
        if (not words or silence > settings.whisper_no_speech_threshold
                or (segment.get("compression_ratio") or 0) > 2.4
                or (score is not None and score < settings.whisper_log_prob_threshold)):
            omitted += len(words) or 1
            continue
        valid = []
        for word in words:
            start, end = word.get("start_seconds"), word.get("end_seconds")
            confidence = word.get("confidence")
            if (start is None or end is None or not 0 <= start < end or start >= duration
                    or not any(c.isalnum() for c in word["text"])
                    or (confidence is not None and not settings.uncertain_word_threshold <= confidence <= 1)):
                omitted += 1
                continue
            doubtful = bool(confidence is None or segment.get("uncertain") or word.get("uncertain"))
            uncertain += int(doubtful)
            valid.append({**word, "end_seconds": min(duration, end), "uncertain": doubtful})
        if valid:
            kept.append({**segment, "words": valid,
                         "text": " ".join(w["text"] for w in valid),
                         "start_seconds": min(w["start_seconds"] for w in valid),
                         "end_seconds": max(w["end_seconds"] for w in valid)})
    return kept, {"status": "partial" if omitted or uncertain else "recognized",
                  "omitted_items": omitted, "uncertain_words": uncertain}


def unload_model():
    """Release ASR weights before another heavy stage on low-memory laptops."""
    global _model, _loaded_key
    with _model_lock:
        _model = None
        _loaded_key = None


def transcribe_for_selection(path, duration, work_dir, model_name, model_dir, compute_type, language=None):
    """Bound ASR input memory during the song-wide section-selection pass.

    Overlap is used for context; midpoint ownership removes duplicate words
    at seams. This is a selection hint, never the final lyric source.
    """
    core, context = 30.0, 2.0
    output, languages, load_seconds = [], set(), None
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        clip = Path(tmp) / "selection.wav"
        for start in range(0, int(duration) + 1, int(core)):
            if start >= duration:
                break
            left, right = max(0.0, start - context), min(duration, start + core + context)
            end = min(duration, start + core)
            command = [settings.ffmpeg, "-y", "-v", "error", "-threads", "1",
                       "-ss", str(left), "-i", str(path), "-t", str(right - left),
                       "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(clip)]
            try:
                subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True, timeout=120)
            except (OSError, subprocess.SubprocessError) as exc:
                raise TranscriptionError("Could not prepare an audio window for section selection.") from exc
            segments, meta = transcribe(clip, model_name, model_dir, compute_type, language)
            load_seconds = meta.get("model_last_load_seconds")
            if meta.get("detected_language"):
                languages.add(meta["detected_language"])
            for segment in segments:
                words = []
                for word in segment.get("words", []):
                    a, b = left + word["start_seconds"], left + word["end_seconds"]
                    if start <= (a + b) / 2 < end:
                        words.append({**word, "start_seconds": a, "end_seconds": b})
                if words:
                    output.append({**segment, "text": " ".join(w["text"] for w in words),
                                   "start_seconds": min(w["start_seconds"] for w in words),
                                   "end_seconds": max(w["end_seconds"] for w in words), "words": words})
            del segments
    return output, {"engine": "faster-whisper", "model": model_name,
                    "detected_language": next(iter(languages)) if len(languages) == 1 else None,
                    "selection_languages": sorted(languages),
                    "model_last_load_seconds": load_seconds,
                    "word_timestamp_method": "faster-whisper_attention_alignment",
                    "selection_method": "overlapping_30_second_asr_windows"}
