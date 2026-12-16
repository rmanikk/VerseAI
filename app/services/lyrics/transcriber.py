"""Lazy CPU-first Faster-Whisper adapter with singing-aware decoding defaults."""

import gc
import threading
from pathlib import Path

from app.core.config import settings


class TranscriptionError(Exception):
    code = "MODEL_UNAVAILABLE"


_model = None
_loaded_key = None
_model_lock = threading.RLock()


def _language_code(language):
    value = str(language or "").strip().lower().replace("_", "-").split("-")[0]
    aliases = {"nepali": "ne", "hindi": "hi", "english": "en", "auto": ""}
    return aliases.get(value, value) or None


def _get_model(model_name, model_dir, compute_type):
    global _model, _loaded_key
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
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise TranscriptionError(
                "Transcription requires faster-whisper. Install requirements-transcription.txt and place a converted model in VERSEAI_MODEL_DIR."
            ) from exc
        _model = WhisperModel(str(local_path), device="cpu", compute_type=compute_type)
        _loaded_key = key
    return _model


def transcribe(path, model_name, model_dir, compute_type, language=None, initial_prompt=None):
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


def unload_model():
    """Release ASR weights before optional CPU image generation on low-memory laptops."""
    global _model, _loaded_key
    with _model_lock:
        _model = None
        _loaded_key = None
    gc.collect()
