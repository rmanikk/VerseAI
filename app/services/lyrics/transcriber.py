class TranscriptionError(Exception):
    code = "MODEL_UNAVAILABLE"


_model = None
_loaded_name = None


def transcribe(path, model_name, model_dir, compute_type, language=None):
    global _model, _loaded_name
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptionError("Transcription requires faster-whisper. Install the optional transcription dependencies and explicitly download a model; VerseAI does not download models at startup.") from exc
    key=(model_name, str(model_dir), compute_type)
    if _model is None or _loaded_name != key:
        local = model_dir / model_name
        if not local.exists():
            raise TranscriptionError(f"Whisper model is not present at {local}. Follow the model setup instructions; automatic downloads are disabled.")
        _model=WhisperModel(str(local), device="cpu", compute_type=compute_type); _loaded_name=key
    aliases = {
        "nepali": "ne",
        "hindi": "hi",
        "english": "en",
    }

    language_key = str(language or "").strip().lower().replace("_", "-")
    language_key = language_key.split("-")[0]
    language_code = aliases.get(language_key, language_key or None)

    segments, info = _model.transcribe(
        str(path),
        language=language_code,
        word_timestamps=True,
        vad_filter=False,
        beam_size=5,
    )
    out=[]
    for seg in segments:
        words=[]
        for word in seg.words or []:
            words.append({"text": word.word.strip(), "start_seconds": float(word.start), "end_seconds": float(word.end), "confidence": max(0.0,min(1.0,float(word.probability))) if word.probability is not None else None})
        out.append({"text": seg.text.strip(), "start_seconds": float(seg.start), "end_seconds": float(seg.end), "confidence": float(seg.avg_logprob), "words": words})
    return out, {"detected_language": info.language, "language_probability": info.language_probability, "engine": "faster-whisper", "model": model_name}
