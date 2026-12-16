"""Single-reference pipeline: the extracted clip feeds ASR, timing, and video audio."""

import copy
import json
import subprocess
from pathlib import Path

from app.core.config import settings
from app.services.audio_analysis.analyzer import probe, loudness_windows
from app.services.lyrics.romanizer import romanize_segments
from app.services.lyrics.transcriber import transcribe
from app.services.song_selection.selector import select_section
from app.services.synchronization.aligner import normalize_segments, align_reference_lyrics
from app.services.video_generation.renderer import render


class PipelineError(ValueError):
    code = "PROCESSING_FAILED"


def _extract_canonical_clip(source, output, offset, duration):
    """Decode and trim once; all final ASR and rendering use these exact PCM samples."""
    command = [
        settings.ffmpeg, "-y", "-v", "error", "-i", str(source),
        "-vn", "-af", f"atrim=start={offset:.9f}:duration={duration:.9f},asetpts=PTS-STARTPTS",
        "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(output),
    ]
    try:
        subprocess.run(command, capture_output=True, text=True, timeout=180, check=True)
    except FileNotFoundError as exc:
        err = PipelineError("FFmpeg was not found; install it and add it to PATH.")
        err.code = "FFMPEG_UNAVAILABLE"
        raise err from exc
    except subprocess.TimeoutExpired as exc:
        err = PipelineError("Audio extraction timed out.")
        err.code = "AUDIO_EXTRACTION_TIMEOUT"
        raise err from exc
    except subprocess.CalledProcessError as exc:
        err = PipelineError("Could not extract the selected audio section.")
        err.code = "AUDIO_EXTRACTION_FAILED"
        raise err from exc


def process_job(payload, progress):
    source = Path(payload["audio_path"])
    if not source.is_file():
        raise PipelineError("The temporary audio file is missing.")

    info = probe(source)
    full_duration = float(info["duration_seconds"])
    work = Path(payload["attempt_dir"])
    work.mkdir(parents=True, exist_ok=True)
    progress("audio_analysis", 12)

    explicit = payload.get("start_seconds") is not None
    target_duration = min(60.0, float(payload.get("target_duration_seconds", 60.0)))
    lyrics_prompt = payload.get("lyrics") if payload.get("lyrics") else None

    if explicit:
        offset = float(payload["start_seconds"])
        end = float(payload["end_seconds"])
        if end > full_duration:
            raise PipelineError("Admin-selected end timestamp exceeds the audio duration.")
        if offset < 0 or end <= offset:
            raise PipelineError("Admin-selected timestamps are outside the audio duration.")
        if end - offset > target_duration + 0.001:
            raise PipelineError("The explicit section exceeds target_duration_seconds.")
        chosen = {
            "start_seconds": offset,
            "end_seconds": end,
            "duration_seconds": end - offset,
            "score": None,
            "metadata": {"method": "admin_timestamp", "timestamps_honored": True},
        }
        alternatives = []
        selection_transcription = None
    else:
        progress("transcription", 20)
        full_segments, selection_meta = transcribe(
            source,
            payload.get("transcription_model") or settings.transcription_model,
            settings.model_dir,
            settings.transcription_compute_type,
            payload.get("language") or settings.language or None,
            initial_prompt=lyrics_prompt,
        )
        if not full_segments:
            raise PipelineError("No lyric-bearing vocal segments were recognized in the song.")

        progress("section_selection", 46)
        windows = loudness_windows(source, full_duration)
        try:
            alternatives = select_section(
                full_segments,
                windows,
                full_duration,
                target_duration,
                excluded_centers=payload.get("excluded_centers"),
            )
        except ValueError as exc:
            if payload.get("excluded_centers"):
                err = PipelineError("No sufficiently distinct alternative lyric passage is available.")
                err.code = "NO_ALTERNATIVE_SECTION"
                raise err from exc
            raise
        if not alternatives:
            raise PipelineError("No suitable vocal passage was found for the requested duration.")
        chosen = alternatives[0]
        offset = float(chosen["start_seconds"])
        end = float(chosen["end_seconds"])
        selection_transcription = {
            "engine": selection_meta.get("engine"),
            "model": selection_meta.get("model"),
            "language": selection_meta.get("detected_language"),
            "purpose": "candidate_section_selection_only",
        }

    duration = end - offset
    if duration <= 0 or duration > 60:
        raise PipelineError("Selected audio duration must be greater than zero and no longer than 60 seconds.")

    progress("audio_extraction", 54 if not explicit else 24)
    clip = work / "selected_audio.wav"
    _extract_canonical_clip(source, clip, offset, duration)

    progress("transcription", 60 if not explicit else 42)
    segments, transcription_meta = transcribe(
        clip,
        payload.get("transcription_model") or settings.transcription_model,
        settings.model_dir,
        settings.transcription_compute_type,
        payload.get("language") or settings.language or None,
        initial_prompt=lyrics_prompt,
    )
    if not segments:
        raise PipelineError("No lyrics were recognized in the selected audio section.")
    if selection_transcription:
        transcription_meta["selection_pass"] = selection_transcription

    detected_language = str(transcription_meta.get("detected_language") or "").lower().split("-")[0]
    romanized_asr = romanize_segments(segments, detected_language)
    calibration = payload.get("synchronization_offset_ms")
    if calibration is None:
        calibration = settings.synchronization_offset_ms
    karaoke = normalize_segments(romanized_asr, offset, duration, calibration_ms=calibration)
    karaoke["duration_seconds"] = duration
    karaoke["source_start_seconds"] = offset
    karaoke["selected_section"] = chosen
    karaoke["mood"] = payload.get("mood")
    karaoke["background_provider"] = payload.get("background_provider") or settings.background_provider
    karaoke["visual_instructions"] = payload.get("visual_instructions")
    karaoke["language"] = {
        "requested": payload.get("language") or settings.language or None,
        "detected": transcription_meta.get("detected_language"),
        "detection_probability": transcription_meta.get("language_probability"),
        "category": payload.get("category"),
        "category_language_mapping": "not_inferred",
    }
    # Preserve verbatim ASR output even when trusted/corrected lyrics drive display text.
    karaoke["original_transcription"] = copy.deepcopy(karaoke["segments"])

    reference = payload.get("lyrics") or payload.get("romanized_lyrics")
    display_reference = payload.get("romanized_lyrics")
    if reference:
        progress("lyrics_alignment", 70)
        aligned, validation = align_reference_lyrics(
            karaoke["segments"], reference, detected_language, display_text=display_reference
        )
        karaoke["segments"] = aligned
        karaoke["alignment_status"] = validation["status"]
        karaoke["alignment_confidence"] = validation["alignment_confidence"]
        karaoke["supplied_lyrics_validation"] = validation
    else:
        karaoke["alignment_confidence"] = _mean_word_confidence(karaoke["segments"])
        karaoke["supplied_lyrics_validation"] = {
            "status": "transcribed_from_audio",
            "timings_source": "faster_whisper_word_timestamps",
        }

    karaoke["alignment_method"] = transcription_meta.get("word_timestamp_method")
    karaoke["uncertain_word_count"] = sum(
        1 for segment in karaoke["segments"]
        for word in segment.get("words", []) if word.get("uncertain")
    )

    # On the default single-worker laptop setup, free ASR weights before CPU diffusion.
    if karaoke["background_provider"] == "diffusers_local" and settings.max_concurrent_jobs == 1:
        from app.services.lyrics.transcriber import unload_model
        unload_model()

    progress("video_rendering", 78)
    video = render(
        clip,
        karaoke,
        work / "lyric_reel.mp4",
        payload.get("width", settings.video_width),
        payload.get("height", settings.video_height),
        payload.get("fps", settings.video_fps),
        settings.video_font,
        payload.get("background", "dark_gradient"),
    )

    progress("output_validation", 94)
    verified = probe_video(video["path"])
    difference = abs(verified["duration_seconds"] - duration)
    tolerance = max(0.25, duration * 0.01)
    if difference > tolerance:
        raise PipelineError(
            f"Rendered video duration mismatch ({verified['duration_seconds']:.3f}s; selected {duration:.3f}s)."
        )
    video.update(verified)

    warnings = []
    if not explicit:
        warnings.append("Automatic passage selection uses vocal transcript continuity and loudness; it does not infer chorus labels or emotional peaks.")
    if karaoke["uncertain_word_count"]:
        warnings.append("Some recognized words have low model confidence; review uncertain markers before publishing.")
    if karaoke.get("alignment_status") in {"partial_alignment", "unmatched"}:
        warnings.append("Some supplied lyric words could not be matched to recognized audio and have no fabricated word timestamps.")

    return {
        "schema_version": "1.1",
        "job_id": payload.get("job_id"),
        "request_id": payload["request_id"],
        "attempt": payload.get("attempt", 1),
        "revision": payload.get("revision"),
        "selected_section": chosen,
        "alternatives": alternatives,
        "audio_analysis": info,
        "transcription": transcription_meta,
        "lyrics": karaoke,
        "video": {key: value for key, value in video.items() if key != "path"},
        "background_generation": video.get("background_generation"),
        "warnings": warnings,
    }


def _mean_word_confidence(segments):
    values = [
        float(word["confidence"])
        for segment in segments
        for word in segment.get("words", [])
        if word.get("confidence") is not None
    ]
    return round(sum(values) / len(values), 4) if values else None


def probe_video(path):
    try:
        result = subprocess.run(
            [settings.ffprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        data = json.loads(result.stdout)
        video_stream = next(stream for stream in data["streams"] if stream["codec_type"] == "video")
        has_audio = any(stream["codec_type"] == "audio" for stream in data["streams"])
        if not has_audio:
            raise ValueError("Rendered file has no audio stream.")
        width, height = int(video_stream["width"]), int(video_stream["height"])
        if height <= width or abs(width / height - 9 / 16) > 0.02:
            raise ValueError("Rendered video is not 9:16 portrait format.")
        return {
            "duration_seconds": float(data["format"]["duration"]),
            "width": width,
            "height": height,
            "has_audio": has_audio,
        }
    except Exception as exc:
        raise PipelineError("Rendered output failed FFprobe validation.") from exc
