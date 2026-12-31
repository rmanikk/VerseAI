"""Process source audio using supplied-lyrics CTC alignment or legacy ASR fallback."""

import copy
import gc
import json
import logging
import subprocess
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path

from app.core.config import settings
from app.services.karaoke import generate as generate_karaoke
from app.services.audio_analysis.analyzer import probe, loudness_windows
from app.services.lyrics.romanizer import romanize_segments
from app.services.lyrics.language import reference_language
from app.services.lyrics.verification import verify_reference
from app.services.lyrics.transcriber import (
    TranscriptionError, reliable_segments, transcribe, transcribe_for_selection, unload_model,
)
from app.services.memory_monitor import MemoryPressureError, StageMonitor, check_memory, whisper_workspace_mb
from app.services.synchronization import music
from app.services.song_selection.selector import MIN_DURATION, expand_window, select_section
from app.services.synchronization.aligner import normalize_segments
from app.services.synchronization.ctc_aligner import (
    AlignmentAudioTooLong, AlignmentModelIncompatible, AlignmentModelUnavailable,
    align_audio_reference, unload_alignment_model,
)
from app.services.video_generation.renderer import render


class PipelineError(ValueError):
    code = "PROCESSING_FAILED"


def _no_reliable_lyrics(diagnostics):
    error = PipelineError("No reliable timed lyrics were recognized. Please supply lyrics for this song.")
    error.code = "NO_RELIABLE_LYRICS"
    error.recognition = diagnostics
    return error


def _automatic_lyrics(segments, duration, diagnostics=None):
    stats = diagnostics["passes"][-1] if diagnostics else None
    filtered, quality = reliable_segments(segments, duration, stats)
    if not filtered:
        raise _no_reliable_lyrics(diagnostics)
    return filtered, quality


def _passage_words(segments, start, end):
    """Translate owned song words once, before calibration and CTC."""
    local = []
    for segment in segments:
        words = []
        for word in segment["words"]:
            a, b = word["start_seconds"], word["end_seconds"]
            if start <= (a + b) / 2 < end:
                words.append({**word, "start_seconds": max(0., a - start),
                              "end_seconds": min(end, b) - start})
        if words:
            local.append({**segment, "words": words})
    return local


def _recognize_clip(payload, source, clip, chosen, alternatives, evidence, meta, diagnostics):
    duration = chosen["end_seconds"] - chosen["start_seconds"]
    diagnostics["selected_duration_seconds"] = duration
    stats = {"pass": "clip", "duration_seconds": duration}
    diagnostics["passes"].append(stats)
    language = payload.get("language") or settings.language
    if not language or language.lower() == "auto":
        language = meta.get("detected_language")
    try:
        raw, clip_meta = _transcribe(
            clip, payload.get("transcription_model") or settings.transcription_model,
            settings.model_dir, settings.transcription_compute_type, language, initial_prompt=None,
        )
    except TranscriptionError as exc:
        if exc.code != "TRANSCRIPTION_FAILED" or not evidence:
            raise
        stats["error"] = exc.code
        raw, clip_meta = [], {}
    stats["detected_language"] = clip_meta.get("detected_language")
    segments, quality = reliable_segments(raw, duration, stats)
    if segments:
        diagnostics["outcome"] = "clip"
        return chosen, segments, quality, clip_meta

    # No more inference. Only automatically ranked passages may change.
    diagnostics["recovery_attempted"] = bool(evidence)
    for rank, candidate in enumerate(alternatives, 1):
        start, end = candidate["start_seconds"], candidate["end_seconds"]
        local = _passage_words(evidence, start, end)
        stats = {"pass": "recovery", "rank": rank, "duration_seconds": end - start}
        diagnostics["passes"].append(stats)
        segments, quality = reliable_segments(local, end - start, stats, recovery=True)
        if not segments:
            continue
        if candidate != chosen:
            _extract_canonical_clip(source, clip, start, end - start)
            diagnostics["another_passage_selected"] = True
        detected = segments[0].get("window_language") or meta.get("detected_language") or language
        stats["detected_language"] = detected
        diagnostics.update(outcome="recovered", selected_duration_seconds=end - start)
        quality["status"] = "partial"
        return candidate, segments, quality, {**meta, "detected_language": detected}

    raise _no_reliable_lyrics(diagnostics)


def _prepare_reference(payload):
    """Return source lyrics, optional display correction, and normalized language."""
    source = payload.get("lyrics") or payload.get("romanized_lyrics")
    if not source:
        return None, None, None, None
    language, origin = reference_language(source, payload.get("language"), settings.language)
    # Supplied original lyrics remain the CTC source.
    # Romanized lyrics are optional display text only.
    display = payload.get("romanized_lyrics") if payload.get("lyrics") else None
    return source, display, language, origin


def _slice_aligned_segments(segments, source_start, source_end, calibration_ms):
    """Project full-song CTC times into the selected clip without inventing times."""
    duration = source_end - source_start
    delta = float(calibration_ms) / 1000.0
    selected = []
    for segment in segments:
        relevant_words = []
        for source_word in segment.get("words", []):
            word = dict(source_word)
            start = word.get("start_seconds")
            end = word.get("end_seconds")
            overlaps = (word.get("matched") is not False and word.get("timestamp_assigned") is not False
                        and start is not None and end is not None and end > source_start and start < source_end)
            if overlaps:
                relative_start = max(0.0, min(duration, float(start) - source_start + delta))
                relative_end = max(0.0, min(duration, float(end) - source_start + delta))
                if relative_end > relative_start:
                    word.update({
                        "start_seconds": round(relative_start, 3),
                        "end_seconds": round(relative_end, 3),
                        "original_start_seconds": round(source_start + relative_start, 3),
                        "original_end_seconds": round(source_start + relative_end, 3),
                        "matched": True,
                        "timestamp_assigned": True,
                    })
                else:
                    overlaps = False
            if not overlaps:
                word.update({
                    "start_seconds": None, "end_seconds": None,
                    "original_start_seconds": None, "original_end_seconds": None,
                    "matched": False, "timestamp_assigned": False,
                    "uncertain": True,
                })
            relevant_words.append(word)
        timed = [word for word in relevant_words if word.get("timestamp_assigned")]
        if not timed:
            continue
        selected.append({
            **segment,
            "start_seconds": min(word["start_seconds"] for word in timed),
            "end_seconds": max(word["end_seconds"] for word in timed),
            "original_start_seconds": min(word["original_start_seconds"] for word in timed),
            "original_end_seconds": max(word["original_end_seconds"] for word in timed),
            "words": relevant_words,
        })
    return selected


def _section_alignment_validation(segments, full_validation):
    words = [word for segment in segments for word in segment.get("words", [])]
    matched = [word for word in words if word.get("timestamp_assigned")]
    total = len(words)
    if not matched:
        status = "unmatched"
    elif len(matched) < total:
        status = "partial_alignment"
    else:
        status = "aligned_unverified"
    confidences = [word["alignment_confidence"] for word in matched if word.get("alignment_confidence") is not None]
    return {
        **full_validation,
        "status": status,
        "validation": "ctc_posterior_heuristic_unverified_for_singing",
        "matched_ratio": round(len(matched) / max(1, total), 4),
        "matched_words": len(matched),
        "reference_words": total,
        "untimestamped_words": total - len(matched),
        "unmatched_reference_words": [word.get("text", "") for word in words if not word.get("timestamp_assigned")],
        "alignment_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
    }


def _extract_canonical_clip(source, output, offset, duration):
    """Decode and trim once; all final ASR and rendering use these exact PCM samples."""
    command = [
        settings.ffmpeg, "-y", "-v", "error", "-threads", str(max(1, settings.ffmpeg_threads)), "-i", str(source),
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


def _align(path, reference, **kwargs):
    try:
        unload_model()
        route = music.select(reference, kwargs.get("language"))[0] if kwargs.get("supplied") else None
        check_memory(f"ctc_{route}" if route else "lyrics_alignment")
        return align_audio_reference(path, reference, **kwargs)
    finally:
        if not settings.keep_models_loaded:
            unload_alignment_model()


def _transcribe(*args, **kwargs):
    try:
        return transcribe(*args, **kwargs)
    finally:
        if not settings.keep_models_loaded:
            unload_model()


def _select_transcription(*args, **kwargs):
    try:
        return transcribe_for_selection(*args, **kwargs)
    finally:
        if not settings.keep_models_loaded:
            unload_model()


_processing_lock = threading.Lock()


def process_job(payload, progress):
    # Also cover direct callers and multiple managers in the same worker process.
    with _processing_lock:
        return _run_job(payload, progress)


def _run_job(payload, progress):
    monitor = StageMonitor()
    try:
        with monitor:
            try:
                check_memory("audio_validation")
            except MemoryPressureError:
                # Reclaim idle caches before refusing a new job, even if the
                # operator normally keeps weights warm between requests.
                unload_model()
                unload_alignment_model()
                gc.collect()
                check_memory("audio_validation")

            def report(stage, percentage):
                if stage in {"transcription", "lyrics_verification"}:
                    unload_alignment_model()
                if stage in {"video_rendering", "karaoke_generation"}:
                    unload_alignment_model()
                    unload_model()
                gc.collect()
                monitor.mark(stage)
                # Alignment checks at model entry (slicing is cheap). Karaoke
                # owns its failure boundary after the original has validated.
                if stage in {"transcription", "lyrics_verification"}:
                    model = payload.get("transcription_model") or settings.transcription_model
                    check_memory(stage, workspace_mb=whisper_workspace_mb(settings.model_dir, model))
                elif stage not in {"lyrics_alignment", "karaoke_generation"}:
                    check_memory(stage)
                progress(stage, percentage)

            result = _process_job(payload, report)
    except Exception as exc:
        exc.processing_diagnostics = {
            "memory_scope": "python_process_only_excludes_ffmpeg",
            "stages": monitor.stages,
        }
        if getattr(exc, "recognition", None):
            exc.processing_diagnostics["automatic_lyrics"] = exc.recognition
        if isinstance(exc, MemoryPressureError):
            exc.processing_diagnostics["memory"] = exc.details
        raise
    finally:
        if not settings.keep_models_loaded:
            unload_alignment_model()
            unload_model()
        gc.collect()
    result["processing_diagnostics"] = {
        "memory_scope": "python_process_only_excludes_ffmpeg",
        "stages": monitor.stages,
    }
    return result


def _process_job(payload, progress):
    with ExitStack() as cleanup:
        return _build_flow(payload, progress, cleanup)


def _remove_clip(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logging.getLogger(__name__).warning("Could not remove temporary PCM clip", exc_info=True)


def _build_flow(payload, progress, cleanup):
    source = Path(payload["audio_path"])
    if not source.is_file():
        raise PipelineError("The temporary audio file is missing.")

    info = probe(source)
    full_duration = float(info["duration_seconds"])
    work = Path(payload["attempt_dir"])
    work.mkdir(parents=True, exist_ok=True)
    progress("audio_analysis", 12)

    explicit = payload.get("start_seconds") is not None
    target_duration = max(MIN_DURATION, min(60.0, float(payload.get("target_duration_seconds", 60.0))))
    # Reject invalid selections before loading a model or decoding the song.
    if explicit:
        start, end = float(payload["start_seconds"]), float(payload["end_seconds"])
        if end > full_duration:
            raise PipelineError("Admin-selected end timestamp exceeds the audio duration.")
        if start < 0 or end <= start:
            raise PipelineError("Admin-selected timestamps are outside the audio duration.")
        if end - start > target_duration + 0.001:
            raise PipelineError("The explicit section exceeds target_duration_seconds.")
    supplied_lyrics, display_lyrics, supplied_language, language_origin = _prepare_reference(payload)
    evidence, selection_meta = [], {}
    recognition = {"passes": [], "outcome": "no_reliable_lyrics",
                   "recovery_attempted": False, "another_passage_selected": False}
    full_aligned = None
    full_alignment_validation = None
    if supplied_lyrics:
        progress("lyrics_alignment", 18)
        full_aligned, full_alignment_validation = _align(
            source,
            supplied_lyrics,
            offset_seconds=0.0,
            calibration_ms=0.0,
            language=supplied_language,
            display_text=display_lyrics,
            supplied=True,
        )

    if explicit:
        offset = float(payload["start_seconds"])
        end = float(payload["end_seconds"])
        if end > full_duration:
            raise PipelineError("Admin-selected end timestamp exceeds the audio duration.")
        if offset < 0 or end <= offset:
            raise PipelineError("Admin-selected timestamps are outside the audio duration.")
        if end - offset > target_duration + 0.001:
            raise PipelineError("The explicit section exceeds target_duration_seconds.")
        requested = (offset, end)
        phrases = [(s["start_seconds"], s["end_seconds"]) for s in full_aligned or []
                   if s.get("start_seconds") is not None and s.get("end_seconds") is not None]
        if end - offset < MIN_DURATION:
            offset, end = expand_window(offset, end, full_duration, phrases)
        chosen = {
            "start_seconds": offset,
            "end_seconds": end,
            "duration_seconds": end - offset,
            "score": None,
            "metadata": {"method": "admin_timestamp", "timestamps_honored": requested == (offset, end),
                         "leading_padding_seconds": requested[0] - offset,
                         "trailing_padding_seconds": end - requested[1]},
        }
        alternatives = []
        selection_transcription = None
    else:
        if supplied_lyrics:
            full_segments = [
                segment for segment in full_aligned
                if segment.get("start_seconds") is not None and segment.get("end_seconds") is not None
            ]
            selection_meta = {
                "engine": "ctc_forced_alignment",
                "model": full_alignment_validation["model"],
                "model_revision": full_alignment_validation.get("model_revision"),
                "detected_language": supplied_language,
                "purpose": "supplied_lyrics_section_selection",
            }
            if not full_segments:
                diagnostic = full_alignment_validation
                error = PipelineError(
                    "The supplied lyrics could not be confidently located in the audio. "
                    f"CTC diagnostics: status={diagnostic.get('status')}, "
                    f"matched_words={diagnostic.get('matched_words')}/"
                    f"{diagnostic.get('reference_words')}, "
                    f"matched_ratio={diagnostic.get('matched_ratio')}, "
                    f"alignment_confidence={diagnostic.get('alignment_confidence')}, "
                    f"thresholds={diagnostic.get('thresholds')}, "
                    f"language={supplied_language or 'undetermined'} ({language_origin}), "
                    f"coverage={diagnostic.get('training_coverage')}, "
                    f"best_word_blank_margin={diagnostic.get('best_word_blank_margin')}, "
                    f"median_word_posterior={diagnostic.get('median_word_posterior')}, "
                    f"model={diagnostic.get('model')}, revision={diagnostic.get('model_revision')}."
                )
                error.code = "LYRICS_NOT_ALIGNED"
                raise error
        else:
            progress("transcription", 20)
            full_segments, selection_meta = _select_transcription(
                source,
                full_duration,
                work,
                payload.get("transcription_model") or settings.transcription_model,
                settings.model_dir,
                settings.transcription_compute_type,
                payload.get("language") or settings.language or None,
            )
            recognition["passes"].append({
                "pass": "selection", "detected_language": selection_meta.get("detected_language"),
                "languages": selection_meta.get("selection_languages", []),
                "raw_segments": selection_meta.get("raw_segments", len(full_segments)),
                "raw_words": selection_meta.get("raw_words"),
            })
            full_segments, _ = _automatic_lyrics(full_segments, full_duration, recognition)
            evidence = full_segments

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
            # Keep the full ranking out of the lyric stream and repeated section metadata.
            "evaluated": chosen["metadata"].pop("evaluated", []),
            "model": selection_meta.get("model"),
            "model_revision": selection_meta.get("model_revision"),
            "language": selection_meta.get("detected_language"),
            "purpose": "candidate_section_selection_only",
        }
        del windows, full_segments

    duration = end - offset
    if duration <= 0:
        raise PipelineError("Selected audio duration must be greater than zero.")

    progress("audio_extraction", 54 if not explicit else 24)
    with tempfile.NamedTemporaryFile(dir=work, suffix=".wav", delete=False) as handle:
        clip = Path(handle.name)
    cleanup.callback(_remove_clip, clip)
    _extract_canonical_clip(source, clip, offset, duration)

    calibration = payload.get("synchronization_offset_ms")
    if calibration is None:
        calibration = settings.synchronization_offset_ms

    if supplied_lyrics:
        progress("lyrics_alignment", 65)
        aligned = _slice_aligned_segments(full_aligned, offset, end, calibration)
        del full_aligned
        validation = _section_alignment_validation(aligned, full_alignment_validation)
        if validation["matched_words"] == 0:
            error = PipelineError(
                "No supplied lyric word passed the CTC confidence checks in the selected audio section. "
                f"model={validation['model']}, revision={validation.get('model_revision')}."
            )
            error.code = "LYRICS_NOT_ALIGNED"
            raise error

        transcription_meta = {
            "engine": "ctc_forced_alignment",
            "model": validation["model"],
            "model_revision": validation.get("model_revision"),
            "experimental_fallback": validation.get("experimental_fallback", False),
            "purpose": "timestamp_original_user_supplied_lyrics",
            "word_timestamp_method": "ctc_forced_alignment",
            "selection_pass": selection_transcription,
            "detected_language": supplied_language,
            "language_source": language_origin,
            "training_coverage": validation.get("training_coverage"),
        }

        karaoke = {
            "schema_version": "1.0",
            "timebase": "seconds",
            "section_offset_seconds": offset,
            "synchronization_offset_ms": calibration,
            "segments": aligned,
            "alignment_status": validation["status"],
            "alignment_confidence": validation["alignment_confidence"],
            "supplied_lyrics_validation": validation,
            "language": {
                "requested": payload.get("language"),
                "source": language_origin,
                "detected": supplied_language,
                "category": payload.get("category"),
                "category_language_mapping": "not_inferred",
            },
            "original_transcription": [],
            "original_supplied_lyrics": supplied_lyrics,
        }
        recognized = None
        verification_warning = None
        if settings.verify_with_whisper:
            try:
                progress("lyrics_verification", 72)
                recognized, _ = _transcribe(
                    clip, payload.get("transcription_model") or settings.transcription_model,
                    settings.model_dir, settings.transcription_compute_type, supplied_language,
                )
            except Exception as exc:
                verification_warning = f"Independent transcription unavailable: {exc}"
        karaoke["verification"] = verify_reference(aligned, recognized, verification_warning)
    else:
        progress("transcription", 60 if not explicit else 42)

        chosen, segments, quality, transcription_meta = _recognize_clip(
            payload, source, clip, chosen, alternatives, evidence, selection_meta, recognition,
        )
        del evidence
        offset, end = chosen["start_seconds"], chosen["end_seconds"]
        duration = end - offset
        quality.update(recognition)
        if recognition["recovery_attempted"]:
            selection_transcription["purpose"] = "selection_and_lyric_recovery"
        if recognition["another_passage_selected"]:
            chosen["metadata"]["reason"] = "highest_ranked_with_scored_recovery_words"
            chosen["metadata"]["candidate_count"] = len(selection_transcription["evaluated"])
        quality["mean_word_confidence"] = _mean_word_confidence(segments)
        transcription_meta["automatic_lyrics"] = quality

        if selection_transcription:
            transcription_meta["selection_pass"] = selection_transcription

        detected_language = str(
            transcription_meta.get("detected_language") or ""
        ).lower().split("-")[0]

        romanized_asr = romanize_segments(segments, detected_language)
        karaoke = normalize_segments(romanized_asr, offset, duration, calibration_ms=calibration)
        original_transcription = copy.deepcopy(karaoke["segments"])
        if not any(s["words"] for s in original_transcription):
            raise PipelineError("No usable word times after calibration. Please supply lyrics or adjust timing.")
        # CTC can refine the recognized text's timings without changing its wording.
        # If its local model is absent or incompatible, retain explicitly labelled ASR times.
        progress("lyrics_alignment", 70)
        alignment_warning = None
        try:
            reference = "\n".join(str(s.get("text", "")) for s in segments)
            ctc_segments, ctc_meta = _align(
                clip, reference, offset_seconds=offset, calibration_ms=calibration,
                language=detected_language or None,
            )
            if ctc_meta["matched_words"] == 0:
                alignment_warning = "CTC found no confident words; using transcription timestamps."
            else:
                karaoke["segments"] = ctc_segments
                karaoke["alignment_status"] = ctc_meta["status"]
                karaoke["alignment_confidence"] = ctc_meta["alignment_confidence"]
                karaoke["transcription_alignment"] = ctc_meta
                transcription_meta["word_timestamp_method"] = "ctc_forced_alignment"
        except (AlignmentModelUnavailable, AlignmentModelIncompatible, AlignmentAudioTooLong, MemoryPressureError, ValueError) as exc:
            alignment_warning = f"CTC unavailable for transcription; using transcription timestamps: {exc}"

        karaoke["language"] = {
            "requested": payload.get("language") or settings.language or None,
            "detected": transcription_meta.get("detected_language"),
            "detection_probability": transcription_meta.get("language_probability"),
            "category": payload.get("category"),
            "category_language_mapping": "not_inferred",
        }
        karaoke["original_transcription"] = original_transcription

        if "alignment_confidence" not in karaoke:
            karaoke["alignment_confidence"] = _mean_word_confidence(karaoke["segments"])
        karaoke["supplied_lyrics_validation"] = {
            "status": "transcribed_from_audio",
            "timings_source": transcription_meta.get("word_timestamp_method"),
            "warning": alignment_warning,
        }

    if full_duration < MIN_DURATION:
        chosen["metadata"]["limitation"] = "source_shorter_than_minimum"
    karaoke["duration_seconds"] = duration
    karaoke["source_start_seconds"] = offset
    karaoke["selected_section"] = chosen
    karaoke["mood"] = payload.get("mood")
    background = ("black" if payload.get("background") == "solid" else
                  payload.get("background_provider") or settings.background_provider)
    karaoke["background_provider"] = "solid_black" if background == "black" else background
    karaoke["visual_instructions"] = payload.get("visual_instructions")
    if not supplied_lyrics:
        karaoke["language"] = {
            "requested": payload.get("language") or settings.language or None,
            "detected": transcription_meta.get("detected_language"),
            "detection_probability": transcription_meta.get("language_probability"),
            "category": payload.get("category"),
            "category_language_mapping": "not_inferred",
        }

    karaoke["alignment_method"] = transcription_meta.get("word_timestamp_method")
    karaoke["uncertain_word_count"] = sum(
        1 for segment in karaoke["segments"]
        for word in segment.get("words", []) if word.get("uncertain")
    )

    progress("video_rendering", 78)
    video = render(
        clip,
        karaoke,
        work / "lyric_reel.mp4",
        payload.get("width", settings.video_width),
        payload.get("height", settings.video_height),
        payload.get("fps", settings.video_fps),
        settings.video_font,
        background,
    )

    progress("output_validation", 94)
    verified = probe_video(video["path"])
    difference = abs(verified["duration_seconds"] - duration)
    tolerance = max(.05, 1 / (payload.get("fps") or settings.video_fps))
    streams = [verified.get(key) for key in ("audio_stream_duration_seconds", "video_stream_duration_seconds")]
    if (difference > tolerance
            or any(abs(value - duration) > tolerance for value in streams if value is not None)
            or (full_duration >= MIN_DURATION and verified["duration_seconds"] < MIN_DURATION)):
        raise PipelineError(
            f"Rendered video duration mismatch ({verified['duration_seconds']:.3f}s; selected {duration:.3f}s)."
        )
    video.update(verified)

    warnings = []
    if not supplied_lyrics:
        warnings.append("Automatic lyrics may be incomplete. Review the recognized words against the audio.")
        probability = transcription_meta.get("language_probability")
        if probability is not None and probability < .5:
            warnings.append("Language detection has low confidence. Check the language and romanization.")
        if quality["status"] == "partial":
            warnings.append("Partial transcription. Unreliable items were omitted or marked uncertain.")
    if not supplied_lyrics and alignment_warning:
        warnings.append(alignment_warning)
    if not explicit:
        warnings.append("Automatic selection uses timed lyric coverage, recurring phrases and audio energy. Chorus labels are unverified.")
    if karaoke["uncertain_word_count"]:
        warnings.append("Some recognized words have low model confidence; review uncertain markers before publishing.")
    if supplied_lyrics:
        warnings.append(
            "VerseAI used the supplied lyrics as the text source and force-aligned their original script. "
            "CTC timing confidence is heuristic and unverified for singing; review against the song before publishing."
        )
        if validation.get("experimental_fallback"):
            warnings.append("Experimental Omnilingual speech fallback used. Singing accuracy is unverified.")
        if karaoke["alignment_status"] != "aligned_unverified":
            warnings.append("Some supplied words were not confidently aligned and have no word timestamps.")

    progress("karaoke_generation", 96)
    assets = generate_karaoke(clip, video["path"], karaoke, verified, probe_video, warnings)
    return {
        "schema_version": "1.1",
        "flow_status": "completed",
        "karaoke": assets,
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
            [settings.ffprobe, "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,width,height,duration,nb_frames,avg_frame_rate,start_time", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        data = json.loads(result.stdout)
        video_stream = next(stream for stream in data["streams"] if stream["codec_type"] == "video")
        audio_stream = next((stream for stream in data["streams"] if stream["codec_type"] == "audio"), None)
        if audio_stream is None:
            raise ValueError("Rendered file has no audio stream.")
        width, height = int(video_stream["width"]), int(video_stream["height"])
        if height <= width or abs(width / height - 9 / 16) > 0.02:
            raise ValueError("Rendered video is not 9:16 portrait format.")
        def stream_duration(stream):
            value = stream.get("duration")
            return float(value) if value not in (None, "N/A") else None

        video_duration, audio_duration = stream_duration(video_stream), stream_duration(audio_stream)
        if video_duration is not None and audio_duration is not None:
            if abs(video_duration - audio_duration) > max(0.25, video_duration * 0.01):
                raise ValueError("Rendered audio and video stream durations differ.")
        return {
            "duration_seconds": float(data["format"]["duration"]),
            "width": width,
            "height": height,
            "has_audio": audio_stream is not None,
            "video_stream_duration_seconds": video_duration,
            "audio_stream_duration_seconds": audio_duration,
            "frame_count": video_stream.get("nb_frames"),
            "frame_rate": video_stream.get("avg_frame_rate"),
            "audio_start_seconds": float(audio_stream.get("start_time") or 0),
            "video_start_seconds": float(video_stream.get("start_time") or 0),
        }
    except Exception as exc:
        raise PipelineError("Rendered output failed FFprobe validation.") from exc
