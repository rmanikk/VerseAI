import json
import shutil
from pathlib import Path

from app.core.config import settings
from app.services.audio_analysis.analyzer import probe, loudness_windows
from app.services.song_selection.selector import select_section
from app.services.lyrics.transcriber import transcribe
from app.services.synchronization.aligner import normalize_segments, apply_supplied_lyrics
from app.services.video_generation.renderer import render


def process_job(payload, progress):
    source = Path(payload["audio_path"])
    if not source.is_file():
        raise ValueError("The temporary audio file is missing.")

    info = probe(source)
    full_duration = info["duration_seconds"]
    work = Path(payload["attempt_dir"])
    work.mkdir(parents=True, exist_ok=True)
    progress("audio_analysis", 15)

    import subprocess

    explicit = payload.get("start_seconds") is not None

    if explicit:
        offset = float(payload["start_seconds"])
        end = float(payload["end_seconds"])
        if end - offset > 60.0:
            raise ValueError("Selected clip cannot exceed 60 seconds.")

        if offset < 0 or end > full_duration or end <= offset:
            raise ValueError("Invalid admin-selected audio timestamps.")

        duration = end - offset
        chosen = {
            "start_seconds": offset,
            "end_seconds": end,
            "duration_seconds": duration,
            "score": None,
            "metadata": {"method": "admin_timestamp", "timestamps_honored": True},
        }
        alternatives = []

        progress("transcription", 35)
        clip = work / "selected_audio.wav"

        try:
            subprocess.run(
                [settings.ffmpeg, "-y", "-v", "error",
                 "-ss", str(offset), "-i", str(source),
                 "-t", str(duration), "-vn", "-ac", "1",
                 "-ar", "16000", str(clip)],
                capture_output=True, timeout=120, check=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("FFmpeg was not found.") from exc
        except subprocess.SubprocessError as exc:
            raise RuntimeError("Could not extract the admin-selected audio section.") from exc

        segments, transcription_meta = transcribe(
            clip,
            payload.get("model") or settings.transcription_model,
            settings.model_dir,
            payload.get("compute_type") or settings.transcription_compute_type,
            payload.get("language") or settings.language or None,
        )
        relative_segments = segments
        timings_source = "selected_section_transcription"

    else:
        # Transcribe the entire song before selecting its best lyric passage.
        progress("transcription", 30)
        full_segments, transcription_meta = transcribe(
            source,
            payload.get("model") or settings.transcription_model,
            settings.model_dir,
            payload.get("compute_type") or settings.transcription_compute_type,
            payload.get("language") or settings.language or None,
        )

        if not full_segments:
            raise ValueError("No lyrics were recognized in the audio.")

        progress("section_selection", 58)
        windows = loudness_windows(source, full_duration)

        try:
            # This is a maximum search window, not the requested output duration.
            alternatives = select_section(
                full_segments,
                windows,
                full_duration,
                min(60.0, full_duration),
                excluded_centers=payload.get("excluded_centers"),
            )
        except ValueError as exc:
            if payload.get("excluded_centers"):
                err = ValueError("No sufficiently distinct alternative lyric passage is available.")
                err.code = "NO_ALTERNATIVE_SECTION"
                raise err from exc
            raise

        chosen = alternatives[0]
        offset = float(chosen["start_seconds"])
        end = float(chosen["end_seconds"])
        duration = end - offset
        relative_segments = []

        for seg in full_segments:
            seg_start = float(seg["start_seconds"])
            seg_end = float(seg["end_seconds"])

            if seg_end <= offset or seg_start >= end:
                continue

            words = []
            for word in seg.get("words", []):
                word_start = float(word["start_seconds"])
                word_end = float(word["end_seconds"])

                if word_end <= offset or word_start >= end:
                    continue

                words.append({
                    **word,
                    "start_seconds": max(0.0, word_start - offset),
                    "end_seconds": min(duration, word_end - offset),
                })

            relative_segments.append({
                **seg,
                "start_seconds": max(0.0, seg_start - offset),
                "end_seconds": min(duration, seg_end - offset),
                "words": words,
            })

        if not relative_segments:
            raise ValueError("The selected passage contains no usable timed lyrics.")

        timings_source = "full_track_transcription"

    if payload.get("lyrics"):
        _, lyrics_validation = apply_supplied_lyrics(
            relative_segments, payload["lyrics"]
        )
    else:
        lyrics_validation = {
            "status": "transcribed_from_audio",
            "timings_source": timings_source,
        }

    progress("lyrics_alignment", 68)

    karaoke = normalize_segments(relative_segments, offset, duration)
    karaoke["duration_seconds"] = duration
    karaoke["source_start_seconds"] = offset
    karaoke["language"] = {
        "category": payload.get("category"),
        "requested": payload.get("language"),
        "detected": transcription_meta.get("detected_language"),
        "detection_probability": transcription_meta.get("language_probability"),
        "category_language_mapping": "not_inferred",
    }
    karaoke["supplied_lyrics_validation"] = lyrics_validation

    progress("video_rendering", 76)

    detected_language = str(
        transcription_meta.get("detected_language") or ""
    ).lower().split("-")[0]

    video_font = (
        "Noto Sans Devanagari"
        if detected_language in {"ne", "hi"}
        else "Fira Sans"
    )

    video = render(
        source,
        karaoke,
        work / "lyric_reel.mp4",
        payload.get("width", settings.video_width),
        payload.get("height", settings.video_height),
        payload.get("fps", settings.video_fps),
        video_font,
        payload.get("background", "dark_gradient"),
    )

    progress("output_validation", 94)
    verified = probe_video(video["path"])

    if abs(verified["duration_seconds"] - duration) > max(1.0, duration * 0.03):
        raise ValueError("Rendered video duration did not match the selected lyric passage.")

    video.update(verified)

    return {
        "schema_version": "1.0",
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
        "warnings": [
            "Automatic selection uses full-track lyric continuity and loudness; it does not yet identify chorus labels, musical build-up, or emotional peaks."
            if not explicit else "The admin-selected timestamps were honored exactly.",
            "Supplied lyric text is validated against transcription; transcription timings are retained and mismatches are reported.",
        ],
    }


def probe_video(path):
    import subprocess
    try:
        result=subprocess.run([settings.ffprobe,"-v","error","-show_entries","format=duration:stream=codec_type,width,height","-of","json",str(path)],capture_output=True,text=True,timeout=30,check=True)
        data=json.loads(result.stdout); video=next(x for x in data["streams"] if x["codec_type"]=="video"); audio=any(x["codec_type"]=="audio" for x in data["streams"])
        if not audio: raise ValueError("Rendered file has no audio stream.")
        if video["height"] <= video["width"]: raise ValueError("Rendered video is not in vertical portrait format.")
        return {"duration_seconds":float(data["format"]["duration"]),"width":video["width"],"height":video["height"],"has_audio":audio}
    except Exception as exc: raise ValueError("Rendered output failed FFprobe validation.") from exc
