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
    source=Path(payload["audio_path"])
    if not source.is_file(): raise ValueError("The temporary audio file is missing.")
    info=probe(source)
    progress("audio_analysis",15)
    if payload.get("start_seconds") is not None:
        start=float(payload["start_seconds"]); end=float(payload["end_seconds"])
        if end>info["duration_seconds"]: raise ValueError("Requested end timestamp exceeds the audio duration.")
        if end-start>float(payload["target_duration_seconds"])+0.001: raise ValueError("Explicit section exceeds target_duration_seconds.")
        chosen={"start_seconds":start,"end_seconds":end,"duration_seconds":end-start,"score":None,"metadata":{"method":"admin_timestamp","vocal_presence_assessed":False}}
        alternatives=[]
    else:
        windows=loudness_windows(source,info["duration_seconds"])
        progress("section_selection",30)
        try:
            alternatives=select_section(windows,info["duration_seconds"],payload["target_duration_seconds"],excluded_centers=payload.get("excluded_centers"))
        except ValueError as exc:
            if payload.get("excluded_centers"):
                err=ValueError("No sufficiently distinct alternative section is available for this song.")
                err.code="NO_ALTERNATIVE_SECTION"
                raise err from exc
            raise
        chosen=alternatives[0]
    duration=chosen["duration_seconds"]; offset=chosen["start_seconds"]
    work=Path(payload["attempt_dir"]); work.mkdir(parents=True,exist_ok=True)
    clip=work/"selected_audio.wav"
    import subprocess
    try:
        subprocess.run([settings.ffmpeg,"-y","-v","error","-ss",str(offset),"-i",str(source),"-t",str(duration),"-vn","-ac","1","-ar","16000",str(clip)],capture_output=True,timeout=120,check=True)
    except FileNotFoundError as exc: raise RuntimeError("FFmpeg was not found; required to extract and render audio.") from exc
    except subprocess.SubprocessError as exc: raise RuntimeError("Could not extract the selected audio section.") from exc
    progress("transcription",45)
    segments, transcription_meta=transcribe(clip,payload.get("model") or settings.transcription_model,settings.model_dir,payload.get("compute_type") or settings.transcription_compute_type,payload.get("language") or settings.language or None)
    if payload.get("lyrics"):
        _, lyrics_validation=apply_supplied_lyrics(segments,payload["lyrics"])
    else: lyrics_validation={"status":"transcribed_from_audio","timings_source":"audio_transcription"}
    if not segments: raise ValueError("No speech was recognized; no lyric video was generated.")
    progress("lyrics_alignment",68)
    karaoke=normalize_segments(segments,offset,duration)
    karaoke["duration_seconds"]=duration; karaoke["source_start_seconds"]=offset
    karaoke["language"]={"category":payload.get("category"),"requested":payload.get("language"),"detected":transcription_meta.get("detected_language"),"detection_probability":transcription_meta.get("language_probability"),"category_language_mapping":"not_inferred"}
    karaoke["supplied_lyrics_validation"]=lyrics_validation
    progress("video_rendering",76)
    video=render(source,karaoke,work/"lyric_reel.mp4",payload.get("width",settings.video_width),payload.get("height",settings.video_height),payload.get("fps",settings.video_fps),settings.video_font,payload.get("background","dark_gradient"))
    progress("output_validation",94)
    # Verify video metadata through ffprobe. Renderer output duration is not assumed to be correct.
    verified=probe_video(video["path"])
    if abs(verified["duration_seconds"]-duration)>max(1.0,duration*0.03): raise ValueError("Rendered video duration did not match the selected audio section.")
    video.update(verified)
    return {"schema_version":"1.0","job_id":payload.get("job_id"),"request_id":payload["request_id"],"attempt":payload.get("attempt",1),"revision":payload.get("revision"),"selected_section":chosen,"alternatives":alternatives,"audio_analysis":info,"transcription":transcription_meta,"lyrics":karaoke,"video":{k:v for k,v in video.items() if k!="path"},"warnings":["Automatic section selection uses loudness heuristics; vocals and musical structure are not assessed." if alternatives else "Explicit timestamp honored as supplied.","Supplied lyric text is validated against transcription, but ASR timings are retained; mismatch is reported and not silently forced."]}


def probe_video(path):
    import subprocess
    try:
        result=subprocess.run([settings.ffprobe,"-v","error","-show_entries","format=duration:stream=codec_type,width,height","-of","json",str(path)],capture_output=True,text=True,timeout=30,check=True)
        data=json.loads(result.stdout); video=next(x for x in data["streams"] if x["codec_type"]=="video"); audio=any(x["codec_type"]=="audio" for x in data["streams"])
        if not audio: raise ValueError("Rendered file has no audio stream.")
        if video["height"] <= video["width"]: raise ValueError("Rendered video is not in vertical portrait format.")
        return {"duration_seconds":float(data["format"]["duration"]),"width":video["width"],"height":video["height"],"has_audio":audio}
    except Exception as exc: raise ValueError("Rendered output failed FFprobe validation.") from exc
