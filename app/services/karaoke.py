"""Build optional assets only after the original Flow passes validation."""

import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

from app.core.config import settings
from app.services import separation
from app.services.memory_monitor import MemoryPressureError, check_memory

ASSETS = {
    "lyrics": ("karaoke.json", "application/json"),
    "instrumental": ("instrumental.m4a", "audio/mp4"),
    "video": ("karaoke.mp4", "video/mp4"),
}


def _instrumental(clip, output):
    if not clip.is_file():
        raise FileNotFoundError("Selected audio missing")
    model = settings.model_dir / separation.CHECKPOINT
    if not model.is_file():
        raise FileNotFoundError(separation.CHECKPOINT)
    check_memory("vocal_separation", affected="karaoke")
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        wav = Path(folder) / "backing.wav"
        subprocess.run([sys.executable, str(Path(separation.__file__).resolve()),
                        str(clip), str(wav), str(model)],
                       check=True, timeout=1800, capture_output=True)
        check_memory("instrumental_encoding", affected="karaoke")
        subprocess.run([settings.ffmpeg, "-v", "error", "-y", "-i", str(wav),
                        "-map", "0:a:0", "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart", str(output)],
                       check=True, timeout=120, capture_output=True)


def remux(original, instrumental, output):
    subprocess.run([settings.ffmpeg, "-v", "error", "-y", "-i", str(original),
                    "-i", str(instrumental), "-map", "0:v:0", "-map", "1:a:0",
                    "-c", "copy", "-movflags", "+faststart", str(output)],
                   check=True, timeout=120, capture_output=True)


def generate(clip, original, lyrics, verified, probe_video, warnings):
    result = {"status": "failed", "model": "Open-Unmix UMX-HQ",
              "checkpoint": separation.CHECKPOINT, "device": "cpu"}
    stage = "lyrics"
    try:
        with tempfile.TemporaryDirectory(dir=clip.parent) as folder:
            for stage, (filename, media_type) in ASSETS.items():
                temporary = Path(folder) / filename
                destination = clip.parent / filename
                if stage == "lyrics":
                    temporary.write_text(json.dumps(lyrics, ensure_ascii=False), encoding="utf-8")
                elif stage == "instrumental":
                    if not Path(original).is_file():
                        raise FileNotFoundError("Original Flow missing")
                    _instrumental(clip, temporary)
                else:
                    check_memory("karaoke_remux", affected="karaoke")
                    remux(original, clip.parent / ASSETS["instrumental"][0], temporary)
                    check_memory("karaoke_validation", affected="karaoke")
                    info = probe_video(temporary)
                    if (any(info.get(k) != verified.get(k) for k in
                            ("width", "height", "frame_count", "frame_rate", "video_start_seconds"))
                            or abs(info.get("audio_start_seconds", 0) - verified.get("audio_start_seconds", 0)) > .025
                            or abs((info.get("audio_stream_duration_seconds") or info["duration_seconds"])
                                   - lyrics["duration_seconds"]) > .05
                            or abs(info["duration_seconds"] - verified["duration_seconds"]) > .05):
                        raise ValueError("Karaoke video failed comparison with Flow")
                temporary.replace(destination)
                result[stage] = {"filename": filename, "content_type": media_type}
        result["status"] = "completed"
    except Exception as exc:
        logging.getLogger(__name__).warning("Karaoke %s failed", stage, exc_info=True)
        result.update(failed_stage=stage, error_code=getattr(exc, "code", type(exc).__name__))
        if isinstance(exc, MemoryPressureError):
            result.update(memory=exc.details, message=str(exc))
        warnings.append(f"Karaoke {stage} generation failed ({result['error_code']}). Original Flow is available.")
    return result
