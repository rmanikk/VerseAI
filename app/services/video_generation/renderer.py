import subprocess
from pathlib import Path

from app.core.config import settings
from app.services.video_generation.background import generate_background


class RenderError(Exception):
    code = "RENDER_FAILED"


def _ass_time(seconds):
    cs = max(0, int(round(seconds * 100)))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def _safe_ass(text):
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", "\\N")
    )


def render(audio_path, karaoke, out_path, width, height, fps, font="", background="dark_gradient"):
    out_path = Path(out_path)

    duration = float(karaoke["duration_seconds"])
    if duration <= 0 or duration > 60.0:
        raise RenderError(
            "Rendered clip must be longer than zero and no longer than 60 seconds."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    ass_path = out_path.with_suffix(".ass")
    font_name = font.strip() or "Fira Sans"
    font_size = max(32, min(48, int(width * 0.060)))

    bg_path, accent_ass, selected_mood = generate_background(
        karaoke, width, height, out_path.with_suffix(".background.jpg")
    )

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{font_name},{font_size},&H00FFFFFF,{accent_ass},&HCC050B18,&H70030A18,1,0,1,4,3,5,64,64,{int(height * 0.16)},1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    rows = []
    for seg in karaoke["segments"]:
        words = seg.get("words", [])
        if words:
            parts = []
            for index, word in enumerate(words):
                next_start = (
                    words[index + 1]["start_seconds"]
                    if index + 1 < len(words)
                    else word["end_seconds"]
                )
                word_duration_cs = max(
                    1,
                    int(round((next_start - word["start_seconds"]) * 100)),
                )
                parts.append(f"{{\\k{word_duration_cs}}}{_safe_ass(word['text'])} ")

            text = "".join(parts).strip()
            start = min(w["start_seconds"] for w in words)
            end = max(w["end_seconds"] for w in words)
        else:
            text = _safe_ass(seg["text"])
            start = seg["start_seconds"]
            end = seg["end_seconds"]

        if end > start and text:
            rows.append(
                f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Main,,0,0,0,,{text}"
            )

    if not rows:
        raise RenderError("No timed lyrics are available to render.")

    ass_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")


    cmd = [
        settings.ffmpeg, "-y", "-v", "error",
        "-loop", "1", "-framerate", str(fps), "-i", bg_path.name,
        "-ss", f"{karaoke['source_start_seconds']:.3f}",
        "-i", str(audio_path),
        "-t", f"{duration:.3f}",
        "-vf", f"ass={ass_path.name}",
        "-af", f"atrim=duration={duration:.3f},asetpts=PTS-STARTPTS",
        "-map", "0:v:0", "-map", "1:a:0",
        "-frames:v", str(int(round(duration * fps))),
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(out_path),
    ]

    try:
        subprocess.run(
            cmd,
            cwd=out_path.parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError as exc:
        raise RenderError("FFmpeg was not found. Install FFmpeg and add it to PATH.") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()[-1200:]
        raise RenderError(f"FFmpeg rendering failed: {detail}") from exc

    return {
        "path": str(out_path),
        "filename": out_path.name,
        "content_type": "video/mp4",
        "width": width,
        "height": height,
        "duration_seconds": karaoke["duration_seconds"],
        "codec": "h264/aac",
        "background_template": "song_responsive_local_artwork",
        "background_mood": selected_mood,
        "background_image": bg_path.name,
    }
