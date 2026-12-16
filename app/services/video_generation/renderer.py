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
    font_name = (font.strip() or "Inter").replace(",", " ").replace("\n", " ")
    font_size = max(32, min(54, int(width * 0.068)))

    bg_path, accent_ass, selected_mood, background_metadata = generate_background(
        karaoke,
        width,
        height,
        out_path.with_suffix(".background.jpg"),
        provider=karaoke.get("background_provider"),
        visual_instructions=karaoke.get("visual_instructions"),
    )

    readability = background_metadata.get("readability", {}).get("readability_mode", "soft_panel")
    outline_colour = "&HCC020713" if readability == "strong_panel" else "&HAF050B18"
    back_colour = "&H90030A18" if readability == "strong_panel" else "&HCC030A18"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{font_name},{font_size},&H00FFFFFF,{accent_ass},{outline_colour},{back_colour},1,0,1,4,3,2,{int(width * .075)},{int(width * .075)},{int(height * 0.23)},1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    rows = []
    for seg in karaoke["segments"]:
        words = seg.get("words", [])
        timed_words = [
            word for word in words
            if word.get("start_seconds") is not None and word.get("end_seconds") is not None
        ]
        full_word_alignment = bool(words) and len(timed_words) == len(words)
        display_line = str(seg.get("display_text", seg.get("text", "")))
        if full_word_alignment:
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
                parts.append(f"{{\\k{word_duration_cs}}}{_safe_ass(word.get('display_text', word['text']))} ")

            text = "".join(parts).strip()
            start = min(w["start_seconds"] for w in words)
            end = max(w["end_seconds"] for w in words)
        elif timed_words:
            # Partial reference alignments render as a line, never as guessed word timings.
            text = _safe_ass(display_line)
            start = min(w["start_seconds"] for w in timed_words)
            end = max(w["end_seconds"] for w in timed_words)
        else:
            text = _safe_ass(display_line)
            start = seg.get("start_seconds")
            end = seg.get("end_seconds")

        if start is not None and end is not None and end > start and text:
            scaled = min(font_size, max(24, int(font_size * min(1.0, 32 / max(32, len(display_line))))))
            text = f"{{\\fs{scaled}\\fad(60,90)}}{text}"
            rows.append(
                f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Main,,0,0,0,,{text}"
            )

    if not rows:
        raise RenderError("No timed lyrics are available to render.")

    ass_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")


    cmd = [
        settings.ffmpeg, "-y", "-v", "error",
        "-loop", "1", "-framerate", str(fps), "-i", bg_path.name,
        "-i", str(audio_path),
        "-t", f"{duration:.3f}",
        "-vf", f"ass={ass_path.name}",
        "-af", "asetpts=PTS-STARTPTS",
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
        "background_template": "ai_anime_artwork" if background_metadata["provider"] == "diffusers_local" else "adaptive_procedural_artwork",
        "background_mood": selected_mood,
        "background_image": bg_path.name,
        "background_generation": background_metadata,
        "typography": {"font": font_name, "base_size": font_size, "readability_mode": readability, "safe_margins": "7.5_percent_sides_23_percent_bottom"},
        "synchronization_offset_ms": karaoke.get("synchronization_offset_ms", 0),
    }
