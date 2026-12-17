import subprocess
from pathlib import Path

from app.core.config import settings


class RenderError(Exception):
    code = "RENDER_FAILED"


def _ass_time(seconds):
    cs = max(0, int(round(float(seconds) * 100)))
    return f"{cs // 360000}:{(cs // 6000) % 60:02d}:{(cs // 100) % 60:02d}.{cs % 100:02d}"


def _safe_ass(text):
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\n", "\\N")
    )


def render(audio_path, karaoke, out_path, width, height, fps, font="", background="black"):
    out_path = Path(out_path)
    duration = float(karaoke["duration_seconds"])

    if duration <= 0 or duration > 60:
        raise RenderError("Rendered clip must be longer than zero and no longer than 60 seconds.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path = out_path.with_suffix(".ass")

    font_name = (font.strip() or "DejaVu Sans").replace(",", " ").replace("\n", " ")
    font_size = max(34, min(52, int(width * 0.068)))
    margin_x = int(width * 0.12)
    margin_y = int(height * 0.12)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{font_name},{font_size},&H00FFDC00,&H00FFFFFF,&H00000000,&H00000000,1,0,1,2,0,5,{margin_x},{margin_x},{margin_y},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    rows = []

    for seg in karaoke.get("segments", []):
        words = seg.get("words", [])
        timed_words = [
            word for word in words
            if word.get("start_seconds") is not None
            and word.get("end_seconds") is not None
        ]

        full_alignment = bool(words) and len(timed_words) == len(words)
        display_line = str(seg.get("display_text", seg.get("text", ""))).strip()

        if full_alignment:
            parts = []

            cursor = max(0.0, float(words[0]["start_seconds"]))

            for word in words:
                word_start = min(duration, max(0.0, float(word["start_seconds"])))
                word_end = min(duration, max(word_start, float(word["end_seconds"])))

                gap_cs = max(0, int(round((word_start - cursor) * 100)))
                if gap_cs:
                    parts.append(f"{{\\k{gap_cs}}} ")

                word_duration_cs = max(1, int(round((word_end - word_start) * 100)))
                word_text = _safe_ass(
                    word.get("display_text", word.get("text", ""))
                )
                if word_text:
                    parts.append(f"{{\\kf{word_duration_cs}}}{word_text} ")

                cursor = max(cursor, word_end)

            text = "".join(parts).strip()
            start = min(float(word["start_seconds"]) for word in words)
            end = max(float(word["end_seconds"]) for word in words)

        elif timed_words:
            # Partial alignment: show the line, but do not invent per-word timings.
            text = _safe_ass(display_line)
            start = min(float(word["start_seconds"]) for word in timed_words)
            end = max(float(word["end_seconds"]) for word in timed_words)

        else:
            text = _safe_ass(display_line)
            start = seg.get("start_seconds")
            end = seg.get("end_seconds")

        if start is None or end is None or not text:
            continue

        start = max(0.0, float(start))
        end = min(duration, float(end))

        if end <= start:
            continue

        text = f"{{\\an5\\q0\\fad(60,90)}}{text}"
        rows.append(
            f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Main,,0,0,0,,{text}"
        )

    if not rows:
        raise RenderError("No timed lyrics are available to render.")

    ass_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")

    black_source = f"color=c=black:s={width}x{height}:r={fps}"

    cmd = [
        settings.ffmpeg, "-y", "-v", "error",
        "-f", "lavfi", "-i", black_source,
        "-i", str(audio_path),
        "-t", f"{duration:.3f}",
        "-vf", f"ass={ass_path.name}",
        "-af", "asetpts=PTS-STARTPTS",
        "-map", "0:v:0", "-map", "1:a:0",
        "-frames:v", str(int(round(duration * fps))),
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
        "duration_seconds": duration,
        "codec": "h264/aac",
        "background_template": "solid_black",
        "background_image": None,
        "background_generation": {"provider": "solid_black"},
        "typography": {
            "font": font_name,
            "base_size": font_size,
            "alignment": "center",
            "word_wrapping": "automatic",
            "active_word_colour": "#00DCFF",
            "upcoming_word_colour": "#FFFFFF",
            "safe_margins": "12_percent",
        },
        "synchronization_offset_ms": karaoke.get("synchronization_offset_ms", 0),
    }
