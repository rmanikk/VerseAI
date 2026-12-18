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
    accent = "&H00FFDC00&"  # ASS stores colours as AABBGGRR; RGB display accent is #00DCFF.
    white = "&H00FFFFFF&"

    for seg in karaoke.get("segments", []):
        words = seg.get("words", [])
        timed_words = [
            word for word in words
            if word.get("start_seconds") is not None
            and word.get("end_seconds") is not None
        ]

        display_line = str(seg.get("display_text", seg.get("text", ""))).strip()
        if not display_line:
            continue
        if timed_words:
            line_start = max(0.0, min(float(word["start_seconds"]) for word in timed_words))
            line_end = min(duration, max(float(word["end_seconds"]) for word in timed_words))
            if line_end <= line_start:
                continue

            # The base line remains visible across pauses. Highlight overlays use
            # each accepted word's actual start/end, so a held word is not extended
            # through the following silence and uncertain words receive no timing.
            base = f"{{\\an5\\q0\\c{white}\\fad(60,90)}}{_safe_ass(display_line)}"
            rows.append(
                f"Dialogue: 0,{_ass_time(line_start)},{_ass_time(line_end)},Main,,0,0,0,,{base}"
            )
            display_words = [word for word in words]
            for word_index, word in enumerate(display_words):
                if word.get("start_seconds") is None or word.get("end_seconds") is None:
                    continue
                word_start = max(0.0, min(duration, float(word["start_seconds"])))
                word_end = max(word_start, min(duration, float(word["end_seconds"])))
                if word_end <= word_start:
                    continue
                parts = []
                for index, part in enumerate(display_words):
                    part_text = _safe_ass(part.get("display_text", part.get("text", "")))
                    color = accent if index == word_index else white
                    parts.append(f"{{\\c{color}}}{part_text}{{\\c{white}}}")
                active = f"{{\\an5\\q0\\fad(0,0)}}{' '.join(parts)}"
                rows.append(
                    f"Dialogue: 1,{_ass_time(word_start)},{_ass_time(word_end)},Main,,0,0,0,,{active}"
                )
            continue

        # Legacy segment-only timing remains supported for older result payloads.
        start, end = seg.get("start_seconds"), seg.get("end_seconds")
        if start is None or end is None or float(end) <= float(start):
            continue
        text = f"{{\\an5\\q0\\c{white}\\fad(60,90)}}{_safe_ass(display_line)}"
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
