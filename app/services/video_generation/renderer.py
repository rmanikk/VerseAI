import subprocess
import shutil
import unicodedata
import logging
from pathlib import Path

from PIL import ImageFont

from app.core.config import settings

log = logging.getLogger(__name__)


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


def _has_devanagari(text):
    return any("\u0900" <= char <= "\u097f" and unicodedata.category(char)[0] in "LM" for char in str(text))


def _timed_word(word):
    start, end = word.get("start_seconds"), word.get("end_seconds")
    if word.get("matched") is False or word.get("timestamp_assigned") is False or start is None or end is None:
        return False
    try:
        return 0 <= float(start) < float(end) < float("inf")
    except (TypeError, ValueError):
        return False


def _word_layout(segment):
    words = segment.get("words", [])
    source = str(segment.get("original_text") or segment.get("text") or "")
    spans, cursor = [], 0
    for word in words:
        token = str(word.get("text", ""))
        index = source.find(token, cursor) if token else -1
        if index < 0:
            source = " ".join(str(w.get("text", "")) for w in words)
            spans, cursor = [], 0
            for w in words:
                token = str(w.get("text", ""))
                spans.append((cursor, cursor + len(token)))
                cursor += len(token) + 1
            break
        spans.append((index, index + len(token)))
        cursor = index + len(token)
    return words, source, spans


def _line_parts(words, source, spans, first, last, field, active=None):
    """Keep the source separators and apply colour only to the selected word."""
    parts = []
    for index in range(first, last):
        begin, end = spans[index]
        previous_end = spans[index - 1][1] if index > first else (0 if first == 0 else begin)
        parts.append(_safe_ass(source[previous_end:begin]))
        value = words[index].get(field)
        if value is None:
            value = words[index].get("display_text", words[index].get("text", ""))
        colour = "&H00FFDC00&" if index == active else "&H00FFFFFF&"
        parts.append(f"{{\\c{colour}}}{_safe_ass(value)}{{\\c&H00FFFFFF&}}")
    if last == len(words) and last:
        parts.append(_safe_ass(source[spans[last - 1][1]:]))
    return "".join(parts)


def _plain_line(words, source, spans, first, last, field):
    parts = []
    if first == 0 and spans:
        parts.append(source[:spans[0][0]])
    for i in range(first, last):
        if i > first:
            parts.append(source[spans[i-1][1]:spans[i][0]])
        parts.append(str(words[i].get(field) or words[i].get("display_text") or words[i].get("text", "")))
    if last == len(words) and spans:
        parts.append(source[spans[-1][1]:])
    return "".join(parts)


def _bilingual_rows(segment, duration, width, height, font_info):
    segment_only = not segment.get("words")
    if segment_only:
        from app.services.lyrics.romanizer import romanize_word
        source = str(segment.get("original_text") or segment.get("text") or "")
        tokens = source.split()
        displayed = str(segment.get("romanized_text") or segment.get("display_text") or "").split()
        segment = {**segment, "words": [{"text": word, **romanize_word(word, segment.get("language"),
                    displayed[i] if len(displayed) == len(tokens) else None)} for i, word in enumerate(tokens)]}
    words, source, spans = _word_layout(segment)
    if not words:
        return []
    path, face = str(font_info["path"]), font_info["index"]
    size = max(24, min(64, int(width * .075)))
    max_width = width * .76
    while True:
        primary = ImageFont.truetype(path, size, index=face)
        secondary = ImageFont.truetype(path, max(12, round(size * .63)), index=face)
        if all(primary.getlength(str(w.get("text", ""))) <= max_width and
               secondary.getlength(str(w.get("romanized_text") or w.get("display_text") or w.get("text", ""))) <= max_width
               for w in words):
            break
        if size <= 16:
            raise RenderError("A lyric word is too wide to fit the video frame.")
        size -= 2
    roman_size = max(12, round(size * .63))
    groups, first = [], 0
    for end in range(1, len(words) + 1):
        fits = (primary.getlength(_plain_line(words, source, spans, first, end, "text")) <= max_width and
                secondary.getlength(_plain_line(words, source, spans, first, end, "romanized_text")) <= max_width)
        if not fits and end - 1 > first:
            groups.append((first, end - 1))
            first = end - 1
    groups.append((first, len(words)))
    rows = []
    for first, last in groups:
        timed = []
        for index in range(first, last):
            word = words[index]
            start, end = word.get("start_seconds"), word.get("end_seconds")
            if not _timed_word(word):
                continue
            start, end = max(0., float(start)), min(duration, float(end))
            if end > start:
                timed.append((index, start, end))
        if segment_only:
            start, end = segment.get("start_seconds"), segment.get("end_seconds")
            if start is None or end is None or min(duration, float(end)) <= max(0., float(start)):
                continue
            boundaries = [max(0., float(start)), min(duration, float(end))]
        else:
            if not timed:
                continue
            boundaries = sorted({t for _, start, end in timed for t in (start, end)})
        for start, end in zip(boundaries, boundaries[1:]):
            if _ass_time(start) == _ass_time(end):
                continue
            active = next((i for i, a, b in reversed(timed) if a <= start < b), None)
            for field, style, y, fontsize in (("text", "Original", int(height*.5 - size*.48), size),
                    ("romanized_text", "Romanized", int(height*.5 + size*.68), roman_size)):
                line = _line_parts(words, source, spans, first, last, field, active)
                tags = f"{{\\an5\\q2\\pos({width//2},{y})\\fs{fontsize}}}"
                rows.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},{style},,0,0,0,,{tags}{line}")
    return rows


def render(audio_path, karaoke, out_path, width, height, fps, font="", background="black"):
    out_path = Path(out_path)
    duration = float(karaoke["duration_seconds"])

    if duration <= 0 or duration > 60:
        raise RenderError("Rendered clip must be longer than zero and no longer than 60 seconds.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path = out_path.with_suffix(".ass")

    original_text = " ".join(str(s.get("original_text") or s.get("text") or "") for s in karaoke.get("segments", []))
    font_info = None
    if _has_devanagari(original_text):
        from app.services.video_generation.devanagari_font import find_devanagari_font
        font_info = find_devanagari_font(original_text)
        fonts_dir = out_path.parent / "subtitle_fonts"
        fonts_dir.mkdir(exist_ok=True)
        target = fonts_dir / ("lyric_font" + font_info["path"].suffix.lower())
        if font_info["path"].resolve() != target.resolve():
            shutil.copyfile(font_info["path"], target)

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
    if font_info:
        family = font_info["family"].replace(",", " ").replace("\n", " ")
        styles = "\n".join(f"Style: {name},{family},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,1,2,1,5,{margin_x},{margin_x},{margin_y},1"
                           for name in ("Original", "Romanized"))
        header = header.replace("[Events]", styles + "\n\n[Events]")

    rows = []
    accent = "&H00FFDC00&"  # ASS stores colours as AABBGGRR; RGB display accent is #00DCFF.
    white = "&H00FFFFFF&"

    for seg in karaoke.get("segments", []):
        if _has_devanagari(seg.get("original_text") or seg.get("text", "")):
            rows.extend(_bilingual_rows(seg, duration, width, height, font_info))
            continue
        words = seg.get("words", [])
        timed_words = [
            word for word in words if _timed_word(word)
        ]

        display_line = str(seg.get("original_text") or seg.get("text") or seg.get("display_text", "")).strip()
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
                if not _timed_word(word):
                    continue
                word_start = max(0.0, min(duration, float(word["start_seconds"])))
                word_end = max(word_start, min(duration, float(word["end_seconds"])))
                if word_end <= word_start:
                    continue
                parts = []
                for index, part in enumerate(display_words):
                    part_text = _safe_ass(part.get("original_text") or part.get("text", ""))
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
    background_path = None
    background_meta = {"provider": "solid_black"}
    if background not in {"black", "solid_black", None}:
        try:
            from app.services.video_generation.background import generate_background
            background_path, _, _, background_meta = generate_background(
                karaoke, width, height, out_path.parent / "background.jpg",
                provider=background, visual_instructions=karaoke.get("visual_instructions"),
            )
        except Exception as exc:
            if not settings.background_fallback:
                raise RenderError(f"Background generation failed: {exc}") from exc
            log.warning("Background generation failed; using black: %s", exc)
            background_meta = {"provider": "solid_black", "requested_provider": background,
                               "fallback_used": True, "fallback_reason": str(exc)[:500]}

    video_input = (["-loop", "1", "-framerate", str(fps), "-i", str(background_path.resolve())]
                   if background_path else ["-f", "lavfi", "-i", black_source])
    threads = str(max(1, settings.ffmpeg_threads))

    cmd = [
        settings.ffmpeg, "-y", "-v", "error", "-filter_threads", threads,
        "-filter_complex_threads", threads, *video_input,
        "-i", str(Path(audio_path).resolve()),
        "-t", f"{duration:.3f}",
        "-vf", f"ass={ass_path.name}:fontsdir=subtitle_fonts:shaping=complex" if font_info else f"ass={ass_path.name}",
        "-af", "asetpts=PTS-STARTPTS",
        "-map", "0:v:0", "-map", "1:a:0",
        "-frames:v", str(int(round(duration * fps))),
        "-c:v", "libx264", "-preset", "ultrafast", "-threads", threads,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", str(out_path.resolve()),
    ]

    try:
        subprocess.run(
            cmd,
            cwd=out_path.parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=900,
        )
    except FileNotFoundError as exc:
        raise RenderError("FFmpeg was not found. Install FFmpeg and add it to PATH.") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()[-1200:]
        raise RenderError(f"FFmpeg rendering failed: {detail}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RenderError("FFmpeg rendering exceeded the 900-second limit.") from exc

    return {
        "path": str(out_path),
        "filename": out_path.name,
        "content_type": "video/mp4",
        "width": width,
        "height": height,
        "duration_seconds": duration,
        "codec": "h264/aac",
        "background_template": background_meta["provider"],
        "background_image": background_path.name if background_path else None,
        "background_generation": background_meta,
        "typography": {
            "font": font_name,
            "base_size": font_size,
            "alignment": "center",
            "word_wrapping": "automatic",
            "active_word_colour": "#00DCFF",
            "upcoming_word_colour": "#FFFFFF",
            "safe_margins": "12_percent",
            "bilingual": bool(font_info),
            "devanagari_font": font_info["family"] if font_info else None,
        },
        "synchronization_offset_ms": karaoke.get("synchronization_offset_ms", 0),
    }
