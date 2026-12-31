import subprocess
import shutil
import re
import textwrap
import unicodedata
from pathlib import Path

from PIL import ImageFont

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


def _lyric_text(text, columns):
    # libass can balance spaces, but treats a hyphenated vocal run as
    # one unbreakable word. Keep its punctuation and single colour event.
    def wrap_token(match):
        token = match.group()
        if len(token) <= columns:
            return token
        return "\n".join(textwrap.wrap(token, width=columns, break_on_hyphens=True))

    return _safe_ass(re.sub(r"\S+", wrap_token, text))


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


def _fill_colour(duration_cs, remaining=1.0):
    # A 40 ms CTC cue has only one or two frames. Limit its excursion
    # from the held colour instead of stretching it over the next word.
    strength = min(1, duration_cs / 20) * remaining
    return f"&H00FF{232-round(12*strength):02X}{156-round(156*strength):02X}&"


def _highlight(start, end):
    """Sweep across the shaped word, including ligatures, on the ASS time grid."""
    cs = round(end * 100) - round(start * 100)
    return rf"{{\2c&H00FFFFFF&\c{_fill_colour(cs)}\kf{cs}}}"


def _completed(word, start, tail_cs):
    # Resume the same 240 ms transition even across several short cues.
    # Never return a sung word to the upcoming colour during a rest.
    finish = round(float(word["end_seconds"]) * 100)
    duration = finish - round(float(word["start_seconds"]) * 100)
    left = max(0, 24 - (round(start * 100) - finish))
    colour = _fill_colour(duration, left / 24)
    settle = rf"\t(0,{10*left},\c&H00FFE89C&)" if left else ""
    # During a long rest leading into a line change, ease toward the
    # incoming line's white without altering the timing of either line.
    exit_tint = rf"\t({10*tail_cs-200},{10*tail_cs},\c&H00FFFADB&)" if tail_cs >= 44 else ""
    return rf"{{\c{colour}{settle}{exit_tint}}}"


def _font_size(width):
    return max(24, min(68, round(width * 0.068)))


def _line_parts(words, source, spans, field, active, start, end, display_end, columns=None):
    """Use the same cue clock on both scripts without splitting shaped glyphs."""
    def escape(text):
        return _lyric_text(text, columns) if columns else _safe_ass(text)

    parts = []
    tail_cs = round((end-start)*100) if active is None and end == display_end else 0
    cursor = 0
    for index, (word, (begin, stop)) in enumerate(zip(words, spans)):
        parts.append(escape(source[cursor:begin]))
        value = escape(str(word.get(field) or word.get("text", "")))
        if index == active:
            # End the sweep before punctuation or the following word.
            value = _highlight(start, end) + value + r"{\kf0\c&H00FFFFFF&}"
        elif _timed_word(word) and float(word["end_seconds"]) <= start:
            value = _completed(word, start, tail_cs) + value + r"{\c&H00FFFFFF&}"
        parts.append(value)
        cursor = stop
    parts.append(escape(source[cursor:]))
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


def _display_segments(karaoke):
    """Give each line exclusive screen time, independent of its word cues."""
    visible = []
    language = karaoke.get("language") or {}
    if isinstance(language, dict):
        language = language.get("detected") or language.get("requested")
    for segment in karaoke.get("segments", []):
        words = [w for w in segment.get("words", []) if _timed_word(w)]
        if words:
            start = min(float(w["start_seconds"]) for w in words)
            end = max(float(w["end_seconds"]) for w in words)
        elif not segment.get("words") and _timed_word(segment):
            start, end = float(segment["start_seconds"]), float(segment["end_seconds"])
        else:
            continue
        if start < karaoke.get("duration_seconds", float("inf")):
            visible.append({"language": language, **segment, "_display_start": start, "_display_end": end})
    visible.sort(key=lambda item: item["_display_start"])
    if visible:
        visible[0]["_display_start"] = 0.
        for current, following in zip(visible, visible[1:]):
            # Preview the upcoming line during long rests without moving a word cue.
            gap = following["_display_start"] - current["_display_end"]
            if gap >= 1.5:
                following["_display_start"] -= .8
            current["_display_end"] = following["_display_start"]
        visible[-1]["_display_end"] = karaoke.get("duration_seconds", visible[-1]["_display_end"])
    return visible


def _handoff(segment, start, end):
    """Ease line changes at 87–100% opacity, without layering extra rows."""
    if "_display_start" not in segment:
        return ""
    offset = round(start * 1000)
    enter = round(segment["_display_start"] * 1000) - offset
    leave = round(segment["_display_end"] * 1000) - offset
    ramp = min(160, (leave - enter) // 2)
    if not ramp:
        return ""
    # ASS fade times are relative to each event, including held intervals.
    return rf"{{\fade(32,0,32,{enter},{enter+ramp},{leave-ramp},{leave})}}"


def _cue_words(words):
    """Clip overlapping visual cues at the next onset, leaving JSON untouched."""
    result = list(words)
    timed = sorted((float(w["start_seconds"]), i) for i, w in enumerate(words) if _timed_word(w))
    for (_, i), (onset, _) in zip(timed, timed[1:]):
        if float(words[i]["end_seconds"]) > onset:
            result[i] = {**words[i], "end_seconds": onset}
    return result


def _intervals(segment, timed):
    if not timed:
        return
    left = segment.get("_display_start", min(a for _, a, _ in timed))
    right = segment.get("_display_end", max(b for _, _, b in timed))
    boundaries = sorted({left, right} | {t for _, a, b in timed for t in (a, b) if left < t < right})
    for start, end in zip(boundaries, boundaries[1:]):
        if _ass_time(start) != _ass_time(end):
            active = next((i for i, a, b in reversed(timed) if a <= start < b), None)
            yield start, end, active


def _bilingual_rows(segment, duration, width, height, font_info):
    from app.services.lyrics.romanizer import romanize_word
    segment_only = not segment.get("words")
    if segment_only:
        source = str(segment.get("original_text") or segment.get("text") or "")
        tokens = source.split()
        displayed = str(segment.get("romanized_text") or segment.get("display_text") or "").split()
        segment = {**segment, "words": [{"text": word, **romanize_word(word, segment.get("language"),
                    displayed[i] if len(displayed) == len(tokens) else None)} for i, word in enumerate(tokens)]}
    words, source, spans = _word_layout(segment)
    if not words:
        return []
    words = [dict(w) for w in _cue_words(words)]
    for word in words:
        shown = word.get("romanized_text") or word.get("display_text")
        if not shown or _has_devanagari(shown):
            shown = romanize_word(word["text"], segment.get("language"))["romanized_text"]
        word["romanized_text"] = shown
    path, face = str(font_info["path"]), font_info["index"]
    size = _font_size(width)
    max_width = width * .76
    face_font = ImageFont.truetype(path, size, index=face)
    # Fit both scripts together once, so highlights never reflow the text.
    widest = max(face_font.getlength(_plain_line(words, source, spans, 0, len(words), field))
                 for field in ("text", "romanized_text"))
    size = min(size, height * .36, size * max_width / max(1, widest))
    timed = [(i, float(w["start_seconds"]), min(duration, float(w["end_seconds"])))
             for i, w in enumerate(words) if _timed_word(w) and float(w["start_seconds"]) < duration]
    if segment_only:
        start, end = segment.get("start_seconds"), segment.get("end_seconds")
        if start is None or end is None or min(duration, float(end)) <= max(0., float(start)):
            return []
        intervals = [(segment.get("_display_start", max(0., float(start))),
                      segment.get("_display_end", min(duration, float(end))), None)]
    else:
        intervals = _intervals(segment, timed)
    rows = []
    for start, end, active in intervals:
        if _ass_time(start) == _ass_time(end):
            continue
        for field, style, anchor in (("text", "Original", 2), ("romanized_text", "Romanized", 8)):
            line = _line_parts(words, source, spans, field, active, start, end,
                               segment.get("_display_end")).replace(r"\N", " ")
            tags = f"{{\\an{anchor}\\q2\\fs{size:.2f}\\pos({width//2},{height//2})}}"
            tags += r"{\c&H00FFFFFF&}" + _handoff(segment, start, end)
            rows.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},{style},,0,0,0,,{tags}{line}")
    return rows


def render(audio_path, karaoke, out_path, width, height, fps, font="", background="black"):
    out_path = Path(out_path)
    duration = float(karaoke["duration_seconds"])

    if duration <= 0:
        raise RenderError("Rendered clip must be longer than zero.")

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
    if font_info:
        font_name = font_info["family"].replace(",", " ")
    font_size = _font_size(width)
    margin_x = int(width * 0.12)
    margin_y = int(height * 0.12)
    # Reserve room for bold glyphs when breaking unusually long tokens.
    columns = int((width - 2 * margin_x) / (font_size * .70))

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
        main = next(line for line in header.splitlines() if line.startswith("Style: Main,"))
        styles = "\n".join(main.replace("Style: Main,", f"Style: {name},", 1)
                           for name in ("Original", "Romanized"))
        header = header.replace("[Events]", styles + "\n\n[Events]")

    rows = []
    white = "&H00FFFFFF&"

    for seg in _display_segments(karaoke):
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
        # All lines inherit the same video-wide style. libass balances
        # whole words within the horizontal margins at the final font size.
        style = f"{{\\an5\\q0\\c{white}}}"
        if timed_words:
            # One visible line at a time. Reuse the same punctuation and
            # whitespace during pauses, so word changes cannot shift wrapping.
            words, source, spans = _word_layout({**seg, "original_text": display_line})
            words = _cue_words(words)
            timed = [(i, float(w["start_seconds"]), min(duration, float(w["end_seconds"])))
                     for i, w in enumerate(words) if _timed_word(w) and float(w["start_seconds"]) < duration]
            for start, end, active in _intervals(seg, timed):
                line = _line_parts(words, source, spans, "text", active, start, end,
                                   seg["_display_end"], columns)
                rows.append(f"Dialogue: {int(active is not None)},{_ass_time(start)},"
                            f"{_ass_time(end)},Main,,0,0,0,,{style}{_handoff(seg, start, end)}{line}")
            continue

        # Legacy segment-only timing remains supported for older result payloads.
        start, end = seg["_display_start"], seg["_display_end"]
        if start is None or end is None or float(end) <= float(start):
            continue
        text = style + _handoff(seg, start, end) + _lyric_text(display_line, columns)
        rows.append(
            f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Main,,0,0,0,,{text}"
        )

    if not rows:
        raise RenderError("No timed lyrics are available to render.")

    ass_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")

    black_source = f"color=c=black:s={width}x{height}:r={fps}"
    # Keep the background argument for compatibility with existing callers.
    video_input = ["-f", "lavfi", "-i", black_source]
    threads = str(max(1, settings.ffmpeg_threads))
    # Use decimal sub-millisecond ticks while sampling libass. Fractional frame
    # time bases can truncate an exact cue onset to the previous millisecond.
    subtitles = f"ass={ass_path.name}"
    if font_info:
        subtitles += ":fontsdir=subtitle_fonts:shaping=complex"

    cmd = [
        settings.ffmpeg, "-y", "-v", "error", "-filter_threads", threads,
        "-filter_complex_threads", threads, *video_input,
        "-i", str(Path(audio_path).resolve()),
        "-t", f"{duration:.3f}",
        "-vf", f"settb=1/10000,{subtitles},settb=1/{fps}",
        "-af", "asetpts=PTS-STARTPTS",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-threads", threads,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        str(out_path.resolve()),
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
        "background_template": "solid_black",
        "background_image": None,
        "background_generation": {"provider": "solid_black"},
        "typography": {
            "font": font_name,
            "base_size": font_size,
            "alignment": "center",
            "word_wrapping": "automatic",
            "active_word_colour": "#00DCFF",
            "completed_word_colour": "#9CE8FF",
            "upcoming_word_colour": "#FFFFFF",
            "safe_margins": "12_percent",
            "bilingual": bool(font_info),
            "devanagari_font": font_info["family"] if font_info else None,
        },
        "synchronization_offset_ms": karaoke.get("synchronization_offset_ms", 0),
    }
