"""Timestamp normalization and conservative reference-lyrics alignment."""

import re
import unicodedata

from app.core.config import settings


def _clip_time(value, limit):
    return max(0.0, min(float(limit), float(value)))


def normalize_segments(segments, offset, limit, calibration_ms=None):
    """Normalize clip-relative ASR times and add the source offset exactly once."""
    calibration = settings.synchronization_offset_ms if calibration_ms is None else float(calibration_ms)
    delta = calibration / 1000.0
    normalized = []
    for seg in segments:
        words = []
        previous_start = -1.0
        for word in seg.get("words", []):
            raw_start = float(word["start_seconds"]) + delta
            raw_end = float(word["end_seconds"]) + delta
            start, end = _clip_time(raw_start, limit), _clip_time(raw_end, limit)
            if end <= start:
                continue
            confidence = word.get("confidence")
            non_monotonic = start < previous_start
            previous_start = start
            words.append({
                "text": str(word.get("text", "")),
                "original_text": str(word.get("original_text", word.get("text", ""))),
                "display_text": str(word.get("display_text", word.get("text", ""))),
                "romanized_text": str(word.get("romanized_text", word.get("display_text", word.get("text", "")))),
                "romanization_uncertain": bool(word.get("romanization_uncertain", False)),
                "start_seconds": round(start, 3),
                "end_seconds": round(end, 3),
                "original_start_seconds": round(float(offset) + start, 3),
                "original_end_seconds": round(float(offset) + end, 3),
                "confidence": confidence,
                "uncertain": bool(word.get("uncertain", confidence is not None and confidence < settings.uncertain_word_threshold)),
                "matched": True,
                "timing_warning": "non_monotonic" if non_monotonic else None,
            })

        seg_start = _clip_time(float(seg["start_seconds"]) + delta, limit)
        seg_end = _clip_time(float(seg["end_seconds"]) + delta, limit)
        if words:
            seg_start = min(w["start_seconds"] for w in words)
            seg_end = max(w["end_seconds"] for w in words)
        if seg_end < seg_start:
            continue
        confidence_values = [w["confidence"] for w in words if w["confidence"] is not None]
        normalized.append({
            "text": str(seg.get("text", "")),
            "original_text": str(seg.get("original_text", seg.get("text", ""))),
            "display_text": str(seg.get("display_text", seg.get("text", ""))),
            "romanized_text": str(seg.get("display_text", seg.get("text", ""))),
            "start_seconds": round(seg_start, 3),
            "end_seconds": round(seg_end, 3),
            "original_start_seconds": round(float(offset) + seg_start, 3),
            "original_end_seconds": round(float(offset) + seg_end, 3),
            "confidence": seg.get("confidence"),
            "alignment_confidence": round(sum(confidence_values) / len(confidence_values), 4) if confidence_values else None,
            "words": words,
        })

    return {
        "schema_version": "1.0",
        "timebase": "seconds",
        "section_offset_seconds": float(offset),
        "synchronization_offset_ms": calibration,
        "alignment_status": "word_timestamps" if any(s["words"] for s in normalized) else "segment_timestamps_only",
        "segments": normalized,
    }


def _token_key(text):
    value = unicodedata.normalize("NFC", str(text)).casefold()
    return "".join(ch for ch in value if not unicodedata.category(ch).startswith("P"))


def _tokenize(text):
    return re.findall(r"\S+", str(text).strip())


def _one_character_apart(left, right):
    """Return True only when two non-empty tokens differ by one edit."""
    if not left or not right or abs(len(left) - len(right)) > 1:
        return False
    if left == right:
        return False

    i = j = differences = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            i += 1
            j += 1
            continue
        differences += 1
        if differences > 1:
            return False
        if len(left) > len(right):
            i += 1
        elif len(right) > len(left):
            j += 1
        else:
            i += 1
            j += 1

    differences += (len(left) - i) + (len(right) - j)
    return differences == 1


def _is_conservative_near_match(target, heard, recognized_word):
    """Allow only a one-edit difference on longer, high-confidence ASR words."""
    confidence = recognized_word.get("confidence")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return False

    return (
        len(target) >= 5
        and len(heard) >= 5
        and confidence >= 0.75
        and _one_character_apart(target, heard)
    )


def _monotonic_matches(reference, recognized, language):
    """Align exact tokens and a narrowly limited set of high-confidence near matches."""
    from app.services.lyrics.romanizer import romanize_text

    target = [_token_key(romanize_text(word, language)) for word in reference]
    # Compare recognized Hindi/Nepali words in the same Roman form
    # used for the supplied source words.
    heard = [
        _token_key(romanize_text(word.get("display_text", word.get("text", "")), language))
        for word in recognized
    ]
    n, m = len(target), len(heard)
    if n > 3000 or m > 3000 or n * m > 2_000_000:
        raise ValueError("Lyrics are too long for safe local alignment; split them into shorter lines.")

    costs = [[2] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            if target[i] and target[i] == heard[j]:
                costs[i][j] = 0
            elif _is_conservative_near_match(target[i], heard[j], recognized[j]):
                costs[i][j] = 1

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + costs[i - 1][j - 1],
            )

    mapping = {}
    i, j = n, m
    while i or j:
        if (
            i and j and costs[i - 1][j - 1] < 2
            and dp[i][j] == dp[i - 1][j - 1] + costs[i - 1][j - 1]
        ):
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        elif j and dp[i][j] == dp[i][j - 1] + 1:
            j -= 1
        else:
            i -= 1
            j -= 1

    return mapping


def align_reference_lyrics(recognized_segments, reference_text, language, display_text=None):
    """Map supplied lyric tokens to recognized word times, leaving misses untimed."""
    from app.services.lyrics.romanizer import romanize_text, romanize_word

    original_lines = str(reference_text).splitlines() or [str(reference_text)]
    original_lines = [line for line in original_lines if line.strip()]
    if not original_lines:
        return recognized_segments, {"status": "empty_reference", "matched_ratio": 0.0}
    if display_text:
        display_lines = [line for line in str(display_text).splitlines() if line.strip()]
        if len(display_lines) != len(original_lines):
            display_lines = [romanize_text(line, language) for line in original_lines]
    else:
        display_lines = [romanize_text(line, language) for line in original_lines]

    reference_words = [word for line in original_lines for word in _tokenize(line)]
    display_words = [word for line in display_lines for word in _tokenize(line)]
    if len(display_words) != len(reference_words):
        display_words = [romanize_text(word, language) for word in reference_words]
    recognized_words = [word for seg in recognized_segments for word in seg.get("words", [])]
    mapping = _monotonic_matches(reference_words, recognized_words, language)
    from app.services.lyrics.romanizer import romanize_text
    target_keys = [_token_key(romanize_text(word, language)) for word in reference_words]
    approximate_indices = {
        ref_index
        for ref_index, recognized_index in mapping.items()
        if target_keys[ref_index]
        != _token_key(romanize_text(
            recognized_words[recognized_index].get("display_text", recognized_words[recognized_index].get("text", "")),
            language,
        ))
    }
    matched = len(mapping)
    approximate_matches = len(approximate_indices)
    ratio = matched / max(1, len(reference_words))

    output = []
    global_index = 0
    for line, display_line in zip(original_lines, display_lines):
        tokens = _tokenize(line)
        shown_tokens = _tokenize(display_line)
        line_words = []
        for token, shown in zip(tokens, shown_tokens):
            recognized_index = mapping.get(global_index)
            if recognized_index is None:
                line_words.append({
                    "text": token, "original_text": None, "display_text": shown,
                    "start_seconds": None, "end_seconds": None,
                    "original_start_seconds": None, "original_end_seconds": None,
                    "confidence": None, "alignment_confidence": 0.0,
                    "uncertain": True, "matched": False, "approximate_match": False,
                })
            else:
                source = recognized_words[recognized_index]
                line_words.append({
                    "text": token,
                    "original_text": source.get("original_text", source.get("text")),
                    "display_text": shown,
                    "start_seconds": source.get("start_seconds"),
                    "end_seconds": source.get("end_seconds"),
                    "original_start_seconds": (
                        source.get("original_start_seconds")
                        if source.get("original_start_seconds") is not None
                        else source.get("start_seconds")
                    ),
                    "original_end_seconds": (
                        source.get("original_end_seconds")
                        if source.get("original_end_seconds") is not None
                        else source.get("end_seconds")
                    ),
                    "confidence": source.get("confidence"),
                    "alignment_confidence": source.get("confidence"),
                    "uncertain": source.get("uncertain", False) or global_index in approximate_indices,
                    "matched": True,
                    "approximate_match": global_index in approximate_indices,
                })
            line_words[-1].update(romanize_word(token, language, shown))
            global_index += 1
        timed = [w for w in line_words if w["matched"] and w["start_seconds"] is not None]
        start = min((w["start_seconds"] for w in timed), default=None)
        end = max((w["end_seconds"] for w in timed), default=None)
        output.append({
            "text": line,
            "original_text": line,
            "display_text": display_line,
            "romanized_text": display_line,
            "start_seconds": start,
            "end_seconds": end,
            "original_start_seconds": min((w["original_start_seconds"] for w in timed), default=None),
            "original_end_seconds": max((w["original_end_seconds"] for w in timed), default=None),
            "confidence": None,
            "alignment_confidence": round(len(timed) / max(1, len(line_words)) * sum((w.get("confidence") or 0.0) for w in timed) / max(1, len(timed)), 4) if timed else 0.0,
            "words": line_words,
        })

    confidence_values = [w.get("confidence") for w in recognized_words if w.get("confidence") is not None]
    return output, {
        "status": "aligned" if ratio == 1.0 else "partial_alignment" if ratio > 0 else "unmatched",
        "matched_ratio": round(ratio, 4),
        "alignment_confidence": round(ratio * (sum(confidence_values) / len(confidence_values) if confidence_values else 0.0), 4),
        "matched_words": matched,
        "reference_words": len(reference_words),
        "unmatched_reference_words": [word for index, word in enumerate(reference_words) if index not in mapping],
        "approximate_matches": approximate_matches,
        "timings_source": "exact_and_conservative_near_matches_to_asr_word_timestamps",
    }


def apply_supplied_lyrics(segments, supplied):
    """Backward-compatible validation helper; no input timestamps are fabricated."""
    _, result = align_reference_lyrics(segments, supplied, "und")
    if result["status"] == "unmatched":
        result["status"] = "lyrics_mismatch"
    return segments, result
