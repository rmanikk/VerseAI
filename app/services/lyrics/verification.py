"""Compare independent observations without changing the supplied lyric text."""

import unicodedata
from collections import Counter
from difflib import SequenceMatcher


def _key(word):
    value = unicodedata.normalize("NFC", str(word)).casefold()
    return "".join(c for c in value if c.isalnum() or unicodedata.category(c).startswith("M"))


def _tokens(segments):
    return [word for segment in segments for word in segment.get("words", [])
            if _key(word.get("text", ""))]


def verify_reference(aligned, recognized=None, warning=None):
    """CTC coverage and optional independent ASR agreement are heuristic evidence."""
    words = _tokens(aligned)
    timed = sum(bool(w.get("timestamp_assigned", w.get("matched", False))) for w in words)
    uncertain = len(words) - timed
    reference = [_key(w["text"]) for w in words]
    repeated = sum(n - 1 for n in Counter(reference).values() if n > 1)
    intervals = [(w.get("start_seconds"), w.get("end_seconds")) for w in words
                 if w.get("start_seconds") is not None and w.get("end_seconds") is not None]
    discontinuities = sum(a < previous_a or a - previous_b > 8
                          for (previous_a, previous_b), (a, _b) in zip(intervals, intervals[1:]))
    warnings = ["CTC posterior thresholds are uncalibrated for singing; review against the recording."]
    if warning:
        warnings.append(warning)
    if uncertain:
        warnings.append("Some reference words have no accepted timing.")
    if discontinuities:
        warnings.append("Long gaps or non-monotonic word timing need review.")
    result = {
        "status": "failed" if words and not timed else "unverified",
        "matched_word_count": timed,
        "uncertain_word_count": uncertain,
        "missing_word_count": uncertain,
        "suspicious_word_count": 0,
        "repeated_word_count": repeated,
        "timing_discontinuity_count": discontinuities,
        "review_required": True,
        "coverage": round(timed / max(1, len(words)), 4),
        "alignment_method": "ctc_forced_alignment",
        "confidence_basis": "uncalibrated_ctc_scores",
        "warnings": warnings,
    }
    if recognized is None:
        return result
    heard = [_key(w["text"]) for w in _tokens(recognized)]
    matcher = SequenceMatcher(None, reference, heard, autojunk=False)
    equal = missing = substitutions = 0
    differences = []
    for tag, a, b, c, d in matcher.get_opcodes():
        if tag == "equal":
            equal += b - a
        else:
            if tag == "replace":
                substitutions += b - a
            elif tag == "delete":
                missing += b - a
            differences.append({"type": tag, "reference_range": [a, b], "recognized_range": [c, d]})
    agreement = equal / max(1, len(reference))
    result.update({
        "status": ("verified" if timed == len(words) and agreement >= .9 and words and not discontinuities
                   else "partially_verified" if equal and timed else "unverified"),
        "suspicious_word_count": substitutions,
        "missing_word_count": missing,
        "asr_agreement": round(agreement, 4),
        "differences": differences,
        "review_required": bool(differences or uncertain or discontinuities or agreement < .9),
        "confidence_basis": "ctc_coverage_and_independent_asr_agreement_heuristic",
    })
    if differences:
        warnings.append("Independent transcription differs from the supplied words; review the differences.")
    return result
