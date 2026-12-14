def normalize_segments(segments, offset, limit):
    normalized=[]
    for seg in segments:
        words=[]
        for word in seg.get("words", []):
            start=max(0.0,float(word["start_seconds"])); end=min(limit,float(word["end_seconds"]))
            if end < start: continue
            words.append({"text": word["text"], "start_seconds": round(start,3), "end_seconds": round(end,3), "original_start_seconds": round(offset+start,3), "original_end_seconds": round(offset+end,3), "confidence": word.get("confidence")})
        start=max(0.0,float(seg["start_seconds"])); end=min(limit,float(seg["end_seconds"]))
        normalized.append({"text": seg["text"], "start_seconds": round(start,3), "end_seconds": round(end,3), "original_start_seconds": round(offset+start,3), "original_end_seconds": round(offset+end,3), "confidence": seg.get("confidence"), "words": words})
    return {"schema_version": "1.0", "timebase": "seconds", "section_offset_seconds": offset, "alignment_status": "word_timestamps" if any(s["words"] for s in normalized) else "segment_timestamps_only", "segments": normalized}


def apply_supplied_lyrics(segments, supplied):
    """Never invent timings for supplied text: retain ASR timings only when normalized words match."""
    import re, unicodedata
    words=re.findall(r"\S+", unicodedata.normalize("NFC", supplied).strip())
    aligned=[w for s in segments for w in s.get("words", [])]
    def norm(s): return re.sub(r"[^\w]", "", unicodedata.normalize("NFC",s)).casefold()
    recognized=[norm(w["text"]) for w in aligned]
    target=[norm(w) for w in words]
    if not target: return segments, {"status":"empty_supplied_lyrics", "matched_ratio":0.0, "supplied_text":supplied}
    # Conservative monotonic exact token matching; preserve recognition timings, mark mismatches clearly.
    ratio=sum(1 for a,b in zip(recognized,target) if a==b)/max(len(target),len(recognized),1)
    return segments, {"status":"validated_match" if ratio >= 0.8 else "lyrics_mismatch", "matched_ratio":round(ratio,3), "supplied_text_preserved":True, "supplied_text":supplied, "timings_source":"audio_transcription"}
