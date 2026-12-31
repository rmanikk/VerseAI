from collections import Counter

MIN_DURATION = 15.0


def expand_window(start, end, duration, phrases=()):
    """Center the missing context, shifting at track edges and completing cut phrases."""
    minimum = min(duration, MIN_DURATION)
    if end - start < minimum:
        start = max(0., min(duration - minimum, (start + end - minimum) / 2))
        end = min(duration, start + minimum)
    for a, b in phrases:
        if a < start < b:
            start = a
        if a < end < b:
            end = b
    return max(0., start), min(duration, end)


def _score_window(lo, hi, start, end, duration, valid, repeats, windows, max_rms):
    """Score the final audio interval, including rests introduced by expansion."""
    length = hi - lo
    spans = [s for s in valid if s["start"] < hi and s["end"] > lo]
    covered = overlap = 0.
    cursor = lo
    for span in spans:
        overlap += max(0., min(cursor, span["end"]) - span["start"])
        covered += max(0., span["end"] - max(cursor, span["start"]))
        cursor = max(cursor, span["end"])
    coverage = covered / length
    words = [w for s in spans for w in s["words"]]
    # A single ASR line can span a long instrumental break.
    if words:
        cursor = lo
        sung = 0.
        for word in sorted(words, key=lambda w: w["start_seconds"]):
            sung += max(0., word["end_seconds"] - max(cursor, word["start_seconds"]))
            cursor = max(cursor, word["end_seconds"])
        coverage = .5 * coverage + .5 * sung / length
    total = sum(s["total"] for s in spans)
    confidence = sum(
        (.5 if w.get("uncertain") else 1.) *
        float(w.get("confidence") if w.get("confidence") is not None
              else w.get("alignment_confidence") if w.get("alignment_confidence") is not None else .6)
        for w in words
    ) / max(1, total)
    density = min(1., len(words) / max(6., length * .8))
    quality = .55 * confidence + .45 * density
    levels = [max(0., w["rms"]) / max_rms for w in windows
              if w["start_seconds"] < hi and w["end_seconds"] > lo]
    energy = sum(levels) / max(1, len(levels))
    stable = min(1., energy * 4) * (1 - (max(levels) - min(levels))) if levels else 0.
    continuity = max(0., coverage - overlap / length)
    recurring = any(repeats[s["tokens"]] > 1 for s in spans)
    phrase_score = min(1., len(spans) / 3) * min(1., coverage * 2)
    # Saturate duration credit and modestly prefer compact highlights.
    compact = min(1., 30 / length)
    score = (.24 * coverage + .32 * quality + .14 * continuity
             + .08 * phrase_score + .10 * energy + .05 * stable + .04 * compact
             + .03 * recurring)
    metadata = dict(method="lyric_passage_energy_selection",
                    vocal_coverage=round(coverage, 3), lyric_quality=round(quality, 3),
                    continuity=round(continuity, 3), normalized_energy=round(energy, 3),
                    energy_consistency=round(stable, 3), lyric_segments=len(spans),
                    timed_words=len(words), recurring_phrase=recurring, natural_phrase_boundaries=True,
                    leading_padding_seconds=round(start - lo, 6),
                    trailing_padding_seconds=round(hi - end, 6))
    if duration < MIN_DURATION:
        metadata["limitation"] = "source_shorter_than_minimum"
    elif coverage < .5:
        metadata["limitation"] = "sparse_vocal_evidence"
    return dict(start_seconds=lo, end_seconds=hi, duration_seconds=round(length, 6),
                score=round(score, 4), metadata=metadata)


def select_section(segments, windows, duration, max_duration, candidates=5, excluded_centers=None):
    """Select natural lyric passages using vocal continuity and audio energy."""
    duration = float(duration)
    max_duration = min(max(MIN_DURATION, float(max_duration)), duration)
    if duration <= 0 or max_duration <= 0:
        raise ValueError("No usable audio duration")

    valid, lines = [], []
    for seg in segments:
        start = max(0.0, float(seg["start_seconds"]))
        end = min(duration, float(seg["end_seconds"]))
        if end > start:
            words = [w for w in seg.get("words", [])
                     if w.get("matched") is not False and w.get("timestamp_assigned") is not False
                     and w.get("start_seconds") is not None and w.get("end_seconds") is not None
                     and 0 <= w["start_seconds"] < w["end_seconds"] <= duration]
            for word in words:
                start = min(start, word["start_seconds"])
                end = max(end, word["end_seconds"])
            tokens = tuple(str(w.get("text", "")).casefold().strip() for w in words)
            valid.append(dict(start=start, end=end, words=words, tokens=tokens,
                              total=len(seg.get("words") or [])))
            lines.append((start, end, bool(words) and "matched" not in words[0]))

    valid.sort(key=lambda item: item["start"])
    if not valid:
        raise ValueError("No timed lyrics are available for section selection")

    # Split the transcript into continuous vocal passages.
    groups = []
    for seg in valid:
        if not groups or seg["start"] - groups[-1][-1]["end"] > 3.0:
            groups.append([seg])
        else:
            groups[-1].append(seg)

    rms_values = [max(0.0, float(w["rms"])) for w in windows]
    max_rms = max(rms_values, default=0.0) or 1.0

    # Keep overlapping lines and ASR fragments across window seams indivisible.
    phrases = []
    for start, end, asr in sorted(lines):
        seam = round(start / 30) * 30
        if phrases and (start < phrases[-1][1] or (
                asr and seam and abs(start - seam) <= .4 and abs(phrases[-1][1] - seam) <= .4)):
            phrases[-1][1] = max(phrases[-1][1], end)
        else:
            phrases.append([start, end])

    repeats = Counter(s["tokens"] for s in valid if len(set(s["tokens"])) >= 3)
    scored = []
    seen = set()
    for group in groups:
        for left, first in enumerate(group):
            for last in group[left:]:
                start, end = first["start"], last["end"]
                if end - start > max_duration and first is not last:
                    break
                # Evaluate short phrases too, with the actual surrounding audio.
                for x, y in phrases:
                    if x < end and y > start:
                        start, end = min(x, start), max(y, end)
                a, b = expand_window(start, end, duration, phrases)
                before, after = 0., duration
                for x, y in phrases:
                    if y <= a:
                        before = y
                    elif x >= b:
                        after = x
                        break
                    else:
                        start, end = min(x, start), max(y, end)
                lo = max(before, min(a, round(start - .35, 6)))
                hi = min(after, max(b, round(end + .45, 6)))
                if (lo, hi) in seen:
                    continue
                seen.add((lo, hi))
                scored.append(_score_window(lo, hi, start, end, duration, valid, repeats, windows, max_rms))

    scored.sort(key=lambda item: (-item["score"], item["duration_seconds"], item["start_seconds"]))
    excluded_centers = excluded_centers or []
    if excluded_centers:
        separation = max(5.0, min(max_duration * 0.35, 20.0))
        filtered = [
            item for item in scored
            if all(
                abs((item["start_seconds"] + item["end_seconds"]) / 2 - center) >= separation
                for center in excluded_centers
            )
        ]
        if not filtered:
            raise ValueError("Could not generate a sufficiently distinct alternative section")
        scored = filtered

    # Remove near-identical overlapping candidates.
    distinct = []
    for item in scored:
        center = (item["start_seconds"] + item["end_seconds"]) / 2
        if all(
            abs(center - (other["start_seconds"] + other["end_seconds"]) / 2) >= 5.0
            for other in distinct
        ):
            distinct.append(item)
        if len(distinct) >= candidates:
            break

    if distinct:
        distinct[0]["metadata"].update(
            candidate_count=len(scored), reason="highest_balanced_score_then_shorter_then_earlier",
            evaluated=[{k: item[k] for k in ("start_seconds", "duration_seconds", "score")}
                       | {k: item["metadata"][k] for k in
                          ("lyric_quality", "vocal_coverage", "normalized_energy",
                           "leading_padding_seconds", "trailing_padding_seconds")}
                       for item in scored])
    return distinct
