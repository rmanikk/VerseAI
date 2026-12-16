def select_section(segments, windows, duration, max_duration, candidates=5, excluded_centers=None):
    """Select natural lyric passages using vocal continuity and audio energy."""
    import math

    duration = float(duration)
    max_duration = min(float(max_duration), duration)
    if duration <= 0 or max_duration <= 0:
        raise ValueError("No usable audio duration")

    valid = []
    for seg in segments:
        start = max(0.0, float(seg["start_seconds"]))
        end = min(duration, float(seg["end_seconds"]))
        if end > start:
            valid.append({"start": start, "end": end})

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

    def energy_for(start, end):
        selected = [
            w for w in windows
            if float(w["start_seconds"]) < end and float(w["end_seconds"]) > start
        ]
        if not selected:
            return 0.0
        values = [max(0.0, float(w["rms"])) / max_rms for w in selected]
        return min(1.0, sum(values) / len(values))

    scored = []
    for group in groups:
        # Candidate boundaries are transcript phrase boundaries, not arbitrary time cuts.
        for left in range(len(group)):
            for right in range(left, len(group)):
                start = group[left]["start"]
                end = group[right]["end"]
                length = end - start

                if length > max_duration + 0.001:
                    break
                if length < min(12.0, max_duration) and not (
                    len(group) == 1 and length >= 3.0
                ):
                    continue

                overlapping = [
                    seg for seg in valid
                    if seg["start"] < end and seg["end"] > start
                ]
                vocal_time = sum(
                    max(0.0, min(end, seg["end"]) - max(start, seg["start"]))
                    for seg in overlapping
                )
                coverage = min(1.0, vocal_time / max(length, 0.001))
                energy = energy_for(start, end)
                phrase_count = len(overlapping)
                length_score = min(1.0, length / 40.0)

                score = (
                    0.48 * coverage
                    + 0.27 * energy
                    + 0.15 * length_score
                    + 0.10 * min(1.0, phrase_count / 8.0)
                )

                scored.append({
                    "start_seconds": round(start, 3),
                    "end_seconds": round(end, 3),
                    "duration_seconds": round(length, 3),
                    "score": round(score, 4),
                    "metadata": {
                        "method": "lyric_passage_energy_selection",
                        "vocal_coverage": round(coverage, 3),
                        "normalized_energy": round(energy, 3),
                        "lyric_segments": phrase_count,
                        "natural_phrase_boundaries": True,
                    },
                })

    if not scored:
        # Short tracks or sparse lyrics: use the longest available natural passage.
        longest = max(valid, key=lambda item: item["end"] - item["start"])
        start, end = longest["start"], longest["end"]
        scored.append({
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "duration_seconds": round(end - start, 3),
            "score": 0.0,
            "metadata": {
                "method": "short_or_sparse_lyric_fallback",
                "natural_phrase_boundaries": True,
            },
        })

    scored.sort(key=lambda item: (item["score"], item["duration_seconds"]), reverse=True)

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

    return distinct
