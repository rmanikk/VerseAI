def select_section(windows, duration, target, candidates=5, excluded_centers=None):
    """Rank duration-sized windows by normalized energy and stability; score is a heuristic."""
    length = min(float(target), float(duration))
    if length <= 0: raise ValueError("No usable audio duration")
    step = max(1.0, min(5.0, length / 6))
    starts = [0.0] if duration <= length else [i * step for i in range(int((duration-length)/step)+1)]
    scored=[]
    for start in starts:
        selected=[w for w in windows if w["start_seconds"] < start+length and w["end_seconds"] > start]
        if not selected: continue
        energies=[w["rms"] for w in selected]
        mean=sum(energies)/len(energies); peak=max(energies)
        # Audio-only features cannot reliably detect vocals, key, or musical form; expose limitations.
        score=min(1.0, 0.75*mean + 0.25*peak)
        scored.append({"start_seconds": round(start,3), "end_seconds": round(min(duration,start+length),3), "duration_seconds": round(min(length,duration-start),3), "score": round(score,4), "metadata": {"mean_rms": round(mean,5), "peak_rms": round(peak,5), "method": "energy_window_heuristic", "vocal_presence_assessed": False, "musical_structure_assessed": False}})
    scored.sort(key=lambda x: (x["score"], x["start_seconds"]), reverse=True)
    excluded_centers=excluded_centers or []
    if excluded_centers:
        separation=max(5.0,length*0.5)
        scored=[item for item in scored if all(abs((item["start_seconds"]+item["end_seconds"])/2-center)>=separation for center in excluded_centers)]
    if not scored: raise ValueError("Could not generate candidate sections")
    return scored[:candidates]
