"""Check the existing preview against its source text, times and audio bounds."""
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scripts.phase_d import OUT, source
from app.services.synchronization.ctc_aligner import _iter_audio_chunks


def seconds(t):
    h,m,s = t.split(":")
    return round(3600*int(h)+60*int(m)+float(s),3)


def validate():
    audio, lyrics, old = source()
    chunks = _iter_audio_chunks(audio)
    try:
        duration = next(chunks)[3]
    finally:
        chunks.close()
    vtt = Path("temp/music-english.vtt").read_text(encoding="utf8")
    cues = re.findall(r"^([\d:.]+) --> ([\d:.]+)\n(.+)$", vtt, re.M)
    assert [s["text"] for s in old["segments"]] == lyrics.splitlines()
    lines = [s for s in old["segments"] if s["words"]]
    missing, partial, gaps, entries = [], [], [], []
    repeats, groups = Counter(), defaultdict(list)
    prev = 0
    for i,line in enumerate(lines,1):
        words = line["words"]
        timed = [w for w in words if w["timestamp_assigned"]]
        if len(timed) != len(words):
            partial.append([i,len(timed),len(words)])
        assert line["start_seconds"] == (timed[0]["start_seconds"] if timed else None)
        assert line["end_seconds"] == (timed[-1]["end_seconds"] if timed else None)
        groups[tuple(w["normalized"] for w in words)].append(i)
        last = 0
        for j,w in enumerate(words,1):
            a,b = w["source_span"]
            assert a >= last and line["text"][a:b] == w["text"]
            last = b
            repeats[w["normalized"]] += 1
            start,end = w["start_seconds"], w["end_seconds"]
            if not w["timestamp_assigned"]:
                assert start is None and end is None
                missing.append([i,j,w["text"],w["warnings"]])
                continue
            t,u,render = cues[len(entries)]
            assert (seconds(t), seconds(u)) == (start,end)
            expected = html.escape(line["text"][:a]) + "<c.yellow>" + html.escape(w["text"]) + "</c>" + html.escape(line["text"][b:])
            assert render == expected and prev <= start < end <= duration
            if entries and start-prev > 3:
                gaps.append([prev,start])
            prev = end
            entries.append([i,j,w["text"],start,end,round(w["confidence"],3),round(w["blank_margin"],3)])
    assert len(entries) == len(cues) == vtt.count("-->")
    ms = [round(1000*(e[4]-e[3])) for e in entries]
    report = dict(duration=duration, cues=len(cues), lines=len(lines), partial=partial,
                  missing=missing, short=sum(x<=60 for x in ms), long=sum(x>=1500 for x in ms),
                  weakest=sorted(entries,key=lambda r:r[-1])[:6], gaps=gaps,
                  duration_ms=np.percentile(ms,[0,25,50,75,100]).tolist(),
                  repeated_types=sum(v>1 for v in repeats.values()),
                  repeated_lines=[v for v in groups.values() if len(v)>1])
    OUT.mkdir(exist_ok=True)
    (OUT/"preview-audit.json").write_text(json.dumps(report,indent=2))
    print(report)
    print(entries[:4],entries[125:129],entries[-4:])


if __name__ == "__main__":
    validate()
