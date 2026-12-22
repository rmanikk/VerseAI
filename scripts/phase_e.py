"""Experimental English singing offsets. Uses the local mix and Phase D cache only."""
import copy
import csv
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.phase_d_replay import folder_for, music, router, source
from app.services.memory_monitor import memory_snapshot

FPS = 50
HOP = 320
PITCH = 100 * 2**(np.arange(135)/48)
HARM = np.arange(1, 11)
BINS = np.rint(PITCH[:,None]*HARM*4096/16000).astype(int)
OUT = Path("temp/phase-e")


def acoustics(audio):
    """80 ms Hann windows centered on each 20 ms CTC cell, processed in batches."""
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp)/"stereo.raw"
        subprocess.run([router.ctc.settings.ffmpeg, "-v", "error", "-i", str(audio),
                        "-vn", "-ac", "2", "-ar", "16000", "-f", "f32le", str(path)],
                       check=True, timeout=120)
        n = path.stat().st_size//8
        rows = []
        win = np.hanning(1280).astype("f")
        with path.open("rb") as f:
            for start in range(0, n//HOP, 128):
                count = min(128,n//HOP-start)
                left = start*HOP-480
                f.seek(max(left,0)*8)
                length = count*HOP+960
                raw = np.fromfile(f, "<f4", 2*min(n-max(left,0), length+min(left,0))).reshape(-1,2)
                raw = np.pad(raw, ((max(0,-left),max(0,left+length-n)),(0,0)))
                frames = np.lib.stride_tricks.sliding_window_view(raw,1280,axis=0)[::HOP]
                l,r = np.fft.rfft(frames*win,4096).transpose(1,0,2)
                mid,side = abs(l+r),abs(l-r)
                centered = np.maximum(mid - 1.7*side,0)
                # Compress amplitude so a single loud fundamental cannot dominate.
                peaks = np.maximum.reduce([centered[:,BINS+d] for d in (-1,0,1)])
                strength = np.sqrt(peaks)
                score = strength.sum(2)-strength.max(2)
                best = score.argmax(1)
                k = np.arange(count)
                level = 40*np.log10(score[k,best]+1e-6)
                ratio = 20*np.log10((score[k,best]+1e-6)/(np.median(score,axis=1)+1e-6))
                focus = 10*np.log10((np.square(centered[:,40:1200]).sum(1)+1e-9)/
                                    (np.square(mid[:,40:1200]).sum(1)+1e-9))
                # A soft vowel can lose most overtones while its fundamental persists.
                main = centered[:,30:180].argmax(1)+30
                tone = 48*np.log2(main*16000/4096/100)
                power = np.square(centered)
                concentration = power[k[:,None],main[:,None]+np.arange(-3,4)].sum(1)/(
                    power[:,30:1200].sum(1)+1e-9)
                loud = 20*np.log10(centered[k,main]+1e-6)
                rows.append(np.stack([best,level,ratio,focus,tone,concentration,loud],1))
    return np.vstack(rows)


def evidence():
    folder, cfg, _, _ = folder_for("full4")
    vocab = json.loads(music.verified("vocab.json").read_text(encoding="utf8"))
    if cfg["core"] != 10 or cfg["overlap"] != 2:
        raise ValueError("Expected Phase D full4 layout")
    mask = np.ones(len(vocab), bool)
    mask[[0,vocab["|"]]] = False
    out = []
    for path in sorted(folder.glob("*.npy")):
        if path.name != f"{len(out):03}.npy":
            raise ValueError("Missing cached window")
        y = np.load(path, allow_pickle=False)
        if (y.ndim!=2 or y.shape[1]!=len(vocab) or len(y)>500 or not np.isfinite(y).all()
                or (out and len(out[-1])!=500)):
            raise ValueError("Invalid cached window")
        out.append(np.exp(y[:,mask].max(1)))
    return np.concatenate(out)


def activity(rows):
    pitch, level, ratio, focus, tone, concentration, loud = rows.T
    harmonic = ((level > np.percentile(level,95)-16) & (ratio >= 9) & (focus > -8))
    single = ((concentration >= .48) & (loud > np.percentile(loud,95)-17) & (focus > -7))
    return np.where(harmonic,pitch,np.where(single,tone,np.nan))


def tail(start, end, limit, track, letters):
    """Follow only a contour attached to the accepted word. Never restart after a break."""
    seed = track[max(start,end-2):end]
    seed = seed[np.isfinite(seed)]
    if not len(seed):
        return end, "no_anchor"
    prev = seed[-1]
    last = end
    connected = 0
    reason = "next_boundary"
    for i in range(end,min(limit,len(track),len(letters))):
        if letters[i] >= .5:
            reason = "competing_token"
            break
        if np.isfinite(track[i]) and abs(track[i]-prev)<=10:
            prev = track[i]
            last = i+1
            connected += 1
        elif connected < 2 or i-last >= 2:
            reason = "contour_break"
            break
    # Do not promote isolated peaks or extrapolate through the final weak frames.
    if last-end < 3 or np.isfinite(track[end:last]).mean() < .75:
        return end, "weak_continuation"
    return last, reason


def refine(original, track, letters):
    result = copy.deepcopy(original)
    words = [w for line in result["segments"] for w in line["words"]]
    previous = 0.
    for i,w in enumerate(words):
        a,b = w["start_seconds"],w["end_seconds"]
        w.update(ctc_start_seconds=a,ctc_end_seconds=b,refinement="rejected")
        if not w["timestamp_assigned"]:
            if a is not None or b is not None:
                raise ValueError("Rejected word has timing")
            continue
        if not previous <= a < b <= len(track)/FPS:
            raise ValueError("Invalid input or overlap")
        start,end = round(a*FPS),round(b*FPS)
        limit = min(len(track),end+4*FPS)
        if i+1 < len(words):
            nxt = words[i+1]["start_seconds"]
            if nxt is None:
                w["refinement"] = "rejected_neighbor"
                previous = b
                continue
            limit = min(limit,round(nxt*FPS)-4)
        stop,reason = tail(start,end,limit,track,letters)
        w["refinement"] = reason
        w["end_seconds"] = stop/FPS
        previous = w["end_seconds"]
    for line in result["segments"]:
        line["ctc_start_seconds"] = line["start_seconds"]
        line["ctc_end_seconds"] = line["end_seconds"]
        timed = [w for w in line["words"] if w["timestamp_assigned"]]
        if timed:
            line["end_seconds"] = timed[-1]["end_seconds"]
    return result


# Listening audit only. The detector has no access to these ranges.
GAPS = [(0,19), (214.1,232), (276,284)]


def compare(old, new):
    assert old["original_lyrics"] == new["original_lyrics"]
    rows = []
    line_changes = 0
    line_no = 0
    for a,b in zip(old["segments"],new["segments"],strict=True):
        assert a["text"] == b["text"] and a["start_seconds"] == b["start_seconds"]
        if not a["words"]:
            continue
        line_no += 1
        line_changes += a["end_seconds"] != b["end_seconds"]
        for j,(w,r) in enumerate(zip(a["words"],b["words"],strict=True),1):
            assert all(w[k] == r[k] for k in w if k != "end_seconds")
            accepted = w["timestamp_assigned"]
            start, end, after = w["start_seconds"], w["end_seconds"], r["end_seconds"]
            if accepted:
                assert start < end <= after
            else:
                assert start is None and end is None and after is None
            rows.append(dict(line=line_no,word=j,text=w["text"],accepted=accepted,
                             start=start,end=end,new_start=r["start_seconds"],new_end=after,
                             old_ms=round((end-start)*1000) if accepted else None,
                             new_ms=round((after-start)*1000) if accepted else None,
                             delta_ms=round((after-end)*1000) if accepted else None,
                             confidence=w["confidence"],margin=w["blank_margin"],reason=r["refinement"]))
    with (OUT/"words.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    timed = [r for r in rows if r["accepted"]]
    report = dict(adjusted=sum(r["delta_ms"]>0 for r in timed), line_end_changes=line_changes,
                  starts_changed=0, evaluated_gaps=GAPS, rejected=len(rows)-len(timed))
    for key,field in [("old","end"),("new","new_end")]:
        ms = np.array([r[key+"_ms"] for r in timed])
        report[key] = dict(percentiles_ms=np.percentile(ms,[0,25,50,75,100]).tolist(),
                           mean_ms=round(float(ms.mean()),1), under_or_equal_60=int(sum(ms<=60)),
                           at_least_1500=int(sum(ms>=1500)),
                           overlaps=sum(x[field]>y["start"] for x,y in zip(timed,timed[1:])),
                           gap_intrusions=sum(r["start"]<hi and r[field]>lo for r in timed for lo,hi in GAPS))
    return report


def run():
    OUT.mkdir(exist_ok=True)
    music.verified(music.MODEL)
    audio,_,old = source()
    start = time.perf_counter()
    letters = evidence()
    track = activity(acoustics(audio))
    if abs(len(letters)-len(track))>2:
        raise ValueError("Cache and waveform duration mismatch")
    result = refine(old,track,letters)
    result["audio_frames_20ms"] = len(track)
    stats = dict(seconds=round(time.perf_counter()-start,3),
                 peak_mib=round(memory_snapshot()["process_peak_rss_bytes"]/2**20,1))
    stats.update(compare(old,result))
    print(stats)
    result["boundary_experiment"] = stats
    (OUT/"metrics.json").write_text(json.dumps(stats,indent=2))
    (OUT/"refined.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    before = Path("temp/music-english.vtt").read_text(encoding="utf8")
    if router.webvtt(old) != before:
        raise ValueError("Original VTT differs from alignment")
    (OUT/"original.vtt").write_text(before,encoding="utf8")
    (OUT/"refined.vtt").write_text(router.webvtt(result),encoding="utf8")


if __name__ == "__main__":
    run()
