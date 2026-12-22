"""Relative repeat timing from audio. This does not estimate absolute onset error."""
from collections import defaultdict
from statistics import median
from time import perf_counter

import numpy as np
from scripts.phase_d import music, router, source


def measure():
    audio, _, old = source()
    pcm = []
    timings = []
    for i,(wave,first,stop,_) in enumerate(router.ctc._iter_audio_chunks(audio)):
        pcm.append(wave.ravel()[first*320:stop*320].copy())
        if i == 2:
            for _ in range(5):
                start = perf_counter()
                music.features(wave)
                timings.append(perf_counter()-start)
    print("14s features median seconds", median(timings))
    # Relative lag with maximum normalized log-band envelope similarity.
    wave = np.concatenate(pcm)
    spec = []
    for chunk in np.array_split(wave.reshape(-1,320), 30):
        p = np.abs(np.fft.rfft(chunk * np.hanning(320)))[:,1:121]
        spec.append(np.log(1e-5 + p.reshape(-1,30,4).mean(2)))
    bands = np.concatenate(spec)
    bands -= bands.mean(axis=1,keepdims=True)
    groups = defaultdict(list)
    lines = [s for s in old["segments"] if s["words"]]
    for n,line in enumerate(lines,1):
        if line["complete"]:
            groups[tuple(w["normalized"] for w in line["words"])].append((n,line))
    for group in groups.values():
        i,a = group[0]
        start = round(a["start_seconds"]*50)
        x = bands[start:round(a["end_seconds"]*50)]
        x = x-x.mean(0)
        for j,b in group[1:]:
            t = round(b["start_seconds"]*50)
            def similarity(k):
                y = bands[k:k+len(x)]
                y = y-y.mean(0)
                return (x*y).sum() / (np.linalg.norm(x)*np.linalg.norm(y)+1e-12)
            corr,lag = max((similarity(t+k),k) for k in range(-50,51))
            residuals = [round(1000*(v["start_seconds"]-u["start_seconds"]))-20*(t+lag-start)
                         for u,v in zip(a["words"],b["words"])]
            print(i,j,"similarity",round(corr,3),"line offset ms",-20*lag,
                  "word offset median/max abs ms",median(map(abs,residuals)),max(map(abs,residuals)))


if __name__ == "__main__":
    measure()
