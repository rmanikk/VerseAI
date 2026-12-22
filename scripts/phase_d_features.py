"""Compare allocations and time for the original and a scratch-buffer music frontend."""
import time
import tracemalloc
from statistics import median

import numpy as np

from scripts.phase_d import music, router, source


def prepare():
    window = np.hanning(400)**.85
    mel = np.log1p(np.arange(257) * 16000 / 512 / 700)
    edges = np.linspace(np.log1p(20 / 700), mel[-1], 82)
    filters = np.maximum(0., 1 - abs(mel[:, None] - edges[1:-1]) / (edges[1] - edges[0]))

    def features(wave):
        frames = np.lib.stride_tricks.sliding_window_view(wave.ravel(), 400)[::160]
        x = np.array(frames, dtype=np.float64, order="C")
        x *= 32768.
        x -= x.mean(axis=1, keepdims=True)
        x[:, 1:] -= .97 * x[:, :-1]
        x[:, 0] *= .03
        x *= window
        spectrum = np.fft.rfft(x, n=512).astype(np.complex64)
        del x
        power = np.abs(spectrum).astype(np.float64)
        del spectrum
        power **= 2
        bands = power @ filters
        np.maximum(bands, 2**-23, out=bands)
        np.log(bands, out=bands)
        bands = bands.astype("f")
        mean, var = bands.mean(0), bands.var(0, ddof=1)
        bands -= mean
        bands /= np.sqrt(var + 1e-7)
        return bands[:len(bands)//2*2].reshape(1, -1, 160)
    return features


if __name__ == "__main__":
    audio, _, _ = source()
    candidate = prepare()
    times = [[], []]
    peaks = [[], []]
    for i,(wave,*_) in enumerate(router.ctc._iter_audio_chunks(audio)):
        if i in (2,3,25):
            for n in range(6):
                for j in (n%2, 1-n%2):
                    fn = (music.features, candidate)[j]
                    tracemalloc.start()
                    start = time.perf_counter()
                    out = fn(wave)
                    times[j].append(time.perf_counter()-start)
                    peaks[j].append(tracemalloc.get_traced_memory()[1]/2**20)
                    tracemalloc.stop()
        np.testing.assert_array_equal(music.features(wave),candidate(wave))
    print("bit-identical windows", i+1, "median seconds", list(map(median,times)),
          "peak traced MiB", list(map(max,peaks)))
