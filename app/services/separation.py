"""Offline Open-Unmix UMX-HQ inference on the canonical stereo WAV."""

import hashlib
import sys
import wave
from pathlib import Path

CHECKPOINT = "umxhq-vocals.onnx"
SHA256 = "f27742bb52b24cb039614dc76d0764e279df3eb2a9d6daa82c6daee3369ec747"
RATE = 44100
CHUNK = 8 * RATE
STEP = CHUNK // 2


def load_model(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != SHA256:
            raise ValueError("Unexpected separator checkpoint")
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def refine_mask(mask):
    """Bridge one-frame dips only inside sustained vocal-dominant bins."""
    import numpy as np

    middle = mask[..., 1:-1]
    floor = np.minimum(mask[..., :-2], mask[..., 2:])
    # Require evidence in the current frame too. Leave transients and
    # weakly classified accompaniment alone. No phase or timing change.
    strength = np.clip((middle - .25) * 2, 0, 1)
    middle += .45 * strength * np.maximum(0, floor - middle)
    mask += mask * mask * (1 - mask)


def vocals(samples, model):
    import numpy as np

    n, hop = 4096, 1024
    window = np.hanning(n + 1)[:-1].astype("f")
    padded = np.pad(samples.T, ((0, 0), (n // 2, n // 2)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n, axis=1)[:, ::hop]
    spec = np.fft.rfft(frames * window).astype("complex64")
    magnitude = np.ascontiguousarray(np.abs(spec).transpose(0, 2, 1)[None])
    prediction, = model.run(["vocals_magnitude"], {"magnitude": magnitude})
    mask = np.clip(prediction / np.maximum(magnitude, 1e-8), 0, 1)
    # Reduce residual energy where UMX already identifies a strong vocal.
    # Quadratic weighting leaves instrument-dominated bins nearly untouched.
    # Residual gain is (1 - mask) * (1 - mask**2), always in [0, 1].
    refine_mask(mask)
    spec *= mask[0].transpose(0, 2, 1)
    del mask, prediction, magnitude
    frames = np.fft.irfft(spec).astype("f") * window
    result = np.zeros_like(padded)
    weight = np.zeros(result.shape[1], dtype="f")
    for i in range(frames.shape[1]):
        span = slice(i * hop, i * hop + n)
        result[:, span] += frames[:, i]
        weight[span] += window ** 2
    core = slice(n // 2, -n // 2)
    return (result[:, core] / weight[core]).T


def separate(source, output, model):
    import numpy as np

    with wave.open(str(source), "rb") as wav:
        if wav.getparams()[:3] != (2, 2, RATE):
            raise ValueError("Expected 44.1 kHz stereo PCM16")
        pcm = wav.readframes(wav.getnframes())
    mix = np.frombuffer(pcm, "<i2").reshape(-1, 2).astype("f") / 32768
    estimate = np.zeros_like(mix)
    weights = np.zeros((len(mix), 1), dtype="f")
    fade = np.linspace(0, 1, int(.8 * RATE), dtype="f")[:, None]
    for start in range(0, len(mix), STEP):
        chunk = mix[start:start + CHUNK]
        count = len(chunk)
        padded = np.pad(chunk, ((0, CHUNK - count), (0, 0)))
        voice = vocals(padded, model)[:count]
        ramp = np.ones((count, 1), dtype="f")
        if start:
            ramp[:len(fade)] = fade
        if start + count < len(mix):
            ramp[-len(fade):] = fade[::-1]
        estimate[start:start + count] += voice * ramp
        weights[start:start + count] += ramp
        del voice, padded, ramp
        if start + count == len(mix):
            break
    backing = mix - estimate / weights
    if not np.isfinite(backing).all():
        raise ValueError("Invalid separator output")
    data = np.clip(np.rint(backing * 32768), -32768, 32767).astype("<i2").tobytes()
    if data == pcm:
        raise ValueError("No vocal estimate")
    with wave.open(str(output), "wb") as wav:
        wav.setparams((2, 2, RATE, 0, "NONE", ""))
        wav.writeframes(data)


if __name__ == "__main__":
    separate(sys.argv[1], sys.argv[2], load_model(Path(sys.argv[3])))
