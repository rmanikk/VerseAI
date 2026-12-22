"""Shared, offline-only W2V-BERT Music INT8 contract and singing routes."""
import hashlib
import json
import unicodedata

from app.core.config import settings

REPO = "redbaty/ytm-lyrics-aligner"
REV = "5a75dac46091289a9040ac88fca5cf288ea85699"
ROOT = settings.model_dir / "benchmarks/music" / REV
MODEL = "aligner-int8.onnx"
HASHES = {
    "vocab.json": "d5cfe4824d661f406b027e7ffcaa0847de938a0590fb78f148862c1d53309b27",
    "frontend-golden.json": "f9142d905f0ccd0861a08b595fa833dff0e0e8d8efc46f44e1ee1fac4e626d67",
    MODEL: "5bb8ae0e6ce301e366514c2210912d5454fd4e8433c76084d3932a1f1e481c20",
}


def verified(name, folder=ROOT):
    path = folder / name
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != HASHES[name]:
        raise ValueError(f"Invalid SHA-256: {path}")
    return path


def features(wave):
    """SeamlessM4T 16 kHz, 25 ms Povey window, 10 ms hop, stacked in pairs."""
    import numpy as np
    x = np.lib.stride_tricks.sliding_window_view(wave.ravel() * 32768., 400)[::160].astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    x[:, 1:] -= .97 * x[:, :-1]
    x[:, 0] *= .03
    spectrum = np.fft.rfft(x * np.hanning(400)**.85, n=512).astype(np.complex64)
    mel = np.log1p(np.arange(257) * 16000 / 512 / 700)
    edges = np.linspace(np.log1p(20 / 700), mel[-1], 82)
    filters = np.maximum(0., 1 - abs(mel[:, None] - edges[1:-1]) / (edges[1] - edges[0]))
    bands = np.log(np.maximum(np.abs(spectrum).astype(np.float64)**2 @ filters, 2**-23)).astype("f")
    bands = (bands - bands.mean(0)) / np.sqrt(bands.var(0, ddof=1) + 1e-7)
    return bands[:len(bands) // 2 * 2].reshape(1, -1, 160)


def validate_frontend():
    import numpy as np
    ref = json.loads(verified("frontend-golden.json").read_text())
    actual = features(np.asarray(ref["input"], dtype="f"))[0]
    np.testing.assert_allclose(actual, ref["features"], atol=.001, rtol=.001)
    return load_vocab()


def load_vocab():
    vocab = json.loads(verified("vocab.json").read_text(encoding="utf8"))
    if vocab["<blank>"] != 0 or not vocab["|"] or sorted(vocab.values()) != list(range(921)):
        raise ValueError("Unexpected music vocabulary")
    return vocab


OMNI_REV = "2f9e1a61183194f4902b340bc70cac619977dea7"
OMNI_PATH = settings.model_dir / "benchmarks/phase-a" / OMNI_REV / "model.int8.onnx"
OMNI_HASH = "41c9f319e8e157514be67a3d06e16a16bbae8d4fef5dc94849e4aec395b3bd82"


def select(text, lang):
    deva = any("\u0900" <= c <= "\u097f" for c in text)
    latin = any("LATIN" in unicodedata.name(c, "") for c in text if c.isalpha())
    return ("music" if lang == "en" and latin and not deva else "omni"), deva and latin


def normalize(word):
    value = unicodedata.normalize("NFKC", word).lower().replace("’", "'")
    return "".join(c for i, c in enumerate(value) if c.isalnum() or
                   (c == "'" and 0 < i < len(value)-1 and value[i-1].isalnum()
                    and value[i+1].isalnum()))
