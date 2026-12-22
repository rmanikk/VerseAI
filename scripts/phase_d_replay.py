"""Replay cached W2V-BERT emissions without loading model weights."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from scripts.phase_d import OUT, music, router, source


def folder_for(label):
    import onnxruntime as ort
    if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError("Invalid benchmark label")
    audio, text, old = source()
    with audio.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    folder = OUT / f"{sha}-{music.REV}-ort{ort.__version__}" / label
    config = json.loads((folder/"config.json").read_text())
    if config["audio"] != sha or config["model"] != music.HASHES[music.MODEL] or config["frontend"] != 1:
        raise ValueError("Cache mismatch")
    return folder, config, text, old


def scores(folder, cfg, windows, ids, duration):
    cols = list(dict.fromkeys([0, *ids]))
    projected = []
    frames = round(cfg["core"] / router.ctc.FRAME_SECONDS)
    for i in windows:
        data = np.load(folder/f"{i:03}.npy", mmap_mode="r", allow_pickle=False)
        expected = min(frames, int(duration*50)-i*frames)
        if (data.dtype != np.float32 or data.ndim != 2 or data.shape[1] != 921
                or not expected-2 <= len(data) <= expected or not np.isfinite(data).all()):
            raise ValueError("Invalid emission cache")
        if len(data) != expected and (i+1)*cfg["core"] < duration:
            raise ValueError("Missing interior frame")
        projected.append(router.ctc._project_logits(data, cols, 921))
    return np.concatenate(projected), {v:k for k,v in enumerate(cols)}, duration


def replay(label, lyrics=None, excerpt=False, output=None):
    folder, cfg, text, old = folder_for(label)
    duration = json.loads(next(folder.glob("run-*.json")).read_text())["duration"]
    vocab = json.loads(music.verified("vocab.json").read_text(encoding="utf8"))
    offset = 0
    windows = range(int(np.ceil(duration/cfg["core"])))
    if excerpt:
        if cfg["core"] not in (10,20):
            raise ValueError("Excerpt covers 20 to 40 seconds")
        windows, offset = range(20//cfg["core"],40//cfg["core"]), 20
        text = " ".join(w["text"] for l in old["segments"] for w in l["words"]
                        if w["timestamp_assigned"] and 20 <= w["start_seconds"] < 40)
    if lyrics is not None:
        text = lyrics.read_text(encoding="utf-8-sig")
    start = time.perf_counter()
    encoded = router.encode(text, "music", vocab)
    cache = scores(folder, cfg, windows, encoded[0], duration)
    stats = router.decode(encoded, cache, OUT)
    elapsed = time.perf_counter()-start
    if offset:
        for item in encoded[1]+encoded[2]:
            if item["start_seconds"] is not None:
                for field in ("start_seconds", "end_seconds"):
                    item[field] = round(item[field]+offset, 3)
    stats.update(replay_s=round(elapsed,4), cache=label, excerpt=excerpt)
    if not excerpt and lyrics is None:
        oldwords = [w for line in old["segments"] for w in line["words"]]
        assert [w["text"] for w in oldwords] == [w["text"] for w in encoded[2]]
        stats["changed_intervals"] = sum(any(a[k] != b[k] for k in ("start_seconds","end_seconds"))
                                         for a,b in zip(oldwords,encoded[2]))
    if output:
        with output.open("x", encoding="utf8") as f:
            json.dump(dict(original_lyrics=text, diagnostics=stats, segments=encoded[1]), f, ensure_ascii=False)
    print(stats)
    return encoded[2]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("--lyrics", type=Path)
    p.add_argument("--excerpt", action="store_true")
    p.add_argument("--output", type=Path)
    replay(**vars(p.parse_args()))
