"""Run from the repository root with python -m scripts.benchmark_phase_a verify."""

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

REPO = "clairemcw/omnilingual-asr-300M-ctc-v2-int8"
REV = "2f9e1a61183194f4902b340bc70cac619977dea7"
MODEL = Path("models/benchmarks/phase-a") / REV / "model.int8.onnx"
SIZE = 328094351
SHA256 = "41c9f319e8e157514be67a3d06e16a16bbae8d4fef5dc94849e4aec395b3bd82"


def verify():
    from huggingface_hub import HfApi
    from app.services.synchronization import ctc_aligner as ctc

    info = HfApi().model_info(REPO, revision=REV, files_metadata=True,
                              token=False, timeout=20)
    files = {f.rfilename: f for f in info.siblings}
    model, tokens = files[MODEL.name], files["tokens.txt"]
    data = ctc.TOKENS_PATH.read_bytes()
    oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if info.sha != REV or info.card_data.license != "apache-2.0":
        raise ValueError("Unexpected revision or license")
    if oid != tokens.blob_id or len(ctc._load_vocab()) != 10288:
        raise ValueError("Tokenizer differs from upstream")
    if not model.lfs or model.lfs.size != model.size:
        raise ValueError("Missing file integrity metadata")
    print(REPO, REV, info.card_data.license, oid, model.size, model.lfs.sha256, flush=True)
    return model


def check_model():
    with MODEL.open("rb") as stream:
        if MODEL.stat().st_size != SIZE or hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected INT8 model file")
    print("Verified", MODEL, flush=True)


def download():
    from huggingface_hub import hf_hub_download
    model = verify()
    if model.size != SIZE or model.lfs.sha256 != SHA256:
        raise ValueError("Unexpected upstream checkpoint")
    if not MODEL.exists():
        hf_hub_download(REPO, MODEL.name, revision=REV, local_dir=MODEL.parent, token=False)
    check_model()


def samples():
    with closing(sqlite3.connect("file:temp/verseai.sqlite3?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT payload FROM jobs WHERE status='FAILED' ORDER BY created_at")
        job = next(j for j in (json.loads(row[0]) for row in rows)
                   if len((j.get("lyrics") or "").split()) == 260 and Path(j["audio_path"]).exists())
    yield "song", Path(job["audio_path"]), job["lyrics"], "en"
    texts = {"en": "the sun is shining in the sky", "hi": "आज मौसम बहुत अच्छा है",
             "ne": "म तिमीलाई माया गर्छु"}
    for key in ("en", "hi", "ne", "hi en"):
        audio = Path("temp/ctc-speech-test") / (key + ".wav")
        if audio.exists():
            yield key, audio, " ".join(texts[k] for k in key.split()), key.split()[0]


def worker(name):
    import numpy as np
    from app.services.memory_monitor import memory_snapshot
    from app.services.synchronization import ctc_aligner as ctc

    teacher = name == "300m"
    if teacher:
        check_model()
    model = MODEL if teacher else ctc.MODEL_PATH
    tokens = ctc.TOKENS_PATH.read_bytes()
    if hashlib.sha1(f"blob {len(tokens)}\0".encode() + tokens).hexdigest() != "79e577f84739d13de8d1f128aa2a16d0a842b9c7":
        raise ValueError("Wrong vocabulary")
    vocab = ctc._load_vocab()
    if len(vocab) != 10288 or vocab["<s>"] != 0 or vocab[" "] != 4:
        raise ValueError("Incompatible token IDs")
    with patch.object(ctc, "MODEL_PATH", model):
        session = ctc._load_session()
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    print(name, model.name, inp.name, inp.type, inp.shape, out.name, out.shape,
          "threads", ctc.settings.alignment_cpu_threads, "load_s", ctc._SESSION_LOAD_SECONDS, flush=True)
    if inp.type != "tensor(float)" or len(out.shape) != 3 or out.shape[-1] != len(vocab):
        raise ValueError("Incompatible ONNX contract")
    if teacher and (inp.name, out.name) != ("x", "logits"):
        raise ValueError("Unexpected ONNX names")
    original_run = session.run
    decode = ctc._iter_audio_chunks

    def chunks(path):
        nonlocal duration
        for audio, first, stop, duration in decode(path):
            digest.update(audio.tobytes())
            if teacher:
                audio = (audio - audio.mean()) / max(float(audio.std()), 1e-7)
            yield audio, first, stop, duration

    def timed_run(outputs, feed):
        nonlocal inference
        start = time.perf_counter()
        result = original_run(outputs, feed)
        inference += time.perf_counter() - start
        if abs(result[0].shape[1] - feed[inp.name].shape[1] / 320) > 2:
            raise ValueError("Unexpected frame rate")
        return result

    results = []
    for key, audio, text, lang in samples():
        digest = hashlib.sha256(text.encode())
        inference = duration = 0.
        start, cpu = time.perf_counter(), time.process_time()
        with patch.object(ctc, "_iter_audio_chunks", chunks), patch.object(session, "run", timed_run):
            segments, meta = ctc.align_audio_reference(audio, text, language=lang)
        elapsed, used = time.perf_counter() - start, time.process_time() - cpu
        words = [w for seg in segments for w in seg["words"]]
        timed = [w for w in words if w["timestamp_assigned"]]
        if not all(0 <= w["start_seconds"] < w["end_seconds"] <= duration + .001 for w in timed):
            raise ValueError("Out-of-bounds timestamps")
        if not all(a["end_seconds"] <= b["start_seconds"] for a, b in zip(timed, timed[1:])):
            raise ValueError("Non-monotonic timestamps")
        row = dict(model=name, sample=key, input_hash=digest.hexdigest(), audio_s=duration,
                   words=len(words), accepted=len(timed), lines=len(segments),
                   timed_lines=sum(s["start_seconds"] is not None for s in segments),
                   complete_lines=sum(bool(s["words"]) and all(w["timestamp_assigned"] for w in s["words"])
                                      for s in segments),
                   median_p=meta["median_word_posterior"], best_margin=meta["best_word_blank_margin"],
                   thresholds=meta["thresholds"], inference_s=round(inference, 3),
                   elapsed_s=round(elapsed, 3), cpu_s=round(used, 3),
                   cpu_pct=round(100 * used / elapsed / os.cpu_count(), 2),
                   peak_mib=round(memory_snapshot()["process_peak_rss_bytes"] / 2**20, 1))
        print(json.dumps(row), flush=True)
        results.append(row)
    Path(f"temp/phase-a-{name}.json").write_text(json.dumps(results, indent=2))


def compare():
    # A fresh interpreter resets ONNX allocations and the OS peak working set.
    runs = []
    for name in ("s6", "300m"):
        subprocess.run([sys.executable, "-m", "scripts.benchmark_phase_a", name], check=True)
        rows = json.loads(Path(f"temp/phase-a-{name}.json").read_text())
        runs.append([(r["sample"], r["input_hash"], r["thresholds"]) for r in rows])
    if runs[0] != runs[1]:
        raise ValueError("Benchmark inputs or confidence gates differ")
    print("Identical inputs and thresholds")


if __name__ == "__main__":
    command = sys.argv[1]
    if command in ("s6", "300m"):
        worker(command)
    else:
        {"verify": verify, "download": download, "compare": compare}[command]()
