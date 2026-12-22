"""Offline W2V-BERT benchmark. Run one worker per configuration."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from app.services.memory_monitor import memory_snapshot
from scripts import benchmark_phase_a, music_checkpoint as music, singing_router as router

OUT = Path("temp/phase-d")
NOW = time.perf_counter
SAMPLES = (2, 3, 25)


def source():
    _, audio, text, _ = next(benchmark_phase_a.samples())
    old = json.loads(Path("temp/music-english.json").read_text(encoding="utf8"))
    if old["original_lyrics"] != text:
        raise ValueError("Lyrics differ from preview")
    return audio, text, old


def run(args):
    import onnxruntime as ort
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        raise ValueError("Invalid benchmark label")
    audio, _, _ = source()
    model = music.verified(music.MODEL)
    vocab = music.validate_frontend()
    with audio.open("rb") as stream:
        song = hashlib.file_digest(stream, "sha256").hexdigest()
    folder = OUT / f"{song}-{music.REV}-ort{ort.__version__}" / args.label
    folder.mkdir(exist_ok=True, parents=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = getattr(ort.GraphOptimizationLevel, "ORT_ENABLE_"+args.graph)
    options.enable_cpu_mem_arena = args.arena
    options.enable_mem_pattern = args.arena
    opts = dict(threads=args.threads, graph=args.graph, arena=args.arena, core=args.core,
                overlap=args.overlap, model=music.HASHES[music.MODEL], audio=song,
                providers=ort.get_available_providers(), ort=ort.__version__, frontend=1)
    meta = folder/"config.json"
    if meta.exists() and json.loads(meta.read_text()) != opts:
        raise ValueError("Use a new label for a new configuration")
    meta.write_text(json.dumps(opts))
    before = memory_snapshot()["available_bytes"]/2**20
    start = NOW()
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    load = NOW()-start
    print(opts, "load", round(load, 3), "available MiB", round(before), flush=True)
    rows = []
    # New process only. Keep the production settings object untouched.
    from dataclasses import replace
    from unittest.mock import patch
    c = router.ctc
    local = replace(c.settings, alignment_chunk_seconds=args.core, alignment_overlap_seconds=args.overlap)
    begin = NOW()
    frontend = music.features
    if args.buffers:
        from scripts.phase_d_features import prepare
        frontend = prepare()
    with patch.object(c, "settings", local):
        for i, (wave, first, stop, duration) in enumerate(c._iter_audio_chunks(audio)):
            if not args.full and i not in args.windows:
                continue
            path = folder / f"{i:03d}.npy"
            if args.resume and path.exists():
                continue
            t = NOW()
            x = frontend(wave)
            feed = {"features": x, "attention_mask": np.ones(x.shape[:2], np.int64)}
            f = NOW()
            y = session.run(None, feed)[0]
            end = NOW()
            if y.shape != (1, x.shape[1], len(vocab)) or not np.isfinite(y).all():
                raise ValueError("Bad emissions")
            if y.shape[1] < stop and (i+1)*args.core < duration:
                raise ValueError("Interior frame loss")
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as out:
                np.save(out, y[0,first:stop], allow_pickle=False)
            tmp.replace(path)
            row = dict(index=i, feature_s=round(f-t,4), infer_s=round(end-f,4),
                       peak_mib=round(memory_snapshot()["process_peak_rss_bytes"]/2**20,1))
            rows.append(row)
            print(row, flush=True)
            del y, x, feed
    report = dict(load_s=load, wall_s=NOW()-begin, available_mib=before, rows=rows, buffers=args.buffers,
                  duration=duration, inference_s=sum(r["infer_s"] for r in rows))
    (folder/f"run-{time.time_ns()}.json").write_text(json.dumps(report,indent=2))
    print("total inference", report["inference_s"], "wall", report["wall_s"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("threads", type=int, choices=(1,2,4))
    p.add_argument("--graph", choices=("ALL","EXTENDED","BASIC"), default="ALL")
    p.add_argument("--arena", action="store_true")
    p.add_argument("--buffers", action="store_true", help="Use the equivalent scratch-buffer frontend")
    p.add_argument("--core", type=int, default=10)
    p.add_argument("--overlap", type=int, default=2)
    p.add_argument("--windows", type=int, nargs="+", default=SAMPLES)
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not 1 <= args.core or not 1 <= args.overlap <= 5 or args.core+2*args.overlap > 30:
        p.error("Invalid window")
    run(args)
