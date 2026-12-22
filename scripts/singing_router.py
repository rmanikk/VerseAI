"""Standalone experimental aligner. One invocation, one model, no API changes."""
import argparse
import hashlib
import html
import json
import re
import time
from pathlib import Path

import numpy as np

from app.services.lyrics.language import reference_language
from app.services.memory_monitor import memory_snapshot
from app.services.synchronization import ctc_aligner as ctc
from scripts import benchmark_phase_a as omni
from app.services.synchronization import music


def route(text, hint=None, baseline=False):
    lang, source = reference_language(text, hint)
    model, mixed = music.select(text, lang)
    return ("omni" if baseline else model), lang, source, mixed


def normalize(word, model):
    if model == "omni":
        return ctc._normalize_word(word)
    return music.normalize(word)


def encode(text, model, vocab):
    sep = "|" if model == "music" else " "
    target = [sep] if model == "music" else []
    lines, words = [], []
    for number, line in enumerate(text.splitlines()):
        lines.append(dict(line_index=number, text=line, words=[]))
        for match in re.finditer(r"\S+", line):
            raw = match.group()
            token = normalize(raw, model)
            if not token:
                continue
            if words:
                target.append(sep)
            word = dict(text=raw, normalized=token, source_span=list(match.span()),
                        target_span=[len(target), len(target)+len(token)])
            words.append(word)
            lines[-1]["words"].append(word)
            target.extend(token)
    if model == "music":
        target.append(sep)
    if not words or len(target) > ctc.MAX_TARGET_CHARACTERS:
        raise ValueError("Empty or overlong CTC target")
    missing = set(target).difference(vocab)
    if missing:
        raise ValueError(f"{model} cannot encode {sorted(missing)!r}. Original lyrics unchanged.")
    return [vocab[c] for c in target], lines, words


class Acoustic:
    """Adapt each frontend to the existing chunker and compact projection."""
    def __init__(self, model, path, size):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.model = model
        self.seconds = 0.
        self.windows = 0
        inputs = [(i.name, i.type) for i in self.get_inputs()]
        expected = [("x", "tensor(float)")]
        if model == "music":
            expected = [("features", "tensor(float)"), ("attention_mask", "tensor(int64)")]
        if inputs != expected or self.session.get_outputs()[0].shape[-1] != size:
            raise ValueError(f"Unexpected model contract: {inputs}")

    def get_inputs(self):
        return self.session.get_inputs()

    def run(self, outputs, feed):
        audio = next(iter(feed.values()))
        if self.model == "music":
            x = music.features(audio)
            inputs = {"features": x, "attention_mask": np.ones(x.shape[:2], dtype=np.int64)}
        else:
            inputs = {"x": (audio - audio.mean()) / max(float(audio.std()), 1e-7)}
        start = time.perf_counter()
        result = self.session.run(outputs, inputs)
        self.seconds += time.perf_counter() - start
        self.windows += 1
        print(f"Window {self.windows}, cumulative inference {self.seconds:.1f}s", flush=True)
        return result


def decode(encoded, scores, folder):
    ids, lines, words = encoded
    emissions, cols, duration = scores
    path = ctc._ctc_path(emissions, cols, ids, trace_dir=folder)
    limits = ctc.settings
    for word in words:
        lo, hi = word["target_span"]
        frames = np.arange(np.searchsorted(path, 2*lo+1), np.searchsorted(path, 2*hi))
        frames = frames[path[frames] % 2 == 1]
        if not len(frames):
            raise ValueError("CTC path omitted a target")
        columns = [cols[ids[k]] for k in path[frames] // 2]
        p = np.exp(emissions[frames, columns])
        posterior = float(p.mean(dtype=np.float64))
        margin = float((p - np.exp(emissions[frames, cols[0]])).mean(dtype=np.float64))
        reasons = []
        if posterior < limits.alignment_min_token_posterior:
            reasons.append("low_posterior")
        if margin < limits.alignment_min_word_margin:
            reasons.append("low_blank_margin")
        start = round(float(frames[0]) * ctc.FRAME_SECONDS, 3)
        end = round(min(duration, float(frames[-1]+1) * ctc.FRAME_SECONDS), 3)
        if end <= start:
            reasons.append("invalid_interval")
        word.update(confidence=posterior, blank_margin=margin, warnings=reasons,
                    timestamp_assigned=not reasons, start_seconds=None if reasons else start,
                    end_seconds=None if reasons else end)
    for line in lines:
        timed = [w for w in line["words"] if w["timestamp_assigned"]]
        line.update(complete=bool(timed) and len(timed) == len(line["words"]),
                    start_seconds=timed[0]["start_seconds"] if timed else None,
                    end_seconds=timed[-1]["end_seconds"] if timed else None,
                    confidence=float(np.mean([w["confidence"] for w in timed])) if timed else None)
    accepted = [w for w in words if w["timestamp_assigned"]]
    if any(a["end_seconds"] > b["start_seconds"] for a, b in zip(accepted, accepted[1:])):
        raise ValueError("Overlapping word intervals")
    return dict(words=len(words), accepted=len(accepted), source_lines=len(lines),
                lines=sum(bool(line["words"]) for line in lines),
                timed_lines=sum(line["start_seconds"] is not None for line in lines),
                complete_lines=sum(line["complete"] for line in lines),
                median_p=float(np.median([w["confidence"] for w in words])))


def align(audio, text, hint=None, baseline=False, control=False):
    model, lang, origin, mixed = route(text, hint, baseline)
    if model == "music":
        vocab = music.validate_frontend()
        path = music.verified(music.MODEL)
    else:
        omni.check_model()
        data = ctc.TOKENS_PATH.read_bytes()
        oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if oid != "79e577f84739d13de8d1f128aa2a16d0a842b9c7":
            raise ValueError("Phase A tokenizer mismatch")
        vocab = ctc._load_vocab()
        path = omni.MODEL
    encoded = encode(text, model, vocab)
    start = time.perf_counter()
    session = Acoustic(model, path, len(vocab))
    loaded = time.perf_counter()
    scores = ctc._infer_emissions(audio, session, encoded[0], len(vocab))
    stats = decode(encoded, scores, audio.parent)
    stats.update(model=model, revision=music.REV if model == "music" else omni.REV,
                 language=lang, language_source=origin, mixed_scripts=mixed,
                 evidence="music_ctc_unverified_timings" if model == "music" else "speech_only_unverified_singing",
                 posterior_gate=ctc.settings.alignment_min_token_posterior,
                 margin_gate=ctc.settings.alignment_min_word_margin,
                 load_s=round(loaded-start, 3), inference_s=round(session.seconds, 3),
                 alignment_s=round(time.perf_counter()-loaded, 3),
                 peak_mib=round(memory_snapshot()["process_peak_rss_bytes"]/2**20, 1))
    if control:
        reverse = " ".join(w["text"] for w in reversed(encoded[2]))
        stats["reversed_word_control"] = decode(encode(reverse, model, vocab), scores, audio.parent)
    print(json.dumps(stats), flush=True)
    return dict(original_lyrics=text, diagnostics=stats, segments=encoded[1])


def webvtt(result):
    """Show the original line with the currently accepted word highlighted."""
    def clock(seconds):
        minutes, ms = divmod(round(seconds * 1000), 60000)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02}:{minutes:02}:{ms//1000:02}.{ms%1000:03}"

    cues = ["WEBVTT", ""]
    for line in result["segments"]:
        text = line["text"]
        for word in line["words"]:
            if not word["timestamp_assigned"]:
                continue
            a, b = word["source_span"]
            cues.extend([
                f"{clock(word['start_seconds'])} --> {clock(word['end_seconds'])}",
                html.escape(text[:a]) + "<c.yellow>" + html.escape(text[a:b]) +
                "</c>" + html.escape(text[b:]), "",
            ])
    return "\n".join(cues) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--lyrics", type=Path)
    parser.add_argument("--language")
    parser.add_argument("--sample", choices=["song", "hi", "ne", "hi en", "en"])
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vtt", type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.vtt and (args.vtt.exists() or args.vtt == args.output)):
        parser.error("Use a new output path")
    if args.sample:
        _, audio, text, hint = next(row for row in omni.samples() if row[0] == args.sample)
    elif args.audio and args.lyrics:
        audio, text, hint = args.audio, args.lyrics.read_text(encoding="utf-8-sig"), None
    else:
        parser.error("Specify --sample or both --audio and --lyrics")
    result = align(audio, text, args.language or hint, args.baseline, args.control)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if args.vtt:
        with args.vtt.open("x", encoding="utf8") as f:
            f.write(webvtt(result))
