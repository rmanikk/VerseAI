"""Inspect local Phase A synthetic speech before forced alignment. No downloads."""
import itertools
import subprocess
import sys
from unittest.mock import patch


def inspect(model):
    import numpy as np
    from scripts.benchmark_phase_a import MODEL, check_model, samples
    from app.services.synchronization import ctc_aligner as c

    vocab = c._load_vocab()
    tokens = {i: t for t, i in vocab.items()}
    devanagari = [i for i, t in tokens.items() if len(t) == 1 and "\u0900" <= t <= "\u097f"]
    teacher = model == "300m"
    if teacher:
        check_model()
    with patch.object(c, "MODEL_PATH", MODEL if teacher else c.MODEL_PATH):
        session = c._load_session()
    for key, audio, text, lang in samples():
        if key == "song":
            continue
        chars, positions, words, *_ = c._make_target(text, vocab)
        assert "".join(chars) == text
        ids = [vocab[t] for t in chars]
        (x, first, stop, duration), = c._iter_audio_chunks(audio)
        if teacher:
            x = (x - x.mean()) / max(float(x.std()), 1e-7)
        logits = session.run(None, {session.get_inputs()[0].name: x})[0][0, first:stop]
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        best = logits.argmax(axis=1)
        greedy = "".join(tokens[i] for i, _ in itertools.groupby(best) if i)
        print(model, key, "frames", len(best), "blank", int((best == 0).sum()),
              "Deva winners", int(np.isin(best, devanagari).sum()),
              "greedy", ascii(greedy), "peak Deva mass", float(prob[:, devanagari].sum(1).max()))
        targets = sorted(set(ids) - {vocab[" "]})
        print("unique targets ever beating blank", sum(bool((logits[:, i] > logits[:, 0]).any())
              for i in targets), "/", len(targets))
        with patch.object(c, "_iter_audio_chunks", return_value=[(x, first, stop, duration)]):
            lines, meta = c.align_audio_reference(audio, text, language=lang)
        print("accepted", ascii([w["text"] for line in lines for w in line["words"] if w["matched"]]),
              "median", meta["median_word_posterior"], "margin", meta["best_word_blank_margin"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for name in ("s6", "300m"):
            subprocess.run([sys.executable, "-m", "scripts.diagnose_devanagari", name], check=True)
    else:
        inspect(sys.argv[1])
