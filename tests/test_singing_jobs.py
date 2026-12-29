"""Exercise the job path through model loading, without requiring installed weights."""
import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from app.services import pipeline
from app.services.synchronization import ctc_aligner as ctc, music


@pytest.mark.parametrize("language", [None, "en-US"])
def test_english_job_uses_music_checkpoint(tmp_path, monkeypatch, language):
    lyrics = "The sun is shining in the sky and the birds are singing outside"
    checkpoint = tmp_path / music.REV / "aligner-int8.onnx"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"test graph")
    monkeypatch.setattr(music, "ROOT", checkpoint.parent)
    monkeypatch.setitem(music.HASHES, music.MODEL, hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    vocab = {c: i for i, c in enumerate("|abcdefghijklmnopqrstuvwxyz", 1)}
    vocab["<blank>"] = 0
    vocab.update({f"token-{i}": i for i in range(len(vocab),921)})
    monkeypatch.setattr(music, "load_vocab", lambda: vocab)
    monkeypatch.setattr(ctc, "_SESSION", object())
    monkeypatch.setattr(ctc, "_SESSION_KEY", ("legacy", ctc.MODEL_PATH, None))
    monkeypatch.setattr(ctc, "_SESSION_LOAD_SECONDS", None)
    monkeypatch.setattr(pipeline, "probe", lambda path: {"duration_seconds": 4})
    monkeypatch.setattr(pipeline, "check_memory", lambda stage: None)
    monkeypatch.setattr(pipeline, "settings", SimpleNamespace(
        language="", keep_models_loaded=False, synchronization_offset_ms=0))
    wave = np.zeros((1,64000),np.float32)
    monkeypatch.setattr(ctc, "_iter_audio_chunks", lambda path: [(wave,0,200,4.)])
    session = Mock()
    session.get_inputs.return_value = [
        SimpleNamespace(name="features",type="tensor(float)",shape=[1,None,160]),
        SimpleNamespace(name="attention_mask",type="tensor(int64)",shape=[1,None])]
    session.get_outputs.return_value = [SimpleNamespace(shape=[1,None,921])]
    # Uniform logits force the diagnostic failure path without accepting fake timings.
    session.run.return_value = [np.zeros((1,199,921),np.float32)]
    factory = Mock(return_value=session)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=factory))
    payload = dict(audio_path=str(tmp_path/"song.wav"), attempt_dir=str(tmp_path),
                   lyrics=lyrics, language=language)
    (tmp_path/"song.wav").touch()
    with pytest.raises(pipeline.PipelineError) as caught:
        pipeline.process_job(payload, lambda *_: None)
    assert caught.value.code == "LYRICS_NOT_ALIGNED"
    assert factory.call_args.args[0] == str(checkpoint)
    feed = session.run.call_args.args[1]
    assert feed["features"].shape == (1,199,160)
    assert feed["attention_mask"].shape == (1,199)
    message = str(caught.value)
    assert "model=aligner-int8.onnx" in message
    assert "revision=5a75dac46091289a9040ac88fca5cf288ea85699" in message
    assert "coverage=music_lyrics_ctc" in message
    assert "fleurs" not in message and "student-s6" not in message


def test_music_boundaries_and_experimental_fallback():
    chars, positions, words, *_ = ctc._make_target("I’ll go!", dict.fromkeys("|i'lgo"), "music")
    assert "".join(chars) == "|i'll|go|"
    assert positions == [[1,2,3,4],[6,7]]
    assert words == ["I’ll","go!"]
    for text,lang in [("आज", "hi"), ("माया", "ne"), ("आज tonight", "en")]:
        route, _ = music.select(text, lang)
        assert ctc._checkpoint(route)[0].name == "model.int8.onnx"
