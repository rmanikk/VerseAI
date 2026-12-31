import json
import wave
from unittest.mock import Mock

import pytest

from app.services import pipeline


def line(text, confidence=.95):
    return {"text": text, "start_seconds": .2, "end_seconds": 4,
            "words": [{"text": text, "start_seconds": .2, "end_seconds": 4,
                       "confidence": confidence}]}


@pytest.mark.parametrize("language,text", [("en", "morning"), ("hi", "दिल"), ("ne", "माया")])
@pytest.mark.parametrize("supplied", [True, False])
def test_language_paths(tmp_path, monkeypatch, language, text, supplied):
    source = tmp_path / "song.wav"
    source.touch()
    payload = dict(audio_path=str(source), attempt_dir=str(tmp_path), request_id="test",
                   language=language, synchronization_offset_ms=0, target_duration_seconds=5)
    if supplied:
        payload["lyrics"] = text
    monkeypatch.setattr(pipeline, "probe", lambda p: {"duration_seconds": 10})
    monkeypatch.setattr(pipeline, "loudness_windows", lambda *a: [])
    monkeypatch.setattr(pipeline, "_extract_canonical_clip", lambda *a: None)
    def recognize(*args, **kwargs):
        assert not supplied
        return [line(text), line("discard", .01)], {"detected_language": language}
    monkeypatch.setattr(pipeline, "_select_transcription", recognize)
    monkeypatch.setattr(pipeline, "_transcribe", recognize)
    def align(path, reference, **kwargs):
        assert reference == text
        if not supplied:
            raise pipeline.AlignmentModelUnavailable("test")
        return pipeline.romanize_segments([line(text)], language), {"model": "test"}
    monkeypatch.setattr(pipeline, "_align", align)
    monkeypatch.setattr(pipeline, "render", lambda *a: {"path": "mock"})
    monkeypatch.setattr(pipeline, "probe_video", lambda p: {"duration_seconds": 10})
    result = pipeline._process_job(payload, lambda *a: None)
    word = result["lyrics"]["segments"][0]["words"][0]
    assert word["text"] == text
    assert word["original_start_seconds"] == .2
    if language != "en":
        assert word["romanized_text"].isascii()
    if not supplied:
        assert result["transcription"]["automatic_lyrics"]["status"] == "partial"


@pytest.mark.parametrize("segments", [[], [line("weak", .01)], [dict(line("noise"), no_speech_probability=.99)],
                                     [dict(line("loop"), compression_ratio=3.5)]])
def test_requires_lyrics(segments):
    with pytest.raises(pipeline.PipelineError, match="supply lyrics"):
        pipeline._automatic_lyrics(segments, 5)


def test_uncertain_word_and_omitted_word_in_one_line():
    segment = line("hello")
    segment["text"] = "hello unknown world"
    segment["words"] += [dict(line("unknown", .01)["words"][0], start_seconds=4, end_seconds=4.2),
                         dict(line("world", None)["words"][0], start_seconds=4.2, end_seconds=5)]
    kept, quality = pipeline._automatic_lyrics([segment], 5)
    assert kept[0]["text"] == "hello world"
    assert quality == {"status": "partial", "omitted_items": 1, "uncertain_words": 1}
    assert pipeline.romanize_segments(kept, "en")[0]["words"][1]["uncertain"]


def timed(text, a, b, confidence=.95):
    word = dict(text=text, start_seconds=a, end_seconds=b, confidence=confidence)
    return {**word, "words": [word]}


@pytest.mark.parametrize("language,text", [("en", "morning"), ("hi", "दिल"), ("ne", "माया")])
@pytest.mark.parametrize("alternate", [False, True])
def test_recover_ranked_audio(tmp_path, monkeypatch, language, text, alternate):
    source = tmp_path / "fixture.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(16000 * 32) + bytes([0, 16]) * 16000 * 16)
    first = [timed(text, 22, 25.2)]
    if alternate:
        first.insert(0, timed("unscored", .1, 12, None))
    selection = Mock(return_value=(first, {"detected_language": language}))
    clip = Mock(return_value=([line("private", .01)], {"detected_language": "fr"}))
    monkeypatch.setattr(pipeline, "_select_transcription", selection)
    monkeypatch.setattr(pipeline, "_transcribe", clip)
    monkeypatch.setattr(pipeline, "loudness_windows", lambda *a: [])
    monkeypatch.setattr(pipeline, "_align", Mock(side_effect=pipeline.AlignmentModelUnavailable("test")))
    monkeypatch.setattr(pipeline, "generate_karaoke", lambda *a: {})

    def render(path, *args):
        with wave.open(str(path)) as audio:
            assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (2, 44100, 2)
            assert audio.getnframes() / 44100 == pytest.approx(15)
            assert any(audio.readframes(100))
        return {"path": "mock"}

    monkeypatch.setattr(pipeline, "render", render)
    monkeypatch.setattr(pipeline, "probe_video", lambda p: {"duration_seconds": 15})
    result = pipeline._process_job(dict(audio_path=str(source), attempt_dir=str(tmp_path),
                                       language="auto", request_id="test", synchronization_offset_ms=0),
                                   lambda *a: None)
    selection.assert_called_once()
    clip.assert_called_once()
    assert clip.call_args.args[4] == language
    assert result["selected_section"]["start_seconds"] == pytest.approx(16.1)
    word = result["lyrics"]["segments"][0]["words"][0]
    assert (word["text"], word["start_seconds"], word["original_start_seconds"]) == (text, 5.9, 22)
    assert word["romanized_text"].isascii()
    quality = result["transcription"]["automatic_lyrics"]
    assert quality["another_passage_selected"] is alternate
    assert quality["outcome"] == "recovered"
    assert quality["passes"][1]["rejection_reasons"] == {"low_confidence": 1}
    assert "private" not in json.dumps(quality)


@pytest.mark.parametrize("raw", [[], [dict(line("noise"), no_speech_probability=.99)],
                                 [dict(line("loop"), words=line("loop")["words"] * 6)]])
def test_no_clip_evidence_never_moves_admin_selection(monkeypatch, raw):
    monkeypatch.setattr(pipeline, "_transcribe", lambda *a, **kw: (raw, {}))
    diagnostics = {"passes": [], "outcome": "no_reliable_lyrics"}
    with pytest.raises(pipeline.PipelineError) as failure:
        pipeline._recognize_clip({}, None, None, dict(start_seconds=3, end_seconds=4),
                                 [], [], {}, diagnostics)
    assert failure.value.code == "NO_RELIABLE_LYRICS"
    assert not failure.value.recognition["recovery_attempted"]
    assert diagnostics["passes"][0]["accepted_words"] == 0


def test_short_clip_partial_second_pass(monkeypatch):
    segment = timed("start", -.02, .2)
    segment["words"] += [timed("weak", .2, .3, .01)["words"][0],
                         timed("end", .3, .55)["words"][0]]
    monkeypatch.setattr(pipeline, "_transcribe", lambda *a, **kw: ([segment], {}))
    _, kept, _, _ = pipeline._recognize_clip(
        {}, None, None, dict(start_seconds=0, end_seconds=.5), [], [], {}, {"passes": []})
    assert kept[0]["text"] == "start end"
    assert (kept[0]["start_seconds"], kept[0]["end_seconds"]) == (0, .5)


def test_instrumental_selection_stops_before_clip(tmp_path, monkeypatch):
    path = tmp_path / "instrumental.wav"
    path.touch()
    monkeypatch.setattr(pipeline, "probe", lambda p: {"duration_seconds": 2})
    monkeypatch.setattr(pipeline, "_select_transcription", lambda *a: (
        [dict(line("private"), no_speech_probability=.99)], {"detected_language": "en"}))
    with pytest.raises(pipeline.PipelineError) as failure:
        pipeline._process_job({"audio_path": str(path), "attempt_dir": str(tmp_path)}, lambda *a: None)
    assert failure.value.code == "NO_RELIABLE_LYRICS"
    stats = failure.value.recognition["passes"][0]
    assert stats["rejection_reasons"] == {"no_speech": 1}
    assert "private" not in json.dumps(stats)


def test_short_song_decoder_error_reuses_only_scored_words(monkeypatch):
    error = pipeline.TranscriptionError("decode")
    error.code = "TRANSCRIPTION_FAILED"
    decode = Mock(side_effect=error)
    monkeypatch.setattr(pipeline, "_transcribe", decode)
    chosen = dict(start_seconds=0, end_seconds=.8)
    diagnostics = {"passes": []}
    _, segments, _, _ = pipeline._recognize_clip(
        {}, None, None, chosen, [chosen], [timed("yes", 0, .8)], {}, diagnostics)
    assert segments[0]["text"] == "yes"
    assert diagnostics["passes"][0]["error"] == error.code
    decode.assert_called_once()
    with pytest.raises(pipeline.PipelineError) as failure:
        pipeline._recognize_clip({}, None, None, chosen, [chosen],
                                 [timed("unknown", 0, .8, None)], {}, {"passes": []})
    assert failure.value.code == "NO_RELIABLE_LYRICS"
