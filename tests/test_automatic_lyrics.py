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
    monkeypatch.setattr(pipeline, "probe_video", lambda p: {"duration_seconds": 4.45})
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
