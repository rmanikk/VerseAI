import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.services import karaoke, memory_monitor as memory, pipeline
from app.services.audio_analysis import analyzer
from app.services.synchronization import ctc_aligner as ctc


@pytest.fixture
def capacity(monkeypatch):
    ram = SimpleNamespace(mb=4096)
    monkeypatch.setattr(memory, "settings", SimpleNamespace(min_available_memory_mb=256))
    monkeypatch.setattr(memory, "memory_snapshot", lambda: dict(
        available_bytes=ram.mb * memory.MIB, rss_bytes=0, process_peak_rss_bytes=0))
    return ram


def test_threshold_and_stage_budgets(capacity, monkeypatch):
    capacity.mb = 256
    memory.check_memory()
    capacity.mb = 255
    with pytest.raises(memory.MemoryPressureError) as caught:
        memory.check_memory()
    assert caught.value.details["available_bytes"] == 255 * memory.MIB
    capacity.mb = 512
    memory.check_memory("audio_analysis")
    memory.check_memory("video_rendering")
    with pytest.raises(memory.MemoryPressureError):
        memory.check_memory("transcription")
    monkeypatch.setattr(memory.settings, "min_available_memory_mb", 600)
    with pytest.raises(memory.MemoryPressureError):
        memory.check_memory("audio_analysis")


def test_startup_reclaims_idle_cache_before_retry(monkeypatch, capacity):
    capacity.mb = 200
    monkeypatch.setattr(pipeline, "unload_model", lambda: setattr(capacity, "mb", 300))
    monkeypatch.setattr(pipeline, "_process_job", lambda *_: {"ok": True})
    assert pipeline.process_job({}, None)["ok"]


@pytest.mark.parametrize("language,required", [("en", 1600), ("ne", 896)])
def test_supplied_ctc_budget_precedes_loading(language, required, capacity, monkeypatch):
    capacity.mb = required - 1
    model = Mock()
    monkeypatch.setattr(pipeline, "align_audio_reference", model)
    with pytest.raises(memory.MemoryPressureError) as caught:
        pipeline._align("source", "test", supplied=True, language=language)
    assert caught.value.details["required_mb"] == required
    model.assert_not_called()
    capacity.mb = required
    pipeline._align("source", "test", supplied=True, language=language)
    model.assert_called_once()


def test_failed_audio_decode_reaps_ffmpeg(monkeypatch):
    from io import BytesIO
    child = Mock(stdout=BytesIO(b"x"))
    child.poll.return_value = None
    monkeypatch.setattr(analyzer.subprocess, "Popen", lambda *a, **kw: child)
    with pytest.raises(analyzer.ProcessingError):
        analyzer.loudness_windows("source", 1)
    child.kill.assert_called_once()
    child.wait.assert_called_once()
    assert child.stdout.closed


def test_drop_before_transcription_cleans_clip(tmp_path, monkeypatch, capacity):
    source = tmp_path / "source.wav"
    source.touch()
    monkeypatch.setattr(pipeline, "probe", lambda _: {"duration_seconds": 5})

    def extract(_, clip, *args):
        clip.write_bytes(b"temporary")
        capacity.mb = 400

    monkeypatch.setattr(pipeline, "_extract_canonical_clip", extract)
    monkeypatch.setattr(pipeline, "transcribe", lambda *a, **k: pytest.fail("loaded model"))
    payload = dict(audio_path=source, attempt_dir=tmp_path, start_seconds=0, end_seconds=4,
                   transcription_model="mock-small")
    with pytest.raises(memory.MemoryPressureError) as caught:
        pipeline.process_job(payload, lambda *_: None)
    detail = caught.value.processing_diagnostics["memory"]
    assert detail == dict(available_mb=400, available_bytes=400 * memory.MIB,
                          required_mb=1024, configured_minimum_mb=256,
                          stage="transcription", affected="flow", retryable=True)
    assert list(tmp_path.iterdir()) == [source]


def test_waiting_job_rechecks_after_first_job(monkeypatch, capacity):
    entered, release, waiting = (threading.Event() for _ in range(3))
    calls = []

    def process(payload, report):
        calls.append(payload)
        entered.set()
        assert release.wait(5)
        capacity.mb = 100
        return {}

    def second():
        waiting.set()
        return pipeline.process_job(2, None)

    monkeypatch.setattr(pipeline, "_process_job", process)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(pipeline.process_job, 1, None)
        assert entered.wait(5)
        other = pool.submit(second)
        assert waiting.wait(5)
        release.set()
        first.result(timeout=5)
        with pytest.raises(memory.MemoryPressureError):
            other.result(timeout=5)
    assert calls == [1]


def test_ctc_failure_closes_suspended_decoder(monkeypatch):
    closed = []

    def chunks(_):
        try:
            yield None, 0, 1, 1
        finally:
            closed.append(True)

    monkeypatch.setattr(ctc, "_iter_audio_chunks", chunks)
    with pytest.raises(ctc.AlignmentModelIncompatible) as caught:
        ctc._infer_emissions("unused", None, [1], 2)
    assert caught.value and closed == [True]


def test_optional_separation_pressure_preserves_flow(tmp_path, monkeypatch, capacity):
    source = tmp_path / "song.wav"
    source.touch()
    original = tmp_path / "lyric_reel.mp4"
    (tmp_path / karaoke.separation.CHECKPOINT).touch()
    monkeypatch.setattr(karaoke, "settings", SimpleNamespace(model_dir=tmp_path))
    monkeypatch.setattr(pipeline, "probe", lambda _: {"duration_seconds": 5})
    monkeypatch.setattr(pipeline, "_extract_canonical_clip", lambda *_: None)
    words = [dict(text="hello", start_seconds=0, end_seconds=1, matched=True)]
    monkeypatch.setattr(pipeline, "_align", lambda *a, **kw: (
        [dict(words=words)], dict(model="mock")))

    def render(*args):
        original.write_bytes(b"original")
        return {"path": original}

    monkeypatch.setattr(pipeline, "render", render)
    monkeypatch.setattr(pipeline, "probe_video", lambda _: {"duration_seconds": 4})
    def progress(stage, percent):
        if stage == "karaoke_generation":
            capacity.mb = 300

    result = pipeline.process_job(dict(audio_path=source, attempt_dir=tmp_path,
        start_seconds=0, end_seconds=4, request_id="test", lyrics="hello"), progress)
    assert result["flow_status"] == "completed"
    assert original.read_bytes() == b"original"
    assets = result["karaoke"]
    assert assets["status"] == "failed" and assets["error_code"] == "MEMORY_PRESSURE"
    assert assets["memory"]["stage"] == "vocal_separation"
    assert assets["memory"]["affected"] == "karaoke"
    assert assets["memory"]["retryable"]
    assert not (tmp_path / "instrumental.m4a").exists()
    assert not (tmp_path / "karaoke.mp4").exists()
