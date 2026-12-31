import json
from tests.memory_fixture import ample_memory
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from app.api import routes
from app.core.config import settings
from app.services import karaoke, pipeline, separation


def mixture(path, duration):
    t = np.arange(44100 * duration) / 44100
    samples = (9000 * (np.sin(2*np.pi*330*t) + np.sin(2*np.pi*1800*t))).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 44100, 0, "NONE", ""))
        wav.writeframes(samples.repeat(2).tobytes())


def test_separation_removes_estimated_voice_across_seam(tmp_path):
    class KnownVoice:
        def run(self, names, inputs):
            magnitude = inputs["magnitude"].copy()
            magnitude[:, :, 90:] = 0
            return [magnitude]

    source, output = tmp_path / "mix.wav", tmp_path / "out.wav"
    mixture(source, 9)
    separation.separate(source, output, KnownVoice())
    with wave.open(str(output)) as wav:
        assert wav.getnframes() == 9 * 44100
        samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")[::2]
    spectrum = abs(np.fft.rfft(samples))
    assert spectrum[1800 * 9] > 1e9
    assert spectrum[330 * 9] < spectrum[1800 * 9] * .001


def test_partial_voice_mask_reduces_leakage_without_turning_down_backing(tmp_path):
    class PartialVoice:
        def run(self, names, inputs):
            magnitude = inputs["magnitude"].copy()
            magnitude[:, :, :90] *= .7
            magnitude[:, :, 90:] *= .03
            return [magnitude]

    source, output = tmp_path / "mix.wav", tmp_path / "out.wav"
    mixture(source, 1)
    separation.separate(source, output, PartialVoice())
    with wave.open(str(output)) as wav:
        samples = np.frombuffer(wav.readframes(44100), "<i2")[::2]
    gain = abs(np.fft.rfft(samples)) / (9000 * 44100 / 2)
    # The previous linear subtraction left 30% voice and 97% backing.
    assert .14 < gain[330] < .16
    assert .96 < gain[1800] < .98


@pytest.mark.skipif(not shutil.which(settings.ffmpeg), reason="FFmpeg required")
@pytest.mark.parametrize("language,tokens", [
    ("en", ["summer", "summer"]), ("hi", ["मिलकर", "मिलकर"]), ("ne", ["तिमीलाई", "तिमीलाई"])])
def test_decoded_sweep_in_both_videos(tmp_path, language, tokens):
    source = tmp_path / "mix.wav"
    mixture(source, 2)
    flow, video = tmp_path / "lyric_reel.mp4", tmp_path / "karaoke.mp4"
    words = [dict(text=t, start_seconds=a, end_seconds=b)
             for t, (a, b) in zip(tokens, [(.2, .8), (.8, 1.4)])]
    data = dict(language=language, duration_seconds=2,
                segments=[dict(text=" ".join(tokens), words=words)])
    pipeline.render(source, data, flow, 360, 640, 30)
    backing = tmp_path / "instrumental.m4a"
    subprocess.run([settings.ffmpeg, "-v", "error", "-i", str(source), "-af",
                    "highpass=f=1300", "-c:a", "aac", str(backing)], check=True)
    karaoke.remux(flow, backing, video)

    def frames(path):
        raw = subprocess.check_output([settings.ffmpeg, "-v", "error", "-i", str(path),
            "-vf", "crop=360:120:0:260", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        return np.frombuffer(raw, np.uint8).reshape(60, 120, 360, 3)

    decoded = frames(flow)
    assert np.array_equal(decoded, frames(video))
    assert stream(flow, "a") != stream(video, "a") == stream(backing, "a")
    cyan = decoded[..., 2].astype(np.int16) - decoded[..., 0]
    for row in [cyan] if language == "en" else np.split(cyan, 2, axis=1):
        left, right = np.split(row, 2, axis=2)
        for side, onset in [(left, 6), (right, 24)]:
            area = (side > 60).sum(axis=(1, 2))
            assert area[:onset].max() < 5
            assert 0 < area[onset+4] < area[onset+9] < area[onset+15]
            assert area[onset+18:54].min() > area[onset+9] * .5
        assert (row[12:54].max(axis=(1, 2)) > 60).all()


def stream(path, kind):
    return subprocess.check_output([settings.ffmpeg, "-v", "error", "-i", str(path),
                                    "-map", "0:" + kind, "-c", "copy", "-f", "hash", "-"])


def test_sustained_mask_dip_reduces_residual_without_suppressing_transients():
    mask = np.array([[.85, .50, .85], [.03, .03, .03], [0., .6, 0.]], dtype="f")
    previous = (1 - mask) * (1 - mask**2)
    separation.refine_mask(mask)
    residual = 1 - mask
    assert residual[0, 1] < .8 * previous[0, 1]
    assert np.allclose(residual[1:], previous[1:])


@pytest.mark.skipif(not (settings.model_dir / separation.CHECKPOINT).exists(), reason="UMX required")
@ample_memory
def test_real_expanded_flow_and_karaoke(tmp_path, monkeypatch):
    source = tmp_path / "mix.wav"
    mixture(source, 24)
    line = dict(text="summer", start_seconds=10., end_seconds=14., confidence=.95)
    monkeypatch.setattr(pipeline, "_select_transcription",
                        lambda *a: ([dict(line, words=[line])], {"detected_language": "en"}))
    monkeypatch.setattr(pipeline, "_transcribe", lambda *a, **kw: ([], {}))
    def unavailable(*a, **kw):
        raise pipeline.AlignmentModelUnavailable("use evidence")
    monkeypatch.setattr(pipeline, "_align", unavailable)
    measured = []
    extract = pipeline._extract_canonical_clip

    def capture(source, clip, offset, duration):
        extract(source, clip, offset, duration)
        with wave.open(str(clip)) as wav:
            measured.append(wav.getnframes() / wav.getframerate())

    monkeypatch.setattr(pipeline, "_extract_canonical_clip", capture)
    result = pipeline.process_job(dict(audio_path=str(source), attempt_dir=str(tmp_path),
        request_id="expanded", synchronization_offset_ms=0, width=360, height=640, fps=24),
        lambda *args: None)
    assert result["karaoke"]["status"] == "completed"
    flow, video = tmp_path / "lyric_reel.mp4", tmp_path / "karaoke.mp4"
    info, other = pipeline.probe_video(flow), pipeline.probe_video(video)
    print("selection", result["selected_section"]["duration_seconds"], "PCM", measured,
          "Flow", info, "Karaoke", other)
    assert measured == [15]
    assert info["duration_seconds"] == other["duration_seconds"] == 15
    assert info["frame_count"] == other["frame_count"] == "360"
    assert stream(flow, "v") == stream(video, "v")
    assert stream(flow, "a") != stream(video, "a") == stream(tmp_path / "instrumental.m4a", "a")
    word = result["lyrics"]["segments"][0]["words"][0]
    assert (word["start_seconds"], word["original_start_seconds"]) == (5.5, 10)


@pytest.mark.skipif(not (shutil.which(settings.ffmpeg) and shutil.which(settings.ffprobe)),
                    reason="FFmpeg required")
@pytest.mark.parametrize("failure", [None, "instrumental", "video"])
@ample_memory
def test_flow_assets(tmp_path, monkeypatch, failure):
    if failure != "instrumental" and not (settings.model_dir / separation.CHECKPOINT).exists():
        pytest.skip("Install the optional UMX-HQ checkpoint for real inference")
    source = tmp_path / "mix.wav"
    mixture(source, 3)
    original = tmp_path / "lyric_reel.mp4"
    def fail(*args):
        raise RuntimeError("simulated failure")
    if failure:
        monkeypatch.setattr(karaoke, "_instrumental" if failure == "instrumental" else "remux", fail)
    words = [dict(text=text, start_seconds=a, end_seconds=b, confidence=.95)
             for text, a, b in [("red", .2, .7), ("blue", .7, 1.5)]]
    segment = dict(text="red blue", words=words, start_seconds=.2, end_seconds=1.5)
    monkeypatch.setattr(pipeline, "_transcribe", lambda *a, **kw: ([segment], {"detected_language": "en"}))
    def unavailable(*args, **kwargs):
        raise pipeline.AlignmentModelUnavailable("exercise ASR timing fallback")
    monkeypatch.setattr(pipeline, "_align", unavailable)
    before = []
    def progress(stage, percent):
        if stage == "karaoke_generation":
            before.append(original.read_bytes())
    result = pipeline.process_job(dict(audio_path=str(source), attempt_dir=str(tmp_path),
                                       request_id="demo", start_seconds=.5, end_seconds=2.5,
                                       synchronization_offset_ms=0, width=360, height=640, fps=24), progress)
    assets = result["karaoke"]
    assert result["flow_status"] == "completed"
    assert original.read_bytes() == before[0]
    assert json.loads((tmp_path / "karaoke.json").read_text("utf8")) == result["lyrics"]
    assert result["lyrics"]["segments"][0]["words"][1]["original_start_seconds"] == .7
    assert result["video"]["duration_seconds"] == pytest.approx(3, abs=.05)
    assert "0:00:00.70,0:00:01.50" in original.with_suffix(".ass").read_text("utf8")
    if failure:
        assert assets["failed_stage"] == failure and "video" not in assets
        assert ("instrumental" in assets) == (failure == "video")
        return
    assert assets["status"] == "completed"
    video = tmp_path / "karaoke.mp4"
    assert stream(original, "v") == stream(video, "v")
    assert stream(original, "a") != stream(video, "a") == stream(tmp_path / "instrumental.m4a", "a")
    row = dict(status="COMPLETED", result=json.dumps(result), payload=json.dumps(dict(attempt_dir=str(tmp_path))))
    monkeypatch.setattr(routes.manager, "get", lambda key: row)
    response = routes.get_result("id")
    assert response["video"]["user_visible"]
    assert response["karaoke"]["video"]["user_visible"]
    assert not response["karaoke"]["instrumental"]["user_visible"]
    for key in karaoke.ASSETS:
        assert routes.get_result("id")["karaoke"][key]["download_url"].endswith("/karaoke/" + key)
        assert Path(routes.get_karaoke_asset("id", key).path).is_file()
    with pytest.raises(HTTPException) as error:
        routes.get_karaoke_asset("id", "selected_audio.wav")
    assert error.value.status_code == 404
