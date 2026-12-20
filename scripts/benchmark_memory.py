"""Synthetic, local-only memory/render smoke benchmark. Run with python -m scripts.benchmark_memory."""

import array
import json
import math
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.core.config import settings
from app.services.memory_monitor import StageMonitor
from app.services.pipeline import probe_video
from app.services.synchronization.ctc_aligner import _infer_emissions
from app.services.video_generation.renderer import render


class SyntheticSession:
    """Allocate model-shaped logits without loading or evaluating a real model."""

    def get_inputs(self):
        return [SimpleNamespace(name="audio")]

    def run(self, _outputs, inputs):
        frames = inputs["audio"].shape[1] // 320
        return [np.zeros((1, frames, 10288), dtype=np.float32)]


def main():
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=settings.data_dir) as tmp:
        root = Path(tmp)
        audio = root / "tone.wav"
        with wave.open(str(audio), "wb") as output:
            output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            for second in range(12):
                samples = array.array("h", (int(3000 * math.sin(2 * math.pi * 440 * i / 16000))
                                            for i in range(16000)))
                import sys
                if sys.byteorder != "little":
                    samples.byteswap()
                output.writeframesraw(samples.tobytes())
        karaoke = {"duration_seconds": 3, "segments": [{
            "text": "hello world", "words": [
                {"text": "hello", "start_seconds": .2, "end_seconds": 1.2},
                {"text": "world", "start_seconds": 1.5, "end_seconds": 2.6},
            ],
        }]}
        with StageMonitor() as monitor:
            monitor.mark("synthetic_ctc_projection")
            scores, _, _ = _infer_emissions(audio, SyntheticSession(), [1, 2, 3, 4], 10288)
            del scores
            monitor.mark("procedural_ffmpeg_render")
            video = render(audio, karaoke, root / "reel.mp4", 360, 640, 24, background="procedural")
            monitor.mark("video_probe")
            metadata = probe_video(video["path"])
    print(json.dumps({"scope": "Python RSS excludes FFmpeg and other processes",
                      "ctc": "synthetic logits; no real model inference",
                      "video": metadata, "stages": monitor.stages}, indent=2))


if __name__ == "__main__":
    main()
