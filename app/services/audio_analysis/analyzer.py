import array
import json
import math
import subprocess
import sys
import threading

from app.core.config import settings


class ProcessingError(Exception):
    code = "AUDIO_INVALID"


def probe(path):
    cmd = [settings.ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True)
        data = json.loads(result.stdout)
        audio = next(s for s in data["streams"] if s.get("codec_type") == "audio")
        duration = float(audio.get("duration") or data["format"].get("duration"))
        if duration <= 0 or duration > settings.max_audio_seconds:
            raise ProcessingError(f"Audio duration must be between 0 and {settings.max_audio_seconds} seconds.")
        return {"duration_seconds": duration, "sample_rate": int(audio.get("sample_rate", 0)),
                "channels": int(audio.get("channels", 0)), "codec": audio.get("codec_name")}
    except FileNotFoundError as exc:
        error = ProcessingError("FFprobe was not found. Install FFmpeg and add its bin folder to PATH.")
        error.code = "FFMPEG_UNAVAILABLE"
        raise error from exc
    except (subprocess.SubprocessError, ValueError, TypeError, KeyError, StopIteration) as exc:
        raise ProcessingError("Audio could not be inspected; check the file format and integrity.") from exc


def loudness_windows(path, duration, window=5.0):
    """Analyze bounded PCM windows without capturing a full decoded song."""
    cmd = [settings.ffmpeg, "-v", "error", "-threads", str(max(1, settings.ffmpeg_threads)),
           "-i", str(path), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        error = ProcessingError("FFmpeg was not found. Install it and add it to PATH.")
        error.code = "FFMPEG_UNAVAILABLE"
        raise error from exc
    timer = threading.Timer(120, process.kill)
    timer.daemon = True
    timer.start()
    per = max(1, min(int(window * 8000), 8000 * 30))
    out, start = [], 0
    try:
        with process.stdout:
            while data := process.stdout.read(per * 2):
                if len(data) % 2:
                    raise ProcessingError("Decoded audio contains an incomplete sample.")
                chunk = array.array("h")
                chunk.frombytes(data)
                if sys.byteorder != "little":
                    chunk.byteswap()
                if start + len(chunk) > (settings.max_audio_seconds + 1) * 8000:
                    raise ProcessingError("Decoded audio exceeds the configured duration limit.")
                rms = math.sqrt(sum(x*x for x in chunk) / len(chunk)) / 32768
                peak = max(abs(x) for x in chunk) / 32768
                out.append({"start_seconds": start / 8000,
                            "end_seconds": min(duration, (start + len(chunk)) / 8000),
                            "rms": rms, "peak": peak})
                start += len(chunk)
        if process.wait(timeout=5) != 0 or not out:
            raise ProcessingError("FFmpeg could not decode the audio.")
    finally:
        timer.cancel()
        if process.poll() is None:
            process.kill()
        process.wait()
    return out
