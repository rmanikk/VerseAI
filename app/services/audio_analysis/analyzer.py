import json
import subprocess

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
        return {"duration_seconds": duration, "sample_rate": int(audio.get("sample_rate", 0)), "channels": int(audio.get("channels", 0)), "codec": audio.get("codec_name")}
    except FileNotFoundError as exc:
        err = ProcessingError("FFprobe was not found. Install FFmpeg and add its bin folder to PATH."); err.code = "FFMPEG_UNAVAILABLE"; raise err from exc
    except (subprocess.SubprocessError, ValueError, TypeError, KeyError, StopIteration, json.JSONDecodeError) as exc:
        raise ProcessingError("Audio could not be inspected; check the file format and integrity.") from exc


def loudness_windows(path, duration, window=5.0):
    # Decode mono low-rate samples once; bounded by the configured maximum duration.
    cmd = [settings.ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=120, check=True)
    except FileNotFoundError as exc:
        err = ProcessingError("FFmpeg was not found. Install FFmpeg and add its bin folder to PATH."); err.code = "FFMPEG_UNAVAILABLE"; raise err from exc
    except subprocess.SubprocessError as exc:
        raise ProcessingError("FFmpeg could not decode the audio.") from exc
    import array, math
    samples = array.array("h"); samples.frombytes(p.stdout)
    if not samples: raise ProcessingError("Audio contains no decodable samples.")
    per = max(1, int(window * 8000)); out=[]
    for start in range(0, len(samples), per):
        chunk=samples[start:start+per]
        rms=math.sqrt(sum(x*x for x in chunk)/len(chunk))/32768
        out.append({"start_seconds": start/8000, "end_seconds": min(duration,(start+len(chunk))/8000), "rms": rms})
    return out
