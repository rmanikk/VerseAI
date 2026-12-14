import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


ROOT = Path(__file__).resolve().parents[2]
if load_dotenv is not None:
    load_dotenv(ROOT / ".env")


def _config_path(name: str, default: Path) -> Path:
    path=Path(os.getenv(name,str(default))).expanduser()
    return path if path.is_absolute() else (ROOT/path).resolve()


def _service_token() -> str:
    token=os.getenv("VERSEAI_SERVICE_TOKEN", "")
    if len(token)<32 or token.startswith("replace-with-"):
        return ""
    return token


@dataclass(frozen=True)
class Settings:
    service_token: str = _service_token()
    data_dir: Path = _config_path("VERSEAI_DATA_DIR",ROOT/"temp")
    database_path: Path = _config_path("VERSEAI_DATABASE_PATH",ROOT/"temp"/"verseai.sqlite3")
    model_dir: Path = _config_path("VERSEAI_MODEL_DIR",ROOT/"models")
    max_upload_bytes: int = int(os.getenv("VERSEAI_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
    max_audio_seconds: int = int(os.getenv("VERSEAI_MAX_AUDIO_SECONDS", "900"))
    max_concurrent_jobs: int = int(os.getenv("VERSEAI_MAX_CONCURRENT_JOBS", "1"))
    job_retention_hours: int = int(os.getenv("VERSEAI_JOB_RETENTION_HOURS", "72"))
    ffmpeg: str = os.getenv("VERSEAI_FFMPEG", "ffmpeg")
    ffprobe: str = os.getenv("VERSEAI_FFPROBE", "ffprobe")
    transcription_model: str = os.getenv("VERSEAI_WHISPER_MODEL", "small")
    transcription_compute_type: str = os.getenv("VERSEAI_WHISPER_COMPUTE_TYPE", "int8")
    language: str = os.getenv("VERSEAI_DEFAULT_LANGUAGE", "")
    video_width: int = int(os.getenv("VERSEAI_VIDEO_WIDTH", "720"))
    video_height: int = int(os.getenv("VERSEAI_VIDEO_HEIGHT", "1280"))
    video_fps: int = int(os.getenv("VERSEAI_VIDEO_FPS", "30"))
    video_font: str = os.getenv("VERSEAI_VIDEO_FONT", "")
    worker_poll_seconds: float = float(os.getenv("VERSEAI_WORKER_POLL_SECONDS", "1"))


settings = Settings()
