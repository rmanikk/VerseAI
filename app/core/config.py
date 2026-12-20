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


def _env_bool(name: str, default: bool) -> bool:
    value=os.getenv(name)
    if value is None: return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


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
    transcription_model: str = os.getenv("VERSEAI_WHISPER_MODEL", "tiny")
    transcription_compute_type: str = os.getenv("VERSEAI_WHISPER_COMPUTE_TYPE", "int8")
    whisper_beam_size: int = int(os.getenv("VERSEAI_WHISPER_BEAM_SIZE", "1"))
    whisper_best_of: int = int(os.getenv("VERSEAI_WHISPER_BEST_OF", "1"))
    keep_models_loaded: bool = _env_bool("VERSEAI_KEEP_MODELS_LOADED", False)
    alignment_chunk_seconds: int = int(os.getenv("VERSEAI_ALIGNMENT_CHUNK_SECONDS", "10"))
    alignment_overlap_seconds: int = int(os.getenv("VERSEAI_ALIGNMENT_OVERLAP_SECONDS", "2"))
    alignment_max_emission_mb: int = int(os.getenv("VERSEAI_ALIGNMENT_MAX_EMISSION_MB", "128"))
    alignment_cpu_threads: int = int(os.getenv("VERSEAI_ALIGNMENT_CPU_THREADS", "1"))
    ffmpeg_threads: int = int(os.getenv("VERSEAI_FFMPEG_THREADS", "1"))
    min_available_memory_mb: int = int(os.getenv("VERSEAI_MIN_AVAILABLE_MEMORY_MB", "256"))
    verify_with_whisper: bool = _env_bool("VERSEAI_VERIFY_WITH_WHISPER", False)
    whisper_temperature: float = float(os.getenv("VERSEAI_WHISPER_TEMPERATURE", "0"))
    whisper_no_speech_threshold: float = float(os.getenv("VERSEAI_WHISPER_NO_SPEECH_THRESHOLD", "0.6"))
    whisper_log_prob_threshold: float = float(os.getenv("VERSEAI_WHISPER_LOG_PROB_THRESHOLD", "-1"))
    whisper_condition_on_previous_text: bool = _env_bool("VERSEAI_WHISPER_CONDITION_ON_PREVIOUS_TEXT", False)
    language: str = os.getenv("VERSEAI_DEFAULT_LANGUAGE", "")
    synchronization_offset_ms: float = float(os.getenv("VERSEAI_SYNC_OFFSET_MS", "0"))
    uncertain_word_threshold: float = float(os.getenv("VERSEAI_UNCERTAIN_WORD_THRESHOLD", "0.45"))
    alignment_model_path: Path = _config_path(
        "VERSEAI_ALIGNMENT_MODEL_PATH",
        ROOT / "models" / "alignment" / "mimia-student-aligner" / "student-s6-r4fix.int8.onnx",
    )
    alignment_tokens_path: Path = _config_path(
        "VERSEAI_ALIGNMENT_TOKENS_PATH",
        ROOT / "models" / "alignment" / "omnilingual" / "tokens.txt",
    )
    alignment_min_token_posterior: float = float(os.getenv("VERSEAI_ALIGNMENT_MIN_TOKEN_POSTERIOR", "0.15"))
    alignment_min_word_margin: float = float(os.getenv("VERSEAI_ALIGNMENT_MIN_WORD_MARGIN", "0.02"))
    alignment_max_audio_seconds: int = int(os.getenv("VERSEAI_ALIGNMENT_MAX_AUDIO_SECONDS", "420"))
    video_width: int = int(os.getenv("VERSEAI_VIDEO_WIDTH", "720"))
    video_height: int = int(os.getenv("VERSEAI_VIDEO_HEIGHT", "1280"))
    video_fps: int = int(os.getenv("VERSEAI_VIDEO_FPS", "30"))
    video_font: str = os.getenv("VERSEAI_VIDEO_FONT", "Inter")
    devanagari_font_path: Path | None = _config_path("VERSEAI_DEVANAGARI_FONT_PATH", ROOT / "fonts" / "NotoSansDevanagari.ttf") if os.getenv("VERSEAI_DEVANAGARI_FONT_PATH") else None
    background_provider: str = os.getenv("VERSEAI_BACKGROUND_PROVIDER", "procedural")
    background_model_path: Path = _config_path("VERSEAI_BACKGROUND_MODEL_PATH", ROOT/"models"/"anime-background")
    background_fallback: bool = _env_bool("VERSEAI_BACKGROUND_FALLBACK", True)
    background_steps: int = int(os.getenv("VERSEAI_BACKGROUND_STEPS", "2"))
    background_guidance_scale: float = float(os.getenv("VERSEAI_BACKGROUND_GUIDANCE_SCALE", "0"))
    background_license_note: str = os.getenv("VERSEAI_BACKGROUND_LICENSE_NOTE", "")
    worker_poll_seconds: float = float(os.getenv("VERSEAI_WORKER_POLL_SECONDS", "1"))


settings = Settings()
