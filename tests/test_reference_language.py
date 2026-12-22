import pytest

from app.services.lyrics.language import reference_language, training_coverage
from app.services.synchronization.ctc_aligner import _normalize_word, _iter_audio_chunks


def test_reference_language():
    text = "The morning sun shines through the window and the birds are singing outside"
    assert reference_language(text) == ("en", "lyrics_text")
    assert reference_language(text, "ne-NP", "hi") == ("ne", "explicit")
    assert reference_language("नमस्ते", default="hi") == ("hi", "configured")
    assert reference_language("माया") == (None, "insufficient_text")
    assert training_coverage("zz") == "unverified"
    assert all(training_coverage(code) == "fleurs" for code in ("hi", "ne", "en", "mr"))


def test_source_normalization():
    assert _normalize_word("माया") == "माया"
    assert _normalize_word("L’été!") == "l'été"
    assert _normalize_word("Straße") == "straße"


def test_broken_audio(tmp_path):
    import shutil
    from app.core.config import settings
    if not shutil.which(settings.ffmpeg):
        pytest.skip("FFmpeg is required")
    path = tmp_path / "broken.wav"
    path.write_bytes(b"RIFF invalid")
    with pytest.raises(RuntimeError, match="Could not decode audio"):
        list(_iter_audio_chunks(path))
