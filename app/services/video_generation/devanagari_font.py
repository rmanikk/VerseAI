"""Locate a font face with the glyphs required for the original lyric script."""

import os
from pathlib import Path

from fontTools.ttLib import TTCollection, TTFont, TTLibError

from app.core.config import settings


class DevanagariFontError(RuntimeError):
    code = "DEVANAGARI_FONT_UNAVAILABLE"


def _candidates():
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    return [windows / "Nirmala.ttc", windows / "Nirmala.ttf", windows / "Mangal.ttf",
            Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"),
            Path("/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.otf"),
            Path("/usr/local/share/fonts/NotoSansDevanagari-Regular.ttf")]


def find_devanagari_font(text):
    """Return the file, collection face index and family after checking its cmap."""
    required = {ord(c) for c in text if "\u0900" <= c <= "\u097f" or c.isascii() and c.isalpha()}
    candidates = [settings.devanagari_font_path] if settings.devanagari_font_path else _candidates()
    for path in candidates:
        if not path or not Path(path).is_file():
            continue
        path = Path(path)
        fonts = []
        try:
            if path.suffix.lower() in {".ttc", ".otc"}:
                collection = TTCollection(str(path), lazy=True)
                fonts = collection.fonts
            else:
                fonts = [TTFont(str(path), lazy=True)]
            for index, font in enumerate(fonts):
                cmap = font.getBestCmap() or {}
                family = font["name"].getBestFamilyName()
                if family and required.issubset(cmap):
                    return {"path": path, "index": index, "family": family}
        except (OSError, TTLibError, KeyError):
            continue
        finally:
            for font in fonts:
                font.close()
    raise DevanagariFontError(
        "No Devanagari font covers the lyrics. Install Noto Sans Devanagari or set "
        "VERSEAI_DEVANAGARI_FONT_PATH to a compatible TTF, OTF or TTC font file."
    )
