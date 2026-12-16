"""Readable Latin display text for Nepali/Hindi lyrics, separate from ASR text.

This is deterministic orthographic romanization with a small colloquial lexicon,
not machine translation. Unrecognized English text is preserved verbatim.
"""

import re
import unicodedata


_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l", "ड़": "r",
    "ढ़": "rh", "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z",
    "फ़": "f",
}
_INDEPENDENT = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u",
    "ऊ": "uu", "ऋ": "ri", "ॠ": "ri", "ए": "e", "ऐ": "ai",
    "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e", "ॐ": "om",
}
_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ii", "ु": "u", "ू": "uu",
    "ृ": "ri", "ॄ": "ri", "े": "e", "ै": "ai", "ो": "o",
    "ौ": "au", "ॅ": "e", "ॉ": "o",
}
_NEPALI = {
    "म": "ma", "तिमी": "timi", "तिमीलाई": "timilai", "माया": "maya",
    "गर्छु": "garxu", "गर्छ": "garcha", "गर्छौ": "garchhau",
    "छु": "xu", "छ": "chha", "छैन": "chhaina", "छौ": "chhau",
    "मेरो": "mero", "तिम्रो": "timro", "हाम्रो": "hamro",
    "संग": "sanga", "सँग": "sanga", "लाई": "lai", "हो": "ho",
    "हुन्छ": "hunchha", "थियो": "thiyo", "राम्रो": "ramro",
}
_HINDI = {
    "तुमसे": "tumse", "तुम": "tum", "मुझे": "mujhe", "प्यार": "pyaar",
    "है": "hai", "हूँ": "hoon", "हूं": "hoon", "मैं": "main",
    "तेरा": "tera", "तेरी": "teri", "तुम्हारा": "tumhara",
    "दिल": "dil", "मेरे": "mere", "लिए": "liye", "चाहिए": "chahiye",
}
_TOKEN = re.compile(r"[\u0900-\u097F\u1CD0-\u1CFF\uA8E0-\uA8FF]+|[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\w\s]+|\s+", re.UNICODE)


def _devanagari_word(word: str, language: str) -> str:
    lexicon = _NEPALI if language == "ne" else _HINDI if language == "hi" else {}
    normalized = unicodedata.normalize("NFC", word)
    if normalized in lexicon:
        return lexicon[normalized]

    out = []
    i = 0
    while i < len(normalized):
        char = normalized[i]
        pair = normalized[i:i + 2]
        if pair in _CONSONANTS:
            char = pair
            i += 1
        if char in _CONSONANTS:
            value = _CONSONANTS[char]
            i += 1
            if i < len(normalized) and normalized[i] in _MATRAS:
                value += _MATRAS[normalized[i]]
                i += 1
            elif i < len(normalized) and normalized[i] == "्":
                i += 1
            else:
                value += "a"
            out.append(value)
            continue
        if char in _INDEPENDENT:
            out.append(_INDEPENDENT[char])
        elif char == "ं":
            out.append("n")
        elif char == "ँ":
            out.append("n")
        elif char == "ः":
            out.append("h")
        elif char in "़्":
            pass
        else:
            out.append(char)
        i += 1

    result = "".join(out).lower()
    # Colloquial Nepali commonly omits academic vowel-length doubling.
    if language == "ne":
        result = result.replace("aa", "a").replace("ii", "i").replace("uu", "u")
    return result.replace("jnya", "gya")


def romanize_text(text: str, language: str | None) -> str:
    """Romanize Devanagari spans while leaving Latin text, spacing and punctuation intact."""
    lang = str(language or "").lower().replace("_", "-").split("-")[0]
    result = []
    for token in _TOKEN.findall(str(text)):
        if any("\u0900" <= char <= "\u097f" for char in token):
            result.append(_devanagari_word(token, lang))
        else:
            result.append(token)
    return "".join(result)


def romanize_segments(segments: list[dict], language: str) -> list[dict]:
    """Return copied ASR segments with `display_text`; never overwrite recognized text."""
    output = []
    for segment in segments:
        item = dict(segment)
        item["original_text"] = str(segment.get("text", ""))
        item["display_text"] = romanize_text(item["original_text"], language)
        words = []
        for source_word in segment.get("words", []):
            word = dict(source_word)
            word["original_text"] = str(source_word.get("text", ""))
            word["display_text"] = romanize_text(word["original_text"], language)
            confidence = word.get("confidence")
            word["uncertain"] = confidence is not None and float(confidence) < 0.45
            words.append(word)
        item["words"] = words
        output.append(item)
    return output
