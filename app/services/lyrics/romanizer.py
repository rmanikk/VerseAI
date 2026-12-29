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
    "तिमीसँग": "timisanga", "बिताएका": "bitaeka", "पलहरू": "palharu",
    "घामसँग": "ghamsanga", "जुनसँग": "junsanga", "बतासमा": "batasma",
    "बादलमाथि": "badalmathi", "अपूर्णता": "apurnata", "नभए": "nabhaye",
    "म": "ma", "तिमी": "timi", "तिमीलाई": "timilai", "माया": "maya",
    "गर्छु": "garxu", "गर्छ": "garcha", "गर्छौ": "garchhau",
    "छु": "xu", "छ": "chha", "छैन": "chhaina", "छौ": "chhau",
    "मेरो": "mero", "तिम्रो": "timro", "हाम्रो": "hamro",
    "संग": "sanga", "सँग": "sanga", "लाई": "lai", "हो": "ho",
    "हुन्छ": "hunchha", "थियो": "thiyo", "राम्रो": "ramro",
}
_HINDI = {
    "मिलकर": "milkar", "अच्छा": "achha", "लगा": "laga",
    "ऐसा": "aisa", "हँसता": "hansta", "रहूँ": "rahun", "दरअसल": "darasal",
    "इश्क": "ishq", "आती": "aati", "में": "mein", "इंकार": "inkaar",
    "इकरार": "ikraar", "छुपा": "chhupa", "वो": "woh",
    "तुमसे": "tumse", "तुम": "tum", "मुझे": "mujhe", "प्यार": "pyaar",
    "है": "hai", "हूँ": "hoon", "हूं": "hoon", "मैं": "main",
    "तेरा": "tera", "तेरी": "teri", "तुम्हारा": "tumhara",
    "दिल": "dil", "मेरे": "mere", "लिए": "liye", "चाहिए": "chahiye",
    "तुम्हें": "tumhen", "चाहता": "chahta", "चाहती": "chahti",
    "मुझे": "mujhe", "तुम्हारा": "tumhara", "हूं": "hoon",
}
_NEPALI.update({"हामी": "hami", "तपाईं": "tapai", "आँखा": "ankha", "छु": "xu"})


def _script_letter(char):
    return "\u0900" <= char <= "\u097f" and unicodedata.category(char)[0] in "LM"


def _language_code(language):
    lang = str(language or "").lower().replace("_", "-").split("-")[0]
    return {"hindi": "hi", "nepali": "ne"}.get(lang, lang)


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
                # Common Hindi/Nepali spellings omit the final inherent schwa.
                if i < len(normalized) or len(normalized) == 1 or language not in {"hi", "ne"}:
                    value += "a"
            out.append(value)
            continue
        if char in _INDEPENDENT:
            out.append(_INDEPENDENT[char])
        elif char == "ं":
            following = normalized[i + 1:i + 2]
            out.append("m" if following and following in "पफबभम" else "ng" if following and following in "कखगघ" else "n")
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
    lang = _language_code(language)
    text = str(text)
    result, i = [], 0
    while i < len(text):
        if _script_letter(text[i]):
            end = i + 1
            while end < len(text) and (_script_letter(text[end]) or text[end] in "\u200c\u200d"):
                end += 1
            source = text[i:end]
            converted = _devanagari_word(source.replace("\u200c", "").replace("\u200d", ""), lang)
            # Preserve unsupported text instead of emitting a damaged mixture.
            result.append(source if not converted or any(_script_letter(c) for c in converted) else converted)
            i = end
        else:
            result.append(text[i])
            i += 1
    return "".join(result)


def romanize_word(text, language=None, display_text=None):
    """Return one display token and an explicit confidence flag for a source word."""
    source = str(text)
    lang = _language_code(language)
    generated = romanize_text(source, lang)
    shown = str(display_text) if display_text is not None else generated
    spans, current = [], ""
    for char in source + " ":
        if _script_letter(char) or (current and char in "\u200c\u200d"):
            current += char
        elif current:
            spans.append(current)
            current = ""
    lexicon = _NEPALI if lang == "ne" else _HINDI if lang == "hi" else {}
    lexical = all(unicodedata.normalize("NFC", span) in lexicon for span in spans if any(_script_letter(c) for c in span))
    residual = any(_script_letter(c) for c in shown)
    uncertain = bool(spans and (not lexical or residual or lang not in {"hi", "ne"}))
    if not spans:
        shown = source
    if not shown.strip() or len(shown.split()) > 1:
        shown, uncertain = source, True
    return {"romanized_text": shown, "romanization_uncertain": uncertain}


def romanize_segments(segments: list[dict], language: str) -> list[dict]:
    """Return copied ASR segments with `display_text`; never overwrite recognized text."""
    output = []
    for segment in segments:
        item = dict(segment)
        item["original_text"] = str(segment.get("text", ""))
        item["display_text"] = romanize_text(item["original_text"], language)
        item["romanized_text"] = item["display_text"]
        words = []
        for source_word in segment.get("words", []):
            word = dict(source_word)
            word["original_text"] = str(source_word.get("text", ""))
            word["display_text"] = romanize_text(word["original_text"], language)
            word.update(romanize_word(word["original_text"], language, word["display_text"]))
            confidence = word.get("confidence")
            word["uncertain"] = bool(word.get("uncertain") or
                                     (confidence is not None and float(confidence) < 0.45))
            words.append(word)
        item["words"] = words
        output.append(item)
    return output
