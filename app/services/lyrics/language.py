"""Advisory language metadata for supplied text. CTC always uses the original script."""

from functools import lru_cache


# Base codes from https://huggingface.co/datasets/google/fleurs/raw/main/README.md
FLEURS = frozenset("""
af am ar as ast az be bg bn bs ca ceb ckb cmn cs cy da de el en es et fa ff fi
fil fr ga gl gu ha he hi hr hu hy id ig is it ja jv ka kam kea kk km kn ko ky lb
lg ln lo lt luo lv mi mk ml mn mr ms mt my nb ne nl nso ny oc om or pa pl ps pt
ro ru sd sk sl sn so sr sv sw ta te tg th tr uk umb ur uz vi wo xh yo yue zu
""".split())


@lru_cache(maxsize=1)
def _factory():
    from langdetect.detector_factory import DetectorFactory, PROFILES_DIRECTORY
    factory = DetectorFactory()
    factory.seed = 0
    factory.load_profile(PROFILES_DIRECTORY)
    return factory


def reference_language(text, hint=None, default=None):
    for source, value in (("explicit", hint), ("configured", default)):
        code = str(value or "").strip().lower().replace("_", "-").split("-")[0]
        if code and code not in {"auto", "und"}:
            code = {"hindi": "hi", "nepali": "ne", "english": "en"}.get(code, code)
            return code, source
        if code:
            break
    if sum(c.isalpha() for c in text) < 20:
        return None, "insufficient_text"
    try:
        from langdetect.lang_detect_exception import LangDetectException
        detector = _factory().create()
    except ImportError:
        return None, "detector_unavailable"
    detector.append(text)
    try:
        candidates = detector.get_probabilities()
    except LangDetectException:
        return None, "undetermined"
    if candidates and candidates[0].prob >= 0.90:
        return candidates[0].lang.split("-")[0], "lyrics_text"
    return None, "ambiguous_text"


def training_coverage(language):
    if not language:
        return "unknown"
    return "fleurs" if language in FLEURS else "unverified"
