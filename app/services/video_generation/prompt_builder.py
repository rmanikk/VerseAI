"""Song context to image prompts; uses no LLM and never sends lyric text to a model."""

import re


_MOOD_TERMS = {
    "love": ("love", "maya", "pyaar", "prem", "heart", "romance", "kiss"),
    "sad": ("sad", "tears", "lonely", "goodbye", "broken", "pain", "dukha"),
    "rain": ("rain", "storm", "cloud", "ocean", "sea", "pani", "barsa"),
    "night": ("night", "moon", "midnight", "stars", "raat", "jun"),
    "happy": ("happy", "smile", "sunshine", "joy", "beautiful", "khusi"),
    "party": ("party", "tonight", "dance", "fire", "club", "nach"),
    "calm": ("peace", "calm", "breathe", "slow", "dream", "silence", "shanta"),
}
_SCENES = {
    "love": "quiet romantic anime scenery, warm sunset light, distant silhouettes only",
    "sad": "melancholic anime landscape, misty blue hour, gentle rain and reflective streets",
    "rain": "rainy anime city at night, wet reflections, soft lanterns and cinematic haze",
    "night": "dreamy anime night sky, deep indigo clouds, delicate stars and a glowing moon",
    "happy": "bright anime mountain meadow at golden hour, fresh breeze and soft wildflowers",
    "party": "energetic anime-inspired neon cityscape, dynamic colored light trails, no people in focus",
    "calm": "peaceful anime nature scene, quiet lake, layered hills and soft morning clouds",
    "default": "cinematic anime-inspired mountain sunset, dreamy layered clouds and atmospheric light",
}


def choose_mood(karaoke):
    requested = str(karaoke.get("mood") or "").strip().lower()
    if requested in _SCENES:
        return requested
    text = " ".join(
        str(segment.get("display_text", segment.get("text", "")))
        for segment in karaoke.get("segments", [])
    ).lower()
    scores = {mood: sum(len(re.findall(rf"\b{re.escape(term)}\b", text)) for term in terms) for mood, terms in _MOOD_TERMS.items()}
    if max(scores.values(), default=0):
        return max(scores, key=scores.get)
    section = karaoke.get("selected_section") or {}
    energy = float((section.get("metadata") or {}).get("normalized_energy", 0.0) or 0.0)
    return "party" if energy > 0.75 else "calm" if energy < 0.25 else "default"


def build_image_prompt(karaoke, visual_instructions=None):
    mood = choose_mood(karaoke)
    language = (karaoke.get("language") or {}).get("detected") or "unspecified language"
    section = karaoke.get("selected_section") or {}
    duration = float(karaoke.get("duration_seconds", 0.0) or 0.0)
    instructions = re.sub(r"[\x00-\x1f\x7f]", " ", str(visual_instructions or ""))[:500].strip()
    scene = _SCENES[mood]
    prompt = (
        "Vertical 9:16 premium cinematic anime-inspired background illustration, "
        f"{scene}, mood {mood}, song language context {language}, "
        f"short music passage {duration:.1f} seconds, selected original-song section "
        f"{float(section.get('start_seconds', karaoke.get('source_start_seconds', 0.0)) or 0.0):.1f} seconds, "
        "beautiful detailed environment, atmospheric depth, polished color grading, "
        "uncluttered lower-center negative space reserved for readable lyrics, "
        "no text, no letters, no subtitles, no logos, no watermark."
    )
    if instructions:
        prompt += f" Visual direction from admin: {instructions}."
    return {"prompt_version": "1.0", "mood": mood, "prompt": prompt, "negative_prompt": "text, typography, letters, captions, logos, watermark, UI, low contrast lyric area, blurry, malformed anatomy"}
