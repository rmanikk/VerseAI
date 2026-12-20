from pathlib import Path
import hashlib
import random

from PIL import Image, ImageDraw, ImageFilter, ImageStat


PALETTES = {
    "night": ((5, 9, 28), (20, 22, 66), (139, 116, 255)),
    "sad": ((7, 17, 35), (20, 48, 69), (104, 205, 225)),
    "love": ((35, 8, 37), (83, 19, 59), (255, 130, 173)),
    "happy": ((36, 20, 9), (105, 56, 19), (255, 205, 105)),
    "party": ((20, 5, 35), (72, 12, 91), (255, 76, 183)),
    "calm": ((5, 24, 30), (13, 62, 68), (91, 224, 192)),
    "focus": ((5, 13, 27), (14, 39, 65), (93, 204, 239)),
    "rain": ((6, 18, 34), (22, 43, 71), (123, 177, 235)),
    "default": ((6, 13, 30), (23, 31, 62), (111, 190, 235)),
}

KEYWORDS = {
    "night": ("night", "dark", "moon", "midnight", "stars"),
    "sad": ("sad", "tears", "lonely", "goodbye", "broken", "pain"),
    "love": ("love", "heart", "kiss", "forever", "together", "baby"),
    "happy": ("happy", "smile", "sunshine", "joy", "beautiful", "dance"),
    "party": ("party", "tonight", "dance", "fire", "club", "wild"),
    "calm": ("peace", "calm", "breathe", "slow", "dream", "silence"),
    "focus": ("focus", "work", "study", "concentrate", "mind", "clear"),
    "rain": ("rain", "storm", "cloud", "weather", "ocean", "sea"),
}


def _generate_procedural_background(karaoke, width, height, output_path):
    text = " ".join(
        str(segment.get("text", ""))
        for segment in karaoke.get("segments", [])
    ).lower()

    requested_mood = str(karaoke.get("mood") or "").strip().lower()
    mood = requested_mood if requested_mood in PALETTES else "default"

    if mood == "default":
        scores = {
            name: sum(text.count(word) for word in words)
            for name, words in KEYWORDS.items()
        }
        if max(scores.values(), default=0) > 0:
            mood = max(scores, key=scores.get)

    top, bottom, accent = PALETTES[mood]

    seed = int(hashlib.sha256(
        f"{mood}:{text}".encode("utf-8")
    ).hexdigest()[:16], 16)
    rng = random.Random(seed)

    # Smooth cinematic vertical gradient.
    image = Image.new("RGB", (width, height))
    pixels = image.load()

    for y in range(height):
        t = y / max(1, height - 1)
        t = t * t * (3 - 2 * t)
        color = tuple(
            int(top[i] * (1 - t) + bottom[i] * t)
            for i in range(3)
        )
        for x in range(width):
            pixels[x, y] = color

    image = image.convert("RGBA")

    # Large soft atmospheric light blooms.
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)

    for _ in range(7):
        x = rng.randint(-width // 3, width + width // 3)
        y = rng.randint(-height // 4, height + height // 4)
        radius = rng.randint(width // 5, width // 2)
        alpha = rng.randint(15, 38)

        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=(*accent, alpha),
        )

    glow = glow.filter(ImageFilter.GaussianBlur(max(24, width // 5)))
    image = Image.alpha_composite(image, glow)

    # Fine atmospheric particles and restrained light trails.
    details = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(details)

    for _ in range(85):
        x = rng.randint(0, width)
        y = rng.randint(0, height)
        radius = rng.choice((1, 1, 2, 2, 3))
        alpha = rng.randint(25, 95)

        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=(225, 240, 255, alpha),
        )

    for _ in range(9):
        x = rng.randint(-width // 2, width)
        y = rng.randint(0, height)
        length = rng.randint(width // 5, width)
        draw.line(
            (x, y, x + length, y - rng.randint(15, 100)),
            fill=(*accent, rng.randint(8, 24)),
            width=rng.choice((1, 2)),
        )

    details = details.filter(ImageFilter.GaussianBlur(2))
    image = Image.alpha_composite(image, details)

    # Dark vignette around the edges.
    vignette = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vignette)

    for inset in range(0, max(1, width // 2), max(1, width // 18)):
        alpha = int(65 * (1 - inset / max(1, width // 2)))
        vd.rounded_rectangle(
            (inset, inset, width - inset, height - inset),
            radius=max(8, width // 10),
            outline=(0, 3, 13, alpha),
            width=max(2, width // 70),
        )

    vignette = vignette.filter(ImageFilter.GaussianBlur(width // 16))
    image = Image.alpha_composite(image, vignette)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(
        output_path,
        quality=95,
        optimize=True,
    )

    # ASS uses BGR colour ordering.
    accent_ass = (
        f"&H00{accent[2]:02X}{accent[1]:02X}{accent[0]:02X}"
    )

    return output_path, accent_ass, mood


def _add_adaptive_lyric_panel(path, width, height, accent):
    with Image.open(path) as source:
        image = source.convert("RGBA")
    region = image.crop((int(width * .08), int(height * .48), int(width * .92), int(height * .82)))
    statistics = ImageStat.Stat(region.convert("L"))
    average_luma = statistics.mean[0]
    texture = statistics.stddev[0]
    opacity = 112 if average_luma > 130 else 102 if texture > 42 else 78

    panel = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(panel)
    bounds = (int(width * .045), int(height * .47), int(width * .955), int(height * .83))
    draw.rounded_rectangle(
        bounds,
        radius=max(20, width // 14),
        fill=(3, 7, 18, opacity),
        outline=(*accent, 62 if average_luma > 110 or texture > 35 else 24),
        width=max(1, width // 360),
    )
    panel = panel.filter(ImageFilter.GaussianBlur(max(1, width // 500)))
    Image.alpha_composite(image, panel).convert("RGB").save(path, quality=95, optimize=True)
    return {
        "mean_luminance": round(average_luma, 1),
        "background_texture": round(texture, 1),
        "lyric_panel_opacity": opacity,
        "readability_mode": "strong_panel" if opacity >= 102 else "soft_panel",
    }


def _lightweight_procedural(karaoke, width, height, output_path):
    small_width, small_height = max(64, width // 3), max(112, height // 3)
    path, _, mood = _generate_procedural_background(karaoke, small_width, small_height, output_path)
    readability = _add_adaptive_lyric_panel(path, small_width, small_height, PALETTES.get(mood, PALETTES["default"])[2])
    with Image.open(path) as source:
        image = source.resize((width, height), Image.Resampling.BICUBIC)
    image.save(path, format="JPEG", quality=92)
    return path, mood, readability


def generate_background(karaoke, width, height, output_path, provider=None, visual_instructions=None):
    from app.core.config import settings
    from app.services.video_generation.prompt_builder import build_image_prompt

    requested_provider = provider or settings.background_provider
    context = build_image_prompt(karaoke, visual_instructions)
    mood = context["mood"]
    styled = dict(karaoke)
    styled["mood"] = mood
    output_path = Path(output_path)
    fallback_reason = None

    if requested_provider == "diffusers_local":
        try:
            if settings.max_concurrent_jobs != 1:
                raise RuntimeError("Local diffusion is limited to one active job on this low-memory configuration.")
            from app.services.video_generation.local_diffusion import generate_local_background
            path = generate_local_background(
                context["prompt"], context["negative_prompt"], output_path, width, height
            )
            provider_used = "diffusers_local"
        except Exception as exc:
            if not settings.background_fallback:
                raise
            fallback_reason = str(exc)[:500]
            path, mood, readability = _lightweight_procedural(styled, width, height, output_path)
            provider_used = "procedural"
    elif requested_provider == "procedural":
        path, mood, readability = _lightweight_procedural(styled, width, height, output_path)
        provider_used = "procedural"
    else:
        raise ValueError("Unsupported background provider.")

    accent = PALETTES.get(mood, PALETTES["default"])[2]
    accent_ass = f"&H00{accent[2]:02X}{accent[1]:02X}{accent[0]:02X}"
    if provider_used == "diffusers_local":
        readability = _add_adaptive_lyric_panel(path, width, height, accent)
    metadata = {
        "provider": provider_used,
        "requested_provider": requested_provider,
        "model": settings.background_model_path.name if provider_used == "diffusers_local" else None,
        "model_license_note": settings.background_license_note if provider_used == "diffusers_local" else None,
        "fallback_used": fallback_reason is not None,
        "fallback_reason": fallback_reason,
        "prompt_version": context["prompt_version"],
        "prompt": context["prompt"] if provider_used == "diffusers_local" else None,
        "mood": mood,
        "readability": readability,
    }
    return Path(path), accent_ass, mood, metadata
