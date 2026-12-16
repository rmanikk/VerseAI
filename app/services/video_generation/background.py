from pathlib import Path
import hashlib
import random

from PIL import Image, ImageDraw, ImageFilter


PALETTES = {
    "night": ((8, 12, 38), (31, 28, 82), (116, 91, 220)),
    "sad": ((12, 23, 48), (28, 67, 91), (91, 190, 210)),
    "love": ((48, 12, 48), (104, 30, 72), (255, 126, 155)),
    "happy": ((45, 27, 12), (132, 75, 26), (255, 195, 85)),
    "party": ((27, 8, 43), (88, 18, 103), (255, 65, 166)),
    "calm": ((8, 32, 38), (18, 77, 83), (83, 205, 177)),
    "rain": ((10, 24, 42), (32, 57, 88), (105, 160, 210)),
    "default": ((9, 17, 35), (35, 40, 78), (100, 177, 220)),
}

KEYWORDS = {
    "night": ("night", "dark", "moon", "midnight", "stars"),
    "sad": ("sad", "tears", "lonely", "goodbye", "broken", "pain"),
    "love": ("love", "heart", "kiss", "forever", "together", "baby"),
    "happy": ("happy", "smile", "sunshine", "joy", "beautiful", "dance"),
    "party": ("party", "tonight", "dance", "fire", "club", "wild"),
    "calm": ("peace", "calm", "breathe", "slow", "dream", "silence"),
    "rain": ("rain", "storm", "cloud", "weather", "ocean", "sea"),
}


def generate_background(karaoke, width, height, output_path):
    text = " ".join(
        str(segment.get("text", ""))
        for segment in karaoke.get("segments", [])
    ).lower()

    language_info = karaoke.get("language") or {}
    category = str(
        language_info.get("category")
        or karaoke.get("category")
        or karaoke.get("mood")
        or ""
    ).lower()

    mood = category if category in PALETTES else "default"

    if mood == "default":
        scores = {
            name: sum(text.count(word) for word in words)
            for name, words in KEYWORDS.items()
        }
        if max(scores.values(), default=0) > 0:
            mood = max(scores, key=scores.get)

    top, bottom, accent = PALETTES[mood]

    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)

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

    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)

    for _ in range(5):
        x = rng.randint(-width // 3, width)
        y = rng.randint(-height // 4, height)
        radius = rng.randint(width // 5, width // 2)
        draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            fill=(*accent, rng.randint(18, 48)),
        )

    glow = glow.filter(ImageFilter.GaussianBlur(width // 5))
    image = Image.alpha_composite(image.convert("RGBA"), glow)

    details = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(details)

    for _ in range(65):
        x = rng.randint(0, width)
        y = rng.randint(0, height)
        radius = rng.choice((1, 2, 3, 4))
        alpha = rng.randint(35, 125)
        draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            fill=(220, 235, 255, alpha),
        )

    # Subtle atmospheric rings around the outer frame.
    for i in range(4):
        inset = i * 32
        draw.ellipse(
            (inset, height * 0.15, width-inset, height * 0.85),
            outline=(*accent, 22),
            width=3,
        )

    details = details.filter(ImageFilter.GaussianBlur(2))
    image = Image.alpha_composite(image, details)

    # Dark translucent centre improves lyric readability.
    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)
    shade_draw.rounded_rectangle(
        (width * 0.06, height * 0.30, width * 0.94, height * 0.70),
        radius=width // 12,
        fill=(3, 8, 20, 48),
    )
    image = Image.alpha_composite(image, shade)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, quality=94, optimize=True)

    # ASS colours use BGR ordering.
    accent_ass = f"&H00{accent[2]:02X}{accent[1]:02X}{accent[0]:02X}"

    return output_path, accent_ass, mood
