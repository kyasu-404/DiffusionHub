import random
import time
from collections.abc import Callable
from io import BytesIO
from typing import Protocol

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field

PROFILES = {
    "qwen": ("Qwen-Image 2.1", "GGUF · LoRA", "7456d9", "ffbc99"),
    "wai": ("WAI Illustrious v8", "SDXL", "ad4980", "ffd491"),
    "janku": ("Janku v5", "SDXL", "16668d", "92f1dd"),
}


class Request(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=2000)
    profile: str


Progress = Callable[[int], None]


class Engine(Protocol):
    def generate(self, request: Request, seed: int, progress: Progress) -> bytes: ...


class Mock:
    def generate(self, request: Request, seed: int, progress: Progress) -> bytes:
        for i in range(1, 11):
            time.sleep(0.35)
            progress(i * 9)
        return landscape(request, seed)


def landscape(request: Request, seed: int) -> bytes:
    rng = random.Random(f"{seed}/{request.prompt}")
    _, _, top, bottom = PROFILES[request.profile]
    start, end = bytes.fromhex(top), bytes.fromhex(bottom)
    image = Image.new("RGB", (1024, 1024))
    draw = ImageDraw.Draw(image)
    for y in range(1024):
        t = min(y / 660, 1)
        color = tuple(round(a + (b - a) * t) for a, b in zip(start, end))
        draw.line((0, y, 1024, y), color)
    for _ in range(160):
        x, y = rng.randrange(1024), rng.randrange(360)
        draw.circle((x, y), rng.choice([1, 1, 2]), "#fff8de")
    draw.circle((rng.randrange(300, 724), 366), 145, "#fff6ce")
    for layer, shade in enumerate(["#ac82b9", "#7861a4", "#493e80", "#282655"]):
        base = 480 + layer * 115
        ridge = []
        offset = 0
        for x in range(0, 1025, 4):
            offset = offset * 0.966 + rng.uniform(-12, 12)
            y = base + offset - abs(x - 512) * 0.28
            ridge.append((x, y))
            if layer >= 2 and rng.random() < 0.32:
                h = rng.randrange(18, 60) * (layer - 1)
                for k in range(3):
                    tip = y - h + k * h * 0.22
                    w = h * (0.09 + k * 0.035)
                    draw.polygon(
                        [(x, tip), (x - w, tip + h * 0.6), (x + w, tip + h * 0.6)],
                        shade,
                    )
        draw.polygon([*ridge, (1024, 1024), (0, 1024)], shade)
    draw.rounded_rectangle((36, 36, 286, 130), 18, "#221d46")
    draw.text((64, 46), "DEMO", font=ImageFont.load_default(size=64), fill="white")
    draw.text(
        (48, 924), f"Seed {seed}", font=ImageFont.load_default(size=46), fill="white"
    )
    output = BytesIO()
    image.save(output, "PNG")
    return output.getvalue()
