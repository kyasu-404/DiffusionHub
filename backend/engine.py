import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from threading import Event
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
    count: int = Field(default=1, ge=1, le=16, strict=True)


class Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True)
    mode: str
    model: str
    format: str
    lora: str | None
    steps: int | None
    size: tuple[int, int] = (1024, 1024)
    palette: tuple[str, str] | None = None
    recipe: str | None = None
    components: tuple[tuple[str, str], ...] = ()
    multiplier: float = 1.0
    target: str | None = None
    profile: str
    prompt: str
    seed: int


def snapshot(prompt: str, profile: str, seed: int) -> str:
    model, fmt, top, bottom = PROFILES[profile]
    return Snapshot(
        mode="mock",
        model=model,
        format=fmt,
        lora="demo-4-step" if profile == "qwen" else None,
        steps=4 if profile == "qwen" else None,
        palette=(top, bottom),
        profile=profile,
        prompt=prompt,
        seed=seed,
    ).model_dump_json()


class Cancelled(Exception):
    """The engine has stopped work on this job."""


Progress = Callable[[int], None]


class Suspended(Exception):
    """Leave the active job intact for a subsequent process."""


@dataclass
class Execution:
    request: Snapshot
    recovering: bool
    engine_id: str | None
    created: int | None
    deadline: float | None
    stop: Event
    cancelled: Callable[[], bool]
    progress: Callable[..., None]
    accepted: Callable[[str, int, float], None]


class Engine(Protocol):
    mode: str

    def execute(self, run: Execution) -> bytes | None: ...


class Mock:
    mode = "mock"

    def execute(self, run: Execution):
        if run.recovering:
            return self.recover(run.engine_id) if run.engine_id else None
        return self.generate(run.engine_id, run.request, run.progress, run.cancelled)

    def recover(self, engine_id: str) -> None:
        return None

    def generate(
        self,
        engine_id: str,
        request: Snapshot,
        progress: Progress,
        cancelled: Callable[[], bool],
    ) -> bytes:
        for i in range(1, 11):
            time.sleep(0.35)
            if cancelled():
                raise Cancelled
            progress(i * 9)
        return landscape(request)


def landscape(request: Snapshot) -> bytes:
    seed = request.seed
    rng = random.Random(f"{seed}/{request.prompt}")
    top, bottom = request.palette
    start, end = bytes.fromhex(top), bytes.fromhex(bottom)
    image = Image.new("RGB", request.size)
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
