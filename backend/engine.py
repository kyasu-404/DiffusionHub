import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from threading import Event
from typing import Protocol

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .profiles import RECIPES, Adapter, Settings

PROFILES = {
    "qwen": ("Qwen-Image 2.1", "GGUF · LoRA", "7456d9", "ffbc99"),
    "wai": ("WAI Illustrious v8", "SDXL", "ad4980", "ffd491"),
    "wai_dmd2": ("WAI Illustrious v8 · DMD2", "Experimental", "8f4578", "f9be8e"),
    "janku": ("Janku v5", "SDXL", "16668d", "92f1dd"),
    "janku_dmd2": ("Janku v5 · DMD2", "Experimental", "236087", "a9e4d7"),
    "zimage": ("Z-Image Turbo v2", "GGUF · Q8_0", "2e5b73", "f6c28b"),
    "dmd2": ("SDXL · DMD2", "Experimental", "6856a5", "f9be8e"),
}


class Request(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    prompt: str = Field(min_length=1, max_length=2000)
    profile: str
    settings: Settings | None = None
    components: dict[str, str] = Field(default_factory=dict, max_length=16)
    loras: tuple[Adapter, ...] = Field(default=(), max_length=8)
    seed: int | None = Field(default=None, ge=0, lt=2**32, strict=True)
    count: int = Field(default=1, ge=1, le=16, strict=True)
    allow_incompatible: bool = False

    keep_latent: bool = False

    @model_validator(mode="after")
    def check_options(self):
        if not self.settings and (
            self.keep_latent
            or self.components
            or self.loras
            or self.profile in ("dmd2", "wai_dmd2", "janku_dmd2")
        ):
            raise ValueError("settings required")
        return self


class Snapshot(BaseModel):
    settings: Settings | None = None
    loras: tuple[Adapter, ...] = ()
    model_config = ConfigDict(frozen=True)
    keep_latent: bool = False
    decode_from: str | None = Field(default=None, pattern="^[a-f0-9]{32}$")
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
    allow_incompatible: bool = False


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


def configured_snapshot(
    request: Request,
    seed: int,
    mode: str,
    target: str | None,
    recipe: str | None = None,
    *,
    model_name: str | None = None,
    model_format: str | None = None,
):
    settings = request.settings
    if request.profile in PROFILES:
        name, fmt, top, bottom = PROFILES[request.profile]
    else:
        name = model_name or request.profile
        fmt = model_format or (recipe or "Custom")
        top, bottom = "5b6ba8", "e7c6a9"
    first = request.loras[0] if request.loras else None
    return Snapshot(
        mode=mode,
        profile=request.profile,
        prompt=request.prompt,
        seed=seed,
        model=name,
        format=fmt,
        size=(settings.width, settings.height),
        steps=settings.steps,
        lora=first.path if first else None,
        multiplier=first.multiplier if first else 1,
        palette=(top, bottom) if mode == "mock" else None,
        recipe=recipe or RECIPES.get(request.profile, request.profile),
        target=target,
        components=tuple(request.components.items()),
        settings=settings,
        loras=request.loras,
        allow_incompatible=request.allow_incompatible,
        keep_latent=request.keep_latent,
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
    observed: dict = field(default_factory=dict)
    job_id: str = ""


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
    image = Image.new("RGB", (1024, 1024))
    draw = ImageDraw.Draw(image)
    for y in range(1024):
        t = min(y / 660, 1)
        color = tuple(round(a + (b - a) * t) for a, b in zip(start, end))
        draw.line((0, y, 1024, y), color)
    for _ in range(160):
        x, y = rng.randrange(1024), rng.randrange(360)
        draw.circle((x, y), rng.choice([1, 1, 2]), "#fff8de")
    width, height = request.size
    x = rng.randrange(300, 724)
    radius = 145 * min(width, height)
    rx, ry = radius / width, radius / height
    draw.ellipse((x - rx, 366 - ry, x + rx, 366 + ry), "#fff6ce")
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
    w, h = request.size
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    scale = min(w, h) / 1024
    draw.rounded_rectangle(
        tuple(i * scale for i in (36, 36, 286, 130)), 18 * scale, "#221d46"
    )
    draw.text(
        (64 * scale, 46 * scale),
        "DEMO",
        font=ImageFont.load_default(size=64 * scale),
        fill="white",
    )
    draw.text(
        (48 * scale, h - 100 * scale),
        f"Seed {seed}",
        font=ImageFont.load_default(size=46 * scale),
        fill="white",
    )
    output = BytesIO()
    image.save(output, "PNG")
    return output.getvalue()
