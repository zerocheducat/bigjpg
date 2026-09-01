from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelProfile:
    label: str
    filename: str
    family: str
    character: str


BUILTIN_PROFILES: tuple[ModelProfile, ...] = (
    ModelProfile(
        label="Anime · Real-ESRGAN",
        filename="RealESRGAN_x4plus_anime_6B.pth",
        family="Real-ESRGAN",
        character="Detailed",
    ),
    ModelProfile(
        label="General · Real-ESRGAN",
        filename="RealESRGAN_x4plus.pth",
        family="Real-ESRGAN",
        character="Detailed",
    ),
    ModelProfile(
        label="Natural · Real HAT GAN",
        filename="Real_HAT_GAN_SRx4.pth",
        family="HAT",
        character="Fidelity",
    ),
    ModelProfile(
        label="Sharp · Real HAT GAN",
        filename="Real_HAT_GAN_SRx4_sharper.pth",
        family="HAT",
        character="Perceptual",
    ),
    ModelProfile(
        label="Restore · SwinIR Real SR",
        filename="003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        family="SwinIR",
        character="Restoration",
    ),
)

SUPPORTED_MODEL_SUFFIXES = {".pth", ".pt", ".ckpt", ".safetensors"}


def discover_models(model_dir: Path) -> list[Path]:
    model_dir.mkdir(parents=True, exist_ok=True)
    return sorted(
        (
            path
            for path in model_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_MODEL_SUFFIXES
        ),
        key=lambda path: path.name.lower(),
    )


def profile_for_filename(filename: str) -> ModelProfile | None:
    for profile in BUILTIN_PROFILES:
        if profile.filename == filename:
            return profile
    return None


def display_name_for_model(path: Path) -> str:
    profile = profile_for_filename(path.name)
    if profile is None:
        return path.name
    return f"{profile.label}  [{path.name}]"


def filename_from_display_name(display_name: str, model_paths: list[Path]) -> str | None:
    for path in model_paths:
        if display_name_for_model(path) == display_name:
            return path.name
    return None
