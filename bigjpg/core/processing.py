from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PostProcessParams:
    gamma: float = 1.0
    brightness: float = 1.0
    contrast: float = 1.0
    saturation: float = 1.0
    temperature: float = 0.0
    denoise: float = 0.0
    bloom: float = 0.0
    sharpen: float = 0.0


def _split_alpha(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3].copy(), image[:, :, 3].copy()
    return image.copy(), None


def _merge_alpha(color: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    if alpha is None:
        return color
    if alpha.shape[:2] != color.shape[:2]:
        alpha = cv2.resize(alpha, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_CUBIC)
    return np.dstack((color, alpha))


def blend_restoration(source: np.ndarray, enhanced: np.ndarray, strength: float) -> np.ndarray:
    """Blend AI detail as a residual over a conventional resize.

    strength is expressed as 0.0..1.0. 0 returns a conventional resize,
    1 returns the model output, and intermediate values suppress hallucinated
    or overly aggressive high-frequency detail without blurring the result.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    src_color, src_alpha = _split_alpha(source)
    enhanced_color, enhanced_alpha = _split_alpha(enhanced)
    height, width = enhanced_color.shape[:2]
    base = cv2.resize(src_color, (width, height), interpolation=cv2.INTER_CUBIC)
    base_f = base.astype(np.float32)
    enhanced_f = enhanced_color.astype(np.float32)
    mixed = base_f + strength * (enhanced_f - base_f)
    mixed = np.clip(mixed, 0.0, 255.0).astype(np.uint8)

    alpha = enhanced_alpha
    if alpha is None and src_alpha is not None:
        alpha = cv2.resize(src_alpha, (width, height), interpolation=cv2.INTER_CUBIC)
    return _merge_alpha(mixed, alpha)


def _apply_temperature_bgr(image: np.ndarray, temperature: float) -> np.ndarray:
    if abs(temperature) < 1e-6:
        return image
    amount = float(np.clip(temperature, -20.0, 20.0)) / 20.0
    work = image.astype(np.float32)
    if amount > 0.0:
        blue_gain = 1.0 - 0.08 * amount
        red_gain = 1.0 + 0.08 * amount
    else:
        cool = -amount
        blue_gain = 1.0 + 0.08 * cool
        red_gain = 1.0 - 0.08 * cool
    work[:, :, 0] *= blue_gain
    work[:, :, 2] *= red_gain
    return np.clip(work, 0.0, 255.0).astype(np.uint8)


def _apply_bloom_bgr(image: np.ndarray, bloom: float) -> np.ndarray:
    if bloom <= 0.0:
        return image
    amount = float(np.clip(bloom, 0.0, 100.0)) / 100.0
    work = image.astype(np.float32) / 255.0
    luminance = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    threshold = 0.65
    mask = np.clip((luminance - threshold) / (1.0 - threshold), 0.0, 1.0)
    mask = mask * mask
    highlights = work * mask[:, :, None]
    glow = cv2.GaussianBlur(highlights, (0, 0), sigmaX=5.0, sigmaY=5.0)
    result = work + glow * (0.35 * amount)
    return np.clip(result * 255.0, 0.0, 255.0).astype(np.uint8)


def _apply_unsharp_bgr(image: np.ndarray, sharpen: float) -> np.ndarray:
    if sharpen <= 0.0:
        return image
    amount = float(np.clip(sharpen, 0.0, 0.5))
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.0, sigmaY=1.0)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0.0)


def _apply_saturation_bgr(image: np.ndarray, saturation: float) -> np.ndarray:
    if abs(saturation - 1.0) <= 0.001:
        return image
    work = image.astype(np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    result = gray[:, :, None] + saturation * (work - gray[:, :, None])
    return np.clip(result, 0.0, 255.0).astype(np.uint8)


def _apply_contrast_bgr(image: np.ndarray, contrast: float) -> np.ndarray:
    if abs(contrast - 1.0) <= 0.001:
        return image
    work = image.astype(np.float32)
    result = 127.5 + contrast * (work - 127.5)
    return np.clip(result, 0.0, 255.0).astype(np.uint8)


def _apply_gamma_bgr(image: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) <= 0.001:
        return image
    gamma = max(0.01, float(gamma))
    values = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.power(values, 1.0 / gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.LUT(image, lut)


def apply_post_processing(image: np.ndarray, params: PostProcessParams) -> np.ndarray:
    color, alpha = _split_alpha(image)

    if params.denoise > 0.0:
        sigma = max(1, int(float(np.clip(params.denoise, 0.0, 20.0)) * 3.0))
        color = cv2.bilateralFilter(color, d=5, sigmaColor=sigma, sigmaSpace=5)

    color = _apply_bloom_bgr(color, params.bloom)
    color = _apply_unsharp_bgr(color, params.sharpen)
    color = _apply_temperature_bgr(color, params.temperature)

    if abs(params.brightness - 1.0) > 0.001:
        color = np.clip(color.astype(np.float32) * params.brightness, 0.0, 255.0).astype(np.uint8)

    color = _apply_saturation_bgr(color, params.saturation)
    color = _apply_contrast_bgr(color, params.contrast)
    color = _apply_gamma_bgr(color, params.gamma)
    return _merge_alpha(color, alpha)
