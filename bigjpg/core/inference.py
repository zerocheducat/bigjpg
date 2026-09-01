from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as torch_f


ProgressCallback = Callable[[float, str], None]


@dataclass(frozen=True)
class ModelInfo:
    path: Path
    architecture: str
    scale: int
    supports_half: bool
    input_channels: int
    output_channels: int


class UpscaleEngine:
    """Unified image-to-image inference for Spandrel-supported SR models."""

    def __init__(self, model_path: Path, device: torch.device | None = None):
        self.model_path = Path(model_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.descriptor = None
        self.use_half = False
        self.info: ModelInfo | None = None
        self._required_multiple = 1

    def load(self) -> ModelInfo:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        try:
            from spandrel import ImageModelDescriptor, ModelLoader
        except ImportError as exc:
            raise RuntimeError(
                "Spandrel is not installed. Run: pip install -r requirements.txt"
            ) from exc

        descriptor = ModelLoader().load_from_file(str(self.model_path))
        if not isinstance(descriptor, ImageModelDescriptor):
            raise TypeError(f"The selected file is not an image-to-image model: {self.model_path.name}")

        descriptor = descriptor.to(self.device)
        descriptor.eval()

        self.use_half = bool(
            self.device.type == "cuda"
            and bool(getattr(descriptor, "supports_half", False))
        )
        if self.use_half:
            descriptor.model.half()

        input_channels = int(getattr(descriptor, "input_channels", 3))
        output_channels = int(getattr(descriptor, "output_channels", 3))
        if input_channels != 3 or output_channels != 3:
            raise ValueError(
                "bigjpg currently accepts RGB-to-RGB SR models only; "
                f"model channels: {input_channels} -> {output_channels}"
            )

        model = descriptor.model
        window_size = getattr(model, "window_size", 1)
        if isinstance(window_size, (tuple, list)):
            window_size = max(int(value) for value in window_size)
        try:
            self._required_multiple = max(1, int(window_size))
        except (TypeError, ValueError):
            self._required_multiple = 1

        architecture = getattr(getattr(descriptor, "architecture", None), "name", None)
        if not architecture:
            architecture = getattr(getattr(descriptor, "architecture", None), "id", None)
        if not architecture:
            architecture = type(model).__name__

        self.descriptor = descriptor
        self.info = ModelInfo(
            path=self.model_path,
            architecture=str(architecture),
            scale=int(descriptor.scale),
            supports_half=bool(getattr(descriptor, "supports_half", False)),
            input_channels=input_channels,
            output_channels=output_channels,
        )
        return self.info

    def unload(self) -> None:
        self.descriptor = None
        self.info = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _split_alpha(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 4:
            return image[:, :, :3].copy(), image[:, :, 3].copy()
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Unsupported image shape: {image.shape}")
        return image.copy(), None

    @staticmethod
    def _to_tensor(image_bgr: np.ndarray, device: torch.device, half: bool) -> torch.Tensor:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(image_rgb.transpose(2, 0, 1))).float()
        tensor = (tensor / 255.0).unsqueeze(0).to(device)
        return tensor.half() if half else tensor

    @staticmethod
    def _to_bgr(output: torch.Tensor) -> np.ndarray:
        output = output.detach().float().clamp_(0.0, 1.0).squeeze(0).cpu().numpy()
        output_rgb = np.clip(output.transpose(1, 2, 0) * 255.0, 0.0, 255.0).round().astype(np.uint8)
        return cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)

    def _pad_tensor(self, tensor: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        multiple = self._required_multiple
        if multiple <= 1:
            return tensor, 0, 0
        height, width = tensor.shape[-2:]
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        if pad_h == 0 and pad_w == 0:
            return tensor, 0, 0
        mode = "reflect"
        if pad_h >= height or pad_w >= width:
            mode = "replicate"
        return torch_f.pad(tensor, (0, pad_w, 0, pad_h), mode=mode), pad_h, pad_w

    def _forward_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.descriptor is None or self.info is None:
            raise RuntimeError("Model is not loaded")
        padded, pad_h, pad_w = self._pad_tensor(tensor)
        with torch.inference_mode():
            output = self.descriptor(padded)
        if pad_h or pad_w:
            scale = self.info.scale
            target_h = tensor.shape[-2] * scale
            target_w = tensor.shape[-1] * scale
            output = output[:, :, :target_h, :target_w]
        return output

    def _run_whole(self, image_bgr: np.ndarray) -> np.ndarray:
        tensor = self._to_tensor(image_bgr, self.device, self.use_half)
        return self._to_bgr(self._forward_tensor(tensor))

    def _run_tiled(
        self,
        image_bgr: np.ndarray,
        tile_size: int,
        tile_pad: int,
        progress: ProgressCallback | None,
    ) -> np.ndarray:
        if self.info is None:
            raise RuntimeError("Model is not loaded")
        height, width = image_bgr.shape[:2]
        scale = self.info.scale
        output = np.empty((height * scale, width * scale, 3), dtype=np.uint8)

        xs = list(range(0, width, tile_size))
        ys = list(range(0, height, tile_size))
        total = max(1, len(xs) * len(ys))
        completed = 0

        for y0 in ys:
            y1 = min(y0 + tile_size, height)
            for x0 in xs:
                x1 = min(x0 + tile_size, width)
                xp0 = max(0, x0 - tile_pad)
                yp0 = max(0, y0 - tile_pad)
                xp1 = min(width, x1 + tile_pad)
                yp1 = min(height, y1 + tile_pad)

                patch = np.ascontiguousarray(image_bgr[yp0:yp1, xp0:xp1])
                patch_tensor = self._to_tensor(patch, self.device, self.use_half)
                patch_output = self._to_bgr(self._forward_tensor(patch_tensor))

                crop_x0 = (x0 - xp0) * scale
                crop_y0 = (y0 - yp0) * scale
                crop_x1 = crop_x0 + (x1 - x0) * scale
                crop_y1 = crop_y0 + (y1 - y0) * scale
                core = patch_output[crop_y0:crop_y1, crop_x0:crop_x1]

                output[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = core
                completed += 1
                if progress is not None:
                    progress(completed / total, f"Tile {completed}/{total}")

        return output

    def _run_single(
        self,
        image_bgr: np.ndarray,
        tile_size: int,
        tile_pad: int,
        progress: ProgressCallback | None,
    ) -> np.ndarray:
        height, width = image_bgr.shape[:2]
        if tile_size <= 0 or (height <= tile_size and width <= tile_size):
            if progress is not None:
                progress(0.5, "Model inference")
            return self._run_whole(image_bgr)
        return self._run_tiled(image_bgr, tile_size, tile_pad, progress)

    def _run_tta(
        self,
        image_bgr: np.ndarray,
        tile_size: int,
        tile_pad: int,
        progress: ProgressCallback | None,
    ) -> np.ndarray:
        outputs: list[np.ndarray] = []
        total_variants = 8
        variant_index = 0
        for rotations in range(4):
            rotated = np.rot90(image_bgr, rotations)
            for flipped in (False, True):
                variant_index += 1
                augmented = np.fliplr(rotated) if flipped else rotated

                def local_progress(fraction: float, label: str) -> None:
                    if progress is None:
                        return
                    base = (variant_index - 1) / total_variants
                    progress(base + fraction / total_variants, f"TTA {variant_index}/8 · {label}")

                result = self._run_single(
                    np.ascontiguousarray(augmented),
                    tile_size,
                    tile_pad,
                    local_progress,
                )
                if flipped:
                    result = np.fliplr(result)
                result = np.rot90(result, -rotations)
                outputs.append(np.ascontiguousarray(result, dtype=np.float32))
        averaged = np.mean(np.stack(outputs, axis=0), axis=0)
        return np.clip(averaged, 0.0, 255.0).round().astype(np.uint8)

    def upscale(
        self,
        image: np.ndarray,
        outscale: float,
        tile_size: int = 0,
        tile_pad: int = 10,
        tta: bool = False,
        progress: ProgressCallback | None = None,
    ) -> np.ndarray:
        if self.info is None:
            raise RuntimeError("Model is not loaded")
        if outscale <= 0.0:
            raise ValueError("Scale must be greater than zero")
        if tile_size < 0:
            raise ValueError("Tile size cannot be negative")
        if tile_pad < 0:
            raise ValueError("Tile pad cannot be negative")

        color, alpha = self._split_alpha(image)
        if tta:
            enhanced = self._run_tta(color, tile_size, tile_pad, progress)
        else:
            enhanced = self._run_single(color, tile_size, tile_pad, progress)

        target_width = max(1, int(round(color.shape[1] * outscale)))
        target_height = max(1, int(round(color.shape[0] * outscale)))
        if enhanced.shape[1] != target_width or enhanced.shape[0] != target_height:
            interpolation = cv2.INTER_AREA if outscale < self.info.scale else cv2.INTER_LANCZOS4
            enhanced = cv2.resize(enhanced, (target_width, target_height), interpolation=interpolation)

        if alpha is not None:
            alpha_up = cv2.resize(alpha, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
            enhanced = np.dstack((enhanced, alpha_up))

        if progress is not None:
            progress(1.0, "Inference complete")
        return enhanced
