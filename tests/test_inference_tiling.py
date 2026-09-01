import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bigjpg.core.inference import ModelInfo, UpscaleEngine


class _Nearest2xDescriptor:
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return F.interpolate(tensor, scale_factor=2, mode="nearest")


class InferenceTilingTests(unittest.TestCase):
    def make_engine(self) -> UpscaleEngine:
        engine = UpscaleEngine(Path("unused.pth"), torch.device("cpu"))
        engine.descriptor = _Nearest2xDescriptor()
        engine.info = ModelInfo(
            path=Path("unused.pth"),
            architecture="Dummy2x",
            scale=2,
            supports_half=False,
            input_channels=3,
            output_channels=3,
        )
        engine._required_multiple = 1
        return engine

    def test_tiled_matches_whole_for_pointwise_upscale(self):
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, size=(19, 23, 3), dtype=np.uint8)
        engine = self.make_engine()
        whole = engine._run_whole(image)
        tiled = engine._run_tiled(image, tile_size=8, tile_pad=3, progress=None)
        np.testing.assert_array_equal(tiled, whole)

    def test_requested_scale_resizes_native_output(self):
        image = np.full((6, 7, 3), 80, dtype=np.uint8)
        engine = self.make_engine()
        result = engine.upscale(image, outscale=3.0, tile_size=4, tile_pad=1)
        self.assertEqual(result.shape, (18, 21, 3))


if __name__ == "__main__":
    unittest.main()
