import unittest
from pathlib import Path

import numpy as np

from bigjpg.core.inference import UpscaleEngine


class TTATests(unittest.TestCase):
    def test_identity_backend_survives_tta_geometry(self):
        engine = UpscaleEngine(Path("unused.pth"))
        image = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
        engine._run_single = lambda img, tile_size, tile_pad, progress: img.copy()  # type: ignore[method-assign]
        result = engine._run_tta(image, 0, 0, None)
        np.testing.assert_array_equal(result, image)


if __name__ == "__main__":
    unittest.main()
