from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import CanvasInfo


@dataclass
class CanvasManager:
    canvas_info: CanvasInfo

    def convertMaskMat(self, mask: np.ndarray) -> np.ndarray:
        padw = max(0, self.canvas_info.width - mask.shape[1])
        padh = max(0, self.canvas_info.height - mask.shape[0])
        if padw or padh:
            return np.pad(mask, ((0, padh), (0, padw)), mode="edge")
        return mask

    def canvas_width(self) -> int:
        return self.canvas_info.width

    def canvas_height(self) -> int:
        return self.canvas_info.height

    def canvas_positions(self) -> list[tuple[int, int]]:
        return self.canvas_info.positions
