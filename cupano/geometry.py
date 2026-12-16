from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SpatialTiff:
    xpos: float
    ypos: float


@dataclass
class Rect:
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0

    @property
    def empty(self) -> bool:
        return self.width <= 0 or self.height <= 0


@dataclass
class CanvasInfo:
    width: int
    height: int
    positions: list[tuple[int, int]] = field(default_factory=list)
