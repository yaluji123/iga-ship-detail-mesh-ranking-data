"""Geometry and constraint definitions for the hatch benchmark."""
from dataclasses import dataclass
import numpy as np
from .geometry import OPEN_X, OPEN_Y, area_jacobian, area_ratio, opening_area, physical


@dataclass(frozen=True)
class Task:
    name: str
    lower_load: float
    upper_load: float
    minimum_opening: float

    def __post_init__(self):
        if (not np.isfinite([self.lower_load, self.upper_load, self.minimum_opening]).all()
                or self.lower_load > self.upper_load or self.minimum_opening <= 0.):
            raise ValueError("Set a finite ordered load interval and a positive minimum opening ratio.")

    def margin(self, x):
        return 100.0 * (area_ratio(x) - self.minimum_opening)

    def margin_jacobian(self, x):
        return 100.0 * area_jacobian(x)


def geometry_record(x):
    rx, ry, w = physical(x)
    return {"normalized": x.tolist(), "parameters": [float(rx), float(ry), float(w)],
            "quarter_opening_mm2": float(opening_area((rx, ry, w))),
            "opening_ratio": float(area_ratio(x)),
            "nurbs": {"degree": 2, "knots": [0., 0., 0., 1., 1., 1.],
                      "control_points_mm": [[OPEN_X - rx, OPEN_Y], [OPEN_X, OPEN_Y], [OPEN_X, OPEN_Y - ry]],
                      "weights": [1., float(w), 1.]}}
