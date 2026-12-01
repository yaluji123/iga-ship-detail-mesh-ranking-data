"""Load envelopes and atomic output for the hatch and bracket campaigns."""
import json
from .search import Task


TASKS = tuple(Task(f"{load}_{area}", lower, upper, minimum)
              for load, lower, upper in (("light", 0., 0.5), ("nominal", 0.55, 1.), ("high", 0.90, 1.30))
              for area, minimum in (("clearance", 1.), ("larger_aperture", 1.003)))


def save_json(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
