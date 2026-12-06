"""Convert visible semantic segmentation IDs into temperature counts.

This pure conversion does not render, publish ROS messages, or provide ground
truth to the navigation stack. The caller supplies Replicator's ID-to-label map.
"""
import numpy as np

DEFAULT_KELVIN = {
    "unknown": 293.15, "background": 293.15, "floor": 291.15,
    "wall": 293.15, "ceiling": 296.15, "furniture": 295.15,
    "door": 293.15, "glass": 293.15, "equipment": 295.15,
    "heat_source": 307.15, "person": 307.15,
}


def semantic_temperature_counts(ids, id_to_labels, temperatures=None):
    """Return a uint16 image in 0.01 K units for a 2-D semantic ID image.

    ``id_to_labels`` uses Replicator's string or integer keys and per-ID
    dictionaries containing ``class``. Missing or unrecognized labels use the
    unknown temperature. The segmentation must be non-colorized.
    """
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.dtype.kind not in "ui":
        raise ValueError("expected a 2-D integer semantic ID image")
    values = dict(DEFAULT_KELVIN)
    if temperatures:
        values.update(temperatures)
    if not all(np.isfinite(float(v)) for v in values.values()):
        raise ValueError("temperatures must be finite")
    kelvin = np.full(ids.shape, values["unknown"], dtype=np.float64)
    for semantic_id in np.unique(ids):
        label = id_to_labels.get(str(int(semantic_id)), id_to_labels.get(int(semantic_id), {}))
        if isinstance(label, dict):
            label = label.get("class", "unknown")
        if not isinstance(label, str):
            label = "unknown"
        kelvin[ids == semantic_id] = values.get(label.strip().lower(), values["unknown"])
    return np.rint(np.clip(kelvin, 250.0, 350.0) / 0.01).astype(np.uint16)
