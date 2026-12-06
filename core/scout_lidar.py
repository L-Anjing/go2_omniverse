"""RTX world-coordinate scan boundary, independent of Isaac and ROS imports."""
import numpy as np


def world_scan(scan, last_time, sim_time):
    """Consume transformPoints=True output; timestamps are RTX nanoseconds.

    Never attach the current body pose to an accumulated, older sensor scan.
    The RTX annotator owns the scan-to-world transform. ROS consumers must
    therefore receive these coordinates in odom (the simulation world).
    """
    if not isinstance(scan, dict):
        return None
    raw = np.asarray(scan.get('data', []))
    if not raw.size:
        return None
    if raw.dtype.names:
        xyz = np.column_stack([raw[name] for name in ('x', 'y', 'z')])
    else:
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise ValueError('RTX world scan must contain XYZ points')
        xyz = raw
    timestamps = np.asarray(scan.get('timestamp', []))
    if not timestamps.size or not np.isfinite(timestamps).all():
        raise ValueError('RTX scan has no valid acquisition timestamps; outputTimestamp=True is required')
    acquired = float(timestamps.max()) * 1e-9
    if acquired > sim_time + 1e-6 or acquired < 0:
        raise ValueError(f'RTX scan timestamp {acquired} is outside simulation clock {sim_time}')
    # ROS TF treats a zero timestamp as "latest", not an acquisition instant.
    if acquired == 0 or acquired <= last_time:
        return None
    return dict(data=np.asarray(xyz, dtype=np.float32).copy(),
                time=acquired, frame_id='odom')
