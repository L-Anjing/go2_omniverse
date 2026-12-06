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
    timestamps = np.asarray(scan.get('timestamp', [])).reshape(-1)
    if not timestamps.size or not np.isfinite(timestamps).all():
        raise ValueError('RTX scan has no valid acquisition timestamps; outputTimestamp=True is required')
    if len(timestamps) != len(xyz):
        raise ValueError(f'RTX XYZ/timestamp counts differ: {len(xyz)} / {len(timestamps)}')
    if (timestamps < 0).any():
        raise ValueError('RTX scan contains negative acquisition timestamps')
    # Isaac 4.5 leaves unfilled scan-buffer entries stamped UINT64_MAX.
    # These are not measurements. Drop corresponding points before choosing
    # the acquisition time, including zero-time entries (TF means "latest").
    valid = (timestamps > 0) & (timestamps < np.iinfo(np.uint64).max)
    if not valid.any():
        return None
    xyz, timestamps = xyz[valid], timestamps[valid]
    acquired = float(timestamps.max()) / 1e9
    if acquired > sim_time + 1e-6 or acquired < 0:
        raise ValueError(f'RTX scan timestamp {acquired} is outside simulation clock {sim_time}')
    if acquired <= last_time:
        return None
    return dict(data=np.asarray(xyz, dtype=np.float32).copy(),
                time=acquired, frame_id='odom')
