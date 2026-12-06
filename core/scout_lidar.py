"""RTX world-coordinate scan boundary, independent of Isaac and ROS imports."""
import numpy as np


def world_scan(scan, last_time, sim_time, *, render_time):
    """Consume transformPoints=True output with its render acquisition time.

    Never attach the current body pose to an accumulated, older sensor scan.
    The RTX annotator owns the scan-to-world transform. ROS consumers must
    therefore receive these coordinates in odom (the simulation world).

    Isaac Sim 4.5's optional per-point timestamp buffer is corrupt (NVIDIA
    fixed it in 5.1). Use IsaacReadTimes.simulationTime from the same render
    product, which accounts for render latency, as the scan-end timestamp.
    This is a cloud header time, not a claim of per-point deskew timestamps.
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
    if render_time is None or not np.isfinite(render_time):
        raise ValueError('RTX scan has no valid render acquisition time; IsaacReadTimes is required')
    acquired = float(render_time)
    if acquired > sim_time + 1e-6 or acquired < 0:
        raise ValueError(f'RTX scan timestamp {acquired} is outside simulation clock {sim_time}')
    # TF interprets zero as "latest". Repeated reads keep their original time.
    if acquired == 0 or acquired <= last_time:
        return None
    return dict(data=np.asarray(xyz, dtype=np.float32).copy(),
                time=acquired, frame_id='odom')
