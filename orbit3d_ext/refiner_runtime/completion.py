# Inference subset of orbit_ftg_hd_replay_t5_surfaceall.py; selected definitions copied verbatim.
import numpy as np

R = 64

def insist(ok, message):
    if not ok:
        raise RuntimeError(message)

def mask_from_coords(c):
    mask = np.zeros((R, R, R), dtype=np.bool_)
    mask[c[:, 1], c[:, 2], c[:, 3]] = True
    return mask

def coords_from_mask(mask):
    xyz = np.argwhere(mask).astype(np.int32, copy=False)
    return np.ascontiguousarray(np.column_stack((np.zeros(len(xyz), dtype=np.int32), xyz)))

def completed_variants(v, base_coords):
    """Verbatim boolean rules and insertion order from orbit_ft6_surfaceall.py."""
    base = v > 0
    t5 = v > -5
    p = np.pad(t5, 1, constant_values=False)
    pairs = ((p[:-2, 1:-1, 1:-1] & p[2:, 1:-1, 1:-1]).astype(np.uint8)
             + (p[1:-1, :-2, 1:-1] & p[1:-1, 2:, 1:-1]).astype(np.uint8)
             + (p[1:-1, 1:-1, :-2] & p[1:-1, 1:-1, 2:]).astype(np.uint8))
    extra = (~t5) & (pairs >= 2)
    t5_c = np.concatenate((base_coords, coords_from_mask(t5 & ~base)))
    # Preserve historical Surface41 grouping; it changes only the row ordering,
    # not membership in SurfaceAll occupancy.
    extra41 = extra & (v > -41)
    extra_rest = extra & (v <= -41)
    sa_c = np.concatenate((t5_c, coords_from_mask(extra41), coords_from_mask(extra_rest)))
    variants = {
        'RAW': (base, base_coords),
        'T5': (t5, t5_c),
        'T5_SurfaceAll': (t5 | extra, sa_c),
    }
    for stage, (mask, coords) in variants.items():
        insist(len(coords) == int(mask.sum()) and np.array_equal(mask_from_coords(coords), mask),
               f'Invalid occupancy/coordinates of {stage}')
    assert not np.any(base & ~t5)
    return variants, {'t5_added': int((t5 & ~base).sum()),
                      'surfaceall_added': int(extra.sum()),
                      'surface41_added': int(extra41.sum()),
                      'surfaceall_rest_added': int(extra_rest.sum())}
