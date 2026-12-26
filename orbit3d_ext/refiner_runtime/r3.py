# Inference subset of orbit_ss64_refiner_r3.py; selected definitions copied verbatim.
import numpy as np
from . import r1
from .completion import completed_variants, coords_from_mask

CHANNELS = ['t5_surfaceall', 'raw_occupancy', 'signed_log1p_logits'] + r1.MGE_RECIPE['channels']

def make_input(p, logits):
    r1.require(np.array_equal(p, logits > 0), 'RAW/logits mismatch')
    # Training uses masks only. Historical insertion order is irrelevant here.
    t, _ = completed_variants(logits, coords_from_mask(p))[0]['T5_SurfaceAll']
    r1.require(np.all(t[p]), 'T5SA must contain RAW')
    return np.stack((t, p, np.sign(logits)*np.log1p(np.abs(logits))), axis=0).astype(np.float32)
