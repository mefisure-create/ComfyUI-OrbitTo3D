"""Read-only silhouette calibration for the yaw-only Pixal3D camera rig.

Coordinates are canonical Y-up, front +Z. Work radius is exactly one;
only extent/radius is observable. No learned model or occupancy input.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F


def compact_mask(foreground, max_side=512):
    """One CPU alpha view -> conservative compact bool silhouette."""
    h, w = foreground.shape
    scale = min(1., max_side / max(h, w))
    hh, ww = max(1, round(h * scale)), max(1, round(w * scale))
    if (hh, ww) != (h, w):
        out = F.adaptive_max_pool2d(foreground[None, None].float(), (hh, ww))
    else:
        out = foreground[None, None].float()
    return out[0, 0].bool().numpy()


def _grid_bounds(lo, hi, resolution):
    span = hi - lo
    n = np.maximum(8, np.ceil(resolution * span / span.max()).astype(int))
    step = span / n
    axes = [lo[j] + (np.arange(n[j], dtype=np.float64) + .5) * step[j] for j in range(3)]
    return axes, step


def _carve(masks, angles, lo, hi, resolution, focal, cx, cy, width, height, max_misses):
    axes, step = _grid_bounds(lo, hi, resolution)
    # Bound transient point storage and project only surviving points.
    ny, nz = len(axes[1]), len(axes[2])
    slab = max(1, 65536 // (ny * nz))
    strict_lo = np.full(3, np.inf); strict_hi = np.full(3, -np.inf)
    robust_lo = strict_lo.copy(); robust_hi = strict_hi.copy()
    strict_count = robust_count = 0
    # Interleave angles to reject candidates early without changing consensus.
    order = sorted(range(len(angles)), key=lambda i: angles[i] % 360.)
    order = order[::4] + order[1::4] + order[2::4] + order[3::4]
    trig = [(math.sin(math.radians(a)), math.cos(math.radians(a))) for a in angles]
    for start in range(0, len(axes[0]), slab):
        pts = np.stack(np.meshgrid(axes[0][start:start+slab], axes[1], axes[2], indexing='ij'), -1).reshape(-1, 3)
        misses = np.zeros(len(pts), dtype=np.uint16)
        for i in order:
            if not len(pts):
                break
            s, c = trig[i]
            z = 1. - (s * pts[:, 0] + c * pts[:, 2])
            valid = z > 1e-8
            zz = np.where(valid, z, 1.)
            u = focal * (c * pts[:, 0] - s * pts[:, 2]) / zz + cx
            v = cy - focal * pts[:, 1] / zz
            valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
            hit = np.zeros(len(pts), dtype=bool)
            ids = np.flatnonzero(valid)
            mh, mw = masks[i].shape
            # Source pixel coordinates use pixel edges, as does the canvas.
            ui = np.minimum(mw-1, (u[ids] * mw / width).astype(np.int64))
            vi = np.minimum(mh-1, (v[ids] * mh / height).astype(np.int64))
            hit[ids] = masks[i][vi, ui]
            misses += ~hit
            keep = misses <= max_misses
            pts, misses = pts[keep], misses[keep]
        if len(pts):
            robust_count += len(pts)
            robust_lo = np.minimum(robust_lo, pts.min(0)); robust_hi = np.maximum(robust_hi, pts.max(0))
            q = pts[misses == 0]
            if len(q):
                strict_count += len(q)
                strict_lo = np.minimum(strict_lo, q.min(0)); strict_hi = np.maximum(strict_hi, q.max(0))
    def pack(n, a, b):
        if not n:
            return None
        a, b = a-step/2, b+step/2
        return dict(count=int(n), lo=a.tolist(), hi=b.tolist(), extent=(b-a).tolist(), center=((a+b)/2).tolist())
    return dict(strict=pack(strict_count, strict_lo, strict_hi), robust=pack(robust_count, robust_lo, robust_hi), step=step.tolist())


def _necessary_extent(masks, angles, lo, hi, focal, cx, cy, width, height):
    """Approximate lower extent bound from rays that must hit foreground.

    Intersect rays with a conservative hull AABB, not a guessed surface. This
    exposes ambiguity from unobserved top/bottom surfaces in a yaw-only rig.
    Sample interior pixels to avoid using dilated foreground as evidence.
    """
    required_max = np.full(3, -np.inf)
    required_min = np.full(3, np.inf)
    samples = invalid = 0
    for mask, a in zip(masks, angles):
        mh,mw=mask.shape
        interior = mask.copy()
        interior[0]=False; interior[-1]=False; interior[:,0]=False; interior[:,-1]=False
        interior[1:-1,1:-1] &= (mask[:-2,1:-1] & mask[2:,1:-1] & mask[1:-1,:-2] & mask[1:-1,2:])
        ys,xs=np.nonzero(interior)
        if not len(xs):
            continue
        pick=np.unique(np.r_[np.linspace(0,len(xs)-1,min(4096,len(xs)),dtype=int),xs.argmin(),xs.argmax(),ys.argmin(),ys.argmax()])
        u=((xs[pick]+.5)*width/mw-cx)/focal
        v=(cy-(ys[pick]+.5)*height/mh)/focal
        s,c=math.sin(math.radians(a)),math.cos(math.radians(a))
        origin=np.array([s,0.,c]); ray=np.stack((c*u-s,v,-s*u-c),axis=1)
        nonzero=np.abs(ray)>1e-12
        safe=np.where(nonzero,ray,1.)
        t1=(lo-origin)/safe; t2=(hi-origin)/safe
        a1=np.where(nonzero,np.minimum(t1,t2),-np.inf)
        a2=np.where(nonzero,np.maximum(t1,t2),np.inf)
        tmin=np.maximum(0.,a1.max(1)); tmax=a2.min(1)
        valid=(tmax>=tmin)&np.all(nonzero | ((origin>=lo)&(origin<=hi)),axis=1)&np.isfinite(tmax)
        invalid+=int((~valid).sum()); samples+=len(valid)
        if valid.any():
            p=origin+ray[valid]*tmin[valid,None]; q=origin+ray[valid]*tmax[valid,None]
            required_max=np.maximum(required_max,np.minimum(p,q).max(0))
            required_min=np.minimum(required_min,np.maximum(p,q).min(0))
    extent=np.maximum(0.,required_max-required_min)
    if not samples or not np.all(np.isfinite(extent)):
        return None,samples,invalid
    return extent,samples,invalid


def estimate_distance(masks, angles, width, height, side, x_offset, y_offset,
                      canvas_fov_deg, canonical_extent=.98, mesh_scale=1., resolution=128,
                      clipped_views=0):
    """Return report. Candidate uses strict hull; relaxed hull is a sensitivity test.

    All cameras use the same ideal rig as MultiView Config (not VGGT raw poses).
    canonical_extent is a fraction of the canonical unit cube. Pixal's projection
    divides coordinates by mesh_scale, so target world extent is extent/scale.
    """
    if not (0 < canonical_extent <= 1 and mesh_scale > 0 and 0 < canvas_fov_deg < 179):
        raise ValueError('Invalid extent, mesh scale or canvas FOV')
    if resolution not in (64,128,256):
        raise ValueError('resolution must be 64, 128 or 256')
    if len(masks) != len(angles) or not masks:
        raise ValueError('mask/angle mismatch')
    if any(m.ndim != 2 or not m.any() for m in masks):
        raise ValueError('empty or invalid compact mask')
    a = np.sort(np.mod(np.asarray(angles, dtype=np.float64), 360.))
    gaps = np.diff(np.r_[a, a[0]+360.])
    # Duplicates and insufficient orbit coverage undermine consensus.
    report = dict(method='unit_radius_silhouette_hull_v1', canonical_extent=float(canonical_extent),
                  mesh_scale=float(mesh_scale), resolution=int(resolution), views=len(masks),
                  max_yaw_gap_deg=float(gaps.max()), clipped_views=int(clipped_views),
                  candidate_distance=None, accepted=False, warnings=[], work_radius=1.,
                  mask_tolerance_px=1, allowed_misses=int(math.floor(.05*len(masks))))
    warn = report['warnings']
    if len(a)<4 or gaps.min()<1e-4 or gaps.max()>90.001:
        warn.append('insufficient or duplicate angular coverage (need >=4 unique views, max gap <=90 degrees)')
        return report
    if clipped_views:
        warn.append('foreground touches source image boundary; extent may be clipped')
    f = side / (2*math.tan(math.radians(canvas_fov_deg)/2))
    cx, cy = side/2-x_offset, side/2-y_offset
    # All-view positive depth bounds an enclosed yaw orbit. Keep a conservative
    # vertical range from the camera frustum. Reject any solution touching it.
    ylimit = max(abs(cy), abs(height-cy)) / f * 2.5
    lo = np.array([-1., -ylimit, -1.]); hi = -lo
    report['projection'] = dict(focal_px=f, principal_source_px=[cx,cy], canvas_fov_deg=float(canvas_fov_deg))
    # One pixel of tolerance for rasterization only; raw compact masks remain
    # available for the necessary-extent evidence below.
    dilated = [F.max_pool2d(torch.from_numpy(m)[None,None].float(),3,stride=1,padding=1)[0,0].bool().numpy() for m in masks]
    coarse = _carve(dilated, angles, lo, hi, 64, f, cx, cy, width, height, report['allowed_misses'])
    report['coarse'] = coarse
    if coarse['strict'] is None or coarse['robust'] is None:
        warn.append('strict hull empty; no reliable distance')
        return report
    # Conservative refinement box around the relaxed coarse hull. Reject if
    # refinement hits its artificial boundary (possible lost narrow extremum).
    pad = 3*np.asarray(coarse['step'])
    rlo = np.maximum(lo, np.asarray(coarse['robust']['lo'])-pad)
    rhi = np.minimum(hi, np.asarray(coarse['robust']['hi'])+pad)
    fine = _carve(dilated, angles, rlo, rhi, resolution, f,cx,cy,width,height,report['allowed_misses'])
    report['fine'] = fine
    if fine['strict'] is None or fine['robust'] is None:
        warn.append('refined hull empty')
        return report
    strict, robust = fine['strict'], fine['robust']
    e, er = max(strict['extent']), max(robust['extent'])
    d = canonical_extent / (mesh_scale * e)
    report.update(candidate_distance=float(d), relaxed_distance=float(canonical_extent/(mesh_scale*er)),
                  extent_sensitivity=float(abs(er-e)/e),
                  center_fraction_of_extent=float(np.max(np.abs(strict['center']))/e))
    step = np.asarray(fine['step'])
    if np.any(np.asarray(robust['lo']) <= rlo + step*.51) or np.any(np.asarray(robust['hi']) >= rhi - step*.51):
        warn.append('hull touches work/refinement bounds; extent not reliable')
    if abs(er-e)/e > .03:
        warn.append('strict/relaxed extent differs by >3%')
    if report['center_fraction_of_extent'] > .05:
        warn.append('hull center differs from Pixal origin by >5% of extent')
    # Yaw-only visual hull is an outer approximation, even for perfect masks.
    # Use inflated relaxed hull AABB for conservative ray constraints. This is
    # an approximate interval (raster/grid/rig errors), not a formal guarantee.
    bound_lo=np.asarray(robust['lo'])-step*2
    bound_hi=np.asarray(robust['hi'])+step*2
    upper=float(max(bound_hi-bound_lo))
    lower, samples, invalid=_necessary_extent(masks, angles, bound_lo,bound_hi,f,cx,cy,width,height)
    report.update(ray_samples=int(samples), incompatible_ray_samples=int(invalid), extent_upper=upper)
    if lower is None or max(lower)<=0:
        warn.append('could not estimate necessary extent from silhouette rays')
    else:
        lower_max=float(max(lower))
        interval=[float(canonical_extent/(mesh_scale*upper)),float(canonical_extent/(mesh_scale*lower_max))]
        report.update(necessary_extent_xyz=lower.tolist(), extent_lower=lower_max, distance_interval=interval,
                      distance_interval_relative_width=float((interval[1]-interval[0])/d))
        if interval[1]<interval[0] or report['distance_interval_relative_width']>.05:
            warn.append('yaw-only silhouette extent ambiguous (distance interval >5%); audit only')
        if invalid > max(1,.005*samples):
            warn.append('silhouette rays inconsistent with hull bounds')
    if max(step)/e > .03:
        warn.append('grid resolution insufficient for estimated extent')
    report['accepted'] = not warn
    return report
