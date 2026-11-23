"""Experimental SS64 Fill ablation with auditable candidate provenance.

Completely separate from production / existing Force Fill node.  The default
baseline is bit-exact to original `axis_vote` occupancy at the same threshold.
No Shape generator, SLat, or existing node is modified.
"""
from __future__ import annotations

import csv
import json
import math
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, generate_binary_structure, label

from .experimental_ss_force_fill_nodes import Orbit3DSSForceFillExperimental as _Base


def _validate(coords, resolution):
    if not isinstance(coords, torch.Tensor) or coords.ndim != 2 or coords.shape[1] != 4:
        raise TypeError("coords must be a COORDS tensor [N,4]")
    if coords.is_floating_point() or coords.is_complex() or coords.numel() == 0:
        raise ValueError("coords must be non-empty integer tensor")
    a = coords.detach().to('cpu', dtype=torch.int64).numpy()
    if np.any(a[:, 0] != 0) or np.any(a[:, 1:] < 0) or np.any(a[:, 1:] >= resolution):
        raise ValueError("SS coordinates must be batch 0 inside the supplied grid")
    if len(np.unique(a, axis=0)) != len(a):
        raise ValueError("Duplicate SS voxels")
    return a


def _short_gap_votes(grid, max_gap):
    """Vote only in gaps between CONSECUTIVE original occupied cells.

    A long span between first/last occupied in a line can bridge unrelated parts.
    Here each interior gap must contain <= max_gap empty grid cells.
    """
    R = grid.shape[0]
    out = np.zeros_like(grid, dtype=np.uint8)
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for u in range(R):
            for v in range(R):
                line = [slice(None)] * 3
                line[other[0]] = u
                line[other[1]] = v
                line = tuple(line)
                occupied = np.flatnonzero(grid[line])
                if len(occupied) < 2:
                    continue
                for a, b in zip(occupied[:-1], occupied[1:]):
                    if 0 < b - a - 1 <= max_gap:
                        out_line = [slice(None)] * 3
                        out_line[other[0]] = u
                        out_line[other[1]] = v
                        out_line[axis] = slice(int(a) + 1, int(b))
                        out[tuple(out_line)] += 1
    return out


def _planar_candidate_components(candidate_grid, min_voxels, max_small_axis_ratio):
    """Heuristic only: thin 6-connected candidate-only patches (not mesh planes).

    Whole-component rejection is unsafe when valid/invalid additions are joined.
    Consequently the result is diagnostic, except in explicit ablation mode.
    """
    structure = generate_binary_structure(3, 1)
    ids, ncomp = label(candidate_grid, structure=structure)
    counts = np.bincount(ids.ravel(), minlength=ncomp + 1)
    marked = np.zeros_like(candidate_grid)
    components = []
    # Group occupied cells ONCE by component id rather than scanning the whole
    # 64^3 grid separately for every tiny component.
    pts_all = np.argwhere(ids > 0)
    labels_all = ids[pts_all[:, 0], pts_all[:, 1], pts_all[:, 2]]
    order = np.argsort(labels_all, kind='stable')
    starts = np.searchsorted(labels_all[order], np.arange(ncomp + 2), side='left')
    for cid in range(1, ncomp + 1):
        count = int(counts[cid])
        if count < min_voxels:
            continue
        pts = pts_all[order[starts[cid]:starts[cid+1]]]
        lo, hi = pts.min(0), pts.max(0)
        ext = hi - lo + 1
        centered = pts.astype(np.float64) - pts.mean(0)
        ev = np.linalg.eigvalsh((centered.T @ centered) / max(1, len(pts)))
        ev = np.maximum(ev, 0)
        ratio = float(ev[0] / max(ev[1], 1e-10))
        # Avoid flagging one-dimensional rods, even if variance is small.
        span2d = ev[1] > 1.2 and (ev[1] / max(ev[2], 1e-10)) >= 0.025
        thin = span2d and ratio <= max_small_axis_ratio
        if thin:
            marked[pts[:, 0], pts[:, 1], pts[:, 2]] = True
        components.append({
            'component_id': int(cid), 'voxels': count, 'bbox_min': lo.tolist(),
            'bbox_max': hi.tolist(), 'extent': ext.tolist(),
            'pca_variances': [float(x) for x in ev],
            'planarity_ratio': ratio, 'candidate_sheet': bool(thin),
        })
    return marked, sorted(components, key=lambda a: -a['voxels'])


def _ply_points(path, vox, R, color):
    pts = np.argwhere(vox)
    pos = (pts.astype(np.float32) + .5) / float(R) - .5
    with Path(path).open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\n'
                 'comment SS64 voxel centers in native VAE coordinates\n'
                 f'element vertex {len(pos)}\n'
                 'property float x\nproperty float y\nproperty float z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                 'end_header\n').encode('ascii'))
        dt = np.dtype([('xyz', '<f4', (3,)), ('rgb', 'u1', (3,))])
        arr = np.empty(len(pos), dtype=dt)
        arr['xyz'] = pos
        arr['rgb'] = np.array(color, dtype=np.uint8)
        f.write(arr.tobytes())


def _multiview_evidence(original_xyz, candidate_xyz, R, pipeline, views,
                        depth_sources, independent_views, angle_deg,
                        axis_x_source_px, source_width, mask_guard,
                        depth_margin, normal_conf_min, max_original_bg_fraction):
    """Conservative 2D projected SS cell footprint mask veto and depth-front audit.

    Reuses the project's already tested Pixal3D projection and depth-calibration
    functions. Does not assume behind-depth is empty. Fail closed if the
    original SS occupancy is systematically rejected by projected silhouettes.
    """
    from .experimental_hr_free_space_nodes import (
        _getmap, _sample, _apply_axis_x_offset, _cell_corners, _project_corners,
        _footprint_mask_hit, _fit_depth, _angular_agree,
    )
    from ..trellis2.trainers.flow_matching.mixins.image_conditioned_proj import (
        ProjGrid, compute_relative_calc_mat, project_points_to_image_batch,
    )

    if views is None or pipeline is None:
        raise ValueError('Evidence mode requires BOTH pipeline and pixal3d_mv_views')
    if views.get('alphas') is None:
        raise ValueError('PIXAL3D_MV_VIEWS lacks alphas; cannot validate free space')
    from ..orbit_nodes import _require_pixal3d_mv
    _require_pixal3d_mv(pipeline)
    device = torch.device(pipeline.device)
    cam = views['transform_matrix'].float().to(device)
    B, V = cam.shape[:2]
    if B != 1 or V < independent_views:
        raise ValueError('Expected one batch and enough multiview camera positions')
    dist = views['camera_distance'].float().to(device)
    fov = views['camera_angle_x'].float().to(device)
    scale = float(torch.as_tensor(views['mesh_scale']).reshape(-1)[0].item())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid mesh_scale')
    pj = ProjGrid(grid_resolution=R, image_resolution=512).to(device)
    cm = compute_relative_calc_mat(cam, dist, pj.front_view_transform_matrix)
    xyz_base = pj.grid_points
    def world(rows):
        idx = rows[:, 0] * R * R + rows[:, 1] * R + rows[:, 2]
        return (xyz_base[torch.as_tensor(idx, device=device)] / scale / 2.)[None]
    cand = world(candidate_xyz)
    original = world(original_xyz)
    unit = 1.0 / (R - 1) / scale
    cand_corners = _cell_corners(cand, unit)
    original_corners = _cell_corners(original, unit)
    dirs = cam[0, :, :3, 2].detach().cpu().numpy().astype(np.float64)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-10)
    dx = (float(axis_x_source_px) - float(source_width) / 2.) * (512. / source_width)

    n = len(candidate_xyz)
    bg = np.zeros((V, n), dtype=bool)
    bg_original = np.zeros((V, len(original_xyz)), dtype=bool)
    depth = np.zeros((V, n), dtype=bool)
    info = []
    requested = {'none': [], 'moge': ['moge'], 'marigold': ['marigold'],
                 'both': ['moge', 'marigold']}[depth_sources]
    available = [name for name in requested if views.get(name+'_depth_native') is not None
                 and views.get(name+'_alpha_native') is not None]
    for v in range(V):
        alpha = _getmap(views, 'alphas', v)
        alpha_np = alpha.numpy()
        cxy, cvalid = _project_corners(cand_corners, cm[0:1, v], fov[0:1, v], dx, n)
        oxy, ovalid = _project_corners(original_corners, cm[0:1, v], fov[0:1, v],
                                      dx, len(original_xyz))
        _, cand_bg, _ = _footprint_mask_hit(alpha_np, cxy, cvalid, guard=mask_guard)
        _, orig_bg, _ = _footprint_mask_hit(alpha_np, oxy, ovalid, guard=mask_guard)
        bg[v] = cand_bg
        bg_original[v] = orig_bg
        rec = {'view': v, 'mask_background_candidates': int(cand_bg.sum()),
               'mask_background_original': int(orig_bg.sum()), 'depth_fits': {}}
        if available:
            c_proj, c_depth, _ = project_points_to_image_batch(cand, cm[0:1, v], fov[0:1, v], 512)
            o_proj, o_depth, _ = project_points_to_image_batch(original, cm[0:1, v], fov[0:1, v], 512)
            c_d = c_depth[0].detach().cpu().float()
            o_d = o_depth[0].detach().cpu().float()
            cxy_center, cv = _apply_axis_x_offset(c_proj[0].detach().cpu(), c_d, dx)
            oxy_center, ov = _apply_axis_x_offset(o_proj[0].detach().cpu(), o_d, dx)
            ox, oy = (oxy_center[:, 0].round().long().clamp(0, 511).numpy(),
                      oxy_center[:, 1].round().long().clamp(0, 511).numpy())
            pix = oy * 512 + ox
            zbuf = np.full(512*512, np.inf, dtype=np.float32)
            np.minimum.at(zbuf, pix[ov], o_d.numpy()[ov])
            front_anchor = ov & (o_d.numpy() <= zbuf[pix] + 1.5 * unit)
            front_anchor &= _sample(alpha, oxy_center) > .8
            for name in available:
                dm = _getmap(views, name+'_depth_native', v)
                am = _getmap(views, name+'_alpha_native', v)
                nm_key = 'moge_geometry_confidence' if name == 'moge' else 'geometry_confidence'
                nm = _getmap(views, nm_key, v)
                valid_anchor = front_anchor & (_sample(am, oxy_center) > .8)
                if nm is not None:
                    valid_anchor &= (_sample(nm, oxy_center) >= normal_conf_min)
                fit = _fit_depth(_sample(dm, oxy_center), o_d.numpy(), valid_anchor, unit)
                rec['depth_fits'][name] = fit
                if not fit['usable']:
                    continue
                z_est = fit['a'] * _sample(dm, cxy_center) + fit['b']
                margin = max(float(depth_margin), 2 * fit['p90_error_vox']) * unit
                inside_fg = (_sample(alpha, cxy_center) > .8) & (_sample(am, cxy_center) > .8)
                if nm is not None:
                    inside_fg &= _sample(nm, cxy_center) >= normal_conf_min
                front = (cv & inside_fg & np.isfinite(z_est) &
                         (c_d.numpy() < z_est - margin))
                depth[v] |= front
        info.append(rec)
        if (v + 1) % 20 == 0 or v + 1 == V:
            print(f'[Orbit SS64 Fill AB] multiview audit {v+1}/{V}', flush=True)

    mask_confirmed = _angular_agree(bg, dirs, independent_views, angle_deg)
    original_bad = _angular_agree(bg_original, dirs, independent_views, angle_deg)
    original_bg_fraction = float(original_bad.mean()) if len(original_bad) else 0.
    if original_bg_fraction > float(max_original_bg_fraction):
        raise RuntimeError(
            f'Fail-closed: {100*original_bg_fraction:.2f}% of ORIGINAL SS64 coordinates '
            f'contradict silhouettes in >= {independent_views} independent views. '
            'Camera/mask alignment is not reliable enough to veto new SS64. '
            'Set evidence_mode=off and inspect the view calibration.'
        )
    depth_confirmed = _angular_agree(depth, dirs, independent_views, angle_deg)
    return {'mask': mask_confirmed, 'depth': depth_confirmed,
            'mask_votes': bg.sum(axis=0).astype(np.uint16),
            'depth_votes': depth.sum(axis=0).astype(np.uint16),
            'original_background_fraction': original_bg_fraction,
            'views': info, 'depth_usable_sources': available,
            'mask_confirmed': int(mask_confirmed.sum()),
            'depth_confirmed': int(depth_confirmed.sum())}


class Orbit3DSSFillAblationV10:
    """SS64-only ablations: no generator call, no VAE/HR modification."""

    CATEGORY = 'Orbit to 3D/Experimental'
    FUNCTION = 'process'
    OUTPUT_NODE = True
    RETURN_TYPES = ('COORDS', 'INT', 'INT', 'INT', 'STRING')
    RETURN_NAMES = ('coords', 'sparse_structure_resolution', 'added_voxels',
                    'final_voxels', 'report_path')

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'coords': ('COORDS',),
            'sparse_structure_resolution': ('INT', {'forceInput': True}),
            'mode': (['axis_baseline', 'gap_limited', 'near_original',
                      'gap_and_near', 'gap_near_sheet_guard', 'neck_limited'],
                     {'default': 'axis_baseline'}),
            'axis_support_threshold': ('INT', {'default': 2, 'min': 1, 'max': 3}),
            'max_empty_gap_voxels': ('INT', {'default': 12, 'min': 1, 'max': 64}),
            'max_distance_from_original': ('FLOAT', {'default': 3.0, 'min': .5,
                                                      'max': 32., 'step': .5}),
            'sheet_min_voxels': ('INT', {'default': 32, 'min': 8, 'max': 50000}),
            'sheet_planarity_ratio': ('FLOAT', {'default': .12, 'min': .01,
                                                'max': .75, 'step': .01}),
            'neck_clearance_voxels': ('FLOAT', {'default': 2., 'min': 1.25,
                                                'max': 5., 'step': .25}),
            'min_pocket_voxels': ('INT', {'default': 64, 'min': 1, 'max': 50000}),
            'max_added_voxels': ('INT', {'default': 25000, 'min': 0, 'max': 1000000}),
            'evidence_mode': (['off', 'audit', 'veto_mask', 'veto_mask_depth'],
                              {'default': 'off', 'tooltip':
                               'Independent-view geometry evidence. audit only records; veto modes '
                               'exclude CONFIRMED original-free-space conflicts. Depth is experimental.'}),
            'depth_sources': (['moge', 'marigold', 'both', 'none'], {'default': 'moge'}),
            'min_independent_views': ('INT', {'default': 2, 'min': 2, 'max': 8}),
            'min_view_angle_deg': ('FLOAT', {'default': 20., 'min': 1., 'max': 90.}),
            'mask_guard_pixels': ('INT', {'default': 3, 'min': 0, 'max': 12}),
            'depth_front_margin_voxels': ('FLOAT', {'default': 3., 'min': 1.,
                                                    'max': 15., 'step': .5}),
            'normal_confidence_min': ('FLOAT', {'default': .6, 'min': .5,
                                                'max': 1., 'step': .02}),
            'max_original_bg_fraction': ('FLOAT', {'default': .02, 'min': 0.,
                                                    'max': .25, 'step': .005}),
            'axis_x_source_px': ('FLOAT', {'default': 1216., 'min': 0.,
                                           'max': 10000., 'step': .5}),
            'source_image_width_px': ('INT', {'default': 2432, 'min': 32,
                                              'max': 16384}),
            'report_directory': ('STRING', {'default':
                 '/home/ai/orbit3d-cache/experiments/ss64_fill_ablation', 'multiline': False}),
        }, 'optional': {
            'pipeline': ('TRELLIS2PIPELINE',),
            'pixal3d_mv_views': ('PIXAL3D_MV_VIEWS',),
        }}

    @torch.no_grad()
    def process(self, coords, sparse_structure_resolution, mode='axis_baseline',
                axis_support_threshold=2, max_empty_gap_voxels=12,
                max_distance_from_original=3., sheet_min_voxels=32,
                sheet_planarity_ratio=.12, neck_clearance_voxels=2.,
                min_pocket_voxels=64, max_added_voxels=25000,
                evidence_mode='off', depth_sources='moge', min_independent_views=2,
                min_view_angle_deg=20., mask_guard_pixels=3,
                depth_front_margin_voxels=3., normal_confidence_min=.6,
                max_original_bg_fraction=.02, axis_x_source_px=1216.,
                source_image_width_px=2432, report_directory='',
                pipeline=None, pixal3d_mv_views=None):
        R = int(sparse_structure_resolution)
        if R < 8 or R > 128:
            raise ValueError('SS grid resolution must be between 8 and 128')
        xyz_in = _validate(coords, R)
        if axis_support_threshold not in (1, 2, 3):
            raise ValueError('axis_support_threshold must be 1, 2 or 3')
        if evidence_mode not in ('off', 'audit', 'veto_mask', 'veto_mask_depth'):
            raise ValueError('Unknown evidence mode')
        if evidence_mode == 'veto_mask_depth' and depth_sources == 'none':
            raise ValueError('veto_mask_depth requires a depth source')
        if not 0 <= axis_x_source_px < source_image_width_px:
            raise ValueError('axis_x_source_px must be inside source_image_width_px')

        base = _Base()
        grid = base._coords_to_grid(coords.detach().to('cpu', dtype=torch.int64), R)
        original_count = int(grid.sum())
        votes = base._axis_span_votes(grid)
        threshold = int(axis_support_threshold)
        baseline = (votes >= threshold) & ~grid
        gap_votes = _short_gap_votes(grid, int(max_empty_gap_voxels))
        gap_valid = (gap_votes >= threshold) & baseline
        distances = distance_transform_edt(~grid)
        near_valid = baseline & (distances <= float(max_distance_from_original))

        # Candidate-only sheet morphology, never the input SS occupancy.
        planar, planar_components = _planar_candidate_components(
            baseline, int(sheet_min_voxels), float(sheet_planarity_ratio))

        mode_selected = {
            'axis_baseline': baseline,
            'gap_limited': gap_valid,
            'near_original': near_valid,
            'gap_and_near': gap_valid & near_valid,
            'gap_near_sheet_guard': gap_valid & near_valid & ~planar,
        }
        if mode == 'neck_limited':
            # Exactly reuse existing candidate maker: only add, never erase original.
            neck, neck_info = base._neck_limited_candidates(grid,
                float(neck_clearance_voxels), True, int(min_pocket_voxels))
            selected = neck & ~grid
        elif mode in mode_selected:
            selected = mode_selected[mode].copy()
            neck_info = None
        else:
            raise ValueError('Unknown mode: ' + repr(mode))

        evidence = None
        # Audit all baseline candidates AND additional neck-only candidates, so
        # reports stay comparable across modes. Do not use Raw Shape512 meshes.
        pool = baseline | selected
        locations = np.argwhere(pool)
        mask_veto = np.zeros(len(locations), dtype=bool)
        depth_veto = np.zeros(len(locations), dtype=bool)
        if evidence_mode != 'off' and len(locations):
            evidence = _multiview_evidence(
                xyz_in[:, 1:4], locations, R, pipeline, pixal3d_mv_views,
                depth_sources, int(min_independent_views), float(min_view_angle_deg),
                float(axis_x_source_px), int(source_image_width_px),
                int(mask_guard_pixels), float(depth_front_margin_voxels),
                float(normal_confidence_min), float(max_original_bg_fraction))
            mask_veto = evidence['mask']
            depth_veto = evidence['depth']
            if evidence_mode.startswith('veto_'):
                veto = mask_veto | (depth_veto if evidence_mode == 'veto_mask_depth' else False)
                selected[locations[:, 0], locations[:, 1], locations[:, 2]] &= ~veto
        added_count = int(selected.sum())
        if added_count > int(max_added_voxels):
            raise RuntimeError(f'Mode {mode}: would add {added_count} voxels; '
                               f'max_added_voxels={max_added_voxels}')
        merged = grid | selected
        if np.any(grid & ~merged):
            raise RuntimeError('Original SS voxels must never be removed')
        out_coords = base._grid_to_coords(merged)
        report_root = Path(report_directory or '/home/ai/orbit3d-cache/experiments/ss64_fill_ablation').expanduser().resolve()
        report_root.mkdir(parents=True, exist_ok=True)
        report_dir = report_root / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
        report_dir.mkdir(exist_ok=False)
        selected_pool = selected[locations[:, 0], locations[:, 1], locations[:, 2]]
        baseline_pool = baseline[locations[:, 0], locations[:, 1], locations[:, 2]]
        records = {
            'xyz': locations.astype(np.int16), 'axis_votes': votes[pool],
            'gap_votes': gap_votes[pool], 'distance_to_original': distances[pool].astype(np.float32),
            'baseline_candidate': baseline_pool, 'planar_candidate': planar[pool],
            'mask_confirmed_background': mask_veto, 'depth_confirmed_front': depth_veto,
            'selected_for_fill': selected_pool,
        }
        if evidence is not None:
            records['mask_view_votes'] = evidence['mask_votes']
            records['depth_view_votes'] = evidence['depth_votes']
        np.savez_compressed(report_dir / 'ss64_candidates.npz', **records,
                            original_xyz=xyz_in[:, 1:4].astype(np.int16),
                            selected_xyz=np.argwhere(selected).astype(np.int16),
                            resolution=np.int32(R))
        with (report_dir / 'ss64_candidates.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['x', 'y', 'z', 'axis_votes', 'gap_votes',
                             'distance_to_original', 'planar_candidate',
                             'mask_veto', 'depth_veto', 'selected'])
            for i, loc in enumerate(locations):
                writer.writerow([*loc.tolist(), int(records['axis_votes'][i]),
                      int(records['gap_votes'][i]),
                      round(float(records['distance_to_original'][i]), 3),
                      int(records['planar_candidate'][i]), int(mask_veto[i]),
                      int(depth_veto[i]), int(selected_pool[i])])
        _ply_points(report_dir / 'ss_original.ply', grid, R, (180, 180, 180))
        _ply_points(report_dir / 'ss_baseline_additions.ply', baseline, R, (240, 160, 35))
        _ply_points(report_dir / 'ss_selected_additions.ply', selected, R, (44, 198, 136))
        _ply_points(report_dir / 'ss_baseline_rejected.ply', baseline & ~selected, R, (245, 55, 75))
        _ply_points(report_dir / 'ss_sheet_hypothesis.ply', planar, R, (170, 70, 235))
        if evidence is not None:
            confirmed_grid = np.zeros_like(grid)
            confirmed_grid[locations[:, 0], locations[:, 1], locations[:, 2]] = mask_veto | depth_veto
            _ply_points(report_dir / 'ss_mv_confirmed_conflicts.ply', confirmed_grid, R,
                        (255, 40, 210))

        baseline_count = int(baseline.sum())
        summary = {
            'schema': 'orbit_ss64_fill_ablation_v10', 'mode': mode, 'resolution': R,
            'original': original_count, 'baseline_axis_added': baseline_count,
            'output_added': added_count, 'output_total': int(merged.sum()),
            'baseline_rejected': int((baseline & ~selected).sum()),
            'axis_support_threshold': threshold,
            'max_empty_gap_voxels': int(max_empty_gap_voxels),
            'max_distance_from_original': float(max_distance_from_original),
            'near_original_baseline_candidates': int(near_valid.sum()),
            'gap_valid_baseline_candidates': int(gap_valid.sum()),
            'gap_and_near_candidates': int((gap_valid & near_valid).sum()),
            'sheet_hypothesis_candidates': int(planar.sum()),
            'planar_components': planar_components[:100],
            'evidence_mode': evidence_mode, 'depth_sources': depth_sources,
            'independent_views': int(min_independent_views),
            'axis_x_source_px': float(axis_x_source_px),
            'source_image_width_px': int(source_image_width_px),
            'mask_contradiction_count': int(mask_veto.sum()),
            'depth_front_count': int(depth_veto.sum()),
            'original_ss_preserved': bool(np.all(merged[grid])),
            'neck_info': neck_info,
            'description': (
                'Baseline original axis_vote over every first-to-last occupied line. '
                'Other modes test whether long spans / distance / planar candidate patches '
                'cause Shape512 parasites. No automatic claim of correct/incorrect SS labels. '
                'These are candidate proposals to test semantically after Shape512.'
            ),
        }
        if evidence is not None:
            summary['geometry_evidence'] = {
                'original_background_fraction': evidence['original_background_fraction'],
                'depth_usable_sources': evidence['depth_usable_sources'],
                'mask_confirmed': evidence['mask_confirmed'],
                'depth_confirmed': evidence['depth_confirmed'],
                'views': evidence['views'],
            }
        (report_dir / 'report.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(f'[Orbit3D SS Fill V10] {mode}: original {original_count:,}, '
              f'axis baseline +{baseline_count:,}, selected +{added_count:,}, '
              f'output {int(merged.sum()):,}; report={report_dir}', flush=True)
        return out_coords, R, added_count, int(merged.sum()), str(report_dir / 'report.json')
