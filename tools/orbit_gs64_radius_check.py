#!/usr/bin/env python3
"""GS64 camera-only diagnostic: couple per-view focal length and orbit radius.
Requires the existing A0.1 and A0.3 tools alongside this script. No inference,
feature extraction, depth correction, optimization or changes to datasets.
"""
import argparse
import copy
import hashlib
import math
import tempfile
from pathlib import Path
import numpy as np
from orbit_gs64_alignment_audit import require, read_json, write_json, camera_bundle, stats
from orbit_gs64_per_view_camera_audit import audit_sha, evaluate_rigs, sha_file


def coupled_rig(base, individual):
    j = copy.deepcopy(individual)
    b, v = base['views'], j['views']
    require(len(b) == len(v) and len(v) >= 3, 'View count mismatch')
    require(base['native_image_size_wh'] == j['native_image_size_wh'] and
            base['mesh_scale'] == j['mesh_scale'], 'Camera grid/scale mismatch')
    f0 = np.array([x['camera_angle_x_rad'] for x in b], dtype=np.float64)
    d0 = np.array([x['camera_distance'] for x in b], dtype=np.float64)
    require(np.allclose(f0, f0[0], atol=1e-6, rtol=0) and
            np.allclose(d0, d0[0], atol=1e-5, rtol=0), 'Expected shared-FOV fixed-radius baseline')
    f = np.array([x['camera_angle_x_rad'] for x in v], dtype=np.float64)
    d = np.array([x['camera_distance'] for x in v], dtype=np.float64)
    require(np.allclose(d, d0, atol=1e-5, rtol=0), 'Input individual rig must have baseline radius')
    ratio = np.tan(f0 / 2) / np.tan(f / 2)
    require(np.isfinite(ratio).all() and np.all(ratio > 0), 'Invalid focal ratio')
    for i, x in enumerate(v):
        c = np.asarray(x['camera_to_world'], dtype=np.float64).copy()
        require(abs(c[2,3]) < 1e-5 and np.allclose(c[:3,3], c[:3,2]*d[i], atol=1e-5, rtol=1e-5),
                f'View {i}: expected horizontal orbit looking at origin')
        c[:3,3] *= ratio[i]
        x.update(camera_to_world=c.tolist(), world_to_camera=np.linalg.inv(c).tolist(),
                 camera_distance=float(d0[i]*ratio[i]))
    j['gs64_variant'] = 'yaw_fov_radius'
    j['source'] = 'GS64 experimental derived rig; NOT native PIXAL3D_MV_VIEWS export'
    j.pop('shape_input_audit_sha256', None)
    j['gs64_provenance'] = dict(j.get('gs64_provenance', {}),
        distance_policy='d_i = d_native * tan(FOV_native/2) / tan(FOV_i/2); no optimization',
        input_baseline_camera_sha256=base['camera_bundle_sha256'],
        input_individual_camera_sha256=individual['camera_bundle_sha256'])
    j['camera_bundle_sha256'] = hashlib.sha256(b''.join(np.asarray(a,dtype='<f4').tobytes(order='C') for a in (
        [x['camera_to_world'] for x in v], [x['camera_angle_x_rad'] for x in v],
        [x['camera_distance'] for x in v]))).hexdigest()
    return j, ratio


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a03', type=Path, required=True)
    p.add_argument('--tracks', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--feature-resolution', type=int, default=1024)
    p.add_argument('--track-origin', required=True, choices=['historical_baseline','new_yaw_fov'], help='Describe the rig used to select these tracks; important for selection bias')
    a=p.parse_args()
    root=a.a03.resolve(); out=a.output.resolve(); require(not out.exists(), f'Output exists: {out}')
    require(a.feature_resolution>0, 'Invalid feature resolution')
    meta=read_json(root/'summary.json'); require(meta['fov_verification_pass'], 'A0.3 FOV verification failed')
    n=int(meta['views']); rigs={}
    for name in ('baseline','yaw','fov','yaw_fov'):
        path=root/f'camera_config_{name}.json'; fingerprint=meta['rigs'][name]['shape_input_audit_sha256']
        j,_,_,_=camera_bundle(path,n,fingerprint)
        require(j['camera_bundle_sha256']==meta['rigs'][name]['camera_bundle_sha256'], f'{name}: camera hash mismatch')
        rigs[name]=j
    if a.track_origin=='historical_baseline':
        require(meta.get('conditioning_image_equal_views')==n and meta.get('vsr_raw_bitwise_equal') is True,
                'Historical tracks require identical references')
    coupled,ratio=coupled_rig(rigs['baseline'], rigs['yaw_fov']); rigs['yaw_fov_radius']=coupled
    result=evaluate_rigs(rigs,a.tracks,a.feature_resolution)
    result['notes']=[
        'All variants use identical holdout tracks and the same two baseline-selected anchor views per track; no rig-specific pruning.',
        'Track membership is conditioned on the original selection rig: '+a.track_origin+'. Not an unbiased camera benchmark.',
        'yaw_fov_radius keeps f/d constant at the rotation center. This is a weak-perspective framing hypothesis, not measured physical distance.',
        'No depth or pose optimization; no refitting of the other camera variants. Pixel-center convention matches A0.3.',
    ]
    summary=dict(stage='GS64-camera-radius-check',views=n,track_origin=a.track_origin,tracks=str(a.tracks.resolve()),
                 tracks_sha256=sha_file(a.tracks),source_a03=str(root),feature_resolution=a.feature_resolution,
                 focal_radius_ratio=stats(ratio),radius=stats([x['camera_distance'] for x in coupled['views']]),
                 shape_input_audit_sha256=audit_sha(coupled),camera_bundle_sha256=coupled['camera_bundle_sha256'],
                 camera_comparison=result)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gs64_radius_',dir=out.parent) as tmp:
        work=Path(tmp)/'result';work.mkdir()
        path=work/'camera_config_yaw_fov_radius.json';write_json(path,coupled);camera_bundle(path,n,audit_sha(coupled))
        write_json(work/'summary.json',summary);work.rename(out)
    print('rig                         P50       P90       P95       >2.5px or invalid')
    for name,r in result['variants'].items():
        s=r['reprojection_px'];print(f"{name:24s} {s['p50']:9.3f} {s['p90']:9.3f} {s['p95']:9.3f} {100*r['fraction_over_2p5_px_or_invalid']:11.2f}%")
    print(f'Wrote {out}')

if __name__=='__main__': main()
