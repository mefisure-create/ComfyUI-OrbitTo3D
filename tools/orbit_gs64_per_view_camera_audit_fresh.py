#!/usr/bin/env python3
"""GS64 A0.3 fresh dataset: verified per-view FOV and derived camera bundles.
No historical images, masks, tracks, GT or camera distance reused. Input native
camera checkpoint must have been exported from this exact dataset using the
unchanged MultiView Config with its common FOV. Read-only; no inference.
Requires the previous A0.3 and A0.1 scripts in the same directory.
"""
import argparse
import copy
import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open
from orbit_gs64_alignment_audit import (
    require, read_json, write_json, encoded_dict, load_manifest, camera_bundle, stats,
)
from orbit_gs64_per_view_camera_audit import (
    sha_file, audit_sha, array1, vsr, read_fields, tensor, make_rig,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--yaws', type=Path, required=True)
    p.add_argument('--base-cameras', type=Path, required=True,
                   help='Native nominal camera export of this NEW dataset, not historical cameras')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--views', type=int, default=120)
    p.add_argument('--fov-tolerance-deg', type=float, default=.01)
    a = p.parse_args()
    ds, out, base_path = a.dataset.resolve(), a.output.resolve(), a.base_cameras.resolve()
    n = a.views
    require(n >= 3 and a.fov_tolerance_deg > 0, 'Invalid views or tolerance')
    require(not out.exists() and not out.is_relative_to(ds), 'Output must be new and outside input dataset')
    manifest_path, manifest, dirs = load_manifest(ds, n)
    session = manifest['session_id']
    vm, _ = vsr(ds, n, session)
    requested = array1(vm.get('per_view_fov_deg'), n, 'VSR per_view_fov_deg')
    require(np.all((requested > 0) & (requested <= 170)), 'Invalid requested FOV')
    yaw = array1(read_json(a.yaws), n, 'estimated yaw')
    require(np.all((yaw >= 0) & (yaw < 360)) and abs(yaw[0]) < 1e-6,
            'Expected clockwise-positive [0,360) yaw and first view 0')
    base0 = read_json(base_path)
    require(base0.get('source') == 'PIXAL3D_MV_VIEWS in memory; no camera reconstruction',
            'Expected native Pixal3D camera export, not an experimental rig')
    base, _, _, _ = camera_bundle(base_path, n, audit_sha(base0))
    C = np.asarray([v['camera_to_world'] for v in base['views']])
    nominal = np.degrees(np.arctan2(C[:,0,3], -C[:,1,3])) % 360
    nominal[0] = 0
    base_fov = np.array([math.degrees(v['camera_angle_x_rad']) for v in base['views']])
    dist = np.array([v['camera_distance'] for v in base['views']])
    require(np.allclose(C[:,2,3], 0, atol=1e-5), 'Native rig not horizontal')
    require(np.allclose((nominal - np.arange(n)*360/n + 180)%360-180, 0, atol=1e-3),
            'Native rig not nominal uniform yaw order')
    require(np.allclose(base_fov, base_fov[0], atol=1e-4, rtol=0), 'Native rig must use common FOV')
    require(np.allclose(dist, dist[0], atol=1e-5, rtol=1e-5), 'Native rig must use fixed orbit distance')
    # The saved common FOV is a second check on the native checkpoint. It cannot
    # prove that the checkpoint was exported from this exact image set.
    meta = read_json(ds/'loop_static_context.json')
    require(meta.get('orbit3d_cache_type') == 'loop_static_context_meta' and
            int(meta.get('version', -1)) == 1 and meta.get('session_id') == session,
            'Invalid loop_static_context.json or session mismatch')
    common = float(meta['fov'])
    require(math.isfinite(common) and abs(common-base_fov[0]) <= a.fov_tolerance_deg,
            f'Native camera FOV {base_fov[0]} differs from this dataset common FOV {common}; export fresh cameras')
    rows=[]; actual=[]
    delta = (yaw-nominal+180)%360-180
    for i, path in enumerate(dirs):
        j, fields = read_fields(path)
        require(j['iteration_index']==i and j['session_id']==session, f'view {i}: session/order mismatch')
        mg = encoded_dict(fields['moge_geometry'])
        shape = mg['points']['shape']; h,w = shape[1:3]
        require(shape==[1,h,w,3] and h==w and [w,h]==base['native_image_size_wh'] and
                fields['mask']['shape']==[1,h,w] and fields['image']['shape'][:3]==[1,h,w],
                f'view {i}: new geometry/image/mask/camera grid mismatch')
        with safe_open(str(path/'tensors.safetensors'), framework='pt', device='cpu') as f:
            k = tensor(f, mg['intrinsics'])
            require(tuple(k.shape)==(1,3,3), f'view {i}: K shape')
            K = k[0].double().numpy()
            require(np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0 and
                    np.allclose(K[2],[0,0,1],atol=1e-5) and
                    np.allclose(K[:2,2],[.5,.5],atol=1e-5) and
                    abs(K[0,1])<1e-5 and abs(K[1,0])<1e-5 and
                    abs(K[0,0]-K[1,1])/K[0,0]<1e-5,
                    f'view {i}: K not representable as normalized centered square-camera FOV')
        ff = math.degrees(2*math.atan(.5/K[0,0])); actual.append(ff)
        rows.append(dict(view=i, nominal_yaw_deg=float(nominal[i]), estimated_yaw_deg=float(yaw[i]),
                         yaw_delta_deg=float(delta[i]), native_common_fov_deg=float(base_fov[i]),
                         requested_fov_deg=float(requested[i]), actual_fov_deg=ff,
                         abs_fov_error_deg=abs(ff-requested[i])))
        if i==0 or (i+1)%10==0 or i+1==n:
            print(f'[{i+1}/{n}] requested={requested[i]:.6f} actual={ff:.6f} yaw={yaw[i]:.6f}', flush=True)
    actual=np.asarray(actual); errors=np.abs(actual-requested)
    ok=bool(np.all(errors<=a.fov_tolerance_deg)); msha=sha_file(manifest_path)
    source=dict(baseline_camera=str(base_path), baseline_camera_sha256=base['camera_bundle_sha256'],
                baseline_camera_file_sha256=sha_file(base_path), new_dataset=str(ds),
                new_manifest_sha256=msha, yaw_file=str(a.yaws.resolve()), yaw_sha256=sha_file(a.yaws),
                distance_policy='fixed native orbit distance of the NEW dataset',
                fov_source='stored MoGe normalized intrinsics; verified against VSR manifest')
    summary=dict(stage='GS64-A0.3-fresh', dataset=str(ds), views=n, session_id=session,
                 new_manifest_sha256=msha, native_camera=str(base_path), native_camera_distance=float(dist[0]),
                 mesh_scale=base['mesh_scale'], native_common_fov_deg=common,
                 fov_verified_views=int((errors<=a.fov_tolerance_deg).sum()),
                 fov_verification_pass=ok, fov_tolerance_deg=a.fov_tolerance_deg,
                 requested_fov_deg=stats(requested), actual_fov_deg=stats(actual),
                 abs_fov_error_deg=stats(errors), fov_change_from_native_deg=stats(actual-base_fov),
                 yaw_delta_deg=stats(delta), abs_yaw_delta_deg=stats(np.abs(delta)), rigs={},
                 camera_comparison=None,
                 notes=['Fresh dataset: no historical image/mask/track comparison or historical radius used.',
                        'Native camera must be exported from this exact dataset. Matching canvas and common FOV are checks, not independent proof of camera-to-image provenance.',
                        'Yaw array must be in VSR batch order; array alone cannot prove source-frame identity.',
                        'Only fov and yaw_fov are compatible with the stored per-view MoGe K. Baseline and yaw are camera-only controls.',
                        'No MoGe inference, camera fitting, or scale optimization. Camera distance is fixed to the new native checkpoint.'])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gs64_a03_fresh_',dir=out.parent) as td:
        work=Path(td)/'result'; work.mkdir()
        with (work/'per_view_camera_statistics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        if ok:
            for name, (yy,ff) in {'baseline':(nominal,base_fov),'yaw':(yaw,base_fov),
                                   'fov':(nominal,actual),'yaw_fov':(yaw,actual)}.items():
                j=copy.deepcopy(base) if name=='baseline' else make_rig(base,yy,ff,name,source)
                fn=f'camera_config_{name}.json'; path=work/fn
                write_json(path,j); fingerprint=audit_sha(j); camera_bundle(path,n,fingerprint)
                summary['rigs'][name]=dict(path=str(out/fn),shape_input_audit_sha256=fingerprint,
                    camera_bundle_sha256=j['camera_bundle_sha256'],compatible_with_new_moge_intrinsics=name in ('fov','yaw_fov'))
        else:
            summary['notes'].append('No cameras emitted: requested vs stored MoGe FOV mismatch')
        write_json(work/'summary.json',summary); work.rename(out)
    print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
    if not ok: raise SystemExit(2)


if __name__=='__main__':
    main()
