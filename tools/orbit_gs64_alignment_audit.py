#!/usr/bin/env python3
"""GS64-A0.1: read-only Unified cache geometry audit, optional exact Pixal3D pose export.
No inference, alignment fitting, bbox normalization, GT, or source writes.
Requires numpy, torch, safetensors, Pillow (existing ComfyUI environment).
"""
import argparse
import colorsys
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image
from safetensors import safe_open

DATASET = Path('/home/ai/orbit3d-gt-dataset/Item_03_dataset')
OUTPUT = Path('/home/ai/orbit3d-gt-dataset/results/Item_03_GS64/A0')
ITEM03_CAMERA_SHA = 'b66a2135d7aaf9e7865978fc75d11bb97dd36c8b546ef28f5b5de44de20b6c82'
D = np.diag([1., -1., -1.])  # OpenCV to Blender camera
B = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])  # mesh to Blender world
PLY_DTYPE = np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def encoded_dict(node):
    require(isinstance(node, dict) and node.get('kind') == 'dict', 'Expected encoded dictionary')
    out = {}
    for k,v in node['items']:
        if k.get('kind') == 'scalar' and isinstance(k.get('value'), str):
            require(k['value'] not in out, 'Duplicate encoded dictionary key')
            out[k['value']] = v
    return out


def item_dir(dataset, ref):
    p = Path(ref['path'])
    # A persistent snapshot may have relocated absolute paths. Only resolve
    # within the explicitly selected dataset, never read an older session.
    tail = p.parts
    require('spill' in tail, f'Unexpected ref path: {p}')
    i = len(tail)-1-tail[::-1].index('spill')
    require(len(tail[i:]) == 3 and tail[i+1] == 'Unified', f'Unexpected Unified ref: {p}')
    result = (dataset / Path(*tail[i:])).resolve()
    require(result.is_relative_to(dataset), f'Path escapes dataset: {result}')
    require((result/'item.json').is_file() and (result/'tensors.safetensors').is_file(), f'Incomplete item: {result}')
    return result


def load_manifest(dataset, expected):
    path = dataset/'spill_Unified_manifest.json'
    m = read_json(path)
    require(m.get('orbit3d_cache_type') == 'generic_spill_manifest' and str(m.get('stream','')).lower() == 'unified', 'Not a Unified generic spill manifest')
    refs = m['items']
    require(len(refs) == expected and int(m.get('item_count',len(refs))) == expected, f'Expected {expected} views, found {len(refs)}')
    idx = [int(r['iteration_index']) for r in refs]
    require(idx == list(range(expected)), f'Manifest ordering invalid: {idx}')
    dirs = [item_dir(dataset,r) for r in refs]
    require(len(set(dirs)) == expected, 'Duplicate view directories')
    return path, m, dirs


def load_view(path):
    j = read_json(path/'item.json')
    tree = j['tree']
    require(tree.get('kind') == 'bundle' and len(tree['values']) == 1, f'{path}: invalid bundle')
    fields = encoded_dict(tree['values'][0])
    moge = encoded_dict(fields['moge_geometry'])
    needed = {k:moge[k] for k in ('points','depth','normal','mask','intrinsics')}
    needed['foreground'] = fields['mask']
    out = {}
    with safe_open(str(path/'tensors.safetensors'),framework='pt',device='cpu') as f:
        for k,node in needed.items():
            require(node.get('kind') == 'torch', f'{path}: {k} not tensor')
            t = f.get_tensor(node['key'])
            require(tuple(t.shape) == tuple(node['shape']), f'{path}: shape mismatch {k}')
            require(t.shape[0] == 1, f'{path}: {k} expected batch 1')
            if str(t.dtype) == 'torch.bfloat16':
                t = t.float()
            out[k] = t[0].numpy()
    p = out['points']; h,w = p.shape[:2]
    require(p.shape == (h,w,3) and out['normal'].shape == p.shape, f'{path}: point/normal shape')
    for k in ('depth','mask'):
        require(out[k].shape == (h,w), f'{path}: {k} shape')
    require(out['intrinsics'].shape == (3,3), f'{path}: intrinsics shape')
    require(out['foreground'].ndim == 2, f'{path}: foreground shape')
    return out


def stats(x):
    a = np.asarray(x).reshape(-1)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0,p01=None,p10=None,p50=None,p90=None,p95=None,p99=None,max=None)
    v = np.percentile(a,[1,10,50,90,95,99])
    return dict(n=int(len(a)), **{k:float(x) for k,x in zip(('p01','p10','p50','p90','p95','p99'),v)},max=float(a.max()))


def bbox(p):
    if len(p)==0:
        return None
    mn=p.min(axis=0); mx=p.max(axis=0)
    return dict(min=mn.tolist(),max=mx.tolist(),extent=(mx-mn).tolist(),center=((mx+mn)/2).tolist())


def camera_bundle(path, expected, expected_sha):
    j=read_json(path)
    require(j.get('schema') == 'orbit3d_pixal3d_mv_camera_checkpoint_v1', 'Unsupported camera checkpoint schema')
    views=j['views']; require(len(views)==expected and j['view_count']==expected,'Camera count mismatch')
    require([int(v['index']) for v in views] == list(range(expected)), 'Camera order invalid')
    C=np.array([v['camera_to_world'] for v in views],dtype=np.float64)
    fov=np.array([v['camera_angle_x_rad'] for v in views],dtype=np.float64)
    dist=np.array([v['camera_distance'] for v in views],dtype=np.float64)
    m=float(j['mesh_scale'])
    require(C.shape==(expected,4,4) and np.isfinite(C).all() and np.isfinite(fov).all() and np.isfinite(dist).all() and np.isfinite(m) and m>0,'Invalid camera values')
    require(np.allclose(C[:,3,:],[0,0,0,1],atol=1e-5),'Invalid affine pose')
    R=C[:,:3,:3]
    require(np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-4) and np.allclose(np.linalg.det(R),1,atol=1e-4),'Invalid rotation')
    require(np.all((fov>0)&(fov<math.pi)) and np.all(dist>0) and np.allclose(np.linalg.norm(C[:,:3,3],axis=1),dist,atol=1e-5,rtol=1e-5),'Invalid FOV/distance')
    sha=hashlib.sha256(b''.join(np.ascontiguousarray(a,dtype='<f4').tobytes() for a in (C,fov,dist))).hexdigest()
    require(sha==j['camera_bundle_sha256'], 'Stored camera fingerprint does not match matrices/FOV/distance')
    # Historical Shape Input Audit hashes keys, tensor shapes and mesh_scale too.
    audit_h=hashlib.sha256()
    for key,value in [('transform_matrix',C[None]),('camera_angle_x',fov[None]),('camera_distance',dist[None]),('mesh_scale',m)]:
        a=np.asarray(value,dtype='<f4')
        audit_h.update(key.encode()); audit_h.update(str(tuple(a.shape)).encode()); audit_h.update(a.tobytes(order='C'))
    audit_sha=audit_h.hexdigest()
    require(audit_sha==expected_sha, f'Historical Shape Input Audit camera fingerprint mismatch: {audit_sha}; expected {expected_sha}')
    j['shape_input_audit_sha256']=audit_sha
    F=np.array([[1.,0,0,0],[0,0,-1.,-dist[0]],[0,1.,0,0],[0,0,0,1.]])
    # Mirror actual conditioning calc_mat's main-view canonicalization.
    A=F@np.linalg.inv(C[0])@C
    return j,A,fov,m


def transform_points(p,A,m):
    # Row-vector form of q = m B^-1 (R D p + t).
    return m*((p@D@A[:3,:3].T + A[:3,3])@B)


class PlyWriter:
    def __init__(self,path):
        self.path=path; self.body=path.with_suffix('.body.tmp'); self.f=self.body.open('wb'); self.n=0
    def add(self,p,rgb):
        a=np.empty(len(p),dtype=PLY_DTYPE)
        for k,i in zip('xyz',range(3)): a[k]=p[:,i]
        for k,v in zip(('red','green','blue'),rgb): a[k]=v
        self.f.write(a.tobytes()); self.n+=len(p)
    def close(self):
        self.f.close()
        header=(f'ply\nformat binary_little_endian 1.0\nelement vertex {self.n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode('ascii')
        with self.path.open('wb') as out, self.body.open('rb') as inp:
            out.write(header); shutil.copyfileobj(inp,out,1024*1024)
        self.body.unlink()


def audit_view(data,index,stride,fg_invert,A=None,fov=None,m=None,native_size=None):
    p=data['points']; z=p[...,2]; depth=data['depth']; norm=data['normal']; h,w=z.shape
    valid=data['mask'].astype(bool)
    fg0=np.asarray(data['foreground'],dtype=np.float32)
    require(np.isfinite(fg0).all() and fg0.min()>=-1e-5 and fg0.max()<=1+1e-5, f'View {index}: foreground mask outside [0,1]')
    if fg_invert: fg0=1-fg0
    fh,fw=fg0.shape
    require(abs(fw/fh-w/h)<1e-3, f'View {index}: foreground and MoGe aspect ratios differ; explicit pixel transform needed')
    fg=np.asarray(Image.fromarray((fg0>0.5).astype(np.uint8)).resize((w,h),Image.Resampling.NEAREST)).astype(bool) if (fh,fw)!=(h,w) else fg0>0.5
    finite=np.isfinite(p).all(axis=-1)
    good=valid&fg&finite&(z>0)
    # Audit at fixed grid samples; mask counts use every pixel.
    sl=(slice(None,None,stride),slice(None,None,stride))
    mask=good[sl]; yy,xx=np.nonzero(mask); yy=yy*stride; xx=xx*stride
    require(len(xx)>0,f'View {index}: no valid foreground samples')
    pp=p[yy,xx].astype(np.float64); dd=depth[yy,xx].astype(np.float64); nn=norm[yy,xx].astype(np.float64)
    K=np.array(data['intrinsics'],dtype=np.float64)
    require(np.isfinite(K).all() and np.allclose(K[2],[0,0,1],atol=1e-4) and K[0,0]>0 and K[1,1]>0, f'View {index}: invalid intrinsics')
    # Evaluate both units and both center conventions; select one globally in report.
    xy=pp@K.T; xy=xy[:,:2]/xy[:,2,None]
    repro={}
    for unit,pr in [('normalized',xy*np.array([w,h])),('pixels',xy)]:
        for center in (0.,0.5):
            e=np.linalg.norm(pr-np.column_stack((xx+center,yy+center)),axis=1)
            repro[f'{unit}_center_{center:g}']=stats(e)
    delta=np.abs(dd-pp[:,2]); rel=delta/np.maximum(np.abs(pp[:,2]),1e-12)
    normal_len=np.linalg.norm(nn,axis=1)
    # Compare oriented predicted normals with tangents on a local point-map
    # stencil. Exclude invalid neighbors and steep depth discontinuities.
    interior=(yy>0)&(yy<h-1)&(xx>0)&(xx<w-1)
    y,x=yy[interior],xx[interior]
    neigh=good[y-1,x]&good[y+1,x]&good[y,x-1]&good[y,x+1]
    y,x=y[neigh],x[neigh]
    if len(y):
        lr=p[y,x+1]-p[y,x-1]; ud=p[y+1,x]-p[y-1,x]
        d0=z[y,x]; jump=np.maximum.reduce([abs(z[y,x+1]-d0),abs(z[y,x-1]-d0),abs(z[y+1,x]-d0),abs(z[y-1,x]-d0)])
        g=np.cross(lr,ud); n=norm[y,x]; gl=np.linalg.norm(g,axis=1); nl=np.linalg.norm(n,axis=1)
        ok=(jump<0.02*d0)&(gl>1e-12)&(nl>1e-12)&np.isfinite(nl)&np.isfinite(gl)
        cosine=(g[ok]*n[ok]).sum(axis=1)/(gl[ok]*nl[ok]); cosine=np.clip(cosine,-1,1)
    else: cosine=np.array([])
    inter=int((valid&fg).sum()); union=int((valid|fg).sum()); fg_count=int(fg.sum())
    result=dict(index=index,geometry_hw=[h,w],foreground_hw=[fh,fw],sample_count=len(pp),
        mask_counts=dict(moge=int(valid.sum()),foreground=fg_count,intersection=inter,union=union,
            foreground_valid_fraction=inter/max(fg_count,1),iou=inter/max(union,1),
            inverse_mask_iou=int((valid&~fg).sum())/max(int((valid|~fg).sum()),1),
            invalid_points_inside_both=int((valid&fg&~finite).sum()),nonpositive_z_inside_both=int((valid&fg&finite&(z<=0)).sum())),
        intrinsics=K.tolist(),depth_z=stats(pp[:,2]),stored_depth=stats(dd),depth_nonfinite_samples=int((~np.isfinite(dd)).sum()),
        depth_abs_delta=stats(delta),depth_rel_delta=stats(rel),pinhole_error_px=repro,normal_length=stats(normal_len),
        normal_abs_cosine=stats(np.abs(cosine)),normal_signed_cosine=stats(cosine),camera_space_bbox=bbox(pp))
    q=None
    if A is not None:
        require(native_size==[fw,fh], f'View {index}: camera native size {native_size} differs from cached mask {[fw,fh]}')
        require(w==h and fw==fh, f'View {index}: current Pixal3D comparison expects square image')
        q=transform_points(pp,A,m)
        f=w/2/math.tan(fov/2)
        pix=pp[:,:2]/pp[:,2,None]*f+np.array([w/2,h/2])
        # Raw points projected through actual Pixal3D K; report both pixel conventions.
        result['pixal_fov_deg']=math.degrees(fov)
        result['pixal_centered_K_pixels']=[[f,0,w/2],[0,f,h/2],[0,0,1]]
        result['pixal_pinhole_error_px']={f'center_{c:g}':stats(np.linalg.norm(pix-np.column_stack((xx+c,yy+c)),axis=1)) for c in (0.,.5)}
        result['raw_mesh_bbox']=bbox(q)
        result['raw_outside_cube_fraction']=float((np.abs(q)>0.5).any(axis=1).mean())
    return result, q


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,default=DATASET); ap.add_argument('--output',type=Path,default=OUTPUT)
    ap.add_argument('--cameras',type=Path,help='Exact Pixal3D camera checkpoint; omit for camera-independent audit')
    ap.add_argument('--expected-camera-sha',default=ITEM03_CAMERA_SHA,help='Historical Shape Input Audit fingerprint, not export JSON camera_bundle_sha256')
    ap.add_argument('--views',type=int,default=120); ap.add_argument('--stride',type=int,default=6)
    ap.add_argument('--invert-foreground',action='store_true',help='Only if original Pixal3D workflow used invert_mask=True')
    args=ap.parse_args(); dataset=args.dataset.resolve(); out=args.output.resolve()
    require(args.stride>0 and args.views>0,'Positive stride/views required')
    require(not out.is_relative_to(dataset),'Output must not be inside input dataset')
    require(not out.exists(),f'Output exists; choose a fresh directory: {out}')
    manifest_path,manifest,dirs=load_manifest(dataset,args.views)
    cam=None; A=None; fov=None; m=None
    if args.cameras: cam,A,fov,m=camera_bundle(args.cameras,args.views,args.expected_camera_sha)
    out.parent.mkdir(parents=True,exist_ok=True)
    # Publish only a completed result; temp directory removed on any error.
    with tempfile.TemporaryDirectory(prefix='.gs64_a0_',dir=out.parent) as td:
        work=Path(td)/'result'; work.mkdir()
        writers=[]
        if cam is not None:
            writers=[PlyWriter(work/'raw_120views.ply'),PlyWriter(work/'raw_12views_color.ply')]
        rows=[]; global_min=None; global_max=None; all_count=0
        try:
            for i,path in enumerate(dirs):
                data=load_view(path)
                r,q=audit_view(data,i,args.stride,args.invert_foreground,None if A is None else A[i],None if fov is None else fov[i],m,None if cam is None else cam['native_image_size_wh'])
                r['item']=str(path.relative_to(dataset)); rows.append(r)
                if q is not None:
                    col=tuple(int(round(x*255)) for x in colorsys.hsv_to_rgb(i/args.views,.75,.95))
                    writers[0].add(q,col)
                    if i%10==0: writers[1].add(q,col)
                    lo=q.min(axis=0); hi=q.max(axis=0)
                    global_min=lo if global_min is None else np.minimum(global_min,lo)
                    global_max=hi if global_max is None else np.maximum(global_max,hi)
                    all_count+=len(q)
                print(f'[{i+1:03d}/{args.views}] points={r["sample_count"]} z_p50={r["depth_z"]["p50"]:.6g} mask_iou={r["mask_counts"]["iou"]:.4f}',flush=True)
                del data,q
        finally:
            for w in writers: w.close()
        modes=list(rows[0]['pinhole_error_px'])
        rankings=sorted([(mode,float(np.median([r['pinhole_error_px'][mode]['p50'] for r in rows]))) for mode in modes],key=lambda x:x[1])
        best=rankings[0][0]
        csvrows=[]
        for r in rows:
            k=r['intrinsics']; b=r['camera_space_bbox']; rb=r.get('raw_mesh_bbox')
            d=dict(index=r['index'],item=r['item'],height=r['geometry_hw'][0],width=r['geometry_hw'][1],sample_count=r['sample_count'],
                fx=k[0][0],fy=k[1][1],cx=k[0][2],cy=k[1][2],mask_iou=r['mask_counts']['iou'],foreground_valid_fraction=r['mask_counts']['foreground_valid_fraction'],inverse_mask_iou=r['mask_counts']['inverse_mask_iou'],
                z_p01=r['depth_z']['p01'],z_p50=r['depth_z']['p50'],z_p99=r['depth_z']['p99'],depth_delta_p95=r['depth_abs_delta']['p95'],depth_relative_p95=r['depth_rel_delta']['p95'],
                pinhole_p50=r['pinhole_error_px'][best]['p50'],pinhole_p95=r['pinhole_error_px'][best]['p95'],normal_abs_cosine_p50=r['normal_abs_cosine']['p50'])
            if rb:
                d.update({f'raw_mesh_min_{ax}':rb['min'][j] for j,ax in enumerate('xyz')}); d.update({f'raw_mesh_max_{ax}':rb['max'][j] for j,ax in enumerate('xyz')}); d['raw_outside_cube_fraction']=r['raw_outside_cube_fraction']
                d['pixal_pinhole_p95_center0']=r['pixal_pinhole_error_px']['center_0']['p95']; d['pixal_pinhole_p95_center05']=r['pixal_pinhole_error_px']['center_0.5']['p95']
            csvrows.append(d)
        with (work/'per_view_statistics.csv').open('w',newline='',encoding='utf-8') as f:
            wr=csv.DictWriter(f,fieldnames=list(csvrows[0])); wr.writeheader(); wr.writerows(csvrows)
        summary=dict(stage='GS64-A0.1',status='raw_diagnostic_only',views=args.views,stride=args.stride,foreground_inverted=args.invert_foreground,
            dataset=str(dataset),manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),session_id=manifest.get('session_id'),
            cameras=None if cam is None else str(args.cameras.resolve()),camera_sha256=None if cam is None else cam['camera_bundle_sha256'],
            shape_input_audit_sha256=None if cam is None else cam['shape_input_audit_sha256'],expected_camera_sha=args.expected_camera_sha,mesh_scale=m,
            pinhole_convention_rankings_median_per_view_p50_px=rankings,selected_global_pinhole_convention=best,
            per_view_z_median_range=[min(r['depth_z']['p50'] for r in rows),max(r['depth_z']['p50'] for r in rows)],
            raw_cloud_count=all_count,raw_cloud_bbox=None if global_min is None else dict(min=global_min.tolist(),max=global_max.tolist(),extent=(global_max-global_min).tolist(),center=((global_min+global_max)/2).tolist()),
            notes=['Sampled geometry diagnostics; mask counts use full-resolution masks.', 'No depth gauge correction, alignment fit, or surface fusion.', 'Raw cloud uses stored MoGe points, not unprojection with Pixal3D K.', 'Export fingerprint verifies poses/FOV/distances; historical Shape Input Audit fingerprint also verifies mesh_scale. Neither verifies image-to-camera correspondence.', 'Reference mask assumed foreground unless --invert-foreground; compare inverse-mask IoU.', 'No GT or generated occupancy used.'])
        write_json(work/'geometry_report.json',dict(summary=summary,per_view=rows))
        write_json(work/'summary.json',summary)
        work.rename(out)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
