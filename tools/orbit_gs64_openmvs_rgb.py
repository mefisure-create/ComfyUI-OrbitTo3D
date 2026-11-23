#!/usr/bin/env python3
"""A5.1: reconstruct RGB canvas from cached VSR RGBA; fixed-camera RGB tracks.
No new inference, camera fitting, GT, or changes to existing cache/exports.
Requires adjacent A0, A0.2 and OpenMVS export scripts and their dependencies.
"""
import argparse, csv, hashlib, tempfile
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from safetensors import safe_open
from orbit_gs64_alignment_audit import (require, read_json, write_json, encoded_dict,
    load_manifest, camera_bundle, PlyWriter, stats, bbox)
from orbit_gs64_depth_calibration import cameras, match_pairs, build_tracks, triangulate, write_csv
from orbit_gs64_openmvs_export import write_scene
from orbit_gs64_per_view_camera_audit import vsr


def fg_mask(path, size, invert):
    tree=read_json(path/'item.json')['tree']
    require(tree['kind']=='bundle' and len(tree['values'])==1,f'{path}: invalid bundle')
    node=encoded_dict(tree['values'][0])['mask']
    with safe_open(str(path/'tensors.safetensors'),framework='pt',device='cpu') as f:
        t=f.get_tensor(node['key']); require(list(t.shape)==node['shape'] and tuple(t.shape)==(1,size,size),f'{path}: mask shape')
        a=t[0].float().numpy()
    require(np.isfinite(a).all() and a.min()>=-1e-5 and a.max()<=1+1e-5,f'{path}: mask values')
    return 1-a if invert else a


def bounds(mask):
    ys=np.flatnonzero(mask.any(axis=1)); xs=np.flatnonzero(mask.any(axis=0))
    require(len(ys)>0 and len(xs)>0,'Empty foreground')
    return int(xs[0]),int(ys[0]),int(xs[-1]),int(ys[-1])


def paste_alpha(alpha,size,x,y):
    h,w=alpha.shape; require(0<=x<=size-w and 0<=y<=size-h,'Source does not fit canvas; refusing clipping/resizing')
    a=np.zeros((size,size),np.float32); a[y:y+h,x:x+w]=alpha
    return a


def mask_error(alpha,fg,x,y):
    # FeatherMask(2,2,2,2) affects canvas boundary only. Compare every other
    # pixel in FLOAT, not just binary overlap. No fitting/interpolation.
    a=paste_alpha(alpha,fg.shape[0],x,y)
    core=(slice(2,-2),slice(2,-2))
    diff=np.abs(a[core]-fg[core]); err=float(diff.max())
    b=a>.5; c=fg>.5; union=np.count_nonzero(b|c)
    return err, float(np.count_nonzero(b&c)/max(union,1)),int(np.count_nonzero(b[core]!=c[core]))


def offset_candidates(alpha,fg):
    size=fg.shape[0]; h,w=alpha.shape
    require(h<=size and w<=size,'VSR frame larger than canvas')
    a=bounds(alpha>.5); b=bounds(fg>.5)
    # Threshold bounds may move by up to 2 pixels due to FeatherMask.
    xs={x for d in [b[0]-a[0],b[2]-a[2]] for x in range(d-2,d+3) if 0<=x<=size-w}
    ys={y for d in [b[1]-a[1],b[3]-a[3]] for y in range(d-2,d+3) if 0<=y<=size-h}
    return [(x,y) for x in sorted(xs) for y in sorted(ys)]


def rgb_canvas(frame,size,x,y):
    h,w=frame.shape[:2]; out=np.zeros((size,size,3),np.uint8)
    # Keep original unpremultiplied RGB inside foreground. Outside mask is
    # ignored in OpenMVS; black is not treated as a textured background.
    out[y:y+h,x:x+w]=np.uint8(np.clip(frame[...,:3]*255,0,255))
    return out


def extract(rgb,mask,size,nfeatures):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    gray=cv2.resize(gray,(size,size),interpolation=cv2.INTER_AREA)
    mm=cv2.resize(mask.astype(np.uint8),(size,size),interpolation=cv2.INTER_NEAREST)*255
    mm=cv2.erode(mm,np.ones((5,5),np.uint8))
    sift=cv2.SIFT_create(nfeatures=nfeatures,contrastThreshold=.015)
    kp,d=sift.detectAndCompute(gray,mm)
    uv=np.array([k.pt for k in kp],np.float64).reshape(-1,2)
    if d is None: d=np.empty((0,128),np.float32)
    # A0.2 triangulate carries raw depth as metadata, but never uses it to
    # compute the point. Placeholder zeros here are NOT depth observations.
    return uv,np.zeros(len(uv),np.float64),np.ascontiguousarray(d)


def solve(features,C,R,K,cfg,work,label):
    edges,pairs=match_pairs(features,C,R,K,cfg['offsets'],cfg['epipolar_max'],cfg['ratio'])
    write_csv(work/f'{label}_pair_statistics.csv',pairs)
    candidates=build_tracks(edges); train=[]; hold=[]; obs=[]; errs=[]; angles=[]
    for tr in candidates:
        t=triangulate(tr,features,C,R,K,cfg['min_angle'],cfg['reprojection_max'])
        if t is None: continue
        # Exactly the A0.2 whole-track split rule.
        key=';'.join(f'{i}:{k}' for i,k in zip(t['views'],t['ids']))
        split='holdout' if int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%5==0 else 'train'
        tid=len(train)+len(hold); q=t['q']; rows=[]
        for i,k,uv,e in zip(t['views'],t['ids'],t['uv'],t['error']):
            i=int(i); rows.append((i,uv,float(e))); errs.append(float(e))
            obs.append(dict(track=tid,split=split,view=i,keypoint=int(k),u=float(uv[0]),v=float(uv[1]),reprojection_px=float(e),parallax_deg=t['angle'],qx=float(q[0]),qy=float(q[1]),qz=float(q[2])))
        angles.append(t['angle']); (train if split=='train' else hold).append((tid,q,rows))
    require(len(train)>0,f'{label}: no triangulated train anchors')
    write_csv(work/f'{label}_track_observations.csv',obs)
    for split,ts in [('train',train),('holdout',hold)]:
        w=PlyWriter(work/f'{label}_{split}_anchors.ply'); w.add(np.array([t[1] for t in ts]).reshape(-1,3),[128,200,255] if split=='train' else [255,180,64]); w.close()
    q=np.array([t[1] for t in train]); counts=np.bincount([o[0] for t in train for o in t[2]],minlength=len(C)); cells=np.floor((q+.5)*64).astype(int); valid=((cells>=0)&(cells<64)).all(1)
    report=dict(candidate_tracks=len(candidates),accepted_tracks=len(train)+len(hold),train_tracks=len(train),holdout_tracks=len(hold),features_per_view=stats([len(f[0]) for f in features]),mutual_matches=sum(p['mutual'] for p in pairs),epipolar_inliers=sum(p['epipolar_inliers'] for p in pairs),reprojection_px=stats(errs),parallax_deg=stats(angles),train_observations_per_view=counts.tolist(),anchor_bbox=bbox(q),train_occupied_R64_cells=int(len(np.unique(cells[valid],axis=0))),train_outside_cube=int((~valid).sum()))
    return train,hold,report


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--a0',type=Path,required=True); p.add_argument('--a02',type=Path,required=True); p.add_argument('--clay-export',type=Path,required=True,help='Existing A5/Export, for matched mask-only clay control'); p.add_argument('--output',type=Path,required=True); p.add_argument('--mask-atol',type=float,default=1e-5); a=p.parse_args()
    s=read_json(a.a0/'geometry_report.json')['summary']; cal=read_json(a.a02/'summary.json'); cfg=cal['config']; n=int(s['views']); dataset=Path(s['dataset']).resolve(); out=a.output.resolve(); old=read_json(a.clay_export/'export_report.json')
    require(not out.exists() and not out.is_relative_to(dataset),'Output must be fresh and outside dataset')
    require(Path(cal['a0']).resolve()==a.a0.resolve() and Path(cal['dataset']).resolve()==dataset and cal['camera_sha']==s['camera_sha256'],'A0/A0.2 provenance mismatch')
    manifest,mj,dirs=load_manifest(dataset,n); require(hashlib.sha256(manifest.read_bytes()).hexdigest()==s['manifest_sha256'],'Unified manifest changed')
    cam,A,fov,m=camera_bundle(Path(s['cameras']),n,s['shape_input_audit_sha256']); require(cam['camera_bundle_sha256']==s['camera_sha256'] and m==float(cal['mesh_scale']),'Camera/scale mismatch')
    size=int(cam['native_image_size_wh'][0]); require(cam['native_image_size_wh']==[size,size],'Expected square canvas')
    require(old['camera_sha']==s['camera_sha256'] and old['manifest_sha256']==s['manifest_sha256'] and old['views']==n and old['image_size']==size,'Clay export provenance mismatch')
    vm,raw=vsr(dataset,n,mj['session_id']); shape=tuple(vm['shape']); require(shape[-1]==4,'VSR must contain original RGBA (four channels); cannot recover alpha from RGB-only cache')
    h,w=shape[1:3]; require(h<=size and w<=size,'VSR exceeds canvas; no resize/crop assumed')
    # mmap maps the whole file virtually but only one frame is materialized.
    mm=np.memmap(raw,dtype='<f4',mode='r',shape=shape); fsize=int(cfg['feature_resolution']); C,R,K=cameras(A,fov,m,fsize)
    require(a.mask_atol>=0 and size>4,'Invalid mask tolerance/canvas'); cv2.setRNGSeed(1234); cv2.setNumThreads(4)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.a51_',dir=out.parent) as tmp:
        work=Path(tmp)/'export'; work.mkdir(); (work/'images').mkdir(); (work/'masks').mkdir()
        # Resolve unique integer offset on initial views, then verify ALL.
        possible=None
        for i in range(min(n,8)):
            frame=mm[i]; fg=fg_mask(dirs[i],size,bool(s['foreground_inverted'])); alpha=frame[...,3]
            require(np.isfinite(alpha).all() and alpha.min()>=-1e-5 and alpha.max()<=1+1e-5,'Invalid VSR alpha')
            cand=offset_candidates(alpha,fg) if possible is None else possible
            possible=[(x,y) for x,y in cand if mask_error(alpha,fg,x,y)[0]<=a.mask_atol]
            require(possible,f'View {i}: no integer translation reproduces cached alpha; check workflow/alpha/resize, refusing export')
            if len(possible)==1: break
        require(len(possible)==1,f'Ambiguous padding offsets: {possible}')
        x,y=possible[0]; print(f'Verified unique offset x={x}, y={y}; source {w}x{h}, canvas {size}',flush=True)
        rgb_features=[]; clay_features=[]; rows=[]; names=[f'view_{i:03d}.png' for i in range(n)]
        for i,path in enumerate(dirs):
            frame=mm[i]; require(np.isfinite(frame).all() and frame.min()>=-1e-5 and frame.max()<=1+1e-5,f'View {i}: invalid VSR values')
            fg=fg_mask(path,size,bool(s['foreground_inverted'])); e,iou,mis=mask_error(frame[...,3],fg,x,y); require(e<=a.mask_atol,f'View {i}: alpha placement mismatch max={e}')
            mask=fg>.5; oldmask=np.asarray(Image.open(a.clay_export/'masks'/f'view_{i:03d}.mask.png').convert('L'))>127
            require(np.array_equal(mask,oldmask),f'View {i}: existing A5 mask differs')
            rgb=rgb_canvas(frame,size,x,y); clay=np.asarray(Image.open(a.clay_export/'images'/names[i]).convert('RGB')); require(clay.shape==rgb.shape,f'View {i}: clay size mismatch')
            # Make background identically black for the paired SIFT comparison;
            # PNG input has same foreground and mask, outside ignored by MVS.
            rgb[~mask]=0; clay=clay.copy(); clay[~mask]=0
            Image.fromarray(rgb).save(work/'images'/names[i]); Image.fromarray(mask.astype(np.uint8)*255).save(work/'masks'/f'view_{i:03d}.mask.png')
            rgb_features.append(extract(rgb,mask,fsize,int(cfg['features']))); clay_features.append(extract(clay,mask,fsize,int(cfg['features'])))
            rows.append(dict(view=i,x_offset=x,y_offset=y,alpha_max_abs_error_interior=e,mask_iou_full=iou,mask_mismatches_interior=mis,rgb_features=len(rgb_features[-1][0]),clay_features=len(clay_features[-1][0])))
            print(f'View {i+1}/{n}: RGB {rows[-1]["rgb_features"]}, clay {rows[-1]["clay_features"]}, mask IoU={iou:.6f}',flush=True)
        del mm
        write_csv(work/'alignment.csv',rows)
        print('RGB matching...',flush=True); train,hold,rs=solve(rgb_features,C,R,K,cfg,work,'rgb')
        print('Matched clay control...',flush=True); _,_,cs=solve(clay_features,C,R,K,cfg,work,'clay')
        # Reuse tested COLMAP text writer; average RGB over train observations.
        samples=defaultdict(list)
        for tid,q,obs in train:
            for i,uv,e in obs: samples[i].append((tid,uv))
        sums=defaultdict(lambda:np.zeros(3,np.float64)); counts=defaultdict(int)
        for i in range(n):
            rgb=np.asarray(Image.open(work/'images'/names[i]))
            for tid,uv in samples[i]:
                xx,yy=np.clip(np.rint((uv+.5)*size/fsize-.5).astype(int),0,size-1); sums[tid]+=rgb[yy,xx]; counts[tid]+=1
        colors={tid:np.rint(v/counts[tid]).astype(int).tolist() for tid,v in sums.items()}; vis=write_scene(work,C,R,K,size,fsize,train,names,colors)
        require(min(vis)>0,'At least one RGB camera has no train anchors; cannot use same 120-view MVS configuration')
        report=dict(stage='GS64-A5.1-RGB-export',dataset=str(dataset),camera_sha=s['camera_sha256'],shape_input_audit_sha256=s['shape_input_audit_sha256'],manifest_sha256=s['manifest_sha256'],views=n,image_size=size,feature_resolution=fsize,mesh_scale=m,source_shape=list(shape),x_offset=x,y_offset=y,mask_atol=a.mask_atol,alpha_interior_max_error=max(r['alpha_max_abs_error_interior'] for r in rows),mask_iou=stats([r['mask_iou_full'] for r in rows]),rgb=rs,clay_mask_only=cs,historical_clay=dict(train_tracks=cal['train_tracks'],holdout_tracks=cal['holdout_tracks']),train_tracks=len(train),held_out_tracks=len(hold),train_observations_per_view=vis,image_source='VSR RGBA RGB integer-padded; original Unified masks',notes=['All 120 masks checked against translated alpha, excluding only outer 2-pixel FeatherMask boundary from float equality.','No geometry-depth gate for either paired RGB or clay features; historical A0.2 used a MoGe validity/depth gate, so compare RGB to clay_mask_only for controlled source comparison.','Same camera, feature resolution, SIFT settings, ratio, epipolar and reprojection thresholds as A0.2. No camera fitting, MoGe depth, GT or generated sparse.','Holdout points omitted from MVS initial scene; all images still participate.'])
        write_json(work/'export_report.json',report); work.rename(out)
    print(f'Wrote {out}; RGB train {len(train)}, clay train {cs["train_tracks"]}; offsets {x},{y}',flush=True)

if __name__=='__main__': main()
