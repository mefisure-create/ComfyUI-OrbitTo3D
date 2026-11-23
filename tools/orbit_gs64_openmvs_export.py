#!/usr/bin/env python3
"""GS64-A5: export fixed A0 cameras and A0.2 tracks to OpenMVS InterfaceCOLMAP.
No COLMAP executable, camera fitting, MoGe inference, GT, or sparse editing.
Uses precisely the Unified RGB grid on which A0.2 tracks were detected.
"""
import argparse, csv, hashlib, math, tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from safetensors import safe_open
from orbit_gs64_alignment_audit import (require, read_json, write_json, encoded_dict,
    load_manifest, camera_bundle, stats, bbox, PlyWriter)
from orbit_gs64_depth_calibration import cameras, project


def read_rgb_mask(path, size, invert):
    tree=read_json(path/'item.json')['tree']
    require(tree['kind']=='bundle' and len(tree['values'])==1, f'{path}: bundle')
    fields=encoded_dict(tree['values'][0]); data=[]
    with safe_open(str(path/'tensors.safetensors'),framework='pt',device='cpu') as f:
        for key in ('image','mask'):
            node=fields[key]; require(node['kind']=='torch',f'{path}: {key}')
            t=f.get_tensor(node['key']); require(tuple(t.shape)==tuple(node['shape']) and t.shape[0]==1,f'{path}: {key} shape')
            if str(t.dtype)=='torch.bfloat16': t=t.float()
            data.append(t[0].numpy())
    img,fg=data; require(img.ndim==3 and img.shape[:2]==(size,size) and img.shape[2] in (3,4) and fg.shape==(size,size),f'{path}: inconsistent image/mask/camera grids')
    require(np.isfinite(img).all() and np.isfinite(fg).all() and img.min()>=-1e-5 and img.max()<=1+1e-5 and fg.min()>=-1e-5 and fg.max()<=1+1e-5,f'{path}: invalid image/mask values')
    rgb=np.uint8(np.clip(img[...,:3]*255,0,255)); mask=(1-fg if invert else fg)>.5
    require(mask.any(),f'{path}: empty mask')
    return rgb,mask


def load_tracks(path,C,R,K,feature_size,expected,limit):
    groups=defaultdict(list)
    with path.open(newline='') as f:
        for row in csv.DictReader(f): groups[int(row['track'])].append(row)
    require(len(groups)==expected['accepted_tracks'],'Track count differs from A0.2 report')
    train=[]; hold=[]; errors=[]; used=set()
    for tid,rows in sorted(groups.items()):
        split=rows[0]['split']; require(split in ('train','holdout') and all(r['split']==split for r in rows),f'Track {tid}: inconsistent split')
        q=np.array([float(rows[0][k]) for k in ('qx','qy','qz')]); require(np.isfinite(q).all(),f'Track {tid}: invalid point')
        obs=[]; seen=set()
        for row in rows:
            i=int(row['view']); kp=int(row['keypoint']); uv=np.array([float(row[k]) for k in ('u','v')]);
            require(0<=i<len(C) and i not in seen and (i,kp) not in used and np.isfinite(uv).all() and np.all((uv>=0)&(uv<feature_size)),f'Track {tid}: invalid or reused observation')
            seen.add(i); used.add((i,kp)); require(np.allclose(q,[float(row[k]) for k in ('qx','qy','qz')],atol=1e-9,rtol=0),f'Track {tid}: inconsistent anchor')
            pred,z=project(q,C[i],R[i],K[i]); err=float(np.linalg.norm(pred-uv)); recorded=float(row['reprojection_px']);
            require(z>0 and err<=limit+1e-4 and abs(err-recorded)<1e-3,f'Track {tid} view {i}: reprojection {err} disagrees with A0.2 {recorded}; wrong camera or grid')
            errors.append(err); obs.append((i,uv,err))
        require(len(obs)>=3,f'Track {tid}: fewer than three observations')
        (train if split=='train' else hold).append((tid,q,obs))
    require(len(train)==expected['train_tracks'] and len(hold)==expected['holdout_tracks'],'Track split counts differ from report')
    return train,hold,errors


def write_scene(work, C,R,K, size, feature_size, train, names, colors):
    sparse=work/'sparse'; sparse.mkdir(); per_view=[[] for _ in C]; points=[]
    for pid,(tid,q,obs) in enumerate(train,1):
        track=[]
        for i,uv,err in obs:
            # COLMAP pixel centers start at 0.5; A0.2 OpenCV pixel centers at 0.
            xy=(uv+.5)*size/feature_size; idx=len(per_view[i]); per_view[i].append((xy,pid)); track.extend([i+1,idx])
        rgb=colors.get(tid,[128,128,128]); points.append(f'{pid} '+ ' '.join(f'{x:.17g}' for x in q)+' '+' '.join(map(str,rgb))+f' {np.mean([o[2] for o in obs])*size/feature_size:.10g} '+' '.join(map(str,track)))
    with (sparse/'cameras.txt').open('w') as f:
        f.write('# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n')
        for i,k in enumerate(K):
            focal=k[0,0]*size/feature_size; f.write(f'{i+1} PINHOLE {size} {size} {focal:.17g} {focal:.17g} {size/2:.17g} {size/2:.17g}\n')
    with (sparse/'images.txt').open('w') as f:
        f.write('# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n')
        for i,(c,r) in enumerate(zip(C,R)):
            w2c=r.T; t=-w2c@c; x,y,z,w=Rotation.from_matrix(w2c).as_quat();
            require(np.allclose(Rotation.from_quat([x,y,z,w]).as_matrix(),w2c,atol=1e-5),f'View {i}: rotation conversion')
            f.write(f'{i+1} '+' '.join(f'{v:.17g}' for v in [w,x,y,z,*t])+f' {i+1} {names[i]}\n')
            f.write(' '.join(f'{xy[0]:.12g} {xy[1]:.12g} {pid}' for xy,pid in per_view[i])+'\n')
    (sparse/'points3D.txt').write_text('# POINT3D_ID X Y Z R G B ERROR TRACK[]\n'+'\n'.join(points)+'\n')
    return [len(v) for v in per_view]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--a0',type=Path,required=True); p.add_argument('--a02',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    s=read_json(a.a0/'geometry_report.json')['summary']; cal=read_json(a.a02/'summary.json'); n=int(s['views']); dataset=Path(s['dataset']).resolve(); out=a.output.resolve();
    require(cal['stage']=='GS64-A0.2' and Path(cal['a0']).resolve()==a.a0.resolve() and Path(cal['dataset']).resolve()==dataset and cal['camera_sha']==s['camera_sha256'],'A0/A0.2 provenance mismatch')
    require(not out.exists() and not out.is_relative_to(dataset),'Output must be fresh and outside dataset')
    manifest,_,dirs=load_manifest(dataset,n); require(hashlib.sha256(manifest.read_bytes()).hexdigest()==s['manifest_sha256'],'Unified manifest changed')
    cam,A,fov,m=camera_bundle(Path(s['cameras']),n,s['shape_input_audit_sha256']); require(cam['camera_bundle_sha256']==s['camera_sha256'] and m==float(cal['mesh_scale']),'Camera/scale mismatch')
    wh=cam['native_image_size_wh']; size=int(wh[0]); require(size==int(wh[1]),'Expected square native canvas'); feature_size=int(cal['config']['feature_resolution']); C,R,K=cameras(A,fov,m,feature_size)
    tracks=a.a02/'track_observations.csv'; train,hold,errs=load_tracks(tracks,C,R,K,feature_size,cal,float(cal['config']['reprojection_max']));
    require(len(train)>0,'No training anchors'); out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.a5_',dir=out.parent) as tmp:
        work=Path(tmp)/'export'; work.mkdir(); (work/'images').mkdir(); (work/'masks').mkdir(); names=[f'view_{i:03d}.png' for i in range(n)];
        samples=defaultdict(list)
        for tid,q,obs in train:
            for i,uv,err in obs: samples[i].append((tid,uv))
        sums=defaultdict(lambda:np.zeros(3,np.float64)); counts=defaultdict(int); fractions=[]
        for i,path in enumerate(dirs):
            rgb,mask=read_rgb_mask(path,size,bool(s['foreground_inverted'])); Image.fromarray(rgb).save(work/'images'/names[i]); Image.fromarray(mask.astype(np.uint8)*255).save(work/'masks'/f'view_{i:03d}.mask.png'); fractions.append(float(mask.mean()))
            for tid,uv in samples[i]:
                xy=np.clip(np.rint((uv+.5)*size/feature_size-.5).astype(int),0,size-1); sums[tid]+=rgb[xy[1],xy[0]]; counts[tid]+=1
            if (i+1)%10==0: print(f'Exported {i+1}/{n}',flush=True)
        colors={tid:np.rint(v/counts[tid]).astype(int).tolist() for tid,v in sums.items()}; vis=write_scene(work,C,R,K,size,feature_size,train,names,colors)
        require(min(vis)>0,'At least one camera has no train anchors')
        for label,ts in [('train',train),('holdout',hold)]:
            writer=PlyWriter(work/f'{label}_anchors.ply'); writer.add(np.array([t[1] for t in ts]).reshape(-1,3),[128,200,255] if label=='train' else [255,180,64]); writer.close()
        report=dict(stage='GS64-A5-export',dataset=str(dataset),camera_sha=s['camera_sha256'],shape_input_audit_sha256=s['shape_input_audit_sha256'],manifest_sha256=s['manifest_sha256'],tracks_sha256=hashlib.sha256(tracks.read_bytes()).hexdigest(),views=n,image_size=size,feature_resolution=feature_size,mesh_scale=m,train_tracks=len(train),held_out_tracks=len(hold),all_track_reprojection_px=stats(errs),train_observations_per_view=vis,foreground_fraction=stats(fractions),anchor_bbox=bbox(np.array([t[1] for t in train])),coordinate_space='canonical Pixal3D mesh XYZ, OpenCV camera, COLMAP half-pixel centers',image_source='Unified image RGB (clay conditioning); same grid as tracks',notes=['No MoGe depths supplied to MVS; anchors were selected by A0.2 which used valid MoGe depth stencils for features.','No camera optimization, bbox normalization, GT or generated sparse support.','Holdout anchors omitted from sparse model, but image matching in MVS is not independent of these images.'])
        write_json(work/'export_report.json',report); work.rename(out)
    print(f'Wrote {out}; {len(train)} train anchors; {len(hold)} holdout; {n} views; reprojection p90={stats(errs)["p90"]:.4f} px at {feature_size}',flush=True)

if __name__=='__main__': main()
