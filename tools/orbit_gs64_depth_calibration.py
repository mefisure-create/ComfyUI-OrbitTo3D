#!/usr/bin/env python3
"""GS64-A0.2: perspective-aware depth gauge audit, not a reconstruction.
Requires adjacent orbit_gs64_alignment_audit.py, numpy, scipy, opencv, torch,
safetensors. CPU only, reads existing Unified and exact A0 cameras; no GT.
"""
import argparse, colorsys, csv, hashlib, json, math, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
from scipy.optimize import least_squares
from safetensors import safe_open
from orbit_gs64_alignment_audit import (require, read_json, write_json, encoded_dict,
    load_manifest, camera_bundle, transform_points, PlyWriter, stats, bbox, B, D)


def load_sample(path, size, stride, invert, expected_hw):
    tree=read_json(path/'item.json')['tree']
    require(tree['kind']=='bundle' and len(tree['values'])==1, f'{path}: bundle')
    fields=encoded_dict(tree['values'][0]); mg=encoded_dict(fields['moge_geometry'])
    nodes={'points':mg['points'],'mask':mg['mask'],'image':fields['image'],'foreground':fields['mask']}
    data={}
    with safe_open(str(path/'tensors.safetensors'),framework='pt',device='cpu') as f:
        for k,n in nodes.items():
            require(n['kind']=='torch',f'{path}: {k} not tensor')
            t=f.get_tensor(n['key']); require(tuple(t.shape)==tuple(n['shape']) and t.shape[0]==1,f'{path}: shape {k}')
            if str(t.dtype)=='torch.bfloat16': t=t.float()
            data[k]=t[0].numpy()
    p=data['points']; h,w=p.shape[:2]; img=data['image']; fg=data['foreground']
    require((w,h)==tuple(expected_hw) and h==w and p.shape==(h,w,3),f'{path}: geometry/camera size')
    require(img.ndim==3 and img.shape[:2]==(h,w) and img.shape[2] in (3,4) and fg.shape==(h,w) and data['mask'].shape==(h,w),f'{path}: cached image/geometry pixel grids differ; explicit transform required')
    require(np.isfinite(fg).all() and np.isfinite(img).all() and fg.min()>=-1e-5 and fg.max()<=1+1e-5 and img.min()>=-1e-5 and img.max()<=1+1e-5,f'{path}: unexpected image/mask range')
    fg=(1-fg if invert else fg)>.5
    valid=fg & data['mask'].astype(bool) & np.isfinite(p).all(-1) & (p[...,2]>0)
    sl=(slice(None,None,stride),)*2
    sample=np.ascontiguousarray(p[sl][valid[sl]],dtype=np.float32)
    require(len(sample)>0,f'{path}: empty valid foreground')
    gray=cv2.cvtColor(np.uint8(np.clip(img[...,:3]*255,0,255)),cv2.COLOR_RGB2GRAY)
    gray=cv2.resize(gray,(size,size),interpolation=cv2.INTER_AREA)
    mask=cv2.resize(valid.astype(np.uint8),(size,size),interpolation=cv2.INTER_NEAREST)*255
    mask=cv2.erode(mask,np.ones((5,5),np.uint8))
    sift=cv2.SIFT_create(nfeatures=FEATURES,contrastThreshold=.015)
    kp,desc=sift.detectAndCompute(gray,mask)
    if desc is None: return sample,np.empty((0,2)),np.empty(0),np.empty((0,128),np.float32)
    uv=np.array([k.pt for k in kp],dtype=np.float64)
    xy=(uv+.5)*w/size-.5; x=np.floor(xy[:,0]).astype(int); y=np.floor(xy[:,1]).astype(int)
    x=np.clip(x,0,w-2); y=np.clip(y,0,h-2)
    z=p[...,2]; z4=np.stack([z[y,x],z[y,x+1],z[y+1,x],z[y+1,x+1]],axis=1)
    ok=valid[y,x]&valid[y,x+1]&valid[y+1,x]&valid[y+1,x+1]
    # Reject depth discontinuities at the interpolation stencil.
    ok &= np.isfinite(z4).all(1)&(np.ptp(z4,axis=1)<.01*np.median(sample[:,2]))
    dx=xy[:,0]-x; dy=xy[:,1]-y
    zz=(1-dy)*((1-dx)*z4[:,0]+dx*z4[:,1])+dy*((1-dx)*z4[:,2]+dx*z4[:,3])
    return sample,uv[ok],zz[ok].astype(np.float64),np.ascontiguousarray(desc[ok])


def skew(t):
    x,y,z=t; return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])


def cameras(A,fov,m,size):
    # Camera OpenCV -> normalized mesh. Camera center in mesh, rotation from camera to mesh.
    C=np.array([m*(a[:3,3]@B) for a in A])
    R=np.array([B.T@a[:3,:3]@D for a in A])
    K=np.array([[[size/2/math.tan(f/2),0,(size-1)/2],[0,size/2/math.tan(f/2),(size-1)/2],[0,0,1]] for f in fov])
    return C,R,K


def project(q,c,r,k):
    pc=(q-c)@r
    uv=pc@k.T
    return uv[...,:2]/uv[...,2,None],pc[...,2]


def epipolar(i,j,u,v,C,R,K):
    r=R[j].T@R[i]; t=R[j].T@(C[i]-C[j]); F=np.linalg.inv(K[j]).T@skew(t)@r@np.linalg.inv(K[i])
    x=np.column_stack((u,np.ones(len(u)))); y=np.column_stack((v,np.ones(len(v))))
    fx=x@F.T; fy=y@F; num=np.abs(np.sum(y*fx,axis=1))
    return np.sqrt(.5*((num/np.maximum(np.linalg.norm(fx[:,:2],axis=1),1e-12))**2+(num/np.maximum(np.linalg.norm(fy[:,:2],axis=1),1e-12))**2))


def match_pairs(features,C,R,K,offsets,epi_max,ratio):
    n=len(features); edges=[]; reports=[]; done=set(); bf=cv2.BFMatcher(cv2.NORM_L2)
    for i in range(n):
        for off in offsets:
            j=(i+off)%n; pair=tuple(sorted((i,j)))
            if i==j or pair in done: continue
            done.add(pair); ui,_,di=features[i]; uj,_,dj=features[j]
            matches=[]
            if len(di)>=2 and len(dj)>=2:
                a=bf.knnMatch(di,dj,k=2); b=bf.knnMatch(dj,di,k=2)
                rev={x.queryIdx:x.trainIdx for x,y in b if x.distance<ratio*y.distance}
                matches=[(x.queryIdx,x.trainIdx,x.distance/max(y.distance,1e-8)) for x,y in a if x.distance<ratio*y.distance and rev.get(x.trainIdx)==x.queryIdx]
            if matches:
                ij=np.array([(a,b) for a,b,_ in matches]); err=epipolar(i,j,ui[ij[:,0]],uj[ij[:,1]],C,R,K)
                for (a,b,r),e in zip(matches,err):
                    if e<=epi_max: edges.append((r+e/(4*epi_max),i,a,j,b))
            else: err=np.empty(0)
            reports.append(dict(i=i,j=j,offset=off,mutual=len(matches),epipolar_inliers=int((err<=epi_max).sum()),epipolar_p50_px=stats(err)['p50'],epipolar_p90_px=stats(err)['p90']))
        if (i+1)%10==0: print(f'Matching {i+1}/{n}',flush=True)
    return edges,reports


def build_tracks(edges):
    # A track cannot contain two keypoints in the same view.
    parent={}; members={}
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    for _,i,a,j,b in sorted(edges):
        x=(i,a); y=(j,b)
        for z in (x,y):
            if z not in parent: parent[z]=z; members[z]={z[0]:z[1]}
        rx,ry=root(x),root(y)
        if rx==ry or members[rx].keys()&members[ry].keys(): continue
        if len(members[rx])<len(members[ry]): rx,ry=ry,rx
        parent[ry]=rx; members[rx].update(members.pop(ry))
    return [sorted(v.items()) for v in members.values() if len(v)>=3]


def triangulate(track,features,C,R,K,min_angle,reproj_max):
    views=np.array([i for i,k in track]); ids=np.array([k for i,k in track]); uv=np.array([features[i][0][k] for i,k in track]); raw=np.array([features[i][1][k] for i,k in track])
    ray=np.array([R[i]@np.linalg.solve(K[i],np.r_[u,1.]) for i,u in zip(views,uv)]); ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    keep=np.arange(len(views))
    while len(keep)>=3:
        v=views[keep]; rr=ray[keep]; cc=C[v]; M=np.eye(3)[None]-rr[:,:,None]*rr[:,None,:]
        q=np.linalg.lstsq(M.sum(0),np.einsum('nij,nj->i',M,cc),rcond=None)[0]
        pred=np.array([project(q,C[i],R[i],K[i])[0] for i in v]); z=np.array([project(q,C[i],R[i],K[i])[1] for i in v]); e=np.linalg.norm(pred-uv[keep],axis=1)
        # Triangulation needs angular parallax, not just many close views.
        angle=np.degrees(np.arccos(np.clip((rr@rr.T).min(),-1,1)))
        if np.all(z>0) and e.max()<=reproj_max and angle>=min_angle:
            return dict(views=v,ids=ids[keep],uv=uv[keep],raw=raw[keep],q=q,target=z,error=e,angle=float(angle))
        if len(keep)==3 or angle<min_angle: return None
        worst=int(np.argmax(np.where(z>0,e,np.inf))); keep=np.delete(keep,worst)
    return None


def fit_scale(x,y,start,cell):
    f=least_squares(lambda a:(a[0]*x-y)/cell,[start],bounds=(1e-8,np.inf),loss='soft_l1')
    return float(f.x[0]),0.


def fit_affine(x,y,start,zmin,zmax,cell):
    # Parameterize depth at minimum sampled z and positive slope, so output stays positive.
    span=zmax-zmin
    if span<=0 or np.ptp(x)<.05*span: return None
    f=least_squares(lambda p:(p[0]+p[1]*(x-zmin)-y)/cell,[max(start*zmin,1e-6),start],bounds=(1e-8,np.inf),loss='soft_l1')
    a=float(f.x[1]); b=float(f.x[0]-a*zmin)
    return a,b


def write_csv(path,rows):
    if not rows: path.write_text(''); return
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def evaluate(tracks,coeff,C,R,K,m,split):
    err=[]; pair=[]; per=defaultdict(list); counts=defaultdict(int)
    for t in tracks:
        if t['split']!=split: continue
        v=t['views']; ab=coeff[v]; z=ab[:,0]*t['raw']+ab[:,1]
        rays=np.array([R[i]@np.linalg.solve(K[i],np.r_[u,1.]) for i,u in zip(v,t['uv'])]); q=C[v]+rays*z[:,None]*m
        # target depths and C are in mesh units; raw fit outputs camera units.
        d=np.linalg.norm(q-t['q'],axis=1)*64
        err.extend(d); pair.extend(np.linalg.norm(q-q.mean(0),axis=1)*64)
        for i,e in zip(v,d): per[int(i)].append(float(e)); counts[int(i)]+=1
    return dict(anchor_error_cells=stats(err),within_track_dispersion_cells=stats(pair),per_view={str(i):stats(v) for i,v in per.items()},track_count=sum(t['split']==split for t in tracks))


def main():
    global FEATURES
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a0',type=Path,required=True,help='Existing A0 directory containing geometry_report.json')
    p.add_argument('--output',type=Path,required=True); p.add_argument('--feature-resolution',type=int,default=1024)
    p.add_argument('--features',type=int,default=2500); p.add_argument('--stride',type=int,default=6)
    p.add_argument('--offsets',type=int,nargs='+',default=[1,2,5,10,20]); p.add_argument('--ratio',type=float,default=.8)
    p.add_argument('--epipolar-max',type=float,default=2.5); p.add_argument('--reprojection-max',type=float,default=2.5)
    p.add_argument('--min-angle',type=float,default=5.); p.add_argument('--min-train',type=int,default=25); p.add_argument('--min-holdout',type=int,default=8)
    a=p.parse_args(); FEATURES=a.features; require(a.stride>0 and a.feature_resolution>0 and FEATURES>0 and 0<a.ratio<1 and a.epipolar_max>0 and a.reprojection_max>0 and a.min_train>=3 and a.min_holdout>=1,'Invalid parameters')
    report=read_json(a.a0/'geometry_report.json'); s=report['summary']; rows=report['per_view']; n=s['views']; dataset=Path(s['dataset']).resolve(); out=a.output.resolve(); size=a.feature_resolution
    require(not out.exists() and not out.is_relative_to(dataset),'Output must be new and outside dataset')
    require(s['selected_global_pinhole_convention']=='normalized_center_0.5' and s['cameras'],'A0 must include cameras and normalized center convention')
    manifest,_,dirs=load_manifest(dataset,n); require(hashlib.sha256(manifest.read_bytes()).hexdigest()==s['manifest_sha256'],'Manifest changed since A0')
    cam,A,fov,m=camera_bundle(Path(s['cameras']),n,s['shape_input_audit_sha256']); require(cam['camera_bundle_sha256']==s['camera_sha256'],'Camera checkpoint changed')
    require(len(rows)==n and all(r['index']==i and r['pixal_pinhole_error_px']['center_0.5']['p95']<.1 for i,r in enumerate(rows)),'A0 intrinsics audit did not pass')
    C,R,K=cameras(A,fov,m,size); dist=np.array([v['camera_distance'] for v in cam['views']]); zmed=np.array([r['depth_z']['p50'] for r in rows]); init=dist/zmed; cell=1/(64*m)
    out.parent.mkdir(parents=True,exist_ok=True)
    cv2.setRNGSeed(1234); cv2.setNumThreads(4)
    with tempfile.TemporaryDirectory(prefix='.gs64_a02_',dir=out.parent) as td:
        work=Path(td)/'result'; work.mkdir(); scratch=Path(td)/'samples'; scratch.mkdir(); features=[]; zrange=[]
        for i,path in enumerate(dirs):
            sample,uv,z,desc=load_sample(path,size,a.stride,s['foreground_inverted'],cam['native_image_size_wh'])
            np.save(scratch/f'{i:03d}.npy',sample); zrange.append((float(sample[:,2].min()),float(sample[:,2].max())))
            features.append((uv,z,desc)); print(f'Features {i+1}/{n}: {len(uv)}',flush=True)
        edges,pairs=match_pairs(features,C,R,K,a.offsets,a.epipolar_max,a.ratio); write_csv(work/'pair_statistics.csv',pairs)
        candidates=build_tracks(edges); tracks=[]
        for tr in candidates:
            t=triangulate(tr,features,C,R,K,a.min_angle,a.reprojection_max)
            if t is not None:
                # Whole-track split, never split individual observations across train/test.
                key=';'.join(f'{i}:{k}' for i,k in zip(t['views'],t['ids'])); t['split']='holdout' if int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%5==0 else 'train'; tracks.append(t)
        print(f'Tracks: {len(tracks)}/{len(candidates)} accepted',flush=True)
        train=defaultdict(list); hold=defaultdict(list); obs=[]
        for j,t in enumerate(tracks):
            for i,k,uv,x,y,e in zip(t['views'],t['ids'],t['uv'],t['raw'],t['target'],t['error']):
                (train if t['split']=='train' else hold)[int(i)].append((x,y/m))
                obs.append(dict(track=j,split=t['split'],view=int(i),keypoint=int(k),u=uv[0],v=uv[1],raw_depth=x,triangulated_depth=y/m,reprojection_px=e,parallax_deg=t['angle'],qx=t['q'][0],qy=t['q'][1],qz=t['q'][2]))
        write_csv(work/'track_observations.csv',obs)
        coeff={'global_init':np.tile([np.median(init),0.],(n,1)),'per_view_init':np.column_stack((init,np.zeros(n)))}
        alltrain=np.array([xy for v in train.values() for xy in v]); enough_global=len(alltrain)>=a.min_train
        global_fit=fit_scale(alltrain[:,0],alltrain[:,1],np.median(init),cell)[0] if enough_global else float(np.median(init))
        coeff['global_fit']=np.tile([global_fit,0.],(n,1)); coeff['scale_fit']=coeff['per_view_init'].copy(); coeff['affine_fit']=coeff['per_view_init'].copy()
        fitrows=[]
        for i in range(n):
            tr=np.array(train[i]); adequate=len(tr)>=a.min_train and len(hold[i])>=a.min_holdout
            scale_ok=affine_ok=False
            if adequate:
                coeff['scale_fit'][i]=fit_scale(tr[:,0],tr[:,1],init[i],cell); scale_ok=True
                af=fit_affine(tr[:,0],tr[:,1],coeff['scale_fit'][i,0],*zrange[i],cell)
                coeff['affine_fit'][i]=coeff['scale_fit'][i] if af is None else af; affine_ok=af is not None
            fitrows.append(dict(view=i,features=len(features[i][0]),train=len(train[i]),holdout=len(hold[i]),scale_fit_ok=scale_ok,affine_fit_ok=affine_ok,initial_scale=init[i],global_fit=global_fit,scale_a=coeff['scale_fit'][i,0],affine_a=coeff['affine_fit'][i,0],affine_b=coeff['affine_fit'][i,1],affine_min_depth=coeff['affine_fit'][i,0]*zrange[i][0]+coeff['affine_fit'][i,1]))
        write_csv(work/'calibration_parameters.csv',fitrows)
        # Report all methods on identical holdout tracks, plus per-view errors; fallbacks explicitly marked.
        metrics={name:{split:evaluate(tracks,ab,C,R,K,m,split) for split in ('train','holdout')} for name,ab in coeff.items()}
        clouds={}
        for name,ab in coeff.items():
            writers=[PlyWriter(work/f'{name}_120views.ply'),PlyWriter(work/f'{name}_12views_color.ply')]; lo=None; hi=None; outside=total=0
            try:
                for i in range(n):
                    p0=np.load(scratch/f'{i:03d}.npy'); z=p0[:,2].astype(np.float64); zp=ab[i,0]*z+ab[i,1]
                    require(np.all(zp>0),f'{name}: nonpositive corrected depth in view {i}')
                    q=transform_points(p0.astype(np.float64)*(zp/z)[:,None],A[i],m)
                    rgb=tuple(int(round(v*255)) for v in colorsys.hsv_to_rgb(i/n,.75,.95)); writers[0].add(q,rgb)
                    if i%10==0: writers[1].add(q,rgb)
                    mn=q.min(0); mx=q.max(0); lo=mn if lo is None else np.minimum(lo,mn); hi=mx if hi is None else np.maximum(hi,mx); outside+=int((np.abs(q)>.5).any(1).sum()); total+=len(q)
            finally:
                for w in writers:w.close()
            clouds[name]=dict(bbox=dict(min=lo.tolist(),max=hi.tolist(),extent=(hi-lo).tolist()),outside_cube_fraction=outside/total)
        summary=dict(stage='GS64-A0.2',status='diagnostic_only',a0=str(a.a0.resolve()),dataset=str(dataset),camera_sha=s['camera_sha256'],mesh_scale=m,feature_source='Unified image field (conditioning image; may be clay)',config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},candidate_tracks=len(candidates),accepted_tracks=len(tracks),train_tracks=sum(t['split']=='train' for t in tracks),holdout_tracks=sum(t['split']=='holdout' for t in tracks),global_fit_ok=enough_global,scale_fit_views=sum(r['scale_fit_ok'] for r in fitrows),affine_fit_views=sum(r['affine_fit_ok'] for r in fitrows),pair_count=len(pairs),mutual_matches=sum(r['mutual'] for r in pairs),epipolar_inliers=sum(r['epipolar_inliers'] for r in pairs),clouds=clouds,metrics=metrics,notes=['Initial normalization puts visible median depth at orbit distance: diagnostic only, not true surface position.','Refinement uses fixed Pixal3D poses, no GT or generated occupancy, no camera optimization.','Cached conditioning image matches geometry pixel grid by shape, not verified content. Epipolar and triangulation checks may reject nonrigid or inaccurate turntable views.','Whole tracks split deterministically; holdout assesses scale fit, not independent camera accuracy.','Views with insufficient training/holdout support fall back to initial scale; affine with insufficient depth span falls back to fitted scale. Do not interpret these as validated fits.','No dense consistency, fusion, completion or Sparse Structure generation.'])
        write_json(work/'summary.json',summary); work.rename(out)
    print(json.dumps({k:v for k,v in summary.items() if k!='metrics'},indent=2),flush=True)

if __name__=='__main__': main()
