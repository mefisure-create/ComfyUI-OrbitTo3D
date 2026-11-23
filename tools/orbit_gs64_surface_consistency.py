#!/usr/bin/env python3
"""GS64-A1: silhouette envelope + dense depth evidence; diagnostic, not fusion.
Reads the exact A0/A0.2 inputs. CPU-only; no GT, no inference, no source writes.
Requires adjacent A0.1 and A0.2 scripts, numpy, opencv, safetensors, torch,
scipy and scikit-image (marching cubes only). All coordinates are Pixal mesh units.
"""
import argparse, csv, hashlib, json, math, tempfile
from pathlib import Path
import numpy as np
import cv2
from safetensors import safe_open
from skimage.measure import marching_cubes
from orbit_gs64_alignment_audit import (require, read_json, write_json, encoded_dict,
    load_manifest, camera_bundle, transform_points, PlyWriter, bbox, stats)
from orbit_gs64_depth_calibration import cameras, write_csv

METHODS=('scale_fit','affine_fit')
SECTORS=12
# A pair of sectors must be neither equal nor adjacent (including wraparound).
POP=np.array([i.bit_count() for i in range(1<<SECTORS)],dtype=np.uint8)
SEP=np.array([any((i & (1<<a)) and (i & ((1<<SECTORS)-1 ^ ((1<<a)|(1<<((a-1)%SECTORS))|(1<<((a+1)%SECTORS))))) for a in range(SECTORS)) for i in range(1<<SECTORS)],dtype=bool)
COLORS={0:(145,145,145),1:(65,200,110),2:(225,80,60),3:(238,169,45),4:(175,100,220),5:(85,145,230)}
LABELS={0:'unknown_or_single_sector',1:'depth_supported',2:'silhouette_contradiction',3:'depth_contradiction_only',4:'mixed_depth_evidence',5:'occluded_only'}

def get_fields(path, names, expected):
    tree=read_json(path/'item.json')['tree']
    require(tree['kind']=='bundle' and len(tree['values'])==1,f'{path}: invalid bundle')
    fields=encoded_dict(tree['values'][0]); mg=encoded_dict(fields['moge_geometry'])
    nodes={k:(fields['mask'] if k=='foreground' else mg[k]) for k in names}
    out={}
    with safe_open(str(path/'tensors.safetensors'),framework='pt',device='cpu') as f:
        for k,node in nodes.items():
            require(node['kind']=='torch',f'{path}: {k} not tensor')
            t=f.get_tensor(node['key']); require(tuple(t.shape)==tuple(node['shape']) and t.shape[0]==1,f'{path}: invalid {k} shape')
            if str(t.dtype)=='torch.bfloat16': t=t.float()
            out[k]=t[0].numpy()
    w,h=expected
    for k,v in out.items():
        shape=(h,w,3) if k=='points' else (3,3) if k=='intrinsics' else (h,w)
        require(v.shape==shape,f'{path}: {k} shape {v.shape} != {shape}')
    return out

def foreground(a,invert):
    require(np.isfinite(a).all() and a.min()>=-1e-5 and a.max()<=1+1e-5,'Invalid foreground mask')
    return ((1-a if invert else a)>.5)

def project_fast(q,c,r,k):
    # Avoid BLAS thread-pool overhead for many chunks; row-vector OpenCV camera.
    x=q[:,0]-c[0]; y=q[:,1]-c[1]; z=q[:,2]-c[2]
    X=x*r[0,0]+y*r[1,0]+z*r[2,0]
    Y=x*r[0,1]+y*r[1,1]+z*r[2,1]
    Z=x*r[0,2]+y*r[1,2]+z*r[2,2]
    with np.errstate(divide='ignore',invalid='ignore'):
        u=k[0,0]*X/Z+k[0,2]; v=k[1,1]*Y/Z+k[1,2]
    return u,v,Z

def lookup(u,v,z,fg,bgdist,margin):
    h,w=fg.shape
    ok=np.isfinite(u)&np.isfinite(v)&(z>0)&(u>=0)&(u<=w-1)&(v>=0)&(v<=h-1)
    j=np.flatnonzero(ok)
    x=np.floor(u[j]+.5).astype(np.int32); y=np.floor(v[j]+.5).astype(np.int32)
    hit=fg[y,x]
    bg=j[~hit]; far=j[(~hit)&(bgdist[y,x]>margin)]
    return bg,far,j[hit]

def depth_votes(u,v,z,indices,depth,valid,fgdist,margin,tol,jump):
    h,w=depth.shape
    j=indices[(u[indices]<w-1)&(v[indices]<h-1)]
    x=np.floor(u[j]).astype(np.int32); y=np.floor(v[j]).astype(np.int32)
    keep=valid[y,x]&valid[y,x+1]&valid[y+1,x]&valid[y+1,x+1]
    # All four neighbors must be confidently inside the silhouette.
    keep &= (np.minimum.reduce([fgdist[y,x],fgdist[y,x+1],fgdist[y+1,x],fgdist[y+1,x+1]])>margin)
    j=j[keep]; x=x[keep]; y=y[keep]
    z00=depth[y,x]; z10=depth[y,x+1]; z01=depth[y+1,x]; z11=depth[y+1,x+1]
    spread=np.maximum.reduce([z00,z10,z01,z11])-np.minimum.reduce([z00,z10,z01,z11])
    keep=np.isfinite(spread)&(spread<=jump)
    j=j[keep]; x=x[keep]; y=y[keep]
    z00=z00[keep]; z10=z10[keep]; z01=z01[keep]; z11=z11[keep]
    dx=u[j]-x; dy=v[j]-y
    surface=(1-dy)*((1-dx)*z00+dx*z10)+dy*((1-dx)*z01+dx*z11)
    delta=z[j]-surface
    return j[np.abs(delta)<=tol],j[delta<-tol],j[delta>tol]

def grid_points(ids,res):
    a=np.empty((len(ids),3),np.float32)
    a[:,0]=(ids//(res*res)+.5)/res-.5
    a[:,1]=((ids//res)%res+.5)/res-.5
    a[:,2]=(ids%res+.5)/res-.5
    return a

def save_hull(path,grid):
    r=grid.shape[0]
    require(grid.any(),'Empty visual hull; inspect cameras/masks')
    v,f,_,_=marching_cubes(np.pad(grid.astype(np.float32),1),level=.5,allow_degenerate=False)
    v=(v-1+.5)/r-.5
    # skimage default gradient_direction=descent; orient the closed mesh outward.
    tri=v[f]; signed=float(np.sum(np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])),dtype=np.float64))
    if signed<0: f=f[:,::-1]
    with path.open('wb') as out:
        out.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n').encode())
        out.write(np.asarray(v,dtype='<f4').tobytes())
        dt=np.dtype([('n','u1'),('ids','<i4',(3,))]); ff=np.empty(len(f),dt); ff['n']=3; ff['ids']=f; out.write(ff.tobytes())
    boundary=sum(int(np.count_nonzero(np.take(grid,i,axis=a))) for a in range(3) for i in (0,r-1))
    return dict(voxels=int(grid.sum()),volume_fraction=float(grid.mean()),vertices=len(v),faces=len(f),bbox=bbox(v),boundary_face_cell_count=boundary)

def class_labels(e):
    bg=e['silhouette']; sup=e['support']; bad=e['free']; occ=e['occluded']
    # Evidence categories, NOT deletion masks. A sector can contain both kinds.
    labels=np.zeros(len(bg),np.uint8)
    labels[(occ!=0)&(sup==0)&(bad==0)]=5
    labels[SEP[sup]&(bad==0)]=1
    labels[SEP[bad]&(sup==0)]=3
    labels[(sup!=0)&(bad!=0)]=4
    labels[SEP[bg]]=2
    return labels

def ordered_views(n):
    # Widely separated first views shrink the active grid early. No views skipped.
    selected=[0]
    while len(selected)<n:
        selected.append(max((i for i in range(n) if i not in selected),key=lambda i:min(min(abs(i-j),n-abs(i-j)) for j in selected)))
    return selected

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a0',type=Path,required=True); p.add_argument('--a02',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resolution',type=int,default=256); p.add_argument('--stride',type=int,default=6)
    p.add_argument('--mask-margin-px',type=float,default=3.,help='Pixels at 1024 reference grid; scaled to native')
    p.add_argument('--depth-tolerance-cells',type=float,default=1.,help='In R64 cells, axial camera depth in mesh units')
    p.add_argument('--depth-jump-cells',type=float,default=2.,help='Maximum local 2x2 depth spread for interpolation')
    p.add_argument('--min-angle',type=float,default=15.,help='Exclude source and near-adjacent views from dense votes')
    p.add_argument('--chunk',type=int,default=262144); p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    a=p.parse_args(); require(16<=a.resolution<=256 and a.stride>=1 and a.chunk>=1 and a.mask_margin_px>=0 and a.depth_tolerance_cells>0 and a.depth_jump_cells>0 and 0<=a.min_angle<180,'Invalid parameters')
    require(len(set(a.methods))==len(a.methods),'Duplicate methods')
    report=read_json(a.a0/'geometry_report.json'); s=report['summary']; n=s['views']; dataset=Path(s['dataset']).resolve(); out=a.output.resolve()
    require(not out.exists() and not out.is_relative_to(dataset),'Output must be new and outside dataset')
    require(s['selected_global_pinhole_convention']=='normalized_center_0.5' and s['cameras'],'A0 pinhole audit required')
    manifest,_,dirs=load_manifest(dataset,n); require(hashlib.sha256(manifest.read_bytes()).hexdigest()==s['manifest_sha256'],'Dataset manifest changed since A0')
    cam,A,fov,m=camera_bundle(Path(s['cameras']),n,s['shape_input_audit_sha256']); require(cam['camera_bundle_sha256']==s['camera_sha256'],'Camera changed since A0')
    require(len(report['per_view'])==n and all(row['index']==i and row['pixal_pinhole_error_px']['center_0.5']['p95']<.1 for i,row in enumerate(report['per_view'])),'A0 camera intrinsics audit failed')
    prev=read_json(a.a02/'summary.json'); require(Path(prev['a0']).resolve()==a.a0.resolve() and Path(prev['dataset']).resolve()==dataset and prev['camera_sha']==s['camera_sha256'] and math.isclose(prev['mesh_scale'],m),'A0.2 is not from this A0/dataset/camera')
    rows=list(csv.DictReader((a.a02/'calibration_parameters.csv').open())); require(len(rows)==n and [int(r['view']) for r in rows]==list(range(n)),'Calibration row order/count mismatch')
    coeff={name:np.array([[float(r['scale_a']),0] if name=='scale_fit' else [float(r['affine_a']),float(r['affine_b'])] for r in rows]) for name in a.methods}
    require(all(np.isfinite(ab).all() and (ab[:,0]>0).all() for ab in coeff.values()),'Invalid calibration')
    expected=cam['native_image_size_wh']; w,h=expected; require(w==h,'Only square audited canvas supported')
    C,R,K=cameras(A,fov,m,w); C=C.astype(np.float32); R=R.astype(np.float32); K=K.astype(np.float32)
    # Derive physical azimuth bins from camera centers in canonical mesh frame.
    yaw=np.mod(np.arctan2(C[:,0],C[:,2]),2*np.pi); sector=np.floor(np.mod(yaw+np.pi/SECTORS,2*np.pi)/(2*np.pi/SECTORS)).astype(int)
    delta=np.abs(np.angle(np.exp(1j*(yaw[:,None]-yaw[None,:])))); allowed=(delta>=math.radians(a.min_angle)); np.fill_diagonal(allowed,False)
    margin=a.mask_margin_px*w/1024; tol=a.depth_tolerance_cells/64; jump=a.depth_jump_cells/64
    cv2.setNumThreads(4); out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gs64_a1_',dir=out.parent) as td:
        work=Path(td)/'result'; work.mkdir()
        samples={name:[] for name in a.methods}; src=[]; pixels=[]; slices=[]; total=0
        for i,path in enumerate(dirs):
            d=get_fields(path,['points','mask','foreground','intrinsics'],expected); fg=foreground(d['foreground'],s['foreground_inverted']); p0=d['points']; zz=p0[...,2]
            K0=d['intrinsics']; require(np.allclose(K0,[[.5/math.tan(fov[i]/2),0,.5],[0,.5/math.tan(fov[i]/2),.5],[0,0,1]],atol=1e-5,rtol=1e-5),f'View {i}: current K differs from camera')
            sl=(slice(None,None,a.stride),)*2; pp=p0[sl]; valid=fg[sl]&d['mask'][sl].astype(bool)&np.isfinite(pp).all(-1)&(pp[...,2]>0)
            yy,xx=np.nonzero(valid); pp=pp[valid].astype(np.float64); require(len(pp)>0,f'View {i}: no valid samples')
            for name,ab in coeff.items():
                z=pp[:,2]; zp=ab[i,0]*z+ab[i,1]; require(np.all(zp>0),f'{name} view {i}: nonpositive corrected sample depth')
                samples[name].append(transform_points(pp*(zp/z)[:,None],A[i],m).astype(np.float32))
            src.append(np.full(len(pp),i,np.int32)); pixels.append(np.column_stack((xx*a.stride,yy*a.stride)).astype(np.int32)); slices.append(slice(total,total+len(pp))); total+=len(pp)
            del d,fg,p0,zz,pp,valid
            if (i+1)%10==0 or i+1==n: print(f'Samples {i+1}/{n}, total={total:,}',flush=True)
        source=np.concatenate(src); uv_native=np.concatenate(pixels); del src,pixels
        points={name:np.concatenate(samples[name]) for name in a.methods}; del samples
        ev={name:{k:np.zeros(total,np.uint16) for k in ('silhouette','support','free','occluded')} for name in a.methods}
        r=a.resolution; active=np.arange(r**3,dtype=np.int32); bits=np.zeros(r**3,np.uint16); strict_bad=np.zeros(r**3,bool); hull_progress=[]
        for step,i in enumerate(ordered_views(n)):
            d=get_fields(dirs[i],['depth','mask','foreground'],expected); fg=foreground(d['foreground'],s['foreground_inverted']); raw=d['depth']; valid=fg&d['mask'].astype(bool)&np.isfinite(raw)&(raw>0)
            bgdist=cv2.distanceTransform((~fg).astype(np.uint8),cv2.DIST_L2,5); fgdist=cv2.distanceTransform(fg.astype(np.uint8),cv2.DIST_L2,5)
            bit=np.uint16(1<<sector[i]); old_count=len(active)
            # Strict hull is a diagnostic control; tolerant hull rejects only
            # deep background violations in >=2 nonadjacent azimuth sectors.
            for start in range(0,len(active),a.chunk):
                ids=active[start:start+a.chunk]; q=grid_points(ids,r); u,v,z=project_fast(q,C[i],R[i],K[i]); bg,far,_=lookup(u,v,z,fg,bgdist,margin)
                strict_bad[ids[bg]]=True; bits[ids[far]]|=bit
            active=active[~SEP[bits[active]]]
            hull_progress.append(dict(view=i,sector=int(sector[i]),before=old_count,remaining=len(active)))
            require(len(active)>0,f'Empty tolerant hull after view {i}; masks/cameras inconsistent')
            for name in a.methods:
                ab=coeff[name][i]; depth=(raw.astype(np.float32)*ab[0]+ab[1])*m; dv=valid&np.isfinite(depth)&(depth>0); e=ev[name]; q=points[name]
                for start in range(0,total,a.chunk):
                    end=min(start+a.chunk,total); ids=np.arange(start,end,dtype=np.int32); ids=ids[allowed[source[ids],i]]
                    if not len(ids): continue
                    u,v,z=project_fast(q[ids],C[i],R[i],K[i]); _,far,hit=lookup(u,v,z,fg,bgdist,margin)
                    e['silhouette'][ids[far]]|=bit
                    sup,bad,occ=depth_votes(u,v,z,hit,depth,dv,fgdist,margin,tol,jump)
                    e['support'][ids[sup]]|=bit; e['free'][ids[bad]]|=bit; e['occluded'][ids[occ]]|=bit
                del depth,dv
            del d,fg,raw,valid,bgdist,fgdist
            print(f'Views {step+1}/{n}, target={i}, hull={len(active):,}',flush=True)
        relaxed=np.zeros(r**3,bool); relaxed[active]=True; strict=relaxed&~strict_bad; relaxed=relaxed.reshape((r,)*3); strict=strict.reshape((r,)*3)
        np.savez_compressed(work/'hull_occupancy.npz',strict=strict,tolerant=relaxed)
        hull={'tolerant':save_hull(work/'hull_tolerant.ply',relaxed),'strict':save_hull(work/'hull_strict.ply',strict) if strict.any() else {'voxels':0,'note':'Empty strict hull'}}
        write_csv(work/'hull_progress.csv',hull_progress)
        metrics={}
        for name in a.methods:
            q=points[name]; e=ev[name]; labels=class_labels(e); inside_cube=(np.abs(q)<.5).all(1); in_hull=np.zeros(total,bool); j=np.flatnonzero(inside_cube); ijk=np.floor((q[j]+.5)*r).astype(int); ijk=np.clip(ijk,0,r-1); in_hull[j]=relaxed[tuple(ijk.T)]
            def summarize(sl):
                lab=labels[sl]; nn=len(lab)
                result=dict(samples=nn,outside_cube=int((~inside_cube[sl]).sum()),outside_hull_grid=int((~in_hull[sl]).sum()),strong_silhouette=int(SEP[e['silhouette'][sl]].sum()),strong_support=int(SEP[e['support'][sl]].sum()),strong_free_space=int(SEP[e['free'][sl]].sum()),strong_free_inside_hull=int((SEP[e['free'][sl]]&in_hull[sl]).sum()),mixed_sectors=int(((e['support'][sl]&e['free'][sl])!=0).sum()))
                result.update({LABELS[k]:int((lab==k).sum()) for k in LABELS})
                return result
            metrics[name]=summarize(slice(None)); metrics[name]['bbox']=bbox(q); metrics[name]['sector_counts']={k:stats(POP[v]) for k,v in e.items()}; metrics[name]['fallback_views']=[i for i,row in enumerate(rows) if row[name+'_ok'].lower()!='true']
            per=[]
            for i,sl in enumerate(slices): per.append(dict(view=i,sector=int(sector[i]),**summarize(sl)))
            write_csv(work/f'{name}_per_view.csv',per)
            writer=PlyWriter(work/f'{name}_evidence.ply')
            try:
                for k,col in COLORS.items(): writer.add(q[labels==k],col)
            finally: writer.close()
            # Separate inspection clouds: do not rely on vertex-color rendering.
            # These are diagnostic subsets, not a final deletion or fusion policy.
            subsets={
                'silhouette_consistent':(~SEP[e['silhouette']],(180,180,180)),
                'silhouette_contradiction':(SEP[e['silhouette']],COLORS[2]),
                'depth_supported':(labels==1,COLORS[1]),
                'depth_conflict_inside_hull':(SEP[e['free']]&in_hull&~SEP[e['silhouette']],COLORS[3]),
            }
            for suffix,(keep,col) in subsets.items():
                ww=PlyWriter(work/f'{name}_{suffix}.ply')
                try: ww.add(q[keep],col)
                finally: ww.close()
            # The exact source index and native pixel are retained for ROI follow-up.
            np.savez_compressed(work/f'{name}_evidence.npz',points=q,source_view=source,source_uv=uv_native,classification=labels,inside_hull_grid=in_hull,**e)
        result=dict(stage='GS64-A1',status='diagnostic_only',dataset=str(dataset),a0=str(a.a0.resolve()),a02=str(a.a02.resolve()),manifest_sha256=s['manifest_sha256'],camera_sha256=s['camera_sha256'],shape_input_audit_sha256=s['shape_input_audit_sha256'],mesh_scale=m,config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},sample_count=total,margin_native_px=margin,hull=hull,methods=metrics,classification={str(k):{'label':LABELS[k],'rgb':COLORS[k]} for k in LABELS},notes=['Hull is a grid-center silhouette envelope in [-0.5,0.5]^3, not sparse occupancy or a final mesh. Boundary contact means a padded mesh may contain artificial caps.','Tolerant hull excludes points with confident background evidence in at least two nonadjacent 30-degree sectors; outside-image is unknown. Strict uses any background at a valid projection.','Dense votes exclude source and nearby views. Target depth uses the same calibrated method as source; bilinear interpolation only inside foreground and valid smooth depth stencils. Depth tolerance is camera-axis distance, not Euclidean surface distance.','Free-space/occlusion are evidence relative to predicted MoGe depth, NOT ground truth. No cross-view support is not proof of absence. Adjacent sector votes do not constitute independent confirmation.','Points outside hull grid and direct silhouette contradiction are reported separately; grid sampling can miss thin features. Mixed evidence and source identity retained. No filtering, depth modification, fusion, completion, FDG or Shape generation.'])
        write_json(work/'summary.json',result); work.rename(out)
    print(json.dumps({'hull':hull,'methods':metrics},indent=2),flush=True)

if __name__=='__main__': main()
