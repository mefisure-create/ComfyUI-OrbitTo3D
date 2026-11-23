#!/usr/bin/env python3
"""GS64-A3: experimental geometric reconstruction (CPU). Soft silhouette/depth
unaries + 6-neighbor Potts graph cut. No G/GT, no Shape Flow, no inference.
Requires adjacent A0.1, A0.2 and A1 scripts; numpy, scipy, cv2, scikit-image.
"""
import argparse, csv, hashlib, math, tempfile
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from orbit_gs64_alignment_audit import require, read_json, write_json, load_manifest, camera_bundle, stats
from orbit_gs64_depth_calibration import cameras
from orbit_gs64_surface_consistency import get_fields, foreground, project_fast, lookup, grid_points, save_hull, SEP, SECTORS


def grid_ids(q,r):
    q=np.asarray(q); ok=np.isfinite(q).all(1)&(q>=-.5).all(1)&(q<.5).all(1)
    ij=np.floor((q[ok]+.5)*r).astype(np.int32)
    return (ij[:,0]*r*r+ij[:,1]*r+ij[:,2]),ok


def load_anchors(path):
    tracks={}
    with path.open() as f:
        for row in csv.DictReader(f):
            key=int(row['track']); q=np.array([float(row[k]) for k in ('qx','qy','qz')]); split=row['split']
            require(split in ('train','holdout') and np.isfinite(q).all(),'Invalid track')
            if key in tracks:
                require(tracks[key][0]==split and np.allclose(tracks[key][1],q,atol=1e-8,rtol=0),'Inconsistent track anchor')
            else: tracks[key]=(split,q)
    return {s:np.asarray([q for sp,q in tracks.values() if sp==s],np.float32).reshape(-1,3) for s in ('train','holdout')}


def domain_and_prior(hs,ht,points,anchors,pad):
    r=hs.shape[0]; require(hs.shape==ht.shape==(r,)*3 and np.all(~hs|ht),'Invalid nested hulls')
    require(ht.any(),'Empty HT')
    observed=np.zeros_like(ht); ids,_=grid_ids(points,r); observed.flat[ids]=True
    anchor_grid=np.zeros_like(ht); ids,_=grid_ids(anchors,r); anchor_grid.flat[ids]=True
    core=ht|observed|anchor_grid
    # Computational domain, NOT a hard silhouette intersection: reliable
    # surface samples/anchors outside HT can create new occupied components.
    domain=ndi.binary_dilation(core,iterations=pad)
    # Local thickness proxy: max distance to exterior in a 7^3 neighborhood.
    # Thick-region boundary bands do not receive thin-structure protection.
    d=ndi.distance_transform_edt(ht).astype(np.float32)
    thin=ht&(ndi.maximum_filter(d,size=7)<=2.5)
    del d
    anchor_near=ndi.binary_dilation(anchor_grid,iterations=1)
    return domain,thin,anchor_near,observed


def depth_terms(u,v,z,hit,depth,valid,fgdist,margin,tol,jump):
    h,w=depth.shape; j=hit[(u[hit]<w-1)&(v[hit]<h-1)]
    x=np.floor(u[j]).astype(np.int32); y=np.floor(v[j]).astype(np.int32)
    keep=valid[y,x]&valid[y,x+1]&valid[y+1,x]&valid[y+1,x+1]
    keep &= np.minimum.reduce([fgdist[y,x],fgdist[y,x+1],fgdist[y+1,x],fgdist[y+1,x+1]])>margin
    j=j[keep]; x=x[keep]; y=y[keep]
    d00=depth[y,x]; d10=depth[y,x+1]; d01=depth[y+1,x]; d11=depth[y+1,x+1]
    spread=np.maximum.reduce([d00,d10,d01,d11])-np.minimum.reduce([d00,d10,d01,d11])
    keep=np.isfinite(spread)&(spread<=jump)
    j=j[keep]; x=x[keep]; y=y[keep]
    dx=u[j]-x; dy=v[j]-y
    surf=(1-dy)*((1-dx)*d00[keep]+dx*d10[keep])+dy*((1-dx)*d01[keep]+dx*d11[keep])
    delta=z[j]-surf
    # Free space only BEFORE observed surface, no negative vote behind it.
    # Positive evidence is a narrow band behind the surface, not all hidden space.
    free=np.clip((-delta-tol)/tol,0,1)
    inside=np.clip(1-np.abs(delta-tol)/(1.5*tol),0,1)
    return j,free.astype(np.float32),inside.astype(np.float32)


def cut(domain,score,smooth):
    r=domain.shape[0]; ids=np.flatnonzero(domain.ravel()); n=len(ids)
    require(n and len(score)==n and np.isfinite(score).all(),'Invalid graph')
    index=np.full(domain.size,-1,np.int32); index[ids]=np.arange(n,dtype=np.int32)
    row=[]; col=[]; val=[]; missing=np.full(n,6,np.int8)
    for axis,step in enumerate((r*r,r,1)):
        a=np.flatnonzero((ids//step)%r<r-1); b=index[ids[a]+step]; ok=b>=0; a=a[ok].astype(np.int32); b=b[ok]
        missing[a]-=1; missing[b]-=1
        row.extend([a,b]); col.extend([b,a]); val.extend([np.full(len(a),round(smooth*1000),np.int32)]*2)
    # Neighbors outside computational domain are fixed empty.
    s=score-smooth*missing; units=np.rint(np.abs(s)*1000).astype(np.int32)
    pos=np.flatnonzero((s>0)&(units>0)).astype(np.int32); neg=np.flatnonzero((s<0)&(units>0)).astype(np.int32)
    row.extend([np.full(len(pos),n,np.int32),neg]); col.extend([pos,np.full(len(neg),n+1,np.int32)]); val.extend([units[pos],units[neg]])
    graph=coo_matrix((np.concatenate(val),(np.concatenate(row),np.concatenate(col))),shape=(n+2,n+2),dtype=np.int32).tocsr()
    del row,col,val,index
    result=maximum_flow(graph,n,n+1,method='dinic'); residual=(graph-result.flow).tocsr(); residual.eliminate_zeros()
    reachable=breadth_first_order(residual,n,directed=True,return_predecessors=False); chosen=reachable[reachable<n]
    out=np.zeros(domain.size,bool); out[ids[chosen]]=True
    return out.reshape(domain.shape),int(result.flow_value)


def metrics(grid,hs,ht,anchors):
    r=grid.shape[0]; boundary=grid&~ndi.binary_erosion(grid); dist=ndi.distance_transform_edt(~boundary)
    out={}
    for name,q in anchors.items():
        ids,ok=grid_ids(q,r); out[name]={'tracks':len(q),'in_cube':int(ok.sum()),'distance_to_inner_surface_R64_cells':stats(dist.ravel()[ids]*64/r)}
    return dict(voxels=int(grid.sum()),removed_from_HS=int((hs&~grid).sum()),added_outside_HS=int((grid&~hs).sum()),outside_HT=int((grid&~ht).sum()),retained_HT_only=int((grid&ht&~hs).sum()),anchor_distances=out)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--a1',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',choices=('affine_fit','scale_fit'),default='affine_fit'); p.add_argument('--depth-tolerance-cells',type=float,default=1.0); p.add_argument('--depth-jump-cells',type=float,default=2.0); p.add_argument('--mask-margin-px',type=float,default=3.0)
    p.add_argument('--domain-pad',type=int,default=3); p.add_argument('--smooth',type=float,default=.18); p.add_argument('--chunk',type=int,default=262144)
    a=p.parse_args(); require(a.domain_pad>=1 and a.chunk>=1 and a.depth_tolerance_cells>0 and a.depth_jump_cells>0 and a.mask_margin_px>=0 and 0<a.smooth<=5,'Invalid parameters')
    a1=read_json(a.a1/'summary.json'); require(a1['stage']=='GS64-A1','Invalid A1'); a0=Path(a1['a0']); a02=Path(a1['a02']); s=read_json(a0/'geometry_report.json')['summary']; dataset=Path(s['dataset']).resolve(); out=a.output.resolve(); n=s['views']
    require(not out.exists() and not out.is_relative_to(dataset),'Output must be fresh and outside dataset')
    require(a1['manifest_sha256']==s['manifest_sha256'] and a1['camera_sha256']==s['camera_sha256'] and a1['shape_input_audit_sha256']==s['shape_input_audit_sha256'],'A1 provenance mismatch')
    manifest,_,dirs=load_manifest(dataset,n); require(hashlib.sha256(manifest.read_bytes()).hexdigest()==s['manifest_sha256'],'Dataset changed')
    cam,A,fov,m=camera_bundle(Path(s['cameras']),n,s['shape_input_audit_sha256']); require(cam['camera_bundle_sha256']==s['camera_sha256'],'Camera changed')
    prev=read_json(a02/'summary.json'); require(Path(prev['a0']).resolve()==a0.resolve() and Path(prev['dataset']).resolve()==dataset and prev['camera_sha']==s['camera_sha256'] and math.isclose(prev['mesh_scale'],m),'A0.2 provenance mismatch')
    rows=list(csv.DictReader((a02/'calibration_parameters.csv').open())); require(len(rows)==n and [int(x['view']) for x in rows]==list(range(n)),'Calibration order mismatch')
    require(all(x[a.method+'_ok'].lower()=='true' for x in rows),'Fallback calibration present; not supported in A3')
    coeff=np.array([[float(x['scale_a']),0.] if a.method=='scale_fit' else [float(x['affine_a']),float(x['affine_b'])] for x in rows]); require(np.isfinite(coeff).all() and (coeff[:,0]>0).all(),'Invalid calibration')
    with np.load(a.a1/'hull_occupancy.npz') as f: hs=f['strict'].astype(bool); ht=f['tolerant'].astype(bool)
    require(hs.shape==(256,)*3,'Expected R256 A1 hull')
    with np.load(a.a1/f'{a.method}_evidence.npz') as f:
        q=f['points']; support=f['support']; require(q.shape==(a1['sample_count'],3) and support.shape==(len(q),) and (support<(1<<SECTORS)).all(),'Invalid A1 evidence'); points=q[SEP[support]]; del q,support
    anchors=load_anchors(a02/'track_observations.csv'); require(len(anchors['train']) and len(anchors['holdout']),'Need train and holdout anchors')
    domain,thin,anchor_near,observed=domain_and_prior(hs,ht,points,anchors['train'],a.domain_pad); del points
    ids=np.flatnonzero(domain.ravel()).astype(np.int32); r=256; count=len(ids); q=grid_points(ids,r)
    print(f'Domain {count:,} cells, HT {ht.sum():,}, outside HT {count-ht.sum():,}, thin HT {thin.sum():,}',flush=True)
    # Positive prior for HS interior, weak HT-only prior; thin structures
    # explicitly have stronger prior so uniform regularization cannot erase them.
    prior=np.full(count,-2.,np.float32); prior[ht.ravel()[ids]]=.45; prior[hs.ravel()[ids]]=1.4; prior[thin.ravel()[ids]]+=1.8; prior[anchor_near.ravel()[ids]]+=2.0
    prior[observed.ravel()[ids]]+=.65
    w,h=cam['native_image_size_wh']; require(w==h,'Expected square canvas'); C,R,K=cameras(A,fov,m,w); C=C.astype(np.float32); R=R.astype(np.float32); K=K.astype(np.float32)
    yaw=np.mod(np.arctan2(C[:,0],C[:,2]),2*np.pi); sector=np.floor(np.mod(yaw+np.pi/SECTORS,2*np.pi)/(2*np.pi/SECTORS)).astype(int)
    margin=a.mask_margin_px*w/1024; tol=a.depth_tolerance_cells/64; jump=a.depth_jump_cells/64
    totals={k:np.zeros(count,np.float32) for k in ('bg','free','inside')}; cv2.setNumThreads(4)
    for sec in range(SECTORS):
        vi=np.flatnonzero(sector==sec)
        if not len(vi): continue
        tmp={k:np.zeros(count,np.float32) for k in totals}
        for i in vi:
            d=get_fields(dirs[i],['depth','mask','foreground'],(w,h)); fg=foreground(d['foreground'],s['foreground_inverted']); raw=d['depth']; z=(raw.astype(np.float32)*coeff[i,0]+coeff[i,1])*m
            valid=fg&d['mask'].astype(bool)&np.isfinite(raw)&(raw>0)&np.isfinite(z)&(z>0); bgdist=cv2.distanceTransform((~fg).astype(np.uint8),cv2.DIST_L2,5); fgdist=cv2.distanceTransform(fg.astype(np.uint8),cv2.DIST_L2,5)
            for start in range(0,count,a.chunk):
                end=min(start+a.chunk,count); u,v,depth=project_fast(q[start:end],C[i],R[i],K[i]); _,far,hit=lookup(u,v,depth,fg,bgdist,margin)
                tmp['bg'][start+far]+=1; j,free,inside=depth_terms(u,v,depth,hit,z,valid,fgdist,margin,tol,jump); tmp['free'][start+j]+=free; tmp['inside'][start+j]+=inside
            del d,fg,raw,z,valid,bgdist,fgdist
        for k in totals: totals[k]+=tmp[k]/len(vi)
        print(f'Sector {sec+1}/{SECTORS}, {len(vi)} views',flush=True)
    # Sector-normalized soft evidence. One sector cannot independently carve
    # geometry. Occlusion and missing measurements contribute zero.
    score=prior+1.0*totals['inside']-1.25*np.maximum(totals['free']-1.,0)-1.5*np.maximum(totals['bg']-1.,0)
    print('Graph cut...',flush=True); grid,energy=cut(domain,score,a.smooth); require(grid.any(),'Empty reconstruction')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gs64_a3_',dir=out.parent) as td:
        work=Path(td)/'result'; work.mkdir(); mesh=save_hull(work/'reconstructed.ply',grid)
        np.savez_compressed(work/'volume_evidence.npz',ids=ids,resolution=r,prior=prior,score=score,occupancy=grid,thin=thin,**totals)
        report=dict(stage='GS64-A3',method=a.method,config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},dataset=str(dataset),camera_sha256=s['camera_sha256'],manifest_sha256=s['manifest_sha256'],domain_cells=count,thin_HT_cells=int(thin.sum()),graph_cut_flow_units=energy,mesh=mesh,comparisons={name:metrics(g,hs,ht,anchors) for name,g in [('HS',hs),('HT',ht),('A3',grid)]},evidence_stats={k:stats(v) for k,v in totals.items()},notes=['Experimental heuristic unaries, not calibrated probabilities. Unknown interior completed using silhouette priors and pairwise regularization.','Domain is HT + multi-sector depth-supported observations + train anchors, dilated; missing evidence beyond this domain cannot be reconstructed. No hard HS/HT veto.','Thin prior uses local EDT thickness proxy, not semantic branch recognition.','Anchor holdout is excluded from explicit anchors but shares cameras and observations; distance to discretized inner surface is diagnostic, not independent ground truth.','No GT, generated SS64, FDG, encoder or Shape Flow used.'])
        write_json(work/'summary.json',report); work.rename(out)
    print(f'Wrote {out}; {mesh["voxels"]:,} occupied cells',flush=True)

if __name__=='__main__': main()
