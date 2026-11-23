#!/usr/bin/env python3
"""GS64-A2: encode canonical A1 hull meshes using the historical GT FDG/encoder
contract; compare four R64 sparse supports. No Flow, decoder, fill or GT input
in encoding. Run each encode in its own process. Compare is CPU-only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

R = 64
FORMAT = 'orbit3d_stage_checkpoint_v1'
BASE = Path('/home/ai/orbit3d-gt-dataset/results')
REPO = Path('/home/ai/ComfyUI/custom_nodes/ComfyUI-OrbitTo3D')
ENCODER = Path('/home/ai/ComfyUI/models/microsoft/TRELLIS.2-4B/ckpts/shape_enc_next_dc_f16c32_fp16')
CORE = [(21,45,29),(21,46,29),(22,45,29),(22,46,29)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def validate(a, n=None):
    require(a.ndim==2 and a.shape[1]==4 and a.dtype.kind in 'iu' and len(a)>0,'Expected nonempty integer [N,4] coords')
    require(n is None or len(a)==n,'Token count mismatch')
    require(np.all(a[:,0]==0) and np.all((a[:,1:]>=0)&(a[:,1:]<R)),'Invalid batch/grid coordinates')
    require(len(np.unique(a,axis=0))==len(a),'Duplicate coordinates')
    return a


def load_sparse(path):
    from safetensors.numpy import load_file
    j=json.loads((path/'manifest.json').read_text())
    require(j.get('format')==FORMAT and j.get('kind')=='sparse' and j.get('sparse_structure_resolution')==R,f'Invalid R64 checkpoint: {path}')
    return validate(load_file(str(path/'tensors.safetensors'))['coords'],j['num_tokens'])


def save_sparse(path, a):
    from safetensors.numpy import save_file
    validate(a)
    path.mkdir()
    save_file({'coords':np.ascontiguousarray(a)},str(path/'tensors.safetensors'))
    dump(path/'manifest.json',dict(format=FORMAT,kind='sparse',sparse_structure_resolution=R,num_tokens=len(a)))
    require(np.array_equal(load_sparse(path),a),'Sparse roundtrip failed')


def bounds(a):
    return {'min':a.min(0).tolist(),'max':a.max(0).tolist(),'extent':np.ptp(a,axis=0).tolist()}


def encode(a):
    # Match orbit_gt_shape_vae_roundtrip_v1.py exactly through encoder.
    require(a.input.is_file(),f'Missing mesh {a.input}')
    require((a.repo/'trellis2/models/__init__.py').is_file(),'OrbitTo3D runtime missing')
    for ext in ('.json','.safetensors'):
        require(Path(str(a.encoder)+ext).is_file(),f'Missing encoder {a.encoder}{ext}')
    out=a.output.resolve(); require(not out.exists(),f'Output already exists: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    os.environ['SPARSE_CONV_BACKEND']=a.conv_backend
    os.environ['SPARSE_ATTN_BACKEND']=a.attention_backend
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    sys.path.insert(0,str(a.repo.resolve()))
    import torch
    import trimesh
    from trellis2 import models
    from trellis2.modules.sparse import SparseTensor
    from o_voxel.convert import mesh_to_flexible_dual_grid
    from safetensors.torch import save_file
    require(torch.cuda.is_available(),'CUDA required for encoder')
    device=torch.device('cuda:0'); torch.backends.cudnn.benchmark=False
    res=1024; box=[[-.5,-.5,-.5],[.5,.5,.5]]
    with tempfile.TemporaryDirectory(prefix='.hull64_',dir=out.parent) as td, torch.inference_mode():
        work=Path(td)/'result'; work.mkdir()
        print('1/3 Load canonical hull (no normalization)',flush=True)
        mesh=trimesh.load(a.input,force='mesh',process=False)
        v=np.asarray(mesh.vertices,dtype=np.float64); f=np.asarray(mesh.faces,dtype=np.int64)
        require(v.ndim==2 and v.shape[1]==3 and len(v)>0 and np.isfinite(v).all(),'Invalid vertices')
        require(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.min()>=0 and f.max()<len(v),'Invalid triangles')
        v,inverse=np.unique(v,axis=0,return_inverse=True); f=inverse.reshape(-1)[f]
        require(np.max(np.abs(v))<.5 and np.ptp(v,axis=0).max()>0,'Mesh touches/exceeds canonical cube; do not normalize automatically')
        report=dict(stage='GS64-A2',source=str(a.input.resolve()),source_sha256=sha(a.input),mesh_bbox=bounds(v),vertices=len(v),faces=len(f),resolution=res,latent_grid=64,normalization=dict(center=[0,0,0],scale=1.,rotation='none'),encoder=str(a.encoder),conv_backend=a.conv_backend,attention_backend=a.attention_backend,sample_posterior=False,fdg_weights=dict(face_weight=1.,boundary_weight=.2,regularization_weight=.01))
        vt=torch.from_numpy(v.astype(np.float32)); ft=torch.from_numpy(f.astype(np.int64))
        del mesh,v,f,inverse
        print('2/3 FDG1024 (historical weights)',flush=True)
        idx,dual,flags=mesh_to_flexible_dual_grid(vt,ft,grid_size=res,aabb=box,face_weight=1.,boundary_weight=.2,regularization_weight=.01,timing=True)
        del vt,ft
        idx=idx.int().contiguous(); flags=flags.bool().contiguous(); local=(dual.float()*res-idx).contiguous(); del dual
        require(idx.ndim==2 and idx.shape[1]==3 and local.shape==idx.shape and flags.shape==idx.shape and len(idx)>0,'Unexpected FDG tensor shapes')
        require(int(idx.min())>=0 and int(idx.max())<res,'FDG outside grid')
        report['fdg_cells']=len(idx)
        print(f'3/3 Encode posterior mean; FDG cells={len(idx)}',flush=True)
        enc=models.from_pretrained(str(a.encoder)).eval(); enc.low_vram=True; enc.to(device)
        coords=torch.cat([torch.zeros_like(idx[:,:1]),idx],dim=1).to(device)
        x=SparseTensor(feats=local.to(device),coords=coords); intersected=x.replace(flags.to(device))
        z=enc(x,intersected,sample_posterior=False)
        zc= z.coords.detach().cpu().contiguous(); zf=z.feats.detach().cpu().contiguous()
        require(tuple(zf.shape)==(len(zc),32) and bool(torch.isfinite(zf).all()),'Invalid encoder features')
        arr=validate(zc.numpy()); report['slat_tokens']=len(arr); report['slat_channels']=32
        report['coords_sha256']=hashlib.sha256(arr.tobytes()).hexdigest(); report['coords_bbox']=bounds(arr[:,1:]); report['complete']=True
        save_file(dict(coords=zc,feats=zf),str(work/'shape_slat.safetensors'))
        save_sparse(work/'sparse',arr)
        dump(work/'report.json',report)
        del enc,z,x,intersected,coords,idx,local,flags,zc,zf
        require(not out.exists(),'Output appeared during encoding')
        work.rename(out)
        print(f'Wrote {out}: {len(arr)} R64 tokens',flush=True)


def stats(x):
    if not len(x): return None
    return dict(n=len(x),mean=float(np.mean(x)),**{f'p{p}':float(np.percentile(x,p)) for p in (50,90,95,99)},max=float(np.max(x)))


def grid(a):
    g=np.zeros((R,R,R),bool); g[tuple(a.T)]=True; return g


def components(a):
    from scipy.ndimage import label,generate_binary_structure
    result={}
    for k in (1,3):
        labels,n=label(grid(a),structure=generate_binary_structure(3,k))
        counts=np.bincount(labels.ravel())[1:]; order=np.argsort(counts)[::-1]
        result[str(6 if k==1 else 26)]=dict(count=int(n),largest=int(counts.max()) if n else 0,top10=[int(counts[i]) for i in order[:10]])
    return result


def distance(a,b):
    from scipy.spatial import cKDTree
    if not len(a) or not len(b): return None
    d=cKDTree(b).query(a)[0]
    return dict(**stats(d),fraction_within_1_cell=float(np.mean(d<=1)),fraction_within_2_cells=float(np.mean(d<=2)))


def pair(a,b):
    # a is candidate; b reference. Distances in coarse cells, Euclidean.
    ga,gb=grid(a),grid(b); common=np.argwhere(ga&gb); extra=np.argwhere(ga&~gb); missing=np.argwhere(gb&~ga)
    n=len(common); union=len(a)+len(b)-n
    return dict(candidate_tokens=len(a),reference_tokens=len(b),common=n,extra=len(extra),missing=len(missing),iou=n/union if union else None,dice=2*n/(len(a)+len(b)) if len(a)+len(b) else None,precision=n/len(a) if len(a) else None,recall=n/len(b) if len(b) else None,candidate_to_reference=distance(a,b),reference_to_candidate=distance(b,a),extra_to_reference=distance(extra,b),missing_to_candidate=distance(missing,a)),common,extra,missing


def ply(path,groups):
    dt=np.dtype([('xyz','<f4',(3,)),('rgb','u1',(3,))]); arr=np.empty(sum(len(x) for x,c in groups),dt)
    i=0
    for x,c in groups:
        arr['xyz'][i:i+len(x)]=(x.astype(np.float32)+.5)/R-.5; arr['rgb'][i:i+len(x)]=c; i+=len(x)
    with path.open('wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(arr)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode()); f.write(arr.tobytes())


def region(a,lo,hi):
    return a[np.all((a>=lo)&(a<hi),axis=1)]


def compare(a):
    import csv,itertools
    from scipy.ndimage import label,generate_binary_structure
    paths={'G':a.generated,'T':a.gt,'HS':a.strict,'HT':a.tolerant}
    allc={k:load_sparse(v) for k,v in paths.items()}; xyz={k:v[:,1:].astype(np.int64) for k,v in allc.items()}
    # Historical control catches swapped or wrong checkpoints before any interpretation.
    gt_control=pair(xyz['G'],xyz['T'])[0]
    require((len(xyz['G']),len(xyz['T']),gt_control['common'])==(5199,4967,4209),'Historical G/T control mismatch: expected 5199 / 4967 / 4209')
    out=a.output.resolve(); require(not out.exists(),f'Output already exists: {out}'); out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(stage='GS64-A2',resolution=R,inputs={k:dict(path=str(v.resolve()),tensor_sha256=sha(v/'tensors.safetensors')) for k,v in paths.items()},structures={},pairs={},regions={},notes=['T is an evaluation reference, not proof of a uniquely correct support. No alignment or normalization of coordinates.','Distances are in Euclidean R64 cells; PLY coordinates are cell centers (xyz+.5)/64-.5.','The historical core parents are necessary controls but do not guarantee successful Shape Flow.','No anatomical hand ROI is assumed; use full comparison PLY or supply --roi LOX LOY LOZ HIX HIY HIZ.'])
    with tempfile.TemporaryDirectory(prefix='.hull64_compare_',dir=out.parent) as td:
        work=Path(td)/'result'; work.mkdir()
        for k,x in xyz.items():
            gs=grid(x)
            report['structures'][k]=dict(tokens=len(x),bbox_cells=bounds(x),components=components(x),core_parents_present=[list(p) for p in CORE if gs[p]])
            ply(work/f'{k}_support.ply',[(x,(190,190,190))])
        for k,j in [('G','T'),('HS','T'),('HT','T'),('HS','G'),('HT','G'),('HT','HS')]:
            p,common,extra,missing=pair(xyz[k],xyz[j]); name=f'{k}_vs_{j}'; report['pairs'][name]=p
            ply(work/f'{name}.ply',[(common,(80,190,125)),(extra,(235,75,60)),(missing,(65,125,240))])
            ply(work/f'{name}_extra.ply',[(extra,(235,75,60))]); ply(work/f'{name}_missing.ply',[(missing,(65,125,240))])
            print(f'{name:12s} N={p["candidate_tokens"]:5d} common={p["common"]:5d} extra={p["extra"]:5d} missing={p["missing"]:5d} IoU={p["iou"]:.4f}',flush=True)
        rois={'historical_hole':([18,42,26],[26,50,33])}
        if a.roi:
            lo,hi=a.roi[:3],a.roi[3:]; require(all(0<=l<h<=R for l,h in zip(lo,hi)),'Invalid half-open ROI'); rois['user_roi']=(lo,hi)
        for name,(lo,hi) in rois.items():
            local={k:region(x,np.array(lo),np.array(hi)) for k,x in xyz.items()}
            report['regions'][name]=dict(lo=lo,hi=hi,pairs={f'{k}_vs_T':pair(local[k],local['T'])[0] for k in ('G','HS','HT')})
        # Full-object spatial localization of missing/extra, not just counts.
        with (work/'support_cells.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['x','y','z','G','T','HS','HT'])
            grids={k:grid(x) for k,x in xyz.items()}; union=np.logical_or.reduce(list(grids.values()))
            for x,y,z in np.argwhere(union): w.writerow([x,y,z,*[int(grids[k][x,y,z]) for k in paths]])
        dump(work/'summary.json',report)
        require(not out.exists(),'Output appeared during comparison'); work.rename(out)
    print(f'Wrote {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); subs=p.add_subparsers(dest='mode',required=True)
    e=subs.add_parser('encode'); e.add_argument('--input',type=Path,required=True); e.add_argument('--output',type=Path,required=True); e.add_argument('--repo',type=Path,default=REPO); e.add_argument('--encoder',type=Path,default=ENCODER); e.add_argument('--conv-backend',choices=('flex_gemm','spconv','torchsparse'),default='flex_gemm'); e.add_argument('--attention-backend',choices=('flash_attn','xformers','flash_attn_3'),default='flash_attn'); e.set_defaults(fn=encode)
    c=subs.add_parser('compare'); c.add_argument('--generated',type=Path,default=BASE/'Item_03_SS64_T5_run01/T5_SurfaceAll'); c.add_argument('--gt',type=Path,default=BASE/'Item_03_GT64_ScaleMatched'); c.add_argument('--strict',type=Path,required=True); c.add_argument('--tolerant',type=Path,required=True); c.add_argument('--output',type=Path,required=True); c.add_argument('--roi',type=int,nargs=6,help='Optional half-open R64 anatomical ROI'); c.set_defaults(fn=compare)
    a=p.parse_args(); a.fn(a)

if __name__=='__main__': main()
